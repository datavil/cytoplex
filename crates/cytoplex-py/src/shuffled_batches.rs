//! The iterator `Matrix.to_shuffled_batches` returns (issue #36).
//!
//! Does: give the rows of a layer in the order of
//! [`shuffled_order`](cytoplex_exec::shuffled_order), in SciPy CSR matrices of `n_cells`
//! rows, each with the numbers of its rows. A stored cell block is read once, when its
//! first cell is due, and its rows are kept in the order they are due, in parts that are
//! freed as they are given out: at most about a third more than the rows still to come
//! stays in memory. The store is owned, deleted and checked as by [`crate::batches`].
//! Does not: run the plan (it has run before the iterator exists), or read ahead.

use cytoplex_core::{AtlasSchema, LayerDtype};
use cytoplex_error::CytoplexError;
use cytoplex_exec::shuffled_order;
use cytoplex_store::{CellBlock, CsrMatrix, FilesystemLayerReader};
use numpy::PyArray1;
use pyo3::prelude::*;

use crate::batches::{Stored, open_layer, read_block, values_of};
use crate::errors::to_py_err;
use crate::handles::Layer;
use crate::handoff;
use crate::materialize::Materialized;

/// Each part of a block holds this share of the rows left when it is cut.
const PART_SHARE: usize = 4;
/// The fewest rows of a part, but for the last.
const PART_ROWS: usize = 64;

/// How the cells are shuffled.
#[derive(Debug, Clone, Copy)]
pub struct Shuffle {
    /// The seed.
    pub seed: u64,
    /// The pass over the cells; each has its own order.
    pub epoch: u64,
    /// The blocks' worth of cells each cell is drawn from.
    pub mix_blocks: u64,
}

/// The shuffled batches of a layer: a Python iterator.
#[pyclass(module = "cytoplex._cytoplex", name = "_ShuffledBatches")]
pub struct ShuffledBatches {
    /// `None` once the last batch was returned or an error was raised.
    reading: Option<Reading>,
}

/// Where the reading of a layer is. Dropping it deletes a temporary store.
struct Reading {
    reader: FilesystemLayerReader,
    store: Materialized,
    layer: String,
    batch_cells: u64,
    /// Every cell, in the order given out.
    order: Vec<u32>,
    /// How many were given out.
    done: usize,
    held: Held,
}

/// What is left of the blocks read, one slot per block of the store.
enum Held {
    Float32(Vec<Block<f32>>),
    Uint32(Vec<Block<u32>>),
}

/// The rows of a block not yet given out, in the order they are due.
#[derive(Clone)]
struct Block<T> {
    /// The parts, the next one last; empty before the block is read.
    parts: Vec<CsrMatrix<T>>,
    /// The rows of the next part already given out.
    given: usize,
}

impl ShuffledBatches {
    /// Open `layer` of `store` to be read in shuffled batches of `batch_cells` cells.
    ///
    /// # Errors
    /// Those of [`open_layer`].
    pub fn open(
        store: Materialized,
        scanned: &AtlasSchema,
        layer: &str,
        dtype: LayerDtype,
        batch_cells: u64,
        shuffle: Shuffle,
    ) -> Result<Self, CytoplexError> {
        let reader = open_layer(&store, scanned, layer)?;
        let grid = reader.grid();
        // The format allows no more cells than a u32 counts (format.md §4.5).
        let n_cells = u32::try_from(grid.n_cells()).unwrap_or(u32::MAX);
        let order = shuffled_order(
            n_cells,
            grid.cell_block_size(),
            shuffle.mix_blocks,
            shuffle.seed,
            shuffle.epoch,
        );
        let n_blocks = grid.n_cells().div_ceil(grid.cell_block_size()) as usize;
        let reading = Reading {
            reader,
            store,
            layer: layer.to_owned(),
            batch_cells,
            order,
            done: 0,
            held: match dtype {
                LayerDtype::Float32 => Held::Float32(vec![Block::unread(); n_blocks]),
                LayerDtype::Uint32 => Held::Uint32(vec![Block::unread(); n_blocks]),
            },
        };
        Ok(Self {
            reading: (n_cells > 0).then_some(reading),
        })
    }
}

impl Reading {
    /// The next batch and its row numbers, from one version of the store.
    fn next_batch(&mut self) -> Result<(Layer, Vec<i64>), CytoplexError> {
        let left = self.order.len() - self.done;
        let end = self.done + usize::try_from(self.batch_cells).map_or(left, |n| n.min(left));
        let due = Due {
            reader: &self.reader,
            layer: &self.layer,
            order: &self.order,
            from: self.done,
            end,
        };
        let batch = match &mut self.held {
            Held::Float32(blocks) => due.collect(blocks).map(Layer::Float32),
            Held::Uint32(blocks) => due.collect(blocks).map(Layer::Uint32),
        };
        // A replaced store explains any other error, so it is reported first.
        self.store.source.check_scanned()?;
        let rows = &self.order[self.done..end];
        self.done = end;
        Ok((batch?, rows.iter().map(|&row| i64::from(row)).collect()))
    }
}

/// The batch `order[from..end]` of a layer.
struct Due<'a> {
    reader: &'a FilesystemLayerReader,
    layer: &'a str,
    order: &'a [u32],
    from: usize,
    end: usize,
}

impl Due<'_> {
    /// Copy the batch out of `blocks`, reading those it is the first to need.
    fn collect<T: Stored>(&self, blocks: &mut [Block<T>]) -> Result<CsrMatrix<T>, CytoplexError> {
        let size = self.reader.grid().cell_block_size();
        let mut batch = empty(self.end - self.from, self.reader.grid().n_features());
        for position in self.from..self.end {
            let number = u64::from(self.order[position]) / size;
            let block = &mut blocks[number as usize];
            if block.parts.is_empty() {
                // Its first cell: a block is emptied only by its last one.
                *block = self.read(number * size, position)?;
            }
            block.give(&mut batch);
        }
        // The caller keeps these arrays: without the room they grew by.
        batch.indices.shrink_to_fit();
        batch.data.shrink_to_fit();
        Ok(batch)
    }

    /// Read the block of the cells from `first`, the earliest of which is due at `position`.
    fn read<T: Stored>(&self, first: u64, position: usize) -> Result<Block<T>, CytoplexError> {
        let grid = self.reader.grid();
        let end = (first + grid.cell_block_size()).min(grid.n_cells());
        let block = read_block(self.reader, first, end)?;
        let values = values_of::<T>(&block, self.layer)?;
        let mut rows = self.order[position..]
            .iter()
            .map(|&cell| u64::from(cell))
            .filter(|cell| (first..end).contains(cell))
            .map(|cell| (cell - first) as usize);
        let mut left = (end - first) as usize;
        let mut parts = Vec::new();
        while left > 0 {
            let n = left.div_ceil(PART_SHARE).max(PART_ROWS).min(left);
            let part: Vec<usize> = rows.by_ref().take(n).collect();
            parts.push(gather(&block, values, &part));
            left -= n;
        }
        parts.reverse();
        Ok(Block { parts, given: 0 })
    }
}

impl<T: Stored> Block<T> {
    fn unread() -> Self {
        Self {
            parts: Vec::new(),
            given: 0,
        }
    }

    /// Append the next row to `batch`, and free the part it was the last of.
    fn give(&mut self, batch: &mut CsrMatrix<T>) {
        let Some(part) = self.parts.last() else {
            unreachable!("a cell is due once")
        };
        append(batch, &part.indptr, &part.indices, &part.data, self.given);
        self.given += 1;
        if self.given as u64 == part.n_cells {
            self.parts.pop();
            self.given = 0;
        }
    }
}

/// A matrix without rows, with room for the pointers of `rows`.
fn empty<T>(rows: usize, n_features: u64) -> CsrMatrix<T> {
    let mut indptr = Vec::with_capacity(rows + 1);
    indptr.push(0);
    CsrMatrix {
        n_cells: 0,
        n_features,
        indptr,
        indices: Vec::new(),
        data: Vec::new(),
    }
}

/// Append row `row` of the CSR arrays given to `target`.
fn append<T: Copy>(
    target: &mut CsrMatrix<T>,
    indptr: &[u64],
    indices: &[u32],
    data: &[T],
    row: usize,
) {
    let entries = indptr[row] as usize..indptr[row + 1] as usize;
    target.indices.extend_from_slice(&indices[entries.clone()]);
    target.data.extend_from_slice(&data[entries]);
    target.indptr.push(target.indices.len() as u64);
    target.n_cells += 1;
}

/// The rows `rows` of `block`, whose values are `values`, in arrays of their exact size.
fn gather<T: Copy>(block: &CellBlock, values: &[T], rows: &[usize]) -> CsrMatrix<T> {
    let indptr = block.indptr();
    let nnz: u64 = rows.iter().map(|&row| indptr[row + 1] - indptr[row]).sum();
    let mut part = empty(rows.len(), block.n_features());
    part.indices.reserve_exact(nnz as usize);
    part.data.reserve_exact(nnz as usize);
    for &row in rows {
        append(&mut part, indptr, block.indices(), values, row);
    }
    part
}

/// A batch as a `scipy.sparse.csr_matrix`, and the row of each of its cells.
type BatchAndRows<'py> = (Bound<'py, PyAny>, Bound<'py, PyArray1<i64>>);

#[pymethods]
impl ShuffledBatches {
    fn __iter__(this: PyRef<'_, Self>) -> PyRef<'_, Self> {
        this
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<BatchAndRows<'py>>> {
        // Taken out: an error on any path below drops it, and the temporary store with it.
        let Some(mut reading) = self.reading.take() else {
            return Ok(None);
        };
        let (reading, batch, rows) = py
            .detach(move || {
                let (batch, rows) = reading.next_batch()?;
                // Dropped here after the last batch, which needs the store no more.
                let more = reading.done < reading.order.len();
                Ok((more.then_some(reading), batch, rows))
            })
            .map_err(|error: CytoplexError| to_py_err(py, &error))?;
        py.check_signals()?;
        let batch = match batch {
            Layer::Float32(matrix) => handoff::to_scipy(py, matrix),
            Layer::Uint32(matrix) => handoff::to_scipy(py, matrix),
        }?;
        self.reading = reading;
        Ok(Some((batch, PyArray1::from_vec(py, rows))))
    }
}
