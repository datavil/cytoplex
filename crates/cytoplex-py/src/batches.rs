//! The iterator `Matrix.to_batches` returns (issue #22).
//!
//! Does: read a layer of a store from its first cell to its last, one stored cell block at
//! a time, and cut it into SciPy CSR matrices of `n_cells` rows. At most one decoded cell
//! block is held beside the batch being built. The arrays of a batch larger than a block have
//! room for the most such a batch can hold, the same for each: arrays that grew to the size of
//! each batch left pieces that macOS's allocator kept, more with every batch. The store is the one the plan scans, or the
//! temporary store [`materialize`](crate::materialize::materialize) wrote; the iterator
//! owns that one and deletes it with the last batch, on any error, and on drop. A store
//! replaced while it is read is `CP-E127`: its stamp is checked after every batch, before
//! the batch is handed out.
//! Does not: run the plan (it has run before the iterator exists), read ahead, or stream
//! from the executor.

use std::num::NonZeroUsize;

use cytoplex_core::{AtlasSchema, LayerDtype};
use cytoplex_error::CytoplexError;
use cytoplex_store::{
    AxisSelection, CellBlock, CellValues, CsrMatrix, FilesystemLayerReader, TileGrid,
};
use pyo3::prelude::*;

use crate::errors::to_py_err;
use crate::handles::{Layer, layer_dtype_name};
use crate::handoff;
use crate::materialize::Materialized;

/// The batches of a layer, in cell order: a Python iterator.
#[pyclass(module = "cytoplex._cytoplex", name = "_MatrixBatches")]
pub struct MatrixBatches {
    /// `None` once the last batch was returned or an error was raised.
    reading: Option<Reading>,
}

/// Where the reading of a layer is. Dropping it deletes a temporary store.
struct Reading {
    reader: FilesystemLayerReader,
    store: Materialized,
    layer: String,
    dtype: LayerDtype,
    /// Rows per batch.
    batch_cells: u64,
    /// The next cell to return.
    next_cell: u64,
    /// The cell block `next_cell` is in, once a batch ended inside it.
    block: Option<CellBlock>,
    /// The most entries a batch larger than a cell block can have.
    most_entries: usize,
}

impl MatrixBatches {
    /// Open `layer` of `store` to be read in batches of `batch_cells` cells. `scanned` is
    /// the schema the plan was built on, for a store that is read in place.
    ///
    /// # Errors
    /// `CP-E127` if the store is not the one scanned; those of opening the layer.
    pub fn open(
        store: Materialized,
        scanned: &AtlasSchema,
        layer: &str,
        dtype: LayerDtype,
        batch_cells: u64,
    ) -> Result<Self, CytoplexError> {
        let reader = open_layer(&store, scanned, layer)?;
        let n_cells = reader.grid().n_cells();
        let most_entries = most_entries(&reader, batch_cells);
        let reading = Reading {
            reader,
            store,
            layer: layer.to_owned(),
            dtype,
            batch_cells,
            next_cell: 0,
            block: None,
            most_entries,
        };
        Ok(Self {
            // Without cells there is no batch, and nothing to keep.
            reading: (n_cells > 0).then_some(reading),
        })
    }
}

/// The most entries of the cell blocks `batch_cells` consecutive cells can lie in.
fn most_entries(reader: &FilesystemLayerReader, batch_cells: u64) -> usize {
    let grid = reader.grid();
    let entries = reader.cell_block_entries().unwrap_or_else(|| {
        // A dense matrix, which may hold a value in every place.
        (0..grid.n_cell_blocks())
            .map(|block| grid.rows(block) * grid.n_features())
            .collect()
    });
    let blocks = batch_cells
        .div_ceil(grid.cell_block_size())
        .saturating_add(1);
    let blocks = usize::try_from(blocks).unwrap_or(usize::MAX);
    let most = entries
        .windows(blocks.clamp(1, entries.len().max(1)))
        .map(|blocks| blocks.iter().sum::<u64>())
        .max();
    usize::try_from(most.unwrap_or(0)).unwrap_or(usize::MAX)
}

/// A reader of `layer` of `store`. `scanned` is the schema the plan was built on, for a
/// store that is read in place.
///
/// # Errors
/// `CP-E127` if the store is not the one scanned; those of opening the layer.
pub fn open_layer(
    store: &Materialized,
    scanned: &AtlasSchema,
    layer: &str,
) -> Result<FilesystemLayerReader, CytoplexError> {
    if store.is_scanned_store() {
        store.source.check_schema(scanned)?;
    }
    let schema = store.source.schema()?;
    let grid = TileGrid::new(schema.n_cells, schema.n_features, schema.tiling)?;
    store.source.layer_reader(layer, grid)
}

/// The whole cell block of the cells `first..end`.
pub fn read_block(
    reader: &FilesystemLayerReader,
    first: u64,
    end: u64,
) -> Result<CellBlock, CytoplexError> {
    let cells = AxisSelection::Range(first..end);
    let blocks = reader
        .cell_blocks(&cells, &AxisSelection::All, NonZeroUsize::MIN)?
        .next();
    match blocks {
        Some(block) => Ok(block?.block),
        None => unreachable!("a selection of cells yields their block"),
    }
}

/// A value type of a stored layer.
pub trait Stored: Copy {
    /// Its name in the schema.
    const DTYPE: LayerDtype;
    /// `values`, if they are of this type.
    fn of(values: CellValues<'_>) -> Option<&[Self]>;
}

impl Stored for f32 {
    const DTYPE: LayerDtype = LayerDtype::Float32;
    fn of(values: CellValues<'_>) -> Option<&[Self]> {
        match values {
            CellValues::F32(values) => Some(values),
            CellValues::U32(_) => None,
        }
    }
}

impl Stored for u32 {
    const DTYPE: LayerDtype = LayerDtype::Uint32;
    fn of(values: CellValues<'_>) -> Option<&[Self]> {
        match values {
            CellValues::U32(values) => Some(values),
            CellValues::F32(_) => None,
        }
    }
}

/// The values of a block of `layer`, of the type the schema gives.
///
/// # Errors
/// `CP-E108`'s kind, [`CytoplexError::LayerDtype`], if they are of the other one.
pub fn values_of<'a, T: Stored>(
    block: &'a CellBlock,
    layer: &str,
) -> Result<&'a [T], CytoplexError> {
    T::of(block.data()).ok_or_else(|| CytoplexError::LayerDtype {
        layer: layer.to_owned(),
        stored: match block.data() {
            CellValues::F32(_) => layer_dtype_name(LayerDtype::Float32),
            CellValues::U32(_) => layer_dtype_name(LayerDtype::Uint32),
        }
        .to_owned(),
        requested: layer_dtype_name(T::DTYPE).to_owned(),
    })
}

impl Reading {
    fn is_done(&self) -> bool {
        self.next_cell >= self.reader.grid().n_cells()
    }

    /// The next batch, from one version of the store.
    fn next_batch(&mut self) -> Result<Layer, CytoplexError> {
        let batch = match self.dtype {
            LayerDtype::Float32 => self.build().map(Layer::Float32),
            LayerDtype::Uint32 => self.build().map(Layer::Uint32),
        };
        // A replaced store explains any other error, so it is reported first.
        self.store.source.check_scanned()?;
        batch
    }

    /// Copy the rows of the next batch out of the cell blocks that hold them.
    fn build<T: Stored>(&mut self) -> Result<CsrMatrix<T>, CytoplexError> {
        let (n_cells, size) = (
            self.reader.grid().n_cells(),
            self.reader.grid().cell_block_size(),
        );
        let first = self.next_cell;
        let end = first.saturating_add(self.batch_cells).min(n_cells);
        let mut batch = CsrMatrix {
            n_cells: end - first,
            n_features: self.reader.grid().n_features(),
            indptr: Vec::with_capacity((end - first) as usize + 1),
            indices: Vec::new(),
            data: Vec::new(),
        };
        batch.indptr.push(0);
        let larger_than_a_block = self.batch_cells > size;
        if larger_than_a_block {
            // Room not used takes no memory: the system gives pages when they are written.
            batch.indices.reserve_exact(self.most_entries);
            batch.data.reserve_exact(self.most_entries);
        }
        while self.next_cell < end {
            let block_first = self.next_cell / size * size;
            let block_end = (block_first + size).min(n_cells);
            let block = match self.block.take() {
                Some(block) => block,
                None => read_block(&self.reader, block_first, block_end)?,
            };
            let stop = end.min(block_end);
            let rows = &block.indptr()
                [(self.next_cell - block_first) as usize..=(stop - block_first) as usize];
            let (from, to) = (rows[0], rows[rows.len() - 1]);
            let entries = from as usize..to as usize;
            let values = values_of::<T>(&block, &self.layer)?;
            let before = batch.indices.len() as u64;
            batch
                .indptr
                .extend(rows[1..].iter().map(|&row_end| before + (row_end - from)));
            batch
                .indices
                .extend_from_slice(&block.indices()[entries.clone()]);
            batch.data.extend_from_slice(&values[entries]);
            self.next_cell = stop;
            if stop < block_end {
                self.block = Some(block);
            }
        }
        if !larger_than_a_block {
            // The caller keeps these arrays: without the room they grew by.
            batch.indices.shrink_to_fit();
            batch.data.shrink_to_fit();
        }
        Ok(batch)
    }
}

#[pymethods]
impl MatrixBatches {
    fn __iter__(this: PyRef<'_, Self>) -> PyRef<'_, Self> {
        this
    }

    fn __next__<'py>(&mut self, py: Python<'py>) -> PyResult<Option<Bound<'py, PyAny>>> {
        // Taken out: an error on any path below drops it, and the temporary store with it.
        let Some(mut reading) = self.reading.take() else {
            return Ok(None);
        };
        let (reading, batch) = py
            .detach(move || {
                let batch = reading.next_batch()?;
                // Dropped here after the last batch, which needs the store no more.
                Ok(((!reading.is_done()).then_some(reading), batch))
            })
            .map_err(|error: CytoplexError| to_py_err(py, &error))?;
        py.check_signals()?;
        let batch = match batch {
            Layer::Float32(matrix) => handoff::to_scipy(py, matrix),
            Layer::Uint32(matrix) => handoff::to_scipy(py, matrix),
        }?;
        self.reading = reading;
        Ok(Some(batch))
    }
}
