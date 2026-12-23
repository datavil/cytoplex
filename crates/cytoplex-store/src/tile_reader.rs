//! Read selected tiles of a layer in parallel and stream them as `CellBlock`s
//! (format.md §4.7, §4.8, §3 and §11 on open).
//!
//! Does: open a layer after checking the store's `format_version`, then for a cell and a
//! feature selection read exactly the tiles in the product of the selected cell blocks and
//! feature blocks (projection and predicate), check each tile, filter unselected rows and
//! features in memory, and yield one [`SelectedBlock`] per selected cell block, in cell
//! order, whatever the thread count (R11).
//! [`LayerReader::cell_blocks_of_rows`] splits each cell block into blocks of at most a
//! given number of selected rows, reading only those rows' entries of each tile (task
//! 5.5's smaller blocks). A stream given [`BlockBuffers`] ([`CellBlocks::with_buffers`],
//! cytoplex-exec's block pool) joins its blocks into buffers taken from them, so a stream
//! whose consumer gives its blocks back allocates no new block buffers once they have
//! grown (task 5.18). The tiles of adjacent feature blocks of a cell block are read
//! together, one read per array, so each inner chunk is decoded once and each shard opened
//! once (task 12.10).
//! Does not: resolve names, evaluate predicates, plan or choose a block size for a
//! memory limit (tasks 3.x, 4.x, 5.5); it takes plain, canonical position selections.
//! Never writes.

use std::collections::{BTreeSet, VecDeque};
use std::num::{NonZeroU64, NonZeroUsize};
use std::path::Path;
use std::sync::Arc;

use cytoplex_core::H5adScan;
use cytoplex_error::CytoplexError;
use rayon::prelude::*;
use zarrs::array::Array;
use zarrs::array_subset::ArraySubset;
use zarrs::storage::ReadableStorageTraits;

use crate::aligned_buffer::AlignedBuffer;
use crate::atlas_source::AtlasSource;
use crate::cell_block::{CellBlock, CellBlockParts, CellData};
use crate::h5ad_layer::{H5Value, H5adLayer};
use crate::layer_open::{OpenedLayer, ValueDtype, open_layer};
use crate::selection::{AxisSelection, BlockPick, block_picks};
use crate::store_storage::StoreStorage;
use crate::store_version::check_format_version;
use crate::stored_numbers::space_for;
use crate::table_axis::TableAxis;
use crate::tile_decode::{check_tile_indptr, check_tile_rows};
use crate::tiling::TileGrid;
use crate::value::LayerValue;
use crate::zarr_arrays::store_io;

/// Where a [`CellBlocks`] stream takes the empty buffers it joins its blocks into
/// (task 5.18): cytoplex-exec's `CellBlockPool`, which gets back the blocks a stream is
/// done with. Without one, every block is joined into new buffers.
pub trait BlockBuffers: Sync {
    /// Empty buffers for a block of `dtype` values (they may keep the capacity of
    /// blocks given back before). `entries` is about what the densest block of the stream
    /// holds: buffers with that room serve every block and never grow.
    fn take(&self, dtype: ValueDtype, entries: usize) -> CellBlockParts;
}

/// A reader of one layer that reads only the tiles a selection touches.
///
/// Generic over the Zarr storage, so a test can count reads through a wrapping store
/// and remote stores (task 2.8) reuse it. Reading never modifies the store.
pub struct LayerReader<S: ?Sized> {
    store: String,
    grid: TileGrid,
    layer: Backing<S>,
    /// The scanned store the blocks must come from, checked after every read of one.
    source: Option<AtlasSource>,
}

/// A [`LayerReader`] of a local store or an `.h5ad` file.
pub type FilesystemLayerReader = LayerReader<StoreStorage>;

/// Where a [`LayerReader`]'s rows come from.
enum Backing<S: ?Sized> {
    /// The tiles of a stored layer.
    Tiles(Box<OpenedLayer<S>>),
    /// A matrix of an `.h5ad` file: each cell block is one tile over every feature.
    H5ad(Box<H5adLayer>),
}

/// One cell block's selected rows (or, from [`LayerReader::cell_blocks_of_rows`], a
/// run of them), as yielded by [`LayerReader::cell_blocks`].
#[derive(Debug, Clone, PartialEq)]
pub struct SelectedBlock {
    /// The cell block `b` the rows come from (format.md §4.1).
    pub cell_block: u64,
    /// Table position of the cell of each row, increasing.
    pub cells: Vec<u64>,
    /// The rows over the selected features.
    pub block: CellBlock,
}

/// The tiles of a run of adjacent feature blocks of one cell block, read together
/// (task 12.10): their `indptr` rows and the entries of the rows read, one read per
/// array (format.md §4.3). A run's tiles are adjacent in `indices` and `data`
/// (tile `b * n_feature_blocks + g`), so reading them at once decodes each inner chunk once
/// and opens each shard once, where reading tile by tile decoded the chunk at every
/// tile boundary twice.
struct TileRun<T> {
    /// The run's `indptr` rows, one per tile, `indptr_len` values each.
    indptr: Vec<u32>,
    indices: Vec<u32>,
    data: Vec<T>,
    /// Where each tile's read entries start in `indices` and `data`, and the `indptr`
    /// of its first row read (its `first_entry`).
    tiles: Vec<(usize, u32)>,
}

/// One read tile, a view into its [`TileRun`]: its `indptr` row and the entries of the
/// rows read.
struct Tile<'a, T> {
    indptr: &'a [u32],
    /// `indptr` of the first row read: `indices[0]` is the tile's entry `first_entry`.
    first_entry: u32,
    indices: &'a [u32],
    data: &'a [T],
}

impl<S: ?Sized + ReadableStorageTraits + 'static> LayerReader<S> {
    /// Open layer `layer` of the store in `storage`.
    ///
    /// Checks the store's `format_version` (format.md §3, §11), opens the layer's arrays
    /// against `grid`, and reads and checks `tile_offsets` (§4.7 step 1, §1.2). `grid`
    /// holds the store's `n_cells`, `n_features` and tiling from `schema.json` (§8). `store`
    /// names the store in error messages.
    ///
    /// # Errors
    /// - `CP-E116` if `storage` is not a cytoplex store, `CP-E115` if its version is not
    ///   supported.
    /// - `CP-E102` if `layer` breaks format.md §2.1, `CP-E109` if there is no such layer.
    /// - `CP-E107` if the layer's arrays break format.md §4.
    /// - `CP-E110` if the storage fails.
    pub fn open(
        storage: Arc<S>,
        store: &str,
        layer: &str,
        grid: TileGrid,
    ) -> Result<Self, CytoplexError> {
        let version = check_format_version(&*storage, store)?;
        let layer = open_layer(&storage, store, layer, &grid, Some(&version))?;
        Ok(Self {
            store: store.to_owned(),
            grid,
            layer: Backing::Tiles(Box::new(layer)),
            source: None,
        })
    }

    /// This reader of a layer of `source`: its blocks are refused (`CP-E127`) once another
    /// store is in the place of the one scanned.
    pub(crate) fn of_source(mut self, source: AtlasSource) -> Self {
        self.source = Some(source);
        self
    }

    /// The layer's tile grid.
    pub fn grid(&self) -> &TileGrid {
        &self.grid
    }

    /// Entries of each cell block, or `None` for a matrix of an `.h5ad` file that does not
    /// tell without being read (a dense one). Reads nothing: the positions were read when
    /// the layer was opened.
    pub(crate) fn cell_block_entries(&self) -> Option<Vec<u64>> {
        let blocks = 0..self.grid.n_cell_blocks();
        match &self.layer {
            Backing::Tiles(layer) => {
                let per_block = self.grid.n_feature_blocks() as usize;
                Some(
                    blocks
                        .map(|block| {
                            let first = block as usize * per_block;
                            layer.tile_offsets[first + per_block] - layer.tile_offsets[first]
                        })
                        .collect(),
                )
            }
            Backing::H5ad(layer) => {
                let indptr = layer.indptr()?;
                let size = self.grid.cell_block_size();
                Some(
                    blocks
                        .map(|block| {
                            let first = block * size;
                            let end = first + self.grid.rows(block);
                            indptr[end as usize].saturating_sub(indptr[first as usize])
                        })
                        .collect(),
                )
            }
        }
    }

    /// The store name given to [`LayerReader::open`].
    pub fn store(&self) -> &str {
        &self.store
    }

    /// Stream the `cells` x `features` part of the layer, one [`SelectedBlock`] per cell
    /// block that holds a selected cell, in cell order.
    ///
    /// Reads exactly the tiles `(b, g)` with `b` a selected cell block and `g` a selected
    /// feature block, skipping empty ones (format.md §4.7); 3 features in one feature block
    /// read one tile per selected cell block. CellBlock `indices` are positions in
    /// `features` (§4.8). Up to `blocks_in_flight` cell blocks are read at once, their
    /// tiles in parallel on the current rayon pool; the output is the same on any thread
    /// count (R11). An empty cell selection yields nothing; an empty feature selection
    /// yields rows without entries and reads no tiles.
    ///
    /// # Errors
    /// `CP-E114` before reading anything if a selection is out of range or not strictly
    /// increasing. While streaming, an item is `CP-E107` for a tile that breaks
    /// format.md §4.3 or `CP-E110` if the storage fails; the stream ends after it.
    pub fn cell_blocks(
        &self,
        cells: &AxisSelection,
        features: &AxisSelection,
        blocks_in_flight: NonZeroUsize,
    ) -> Result<CellBlocks<'_, S>, CytoplexError> {
        // A cell block never holds more than C selected rows: nothing is split.
        let max_rows = NonZeroU64::new(self.grid.cell_block_size()).unwrap_or(NonZeroU64::MIN);
        self.cell_blocks_of_rows(cells, features, max_rows, blocks_in_flight)
    }

    /// As [`LayerReader::cell_blocks`], but each cell block's selected rows come as
    /// blocks of at most `max_rows` rows, in cell order (task 5.5: smaller blocks for a
    /// memory limit); a block's [`SelectedBlock::cell_block`] is the cell block its
    /// rows come from. A cell block with more selected rows than `max_rows` is split,
    /// and each part reads, per tile, the tile's `indptr` (checked whole) and only the
    /// entries of the local rows from its first to its last selected row (checked).
    /// A cell block that is not split is read as by [`LayerReader::cell_blocks`]: its
    /// whole tiles, every row checked.
    ///
    /// # Errors
    /// As [`LayerReader::cell_blocks`].
    pub fn cell_blocks_of_rows(
        &self,
        cells: &AxisSelection,
        features: &AxisSelection,
        max_rows: NonZeroU64,
        blocks_in_flight: NonZeroUsize,
    ) -> Result<CellBlocks<'_, S>, CytoplexError> {
        self.cell_blocks_in_parts(cells, features, max_rows, max_rows, blocks_in_flight)
    }

    /// As [`LayerReader::cell_blocks_of_rows`] reading blocks of at most `max_rows`
    /// rows, each then cut into blocks of at most `part_rows` rows in memory (task
    /// 5.14): a read's tiles are read and decoded once, and its parts are joined from
    /// them in parallel, each part's rows as [`LayerReader::cell_blocks`] joins them
    /// (the same bits). `blocks_in_flight` counts the reads at once, not the parts.
    /// With `part_rows >= max_rows` it is [`LayerReader::cell_blocks_of_rows`].
    ///
    /// # Errors
    /// As [`LayerReader::cell_blocks`].
    pub fn cell_blocks_in_parts(
        &self,
        cells: &AxisSelection,
        features: &AxisSelection,
        max_rows: NonZeroU64,
        part_rows: NonZeroU64,
        blocks_in_flight: NonZeroUsize,
    ) -> Result<CellBlocks<'_, S>, CytoplexError> {
        let grid = &self.grid;
        let cell_picks = block_picks(
            cells,
            TableAxis::Cells,
            grid.n_cells(),
            grid.cell_block_size(),
        )?
        .iter()
        .flat_map(|pick| {
            let parts = pick.split(max_rows.get());
            let split = parts.len() > 1;
            parts.into_iter().map(move |part| (part, split))
        })
        .collect();
        let feature_block_size = match &self.layer {
            Backing::Tiles(_) => grid.feature_block_size(),
            Backing::H5ad(_) => grid.n_features().max(1),
        };
        let feature_picks = block_picks(
            features,
            TableAxis::Features,
            grid.n_features(),
            feature_block_size,
        )?;
        let n_features = feature_picks.iter().map(BlockPick::len).sum();
        Ok(CellBlocks {
            reader: self,
            cell_picks,
            feature_picks,
            n_features,
            part_rows: usize::try_from(part_rows.get()).unwrap_or(usize::MAX),
            next: 0,
            blocks_in_flight: blocks_in_flight.get(),
            ready: VecDeque::new(),
            buffers: None,
        })
    }

    /// Read the selected rows of one cell pick over every selected feature block: its
    /// tiles once, then its rows joined in parts of at most `part_rows` rows, the
    /// parts in parallel and in cell order (task 5.14; one part when it fits).
    fn read_parts(
        &self,
        (cell_pick, split): &(BlockPick, bool),
        feature_picks: &[BlockPick],
        n_features: u64,
        part_rows: usize,
        buffers: Option<&dyn BlockBuffers>,
    ) -> Vec<Result<SelectedBlock, CytoplexError>> {
        let dtype = match &self.layer {
            Backing::Tiles(layer) => layer.dtype,
            Backing::H5ad(layer) => layer.dtype,
        };
        let features = (feature_picks, n_features);
        let block = match dtype {
            ValueDtype::F32 => self
                .read_parts_of::<f32>(cell_pick, *split, features, part_rows, buffers)
                .map(|parts| {
                    parts
                        .into_iter()
                        .map(|(rows, (indptr, indices, data))| {
                            let data = CellData::F32(data);
                            (rows, CellBlock::new(indptr, indices, data, n_features))
                        })
                        .collect::<Vec<_>>()
                }),
            ValueDtype::U32 => self
                .read_parts_of::<u32>(cell_pick, *split, features, part_rows, buffers)
                .map(|parts| {
                    parts
                        .into_iter()
                        .map(|(rows, (indptr, indices, data))| {
                            let data = CellData::U32(data);
                            (rows, CellBlock::new(indptr, indices, data, n_features))
                        })
                        .collect::<Vec<_>>()
                }),
        };
        let parts = match block {
            Ok(parts) => parts,
            Err(error) => return vec![Err(error)],
        };
        let first_cell = cell_pick.block * self.grid.cell_block_size();
        parts
            .into_iter()
            .map(|(rows, block)| {
                Ok(SelectedBlock {
                    cell_block: cell_pick.block,
                    cells: rows
                        .into_iter()
                        .map(|row| first_cell + u64::from(row))
                        .collect(),
                    block,
                })
            })
            .collect()
    }

    /// [`LayerReader::read_parts`] for values of type `T`: each part's local rows and
    /// its joined block. `n_features` is the number of features `feature_picks` select.
    fn read_parts_of<T: H5Value>(
        &self,
        cell_pick: &BlockPick,
        split: bool,
        (feature_picks, n_features): (&[BlockPick], u64),
        part_rows: usize,
        buffers: Option<&dyn BlockBuffers>,
    ) -> Result<Vec<JoinedPart<T>>, CytoplexError> {
        let (at, read) = match &self.layer {
            Backing::Tiles(layer) => {
                let runs = self.tile_runs(layer, cell_pick, split, feature_picks);
                // Collect every result in feature block order, then take the first error,
                // so the error reported does not depend on the thread count (R11).
                let read = runs
                    .par_iter()
                    .map(|run| {
                        self.read_run::<T>(layer, cell_pick, split, &feature_picks[run.clone()])
                    })
                    .collect::<Vec<_>>()
                    .into_iter()
                    .collect::<Result<Vec<_>, _>>()?;
                (runs_at(feature_picks.len(), &runs), read)
            }
            // No feature selected: rows without entries, nothing read.
            Backing::H5ad(_) if feature_picks.is_empty() => (Vec::new(), Vec::new()),
            Backing::H5ad(layer) => (
                vec![Some((0, 0))],
                vec![self.read_h5ad_rows::<T>(layer, cell_pick)?],
            ),
        };
        let tiles = run_tiles(&at, &read);
        let rows = cell_pick.locals();
        let part_rows = part_rows.max(1);
        let room = self.joined_room(feature_picks, n_features, part_rows.min(rows.len()));
        // An indexed parallel collect keeps the parts in cell order (R11).
        Ok(rows
            .par_chunks(part_rows)
            .map(|rows| {
                let empty = empty_joined(buffers, room);
                (rows.to_vec(), join_rows(rows, feature_picks, &tiles, empty))
            })
            .collect())
    }

    /// The entries the buffers of a joined block of `n_rows` rows get room for: as
    /// [`LayerReader::densest_rows`], at most every cell of the block.
    fn joined_room(&self, feature_picks: &[BlockPick], n_features: u64, n_rows: usize) -> usize {
        let (Some(first), Some(last)) = (feature_picks.first(), feature_picks.last()) else {
            return 0;
        };
        let densest = match &self.layer {
            Backing::Tiles(layer) => self.densest_rows(layer, (first.block, last.block), n_rows),
            Backing::H5ad(layer) => layer.densest_rows(n_rows as u64),
        };
        let cells = usize::try_from(n_features).map_or(usize::MAX, |n| n.saturating_mul(n_rows));
        densest.min(cells)
    }

    /// The rows `cell_pick` spans of an `.h5ad` file's matrix, as a run of one tile over
    /// every feature. `indptr` covers the cell block's rows up to the last one read.
    fn read_h5ad_rows<T: H5Value>(
        &self,
        layer: &H5adLayer,
        cell_pick: &BlockPick,
    ) -> Result<TileRun<T>, CytoplexError> {
        let first_cell = cell_pick.block * self.grid.cell_block_size();
        let (first_row, last_row) = cell_pick.span();
        let rows = layer
            .read_rows::<T>(first_cell + u64::from(first_row)..first_cell + u64::from(last_row))?;
        let mut indptr = vec![0; first_row as usize];
        indptr.extend_from_slice(&rows.indptr);
        Ok(TileRun {
            indptr,
            indices: rows.indices,
            data: rows.data,
            tiles: vec![(0, 0)],
        })
    }

    /// The runs of `feature_picks` (as ranges of their positions) whose tiles in
    /// `cell_pick`'s cell block are read together: adjacent feature blocks with non-empty
    /// tiles, each tile within its size bound (format.md §4.5). A tile over its bound
    /// or of a `split` pick (whose rows read are not adjacent to the next tile's) is a
    /// run of its own; an empty tile is in none, so it is not read (format.md §4.7).
    /// Fixed by the store and the selection, never by the thread count (R11).
    fn tile_runs(
        &self,
        layer: &OpenedLayer<S>,
        cell_pick: &BlockPick,
        split: bool,
        feature_picks: &[BlockPick],
    ) -> Vec<std::ops::Range<usize>> {
        let grid = &self.grid;
        let block = cell_pick.block;
        let mut runs: Vec<std::ops::Range<usize>> = Vec::new();
        // Whether the last run may grow by the next adjacent tile.
        let mut open = false;
        for (at, feature_pick) in feature_picks.iter().enumerate() {
            let (start, end) = self.tile_entries(layer, block, feature_pick.block);
            if start == end {
                open = false;
                continue;
            }
            let within = end - start <= grid.rows(block) * grid.width(feature_pick.block);
            let adjacent = at > 0 && feature_picks[at - 1].block + 1 == feature_pick.block;
            match runs.last_mut() {
                Some(run) if open && within && adjacent && run.end == at => run.end = at + 1,
                _ => runs.push(at..at + 1),
            }
            open = within && !split;
        }
        runs
    }

    /// Tile `(block, feature_block)`'s entries in `indices` and `data`, from
    /// `tile_offsets` (checked on open).
    fn tile_entries(&self, layer: &OpenedLayer<S>, block: u64, feature_block: u64) -> (u64, u64) {
        let tile = (block * self.grid.n_feature_blocks() + feature_block) as usize;
        (layer.tile_offsets[tile], layer.tile_offsets[tile + 1])
    }

    /// About the entries `n_rows` rows of tiles `first..=last` hold in the cell block
    /// where these tiles hold the most: the room a read's vectors get (issue #69).
    /// Vectors of one size are reused by the allocator once freed. At each block's own
    /// size, on a store whose blocks grow, none freed is large enough for the next, and
    /// macOS keeps them all: three times what the run held. Room that no entry fills is
    /// never touched, so it is not in the process's memory.
    fn densest_rows(
        &self,
        layer: &OpenedLayer<S>,
        (first, last): (u64, u64),
        n_rows: usize,
    ) -> usize {
        let densest = (0..self.grid.n_cell_blocks())
            .map(|block| {
                self.tile_entries(layer, block, last).1 - self.tile_entries(layer, block, first).0
            })
            .max()
            .unwrap_or(0);
        let rows = u128::from(self.grid.cell_block_size().max(1));
        let entries = (u128::from(densest) * n_rows as u128).div_ceil(rows);
        usize::try_from(entries).unwrap_or(0)
    }

    /// Read and check the tiles `(block, g)` of a run from
    /// [`LayerReader::tile_runs`] (format.md §4.7), with `block` the cell pick's: their
    /// `indptr` rows in one read, then their entries in one read per array (only those
    /// of the local rows the pick spans if it is `split` from its cell block, which is
    /// then the run's only tile). The tiles are checked in feature block order, each its
    /// `indptr` and then its rows, as reading them one by one did.
    fn read_run<T: LayerValue>(
        &self,
        layer: &OpenedLayer<S>,
        cell_pick: &BlockPick,
        split: bool,
        run: &[BlockPick],
    ) -> Result<TileRun<T>, CytoplexError> {
        let block = cell_pick.block;
        let grid = &self.grid;
        let rows = grid.rows(block);
        // A run of more than one tile has every tile within its bound (tile_runs).
        if let [feature_pick] = run {
            let (start, end) = self.tile_entries(layer, block, feature_pick.block);
            let width = grid.width(feature_pick.block);
            // tile_offsets passed check_tile_offsets, so end >= start. Bound the tile
            // before allocating for it (format.md §4.5: tile nnz <= rows(b) * width(g)).
            if end - start > rows * width {
                return Err(CytoplexError::CorruptLayer {
                    layer: layer.name.clone(),
                    problem: format!(
                        "tile ({block}, {}): tile_offsets gives {} entries, more than its {rows} x {width} cells",
                        feature_pick.block,
                        end - start
                    ),
                });
            }
        }
        let (Some(first), Some(last)) = (run.first(), run.last()) else {
            return Ok(TileRun {
                indptr: Vec::new(),
                indices: Vec::new(),
                data: Vec::new(),
                tiles: Vec::new(),
            });
        };
        let row_len = grid.indptr_len() as usize;
        let indptr: Vec<u32> = read_subset(
            &layer.indptr,
            &[
                block..block + 1,
                first.block..last.block + 1,
                0..grid.indptr_len(),
            ],
        )?;
        // The rows read: all of them, or a split pick's span (a run of one tile). The
        // pick's local rows lie below rows(b) (block_picks' bound).
        let (first_row, last_row) = if split {
            cell_pick.span()
        } else {
            (0, rows as u32)
        };
        let (first_row, last_row) = (first_row as usize, last_row as usize);
        let run_start = self.tile_entries(layer, block, first.block).0;
        // Each tile's first and last entry read, within the layer. A split tile's come
        // from its indptr, so check it before it sizes a read.
        let (read_start, read_end) = if split {
            let (start, end) = self.tile_entries(layer, block, first.block);
            check_tile_indptr(
                &layer.name,
                (block, first.block),
                &indptr,
                rows as usize,
                end - start,
            )?;
            (
                start + u64::from(indptr[first_row]),
                start + u64::from(indptr[last_row]),
            )
        } else {
            (run_start, self.tile_entries(layer, block, last.block).1)
        };
        let room = self.densest_rows(layer, (first.block, last.block), last_row - first_row);
        let (indices, data) = if read_start == read_end {
            (Vec::new(), Vec::new())
        } else {
            let indices: Vec<u32> = if layer.narrow_indices {
                read_entries_widened::<S, u16, u32>(&layer.indices, read_start..read_end, room)?
            } else {
                read_entries(&layer.indices, read_start..read_end, room)?
            };
            layer.check_indices_present(read_start, &indices)?;
            let data: Vec<T> = read_entries(&layer.data, read_start..read_end, room)?;
            layer.check_data_present(read_start, &data)?;
            (indices, data)
        };
        let mut tiles = Vec::with_capacity(run.len());
        for (place, feature_pick) in run.iter().enumerate() {
            let (start, end) = self.tile_entries(layer, block, feature_pick.block);
            let tile_id = (block, feature_pick.block);
            let tile_indptr = &indptr[place * row_len..(place + 1) * row_len];
            check_tile_indptr(
                &layer.name,
                tile_id,
                tile_indptr,
                rows as usize,
                end - start,
            )?;
            // The checked indptr gives first_entry <= last_entry <= the tile's nnz, and
            // the entries read hold the tile's from first_entry to last_entry.
            let first_entry = tile_indptr[first_row];
            let at = (start + u64::from(first_entry) - read_start) as usize;
            let len = (tile_indptr[last_row] - first_entry) as usize;
            check_tile_rows(
                &layer.name,
                tile_id,
                tile_indptr,
                first_row..last_row,
                grid.width(feature_pick.block),
                &indices[at..at + len],
            )?;
            tiles.push((at, first_entry));
        }
        Ok(TileRun {
            indptr,
            indices,
            data,
            tiles,
        })
    }
}

impl LayerReader<StoreStorage> {
    /// Open layer `layer` of the `.h5ad` file at `path`, read with `options` (see
    /// `h5ad_layer`). The storage type is only a placeholder: the file has no storage.
    ///
    /// # Errors
    /// Those of [`H5adLayer::open`].
    pub(crate) fn open_h5ad(
        path: &Path,
        layer: &str,
        grid: TileGrid,
        options: &H5adScan,
    ) -> Result<Self, CytoplexError> {
        Ok(Self {
            layer: Backing::H5ad(Box::new(H5adLayer::open(path, layer, &grid, options)?)),
            store: path.display().to_string(),
            grid,
            // It checks the file itself.
            source: None,
        })
    }
}

/// The run of each of `n_picks` feature picks and its place in the run, from
/// [`LayerReader::tile_runs`]'s `runs` (`None` for an empty tile).
fn runs_at(n_picks: usize, runs: &[std::ops::Range<usize>]) -> Vec<Option<(usize, usize)>> {
    let mut at = vec![None; n_picks];
    for (run_index, run) in runs.iter().enumerate() {
        for (place, pick) in run.clone().enumerate() {
            at[pick] = Some((run_index, place));
        }
    }
    at
}

/// The read tile of each feature pick (`None` for an empty tile), as views into the
/// `runs` read, placed by `at` ([`runs_at`]).
fn run_tiles<'a, T>(
    at: &[Option<(usize, usize)>],
    runs: &'a [TileRun<T>],
) -> Vec<Option<Tile<'a, T>>> {
    at.iter()
        .map(|place| {
            let (run_index, place) = (*place)?;
            let run = &runs[run_index];
            let row_len = run.indptr.len() / run.tiles.len();
            let (entry_at, first_entry) = run.tiles[place];
            let indptr = &run.indptr[place * row_len..(place + 1) * row_len];
            Some(Tile {
                indptr,
                first_entry,
                indices: &run.indices[entry_at..],
                data: &run.data[entry_at..],
            })
        })
        .collect()
}

/// A joined block's `indptr`, `indices` and `data`.
type Joined<T> = (AlignedBuffer<u64>, AlignedBuffer<u32>, AlignedBuffer<T>);

/// A part's local rows and its joined block.
type JoinedPart<T> = (Vec<u32>, Joined<T>);

/// Empty buffers to join a block into: taken from `buffers` (their capacity kept,
/// task 5.18), else new ones, with room for `room` entries either way.
fn empty_joined<T: LayerValue>(buffers: Option<&dyn BlockBuffers>, room: usize) -> Joined<T> {
    let Some(buffers) = buffers else {
        return (
            AlignedBuffer::new(),
            AlignedBuffer::with_capacity(room),
            AlignedBuffer::with_capacity(room),
        );
    };
    let CellBlockParts {
        indptr,
        indices,
        data,
    } = buffers.take(ValueDtype::U32, room);
    // One allocation serves any value type (AlignedBuffer::into_cleared).
    let data: AlignedBuffer<u32> = match data {
        CellData::F32(values) => values.into_cleared(),
        CellData::U32(values) => values,
    };
    (
        indptr.into_cleared(),
        indices.into_cleared(),
        data.into_cleared(),
    )
}

/// The entries [`join_rows`] joins, or `None` if a pick is not a range.
fn joined_entries<T>(
    rows: &[u32],
    feature_picks: &[BlockPick],
    tiles: &[Option<Tile<T>>],
) -> Option<usize> {
    let mut entries = 0;
    for (feature_pick, tile) in feature_picks.iter().zip(tiles) {
        let Some(tile) = tile else { continue };
        for &row in rows {
            let row = row as usize;
            let from = (tile.indptr[row] - tile.first_entry) as usize;
            let to = (tile.indptr[row + 1] - tile.first_entry) as usize;
            let (low, high, _) = feature_pick.range_shift(&tile.indices[from..to])?;
            entries += high - low;
        }
    }
    Some(entries)
}

/// Join `rows` (local rows of the tiles' cell block) from the read `tiles` into the
/// `empty` buffers, in increasing feature block, entries of unselected features dropped
/// (format.md §4.8).
fn join_rows<T: LayerValue>(
    rows: &[u32],
    feature_picks: &[BlockPick],
    tiles: &[Option<Tile<T>>],
    (mut indptr, mut indices, mut data): Joined<T>,
) -> Joined<T> {
    // Allocated once at the size of the entries selected, which ranges of features (whole
    // blocks, say) tell before the join (issue #69); a list's grow by push. Buffers taken
    // from a pool start with the capacity they had.
    if let Some(entries) = joined_entries(rows, feature_picks, tiles) {
        indices.reserve(entries);
        data.reserve(entries);
    }
    indptr.reserve(rows.len() + 1);
    indptr.push(0);
    for &row in rows {
        let row = row as usize;
        for (feature_pick, tile) in feature_picks.iter().zip(tiles) {
            let Some(tile) = tile else { continue };
            // Rows of this pick lie in the span read: indptr[row] >= first_entry.
            let from = (tile.indptr[row] - tile.first_entry) as usize;
            let to = (tile.indptr[row + 1] - tile.first_entry) as usize;
            let (row_indices, row_data) = (&tile.indices[from..to], &tile.data[from..to]);
            if let Some((low, high, shift)) = feature_pick.range_shift(row_indices) {
                // A range of local positions (a whole feature block, say): its entries are
                // one run of the row, each mapped to `local + shift` (task 12.10), the
                // positions `position` gives, without a lookup per entry.
                let at = indices.len();
                indices.extend_from_slice(&row_indices[low..high]);
                for index in &mut indices.as_mut_slice()[at..] {
                    *index = index.wrapping_add(shift);
                }
                data.extend_from_slice(&row_data[low..high]);
                continue;
            }
            for (&local, &value) in row_indices.iter().zip(row_data) {
                if let Some(position) = feature_pick.position(local) {
                    // position < selection length <= n_features <= 2^32 - 1.
                    indices.push(position as u32);
                    data.push(value);
                }
            }
        }
        indptr.push(indices.len() as u64);
    }
    (indptr, indices, data)
}

/// Entries `range` of the 1-D `array` (`indices` or `data`), read shard by shard in
/// parallel into one vector (task 12.10): a shard's edges are inner chunk edges, so
/// no chunk is decoded twice, and each read's decoded bytes are copied into the vector
/// and dropped at once, so a long range never holds its bytes twice. The vector has space
/// for `room` entries if that is more than a shard ([`LayerReader::densest_rows`]).
fn read_entries<S, T>(
    array: &Array<S>,
    range: std::ops::Range<u64>,
    room: usize,
) -> Result<Vec<T>, CytoplexError>
where
    S: ?Sized + ReadableStorageTraits + 'static,
    T: zarrs::array::ElementOwned + bytemuck::Pod + Send,
{
    read_entries_widened::<S, T, T>(array, range, room)
}

/// As [`read_entries`], with each stored `N` converted to `T` as a piece is copied
/// out (format 0.2's `uint16` `indices` into the CellBlock's `u32`, format.md §4.2):
/// no second pass over the range and no full-width copy of the stored values.
fn read_entries_widened<S, N, T>(
    array: &Array<S>,
    range: std::ops::Range<u64>,
    room: usize,
) -> Result<Vec<T>, CytoplexError>
where
    S: ?Sized + ReadableStorageTraits + 'static,
    N: zarrs::array::ElementOwned + Copy + Send,
    T: From<N> + bytemuck::Pod + Send,
{
    read_entries_in_pieces::<S, N, T>(array, range, u64::MAX, room)
}

/// As [`read_entries_widened`], in pieces of at most `piece` entries that also end where
/// a shard does. Each thread holds the decoded bytes of one piece, so smaller pieces take
/// less memory; multiples of the inner chunk size decode no chunk twice. `room` is as for
/// [`read_entries`].
pub(crate) fn read_entries_in_pieces<S, N, T>(
    array: &Array<S>,
    range: std::ops::Range<u64>,
    piece: u64,
    room: usize,
) -> Result<Vec<T>, CytoplexError>
where
    S: ?Sized + ReadableStorageTraits + 'static,
    N: zarrs::array::ElementOwned + Copy + Send,
    T: From<N> + bytemuck::Pod + Send,
{
    let shard = array
        .chunk_shape(&[0])
        .ok()
        .and_then(|shape| shape.first().map(|size| size.get()))
        .unwrap_or(u64::MAX);
    let next = |size: u64, at: u64| (at / size).saturating_add(1).saturating_mul(size);
    let mut pieces = Vec::new();
    let mut start = range.start;
    while start < range.end {
        let end = next(shard, start).min(next(piece, start)).min(range.end);
        pieces.push(start..end);
        start = end;
    }
    if pieces.len() <= 1 && room as u64 <= shard {
        let values: Vec<N> = read_subset(array, std::slice::from_ref(&range))?;
        return Ok(values.into_iter().map(T::from).collect());
    }
    let entries = (range.end - range.start) as usize;
    let mut out = Vec::with_capacity(space_for(entries, room));
    out.resize(entries, T::zeroed());
    let mut slices = Vec::with_capacity(pieces.len());
    let mut rest = out.as_mut_slice();
    for piece in &pieces {
        let (head, tail) = rest.split_at_mut((piece.end - piece.start) as usize);
        slices.push(head);
        rest = tail;
    }
    // Collect every result in piece order, then take the first error (R11).
    pieces
        .par_iter()
        .zip(slices)
        .map(|(piece, slice)| {
            let values: Vec<N> = read_subset(array, std::slice::from_ref(piece))?;
            for (out, value) in slice.iter_mut().zip(values) {
                *out = T::from(value);
            }
            Ok(())
        })
        .collect::<Vec<Result<(), CytoplexError>>>()
        .into_iter()
        .collect::<Result<(), CytoplexError>>()?;
    Ok(out)
}

/// The elements of `array` in `ranges`, one per dimension.
pub(crate) fn read_subset<S, T>(
    array: &Array<S>,
    ranges: &[std::ops::Range<u64>],
) -> Result<Vec<T>, CytoplexError>
where
    S: ?Sized + ReadableStorageTraits + 'static,
    T: zarrs::array::ElementOwned,
{
    array
        .retrieve_array_subset_elements(&ArraySubset::new_with_ranges(ranges))
        .map_err(|error| store_io("read", array.path().as_str(), error))
}

/// The stream of [`SelectedBlock`]s from [`LayerReader::cell_blocks`], in cell order.
///
/// Each item is a `Result`; after the first error the stream ends.
pub struct CellBlocks<'a, S: ?Sized> {
    reader: &'a LayerReader<S>,
    /// Each cell pick, and whether it is a part split from its cell block.
    cell_picks: Vec<(BlockPick, bool)>,
    feature_picks: Vec<BlockPick>,
    n_features: u64,
    /// Rows per part a read is cut into (task 5.14).
    part_rows: usize,
    next: usize,
    blocks_in_flight: usize,
    ready: VecDeque<Result<SelectedBlock, CytoplexError>>,
    /// Where blocks are joined into, if given (task 5.18).
    buffers: Option<&'a dyn BlockBuffers>,
}

impl<'a, S: ?Sized> CellBlocks<'a, S> {
    /// Read only the feature blocks that hold one of `features` (store positions, issue
    /// 35): the others give no entries. Every feature keeps its column, so a reader of
    /// `features` alone sees the same values. The rows of an `.h5ad` file are read whole
    /// either way.
    #[must_use]
    pub fn only_feature_blocks_of(mut self, features: &BTreeSet<u32>) -> Self {
        let grid = self.reader.grid;
        if let Backing::Tiles(_) = &self.reader.layer {
            let width = grid.feature_block_size();
            let blocks: BTreeSet<u64> = features
                .iter()
                .map(|&feature| u64::from(feature) / width)
                .collect();
            self.feature_picks
                .retain(|pick| blocks.contains(&pick.block));
        }
        self
    }

    /// Join every block into buffers taken from `buffers` (task 5.18) instead of new
    /// ones. The values and their bits are the same.
    #[must_use]
    pub fn with_buffers(mut self, buffers: &'a dyn BlockBuffers) -> Self {
        self.buffers = Some(buffers);
        self
    }
}

impl<S: ?Sized + ReadableStorageTraits + 'static> Iterator for CellBlocks<'_, S> {
    type Item = Result<SelectedBlock, CytoplexError>;

    fn next(&mut self) -> Option<Self::Item> {
        if self.ready.is_empty() && self.next < self.cell_picks.len() {
            let end = (self.next + self.blocks_in_flight).min(self.cell_picks.len());
            let (reader, feature_picks, n_features) =
                (self.reader, &self.feature_picks, self.n_features);
            let (part_rows, buffers) = (self.part_rows, self.buffers);
            // An indexed parallel collect keeps cell order on any thread count (R11).
            let window: Vec<_> = self.cell_picks[self.next..end]
                .par_iter()
                .map(|cell_pick| {
                    reader.read_parts(cell_pick, feature_picks, n_features, part_rows, buffers)
                })
                .collect::<Vec<_>>()
                .into_iter()
                .flatten()
                .collect();
            // Another store explains any other error, so it is reported first.
            match reader.source.as_ref().map(AtlasSource::check_scanned) {
                Some(Err(changed)) => self.ready.push_back(Err(changed)),
                Some(Ok(())) | None => self.ready.extend(window),
            }
            self.next = end;
        }
        let item = self.ready.pop_front()?;
        if item.is_err() {
            // End the stream after the first error, in cell order.
            self.ready.clear();
            self.next = self.cell_picks.len();
        }
        Some(item)
    }
}
