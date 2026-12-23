//! Stream rows of one layer into its tiled arrays (format.md §4, §10.2).
//!
//! Does: take rows in batches of any size, re-block them into cell blocks of exactly `C`
//! rows, and per cell block write its `indptr` shard and its tiles (feature blocks in
//! increasing order, zeros dropped) to `indices` and `data`, writing each shard of `S`
//! entries the moment it fills. [`LayerStream::finish`] encodes the last, shorter cell
//! block, writes the last shard (full shape, fill padded) and then, as format.md §10.2
//! orders, each array's `zarr.json` and `tile_offsets`.
//! Does not: check the rows (the store writer does, with `CellBlock`'s checks), write the
//! layer group's `zarr.json`, or know about other layers.
//!
//! Memory (issue #2; `cytoplex-plan`'s estimate counts it): a stream holds fewer than `C`
//! buffered rows, each batch's copy at its exact size (the rows that complete a cell block
//! are encoded from the batch, never copied), one shard buffer of `S` entries,
//! and `tile_offsets` (8 bytes per tile). While a cell block is written it also holds its
//! `indptr` shard (`n_feature_blocks * (C + 1) * 4` bytes), and while a shard is written, the
//! shard's compressed chunks twice (one by one, then joined) and its `uint16` indices. It
//! never holds the whole layer.
//!
//! The bytes are those of [`crate::write_layer`] for the same matrix, however the rows
//! were batched and on any thread count: chunk contents depend only on the tiles, and
//! each shard's inner chunks are compressed in parallel on the current rayon pool but
//! placed in inner chunk order (`encode_shard`, memory/zarrs_shard_determinism.md).

use std::sync::Arc;

use cytoplex_error::CytoplexError;

use crate::empty_chunks::{all_fill, mark, mark_all};
use crate::store_storage::StoreStorage;
use crate::stored_numbers::space_for;
use crate::tile_encode::{RowSlice, encode_cell_block};
use crate::tiling::{TileGrid, Tiling};
use crate::value::LayerValue;
use crate::write_options::LayerWriteOptions;
use crate::zarr_arrays::{
    LayerArrays, StoreArray, TILE_OFFSETS_CHUNK, encode_index_shard, encode_shard, store_1d,
    store_io, store_metadata, store_shards,
};

/// Largest number of cells (format.md §4.5); sizes the arrays chunks are written through.
const MAX_CELLS: u64 = u32::MAX as u64;
/// Largest layer nnz (format.md §4.5); the same.
const MAX_NNZ: u64 = i64::MAX as u64;

/// A copy of consecutive rows of one batch: `indptr` from 0.
struct PendingRows<T> {
    indptr: Vec<u64>,
    indices: Vec<u32>,
    data: Vec<T>,
}

/// One layer being written, cell block by cell block.
pub(crate) struct LayerStream<T> {
    storage: Arc<StoreStorage>,
    group_path: String,
    tiling: Tiling,
    n_features: u64,
    options: LayerWriteOptions,
    /// Arrays shaped for the largest layer, used only to write chunks: a chunk's bytes do
    /// not depend on the array shape, which is known only at the end.
    indptr: StoreArray,
    indices: StoreArray,
    data: StoreArray,
    /// Rows not yet in a full cell block, global feature indices, as they were pushed.
    pending: Vec<PendingRows<T>>,
    /// Rows in `pending`; fewer than `C`.
    pending_rows: u64,
    /// All `tile_offsets` so far.
    tile_offsets: Vec<u64>,
    /// The shard being filled: local feature indices and values of fewer than `S` entries.
    shard_indices: Vec<u32>,
    shard_data: Vec<T>,
    cell_blocks_written: u64,
    shards_written: u64,
    /// The shards of `indices` that are all 0, so not stored (`empty_chunks`).
    empty_index_shards: Vec<u64>,
}

impl<T: LayerValue> LayerStream<T> {
    /// Start layer `name` (already checked) of a store with `n_features` features. The
    /// tiling and options must be valid (`TileGrid::new`, `LayerWriteOptions::validate`).
    ///
    /// # Errors
    /// `CP-E104`, `CP-E105` or `CP-E110` if the arrays cannot be built.
    pub(crate) fn new(
        storage: Arc<StoreStorage>,
        name: &str,
        n_features: u64,
        tiling: Tiling,
        options: LayerWriteOptions,
    ) -> Result<Self, CytoplexError> {
        let group_path = format!("/layers/{name}");
        let grid = TileGrid::new(MAX_CELLS, n_features, tiling)?;
        let arrays = LayerArrays {
            storage: &storage,
            group_path: &group_path,
            grid: &grid,
            nnz: MAX_NNZ,
            options: &options,
        };
        let indptr = arrays.indptr()?;
        let indices = arrays.indices()?;
        let data = arrays.entries::<T>("data")?;
        Ok(Self {
            storage: storage.clone(),
            group_path,
            tiling,
            n_features,
            options,
            indptr,
            indices,
            data,
            pending: Vec::new(),
            pending_rows: 0,
            tile_offsets: vec![0],
            shard_indices: Vec::new(),
            shard_data: Vec::new(),
            cell_blocks_written: 0,
            shards_written: 0,
            empty_index_shards: Vec::new(),
        })
    }

    /// Append rows given as valid CSR over all features (`indptr` from 0 to
    /// `indices.len()`), writing every cell block they complete. The other layers of the
    /// store may be pushed the same rows at the same time, after
    /// [`StoreStorage::start_turns`]. Copies of the rows get space for `room` entries, the
    /// densest batch's: the allocator reuses freed vectors of one size, and macOS keeps
    /// those too small for the next copy.
    ///
    /// # Errors
    /// `CP-E110` if a chunk cannot be written.
    pub(crate) fn push(
        &mut self,
        indptr: &[u64],
        indices: &[u32],
        data: &[T],
        room: usize,
    ) -> Result<(), CytoplexError> {
        let cell_block_size = self.tiling.cell_block_size;
        let n_rows = indptr.len().saturating_sub(1);
        let mut first = 0;
        while first < n_rows {
            // At most `C` rows, so the count fits `usize` whenever the rows do.
            let missing = cell_block_size - self.pending_rows;
            let rows = missing.min((n_rows - first) as u64) as usize;
            let batch = RowSlice {
                indptr: &indptr[first..=first + rows],
                indices,
                data,
            };
            if rows as u64 == missing {
                self.encode(Some(batch))?;
            } else {
                self.keep(batch, room);
            }
            first += rows;
        }
        Ok(())
    }

    /// Copy `rows` until later rows complete their cell block.
    fn keep(&mut self, rows: RowSlice<'_, T>, room: usize) {
        let (Some(&start), Some(&end)) = (rows.indptr.first(), rows.indptr.last()) else {
            return;
        };
        let range = start as usize..end as usize;
        self.pending_rows += rows.indptr.len() as u64 - 1;
        self.pending.push(PendingRows {
            indptr: rows.indptr.iter().map(|&row| row - start).collect(),
            indices: copy_with_room(&rows.indices[range.clone()], room),
            data: copy_with_room(&rows.data[range], room),
        });
    }

    /// Encode the pending rows followed by `last` as the next cell block and write it.
    fn encode(&mut self, last: Option<RowSlice<'_, T>>) -> Result<(), CytoplexError> {
        let pending = std::mem::take(&mut self.pending);
        self.pending_rows = 0;
        let parts: Vec<RowSlice<'_, T>> = pending
            .iter()
            .map(|rows| RowSlice {
                indptr: &rows.indptr,
                indices: &rows.indices,
                data: &rows.data,
            })
            .chain(last)
            .collect();
        // One cell block of `C` rows: fewer rows (the layer's last block) are padded.
        let grid = TileGrid::new(self.tiling.cell_block_size, self.n_features, self.tiling)?;
        let mut tile_offsets = std::mem::take(&mut self.tile_offsets);
        // A shard's final size at once: growing would hold the buffer twice as it moves.
        let shard_len = self.options.nnz_shard_size as usize;
        self.shard_indices
            .reserve_exact(shard_len - self.shard_indices.len());
        self.shard_data
            .reserve_exact(shard_len - self.shard_data.len());
        let shard = encode_cell_block(&parts, &grid, &mut tile_offsets, |index, value| {
            self.append(index, value, shard_len)
        })?;
        self.tile_offsets = tile_offsets;
        if grid.n_feature_blocks() > 0 {
            let encoded = encode_shard(
                &self.indptr,
                &[self.cell_blocks_written, 0, 0],
                &shard,
                grid.indptr_len() as usize,
                self.options.zstd_level,
            )?;
            store_shards(&self.storage, &self.group_path, [encoded])?;
        }
        self.cell_blocks_written += 1;
        self.storage
            .end_cell_block()
            .map_err(|error| store_io("write chunk of", &self.group_path, error))
    }

    /// Append one entry to the shard being filled, and write the shard once it is full.
    /// Called for every entry of the layer: nothing here but the two pushes and one test.
    #[inline]
    fn append(&mut self, index: u32, value: T, shard_len: usize) -> Result<(), CytoplexError> {
        self.shard_indices.push(index);
        self.shard_data.push(value);
        if self.shard_indices.len() == shard_len {
            return self.write_shard();
        }
        Ok(())
    }

    /// Write the entries gathered so far as the next shard, padded with the fill value to
    /// the full shard shape (format.md §4.4), and empty the buffers.
    #[cold]
    fn write_shard(&mut self) -> Result<(), CytoplexError> {
        let shard_len = self.options.nnz_shard_size as usize;
        self.shard_indices.resize(shard_len, 0);
        self.shard_data.resize(shard_len, T::zero());
        let shard = [self.shards_written];
        if all_fill(&self.shard_indices) {
            self.empty_index_shards.push(self.shards_written);
        }
        let inner_len = self.options.nnz_chunk_size as usize;
        let level = self.options.zstd_level;
        // Both arrays at once; the first error in array order (R11).
        let (indices, data) = rayon::join(
            || encode_index_shard(&self.indices, &shard, &self.shard_indices, inner_len, level),
            || encode_shard(&self.data, &shard, &self.shard_data, inner_len, level),
        );
        store_shards(&self.storage, &self.group_path, [indices?, data?])?;
        self.shard_indices.clear();
        self.shard_data.clear();
        self.shards_written += 1;
        Ok(())
    }

    /// Write the rest of the layer once all `n_cells` rows were pushed: the last cell
    /// block, the last shard, then each array's `zarr.json` and `tile_offsets`
    /// (format.md §10.2). Returns the layer's nnz.
    ///
    /// # Errors
    /// `CP-E105` if `n_cells` is above the format limit, `CP-E110` if a write fails.
    pub(crate) fn finish(mut self, n_cells: u64) -> Result<u64, CytoplexError> {
        if self.pending_rows > 0 {
            self.encode(None)?;
        }
        if !self.shard_indices.is_empty() {
            self.write_shard()?;
        }
        let nnz = self.tile_offsets.last().copied().unwrap_or(0);
        let grid = TileGrid::new(n_cells, self.n_features, self.tiling)?;
        let arrays = LayerArrays {
            storage: &self.storage,
            group_path: &self.group_path,
            grid: &grid,
            nnz,
            options: &self.options,
        };
        let indptr = arrays.indptr()?;
        let mut tile_offsets = arrays.tile_offsets()?;
        mark_all(
            &mut tile_offsets,
            &self.tile_offsets,
            TILE_OFFSETS_CHUNK as usize,
        );
        let mut indices = arrays.indices()?;
        mark(&mut indices, &self.empty_index_shards);
        let data = arrays.entries::<T>("data")?;
        for array in [&indptr, &tile_offsets, &indices, &data] {
            store_metadata(array)?;
        }
        store_1d(&tile_offsets, &self.tile_offsets, TILE_OFFSETS_CHUNK, 0)?;
        Ok(nnz)
    }

    /// Buffered rows and unwritten entries, for the memory bound test.
    #[cfg(test)]
    fn buffered(&self) -> (u64, usize) {
        (self.pending_rows, self.shard_indices.len())
    }
}

/// A copy of `values` in a vector with space for at least `room`.
fn copy_with_room<V: Copy>(values: &[V], room: usize) -> Vec<V> {
    let mut copy = Vec::with_capacity(space_for(values.len(), room));
    copy.extend_from_slice(values);
    copy
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::LayerStream;
    use crate::store_storage::StoreStorage;
    use crate::tiling::Tiling;
    use crate::write_options::LayerWriteOptions;

    #[test]
    fn buffers_stay_below_one_cell_block_and_one_shard() {
        let dir = tempfile::tempdir().unwrap();
        let storage = Arc::new(StoreStorage::open(dir.path()).unwrap());
        let tiling = Tiling {
            cell_block_size: 4,
            feature_block_size: 3,
        };
        let options = LayerWriteOptions {
            nnz_chunk_size: 2,
            nnz_shard_size: 6,
            zstd_level: 3,
        };
        let n_features = 7_u64;
        let mut stream =
            LayerStream::<u32>::new(storage, "x", n_features, tiling, options).unwrap();
        // Dense rows in batches of 1, 5, 2, 9, 3 rows.
        let mut n_cells = 0;
        for rows in [1_u64, 5, 2, 9, 3] {
            let indptr: Vec<u64> = (0..=rows).map(|row| row * n_features).collect();
            let indices: Vec<u32> = (0..rows).flat_map(|_| 0..n_features as u32).collect();
            let data = vec![1_u32; indices.len()];
            stream.push(&indptr, &indices, &data, 0).unwrap();
            n_cells += rows;
            let (buffered_rows, unwritten) = stream.buffered();
            assert!(buffered_rows < tiling.cell_block_size);
            assert!(unwritten < options.nnz_shard_size as usize);
        }
        assert_eq!(stream.finish(n_cells).unwrap(), n_cells * n_features);
    }
}
