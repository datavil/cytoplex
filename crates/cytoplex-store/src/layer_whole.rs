//! Read a whole tiled layer into one CSR matrix (issue #72).
//!
//! Does: read the tiles of a run of cell blocks at a time, one read per array, check
//! them, and copy each row straight to its place in the matrix, whose arrays are
//! allocated once at their final size. A cell block's entries start at the same position
//! in the matrix as in the stored arrays (tiles are stored cell block by cell block,
//! format.md §4.3), so nothing waits for the blocks before it. Decoding, checking and
//! copying are parallel on the current rayon pool; the matrix and the error reported are
//! the same on any thread count (R11).
//! Does not: open the layer (`layer_open`), select cells or features (`tile_reader`), or
//! read an `.h5ad` file (`h5ad_layer`).
//!
//! Memory: beside the matrix, one run of cell blocks (at most [`RUN_ENTRIES`] decoded
//! entries and [`RUN_INDPTR`] values of `indptr`, or one cell block if that has more) and
//! about [`CHUNKS_IN_FLIGHT`] inner chunks being decoded.

use std::ops::Range;

use cytoplex_error::CytoplexError;
use rayon::prelude::*;
use zarrs::array::{Array, ArrayShardedExt, ElementOwned};
use zarrs::storage::ReadableStorageTraits;

use crate::csr::CsrMatrix;
use crate::layer_open::OpenedLayer;
use crate::tile_decode::{check_tile_indptr, check_tile_rows, place_cell_block};
use crate::tile_reader::{read_entries_in_pieces, read_subset};
use crate::tiling::TileGrid;
use crate::value::LayerValue;

/// Entries read at once, in whole cell blocks: enough that small blocks do not each decode
/// the inner chunk they share and that every thread has work. 4 and 8 times as many were
/// no faster and took more memory.
const RUN_ENTRIES: u64 = 2 << 20;
/// Values of `indptr` read at once: nearly all there is to read of a very sparse layer.
const RUN_INDPTR: u64 = 1 << 19;

/// Inner chunks all threads together decode at once, so what is decoded and not yet copied
/// stays small beside the matrix.
const CHUNKS_IN_FLIGHT: u64 = 48;
/// The fewest inner chunks a thread decodes at once: every piece reads its shard's index.
const MIN_CHUNKS_PER_PIECE: u64 = 4;

/// The opened `layer` over `grid` as one CSR matrix, canonical (format.md §4.6).
///
/// # Errors
/// `CP-E107` for the first tile, in cell block and then feature block order, that breaks
/// format.md §4.3, or for a lost shard; `CP-E110` if the storage fails.
pub(crate) fn read_whole<S, T>(
    layer: &OpenedLayer<S>,
    grid: &TileGrid,
) -> Result<CsrMatrix<T>, CytoplexError>
where
    S: ?Sized + ReadableStorageTraits + 'static,
    T: LayerValue,
{
    let nnz = layer.tile_offsets.last().copied().unwrap_or(0) as usize;
    let mut out = CsrMatrix {
        n_cells: grid.n_cells(),
        n_features: grid.n_features(),
        indptr: vec![0; grid.n_cells() as usize + 1],
        indices: vec![0; nnz],
        data: vec![T::zero(); nnz],
    };
    for blocks in block_runs(&layer.tile_offsets, grid, RUN_ENTRIES, RUN_INDPTR) {
        if layer.narrow_indices {
            read_blocks::<S, u16, T>(layer, grid, blocks, &mut out)?;
        } else {
            read_blocks::<S, u32, T>(layer, grid, blocks, &mut out)?;
        }
    }
    Ok(out)
}

/// The stored position of the first entry of cell block `block` (`n_cell_blocks` gives
/// the end), from `tile_offsets` (checked on open).
fn block_start<S: ?Sized>(layer: &OpenedLayer<S>, grid: &TileGrid, block: u64) -> u64 {
    layer.tile_offsets[(block * grid.n_feature_blocks()) as usize]
}

/// The cell blocks in runs of at most `most_entries` entries and `most_indptr` values of
/// `indptr`, at least one block each. `tile_offsets` are the layer's.
fn block_runs(
    tile_offsets: &[u64],
    grid: &TileGrid,
    most_entries: u64,
    most_indptr: u64,
) -> Vec<Range<u64>> {
    let start = |block: u64| tile_offsets[(block * grid.n_feature_blocks()) as usize];
    let indptr_len = grid.n_feature_blocks() * grid.indptr_len();
    let mut runs: Vec<Range<u64>> = Vec::new();
    for block in 0..grid.n_cell_blocks() {
        match runs.last_mut() {
            Some(run)
                if start(block + 1) - start(run.start) <= most_entries
                    && (block + 1 - run.start) * indptr_len <= most_indptr =>
            {
                run.end = block + 1;
            }
            _ => runs.push(block..block + 1),
        }
    }
    runs
}

/// Entries `range` of `array`, read in pieces of a share of [`CHUNKS_IN_FLIGHT`] for each
/// thread of the current pool (only what is held at once depends on the threads).
fn read_pieces<S, T>(array: &Array<S>, range: Range<u64>) -> Result<Vec<T>, CytoplexError>
where
    S: ?Sized + ReadableStorageTraits + 'static,
    T: ElementOwned + bytemuck::Pod + Send,
{
    let chunk = array
        .effective_inner_chunk_shape()
        .and_then(|shape| shape.first().map(|size| size.get()))
        .unwrap_or(u64::MAX);
    let threads = rayon::current_num_threads() as u64;
    let chunks = (CHUNKS_IN_FLIGHT / threads).max(MIN_CHUNKS_PER_PIECE);
    let piece = chunk.saturating_mul(chunks);
    read_entries_in_pieces::<S, T, T>(array, range, piece, 0)
}

/// Read the cell blocks `blocks`, whose `indices` are stored as `I`, into their rows of
/// `out`.
fn read_blocks<S, I, T>(
    layer: &OpenedLayer<S>,
    grid: &TileGrid,
    blocks: Range<u64>,
    out: &mut CsrMatrix<T>,
) -> Result<(), CytoplexError>
where
    S: ?Sized + ReadableStorageTraits + 'static,
    I: ElementOwned + bytemuck::Pod + Into<u32> + Send + Sync,
    T: LayerValue,
{
    let n_feature_blocks = grid.n_feature_blocks();
    let entries = block_start(layer, grid, blocks.start)..block_start(layer, grid, blocks.end);
    let row_len = grid.indptr_len() as usize;
    let indptr: Vec<u32> = if n_feature_blocks == 0 {
        Vec::new()
    } else {
        read_subset(
            &layer.indptr,
            &[blocks.clone(), 0..n_feature_blocks, 0..grid.indptr_len()],
        )?
    };
    let (indices, data) = if entries.is_empty() {
        (Vec::new(), Vec::new())
    } else {
        let (indices, data) = rayon::join(
            || {
                let indices: Vec<I> = read_pieces(&layer.indices, entries.clone())?;
                layer.check_indices_present(entries.start, &indices)?;
                Ok(indices)
            },
            || {
                let data: Vec<T> = read_pieces(&layer.data, entries.clone())?;
                layer.check_data_present(entries.start, &data)?;
                Ok(data)
            },
        );
        (indices?, data?)
    };

    // Every tile is checked before a row is copied. Collect in tile order, then take the
    // first error (R11).
    let first_tile = blocks.start * n_feature_blocks;
    let n_tiles = (blocks.end - blocks.start) * n_feature_blocks;
    (0..n_tiles)
        .into_par_iter()
        .map(|place| {
            let tile = first_tile + place;
            let (block, feature_block) = (tile / n_feature_blocks, tile % n_feature_blocks);
            let start = layer.tile_offsets[tile as usize];
            let end = layer.tile_offsets[tile as usize + 1];
            let rows = grid.rows(block) as usize;
            let at = place as usize * row_len;
            let tile_indptr = &indptr[at..at + row_len];
            let id = (block, feature_block);
            check_tile_indptr(&layer.name, id, tile_indptr, rows, end - start)?;
            check_tile_rows(
                &layer.name,
                id,
                tile_indptr,
                0..rows,
                grid.width(feature_block),
                &indices[(start - entries.start) as usize..(end - entries.start) as usize],
            )
        })
        .collect::<Vec<_>>()
        .into_iter()
        .collect::<Result<(), CytoplexError>>()?;

    for block in blocks.clone() {
        let first_row = (block * grid.cell_block_size()) as usize;
        let rows = grid.rows(block) as usize;
        let first_tile = (block * n_feature_blocks) as usize;
        let offsets = &layer.tile_offsets[first_tile..=first_tile + n_feature_blocks as usize];
        let (start, end) = (offsets[0], offsets[offsets.len() - 1]);
        let read = (start - entries.start) as usize..(end - entries.start) as usize;
        let written = start as usize..end as usize;
        let shard = n_feature_blocks as usize * row_len;
        let at = (block - blocks.start) as usize * shard;
        place_cell_block(
            grid,
            offsets,
            &indptr[at..at + shard],
            (&indices[read.clone()], &data[read]),
            (
                &mut out.indptr[first_row + 1..=first_row + rows],
                &mut out.indices[written.clone()],
                &mut out.data[written],
            ),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::block_runs;
    use crate::tiling::{TileGrid, Tiling};

    #[test]
    fn runs_are_bounded_by_entries_and_by_indptr() {
        let tiling = Tiling {
            cell_block_size: 3,
            feature_block_size: 5,
        };
        // Six cell blocks of two tiles, each block 2 x 4 values of indptr.
        let grid = TileGrid::new(18, 10, tiling).unwrap();
        let runs = |per_tile: &[u64; 6], most_entries, most_indptr| {
            let mut offsets = vec![0];
            for tile in 0..12 {
                offsets.push(offsets[tile] + per_tile[tile / 2]);
            }
            block_runs(&offsets, &grid, most_entries, most_indptr)
        };
        // Bounded by the entries; a block with more is a run of its own.
        assert_eq!(
            runs(&[5, 5, 5, 50, 5, 5], 20, 100),
            [0..2, 2..3, 3..4, 4..6]
        );
        // Without entries, by indptr: two blocks of 8 values in 20.
        assert_eq!(runs(&[0; 6], 100, 20), [0..2, 2..4, 4..6]);
        assert_eq!(runs(&[0; 6], 100, 1), [0..1, 1..2, 2..3, 3..4, 4..5, 5..6]);
    }
}
