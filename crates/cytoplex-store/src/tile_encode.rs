//! Cut a CSR matrix into the tiles of one cell block (format.md §4.3, §4.6).
//!
//! Does: build a cell block's `indptr` shard (all feature blocks, padded rows) and hand out
//! its tiles' entries, feature blocks in increasing order, with local feature indices and
//! zeros dropped. The block's rows may come in several parts, so a writer needs no copy of
//! them in one piece, and the caller decides what to do with each entry, so it can write a
//! shard as soon as one is full (issue #2).
//! Does not: validate the input (the caller does, with `CsrMatrix::validate` and
//! `TileGrid::new`) or touch storage.

use cytoplex_error::CytoplexError;

use crate::tiling::TileGrid;
use crate::value::LayerValue;

/// The tiled arrays of a layer being built, one cell block at a time.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct TiledEntries<T> {
    /// `tile_offsets` so far: starts as `[0]`, one more value per tile.
    pub tile_offsets: Vec<u64>,
    /// Local feature index of each entry.
    pub indices: Vec<u32>,
    /// Value of each entry.
    pub data: Vec<T>,
}

impl<T> TiledEntries<T> {
    pub(crate) fn new() -> Self {
        Self {
            tile_offsets: vec![0],
            indices: Vec::new(),
            data: Vec::new(),
        }
    }
}

/// Consecutive rows of a valid CSR matrix over all features: row `r` holds entries
/// `indptr[r]..indptr[r + 1]` of `indices` and `data` (`indptr` need not start at 0).
#[derive(Debug, Clone, Copy)]
pub(crate) struct RowSlice<'a, T> {
    pub indptr: &'a [u64],
    pub indices: &'a [u32],
    pub data: &'a [T],
}

/// Encode the cell block whose rows are those of `parts`, in order: append one value per
/// tile to `tile_offsets` (which holds at least the first 0), give each entry's local
/// feature index and value to `entry` in stored order, and return the block's `indptr`
/// shard,
/// `n_feature_blocks * (C + 1)` values (tile `g` at `g * (C + 1)`).
///
/// The rows must be valid CSR over the grid's features, at most `C` of them.
///
/// # Errors
/// The first error of `entry`.
pub(crate) fn encode_cell_block<T: LayerValue>(
    parts: &[RowSlice<'_, T>],
    grid: &TileGrid,
    tile_offsets: &mut Vec<u64>,
    mut entry: impl FnMut(u32, T) -> Result<(), CytoplexError>,
) -> Result<Vec<u32>, CytoplexError> {
    let row_len = grid.indptr_len() as usize;
    let mut indptr = vec![0_u32; grid.n_feature_blocks() as usize * row_len];
    // Next unread entry of each row; rows are sorted, so feature blocks are consumed in
    // order.
    let mut cursors: Vec<Vec<usize>> = parts
        .iter()
        .map(|part| {
            let starts = &part.indptr[..part.indptr.len() - 1];
            starts.iter().map(|&start| start as usize).collect()
        })
        .collect();
    for (feature_block, tile_indptr) in indptr.chunks_exact_mut(row_len).enumerate() {
        let feature_start = feature_block as u64 * grid.feature_block_size();
        let feature_end = feature_start + grid.width(feature_block as u64);
        // tile nnz <= rows * width <= C * G <= 2^32 - 1 (TileGrid::new), so u32 holds it.
        let mut tile_nnz: u32 = 0;
        let mut rows = 0;
        for (part, cursor) in parts.iter().zip(&mut cursors) {
            for (next, &row_end) in cursor.iter_mut().zip(&part.indptr[1..]) {
                let row_end = row_end as usize;
                while *next < row_end && u64::from(part.indices[*next]) < feature_end {
                    let value = part.data[*next];
                    if !value.is_zero() {
                        // feature_start <= index < 2^32, so the difference fits u32.
                        entry(
                            (u64::from(part.indices[*next]) - feature_start) as u32,
                            value,
                        )?;
                        tile_nnz += 1;
                    }
                    *next += 1;
                }
                rows += 1;
                tile_indptr[rows] = tile_nnz;
            }
        }
        // Padding rows of the last cell block repeat the tile's nnz (format.md §4.3).
        tile_indptr[rows + 1..].fill(tile_nnz);
        let start = tile_offsets.last().copied().unwrap_or(0);
        tile_offsets.push(start + u64::from(tile_nnz));
    }
    Ok(indptr)
}

#[cfg(test)]
mod tests {
    use super::{RowSlice, TiledEntries, encode_cell_block};
    use crate::tiling::{TileGrid, Tiling};

    #[test]
    fn three_by_five_in_two_by_two_tiles() {
        // Rows: [1 0 2 0 3], [0 0 0 0 0], [0 4 0 -0.0 5]; -0.0 and 0.0 are dropped.
        let indices = [0, 1, 2, 4, 1, 2, 3, 4];
        let data = [1.0_f32, 0.0, 2.0, 3.0, 4.0, 0.0, -0.0, 5.0];
        let rows = |indptr| RowSlice {
            indptr,
            indices: &indices,
            data: &data,
        };
        let tiling = Tiling {
            cell_block_size: 2,
            feature_block_size: 2,
        };
        let grid = TileGrid::new(3, 5, tiling).unwrap();
        let mut entries = TiledEntries::new();
        let TiledEntries {
            tile_offsets,
            indices: local,
            data: values,
        } = &mut entries;
        let mut encode = |parts: &[RowSlice<'_, f32>]| {
            encode_cell_block(parts, &grid, tile_offsets, |index, value| {
                local.push(index);
                values.push(value);
                Ok(())
            })
            .unwrap()
        };
        // The first block's two rows in two parts, with an empty part between.
        let block0 = encode(&[rows(&[0, 4]), rows(&[4]), rows(&[4, 4])]);
        // Tiles (0,0): row0 {0:1}; (0,1): row0 {0:2}; (0,2): row0 {0:3}.
        assert_eq!(block0, vec![0, 1, 1, 0, 1, 1, 0, 1, 1]);
        let block1 = encode(&[rows(&[4, 8])]);
        // Tiles (1,0): row0 {1:4}; (1,1): empty; (1,2): row0 {0:5}; padding row repeats.
        assert_eq!(block1, vec![0, 1, 1, 0, 0, 0, 0, 1, 1]);
        assert_eq!(entries.tile_offsets, vec![0, 1, 2, 3, 4, 4, 5]);
        assert_eq!(entries.indices, vec![0, 0, 0, 1, 0]);
        assert_eq!(entries.data, vec![1.0, 2.0, 3.0, 4.0, 5.0]);
    }
}
