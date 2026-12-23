//! Join the tiles of a layer back into CSR rows, checking them (format.md §1.2, §4.3).
//!
//! Does: check `tile_offsets` and each tile's `indptr` and local indices, and copy a
//! cell block's rows to their place in the matrix, feature blocks in increasing order,
//! with global feature indices.
//! Pure, in-memory.
//! Does not: read storage, select features or cells (see `tile_reader`), or check for
//! stored zeros (readers MAY assume none, format.md §4.6).

use std::ops::Range;

use cytoplex_error::CytoplexError;
use rayon::prelude::*;

use crate::tiling::TileGrid;

fn corrupt(layer: &str, problem: String) -> CytoplexError {
    CytoplexError::CorruptLayer {
        layer: layer.to_owned(),
        problem,
    }
}

/// Check `tile_offsets`: `n_tiles + 1` values, starting at 0, non-decreasing, ending
/// at `nnz` (format.md §4.2, §4.3).
///
/// # Errors
/// `CP-E107` naming the first problem.
pub(crate) fn check_tile_offsets(
    layer: &str,
    grid: &TileGrid,
    tile_offsets: &[u64],
    nnz: u64,
) -> Result<(), CytoplexError> {
    let expected = u128::from(grid.n_tiles()) + 1;
    if tile_offsets.len() as u128 != expected {
        return Err(corrupt(
            layer,
            format!(
                "tile_offsets has {} values but n_tiles + 1 is {expected}",
                tile_offsets.len()
            ),
        ));
    }
    if tile_offsets.first() != Some(&0) {
        return Err(corrupt(layer, "tile_offsets[0] is not 0".to_owned()));
    }
    if let Some(tile) = tile_offsets.windows(2).position(|pair| pair[1] < pair[0]) {
        return Err(corrupt(
            layer,
            format!("tile_offsets decreases after tile {tile}"),
        ));
    }
    if tile_offsets.last() != Some(&nnz) {
        return Err(corrupt(
            layer,
            format!(
                "tile_offsets ends at {:?} but indices and data hold {nnz} entries",
                tile_offsets.last()
            ),
        ));
    }
    Ok(())
}

/// Rows copied by one task of [`place_cell_block`].
const ROWS_PER_TASK: usize = 128;

/// Copy one cell block's rows to their place in a CSR matrix, feature blocks in
/// increasing order, with global feature indices.
///
/// `tile_offsets` holds the stored positions of the block's tiles, their end included;
/// `indptr` is the block's shard (`n_feature_blocks * (C + 1)` values), and `indices` and
/// `data` are the block's entries. The tiles passed [`check_tile_indptr`] and
/// [`check_tile_rows`]. `row_ends`, `out_indices` and `out_data` are the block's part of
/// the matrix: one end per row (a position in the whole matrix) and as many entries as the
/// block has. The rows are copied in parallel on the current rayon pool.
pub(crate) fn place_cell_block<I: Copy + Into<u32> + Sync, T: Copy + Send + Sync>(
    grid: &TileGrid,
    tile_offsets: &[u64],
    indptr: &[u32],
    (indices, data): (&[I], &[T]),
    (row_ends, out_indices, out_data): (&mut [u64], &mut [u32], &mut [T]),
) {
    let row_len = grid.indptr_len() as usize;
    let block_start = tile_offsets[0];
    // A row ends after its entries and those of the rows before it, in every tile.
    row_ends.fill(block_start);
    for tile_indptr in indptr.chunks_exact(row_len) {
        for (end, &tile_end) in row_ends.iter_mut().zip(&tile_indptr[1..]) {
            *end += u64::from(tile_end);
        }
    }
    let mut tasks = Vec::with_capacity(row_ends.len().div_ceil(ROWS_PER_TASK));
    let (mut rest_indices, mut rest_data) = (out_indices, out_data);
    let mut start = block_start;
    for (task, ends) in row_ends.chunks(ROWS_PER_TASK).enumerate() {
        let end = ends[ends.len() - 1];
        let (task_indices, after) = rest_indices.split_at_mut((end - start) as usize);
        rest_indices = after;
        let (task_data, after) = rest_data.split_at_mut((end - start) as usize);
        rest_data = after;
        let first_row = task * ROWS_PER_TASK;
        tasks.push((first_row..first_row + ends.len(), task_indices, task_data));
        start = end;
    }
    tasks
        .into_par_iter()
        .for_each(|(rows, out_indices, out_data)| {
            let mut at = 0;
            for row in rows {
                for (feature_block, tile_indptr) in indptr.chunks_exact(row_len).enumerate() {
                    let tile = (tile_offsets[feature_block] - block_start) as usize;
                    let from = tile + tile_indptr[row] as usize;
                    let to = tile + tile_indptr[row + 1] as usize;
                    // Checked: local < width(g), so feature_start + local < n_features <=
                    // 2^32 - 1.
                    let feature_start = (feature_block as u64 * grid.feature_block_size()) as u32;
                    let next = at + (to - from);
                    for (out, &local) in out_indices[at..next].iter_mut().zip(&indices[from..to]) {
                        *out = feature_start + local.into();
                    }
                    out_data[at..next].copy_from_slice(&data[from..to]);
                    at = next;
                }
            }
        });
}

/// Check one tile's `indptr`: it starts at 0, never decreases, is flat over padding
/// rows and ends at the tile's nnz (format.md §1.2, §4.3). Run before reading entries
/// by its rows, so a corrupt `indptr` never sizes a read.
pub(crate) fn check_tile_indptr(
    layer: &str,
    (block, feature_block): (u64, u64),
    tile_indptr: &[u32],
    rows: usize,
    tile_nnz: u64,
) -> Result<(), CytoplexError> {
    let fail = |what: String| {
        Err(corrupt(
            layer,
            format!("tile ({block}, {feature_block}): {what}"),
        ))
    };
    if tile_indptr.first() != Some(&0) {
        return fail("indptr does not start at 0".to_owned());
    }
    let end = tile_indptr.last().copied().map(u64::from);
    if end != Some(tile_nnz) {
        return fail(format!(
            "indptr ends at {end:?} but tile_offsets gives {tile_nnz} entries"
        ));
    }
    if let Some(row) = tile_indptr.windows(2).position(|pair| pair[1] < pair[0]) {
        return fail(format!("indptr decreases after row {row}"));
    }
    if tile_indptr[rows + 1..]
        .iter()
        .any(|&value| value != tile_indptr[rows])
    {
        return fail(format!("indptr is not flat after the last row {rows}"));
    }
    Ok(())
}

/// Whether each value is larger than the one before. Looks at every value, without a
/// branch, so the compiler compares several at once.
pub(crate) fn strictly_increasing<I: Copy + Into<u32>>(values: &[I]) -> bool {
    let after = values.get(1..).unwrap_or_default();
    values
        .iter()
        .zip(after)
        .fold(true, |ok, (&a, &b)| ok & (a.into() < b.into()))
}

/// Check the local rows `rows` of a tile whose `indptr` passed [`check_tile_indptr`]:
/// each row's local indices strictly increase below the feature block's width.
/// `row_indices` holds the tile's entries `indptr[rows.start]..indptr[rows.end]`.
pub(crate) fn check_tile_rows<I: Copy + Into<u32>>(
    layer: &str,
    (block, feature_block): (u64, u64),
    tile_indptr: &[u32],
    rows: Range<usize>,
    width: u64,
    row_indices: &[I],
) -> Result<(), CytoplexError> {
    let fail = |what: String| {
        Err(corrupt(
            layer,
            format!("tile ({block}, {feature_block}): {what}"),
        ))
    };
    let base = tile_indptr[rows.start] as usize;
    for row in rows {
        let entries = tile_indptr[row] as usize - base..tile_indptr[row + 1] as usize - base;
        let row_indices = &row_indices[entries];
        // Indices that increase to a last one below the width are all below it.
        let last = row_indices.last().map(|&local| local.into());
        if strictly_increasing(row_indices) && last.is_none_or(|last| u64::from(last) < width) {
            continue;
        }
        let mut locals = row_indices.iter().map(|&local| local.into());
        if let Some(local) = locals.find(|&local| u64::from(local) >= width) {
            return fail(format!(
                "row {row}: local feature index {local} is not below the block width {width}"
            ));
        }
        return fail(format!(
            "row {row}: feature indices are not strictly increasing"
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use cytoplex_error::CytoplexError;

    use super::{check_tile_indptr, check_tile_offsets, check_tile_rows, place_cell_block};
    use crate::tiling::{TileGrid, Tiling};

    fn grid() -> TileGrid {
        let tiling = Tiling {
            cell_block_size: 2,
            feature_block_size: 2,
        };
        TileGrid::new(3, 5, tiling).unwrap()
    }

    fn problem(result: Result<(), CytoplexError>) -> String {
        let error = result.unwrap_err();
        assert_eq!(error.code(), "CP-E107");
        error.to_string()
    }

    // The tiles of tile_encode's test matrix.
    const OFFSETS: [u64; 7] = [0, 1, 2, 3, 4, 4, 5];
    const INDICES: [u16; 5] = [0, 0, 0, 1, 0];
    const DATA: [f32; 5] = [1.0, 2.0, 3.0, 4.0, 5.0];

    #[test]
    fn places_rows_with_global_indices() {
        let grid = grid();
        check_tile_offsets("x", &grid, &OFFSETS, 5).unwrap();
        let (mut ends, mut indices, mut data) = ([9; 3], [9; 5], [9.0; 5]);
        let (first, last) = ends.split_at_mut(2);
        // The second block first: a block's place does not depend on the others.
        place_cell_block(
            &grid,
            &OFFSETS[3..],
            &[0, 1, 1, 0, 0, 0, 0, 1, 1],
            (&INDICES[3..], &DATA[3..]),
            (last, &mut indices[3..], &mut data[3..]),
        );
        place_cell_block(
            &grid,
            &OFFSETS[..4],
            &[0, 1, 1, 0, 1, 1, 0, 1, 1],
            (&INDICES[..3], &DATA[..3]),
            (first, &mut indices[..3], &mut data[..3]),
        );
        assert_eq!(ends, [3, 3, 5]);
        assert_eq!(indices, [0, 2, 4, 1, 4]);
        assert_eq!(data, DATA);
    }

    #[test]
    fn bad_tile_offsets_are_reported() {
        let grid = grid();
        assert!(
            problem(check_tile_offsets("x", &grid, &OFFSETS[..6], 5)).contains("n_tiles + 1 is 7")
        );
        assert!(
            problem(check_tile_offsets("x", &grid, &[1, 1, 2, 3, 4, 4, 5], 5))
                .contains("[0] is not 0")
        );
        assert!(
            problem(check_tile_offsets("x", &grid, &[0, 2, 1, 3, 4, 4, 5], 5))
                .contains("decreases after tile 1")
        );
        assert!(problem(check_tile_offsets("x", &grid, &OFFSETS, 6)).contains("hold 6 entries"));
    }

    #[test]
    fn bad_tile_indptrs_are_reported() {
        let check = |indptr: [u32; 3], rows| check_tile_indptr("x", (0, 2), &indptr, rows, 1);
        check([0, 1, 1], 2).unwrap();
        assert!(problem(check([1, 1, 1], 2)).contains("tile (0, 2): indptr does not start at 0"));
        assert!(problem(check([0, 1, 2], 2)).contains("tile_offsets gives 1"));
        assert!(problem(check([0, 2, 1], 2)).contains("indptr decreases"));
        // With one row, row 2 is padding and must repeat row 1.
        check([0, 1, 1], 1).unwrap();
        assert!(problem(check([0, 0, 1], 1)).contains("indptr is not flat after the last row 1"));
    }

    #[test]
    fn bad_tile_rows_are_reported() {
        let check = |indices: &[u16], width| {
            let indptr = [0, indices.len() as u32];
            check_tile_rows("x", (0, 2), &indptr, 0..1, width, indices)
        };
        check(&[1, 3], 4).unwrap();
        assert!(
            problem(check(&[1], 1)).contains(
                "tile (0, 2): row 0: local feature index 1 is not below the block width 1"
            )
        );
        for indices in [[3, 1], [1, 1]] {
            assert!(
                problem(check(&indices, 4))
                    .contains("row 0: feature indices are not strictly increasing")
            );
        }
    }
}
