//! The order `Matrix.to_shuffled_batches` gives the cells of a layer in (issue #36).
//!
//! Does: shuffle the stored cell blocks, hold `mix_blocks` blocks' worth of their cells and
//! draw the next cell at random from those, adding the next block each time a block's worth
//! has been drawn. Every cell comes exactly once, and a block is read once, when its first
//! cell is drawn. Integer arithmetic only: one seed and epoch give one order everywhere.
//! Does not: read any cell (cytoplex-py's `shuffled_batches.rs`), or mix cells that are never
//! held together: with fewer `mix_blocks` than blocks the order is not a uniform shuffle.

use crate::umap_spectral::Draws;

/// The cells `0..n_cells`, stored in blocks of `block_size`, in the order of `epoch`.
///
/// # Panics
/// If `block_size` is 0.
pub fn shuffled_order(
    n_cells: u32,
    block_size: u64,
    mix_blocks: u64,
    seed: u64,
    epoch: u64,
) -> Vec<u32> {
    let mut draws = Draws::new(seed, epoch);
    let n_blocks = u64::from(n_cells).div_ceil(block_size);
    // At most as many blocks as cells, which fit a u32.
    #[allow(clippy::cast_possible_truncation)]
    let mut blocks: Vec<u32> = (0..n_blocks as u32).collect();
    let mut order = Vec::with_capacity(n_cells as usize);
    // A block is added while no more than this many cells are held.
    let refill = mix_blocks.saturating_sub(1).saturating_mul(block_size);
    let mut held: Vec<u32> = Vec::new();
    loop {
        while held.len() as u64 <= refill && !blocks.is_empty() {
            let block = u64::from(blocks.swap_remove(draws.below(blocks.len())));
            let end = ((block + 1) * block_size).min(u64::from(n_cells));
            // Below `n_cells`.
            #[allow(clippy::cast_possible_truncation)]
            held.extend((block * block_size) as u32..end as u32);
        }
        if held.is_empty() {
            return order;
        }
        order.push(held.swap_remove(draws.below(held.len())));
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    #[test]
    fn every_cell_comes_once_and_few_blocks_are_held() {
        for (n_cells, block_size, mix_blocks) in [
            (0, 8, 4),
            (1, 8, 4),
            (100, 8, 1),
            (1_000, 64, 4),
            (1_024, 64, 100),
            (500, 1, 7),
        ] {
            let order = shuffled_order(n_cells, block_size, mix_blocks, 3, 0);
            let mut sorted = order.clone();
            sorted.sort_unstable();
            assert_eq!(sorted, (0..n_cells).collect::<Vec<_>>());
            // The cells of the blocks begun that are still to come.
            let mut begun = BTreeSet::new();
            let mut waiting = 0;
            for cell in order {
                let block = u64::from(cell) / block_size;
                if begun.insert(block) {
                    waiting += block_size.min(u64::from(n_cells) - block * block_size);
                }
                assert!(waiting <= mix_blocks * block_size);
                waiting -= 1;
            }
        }
    }

    #[test]
    fn the_seed_and_the_epoch_give_the_order() {
        let order = |seed, epoch| shuffled_order(1_000, 64, 4, seed, epoch);
        assert_eq!(order(1, 0), order(1, 0));
        let orders: BTreeSet<Vec<u32>> = (0..4)
            .flat_map(|seed| (0..4).map(move |epoch| (seed, epoch)))
            .map(|(seed, epoch)| order(seed, epoch))
            .collect();
        assert_eq!(orders.len(), 16);
    }

    #[test]
    fn all_blocks_held_shuffle_uniformly() {
        // Where 4 cells in 2 blocks end up: each at each place in a quarter of the epochs.
        let mut counts = [[0_u32; 4]; 4];
        for epoch in 0..4_000 {
            for (place, cell) in shuffled_order(4, 2, 2, 0, epoch).into_iter().enumerate() {
                counts[cell as usize][place] += 1;
            }
        }
        for count in counts.concat() {
            assert!((880..1_120).contains(&count), "{counts:?}");
        }
    }
}
