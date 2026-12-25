//! Which cells `sample` keeps (issue #86).
//!
//! Does: give each cell that reaches the step a random key, a function of the seed, the
//! step's arguments and the cell's store position alone, and keep the cells with the
//! smallest keys, of all or of each group. So blocks and threads change nothing (R11), and
//! which cells of one group are kept does not depend on the other groups.
//! Does not: find the cells or their groups (the pipeline's pass over them), or drop the
//! others (the `take_cells` operator does, `cell_steps.rs`).

use std::collections::HashMap;

use cytoplex_plan::{SampleCells, SampleSize};

use crate::umap_spectral::Draws;

/// Tells this step's random streams from others of the same seed.
const PURPOSE: u64 = 0x7361_6D70;

/// The seed of the keys: two steps with one seed and other arguments draw apart.
fn key_seed(sample: &SampleCells) -> u64 {
    let (kind, size) = match sample.size() {
        SampleSize::Count(count) => (0, count),
        SampleSize::Fraction(fraction) => (1, fraction.to_bits()),
    };
    let by = sample.by().unwrap_or_default().bytes().map(u64::from);
    [kind, size].into_iter().chain(by).fold(
        Draws::new(sample.seed(), PURPOSE).next_u64(),
        |seed, part| Draws::new(seed, part).next_u64(),
    )
}

/// The group of each cell, in the order of the cells: a number, with one copy of each name.
#[derive(Debug, Default)]
pub(crate) struct CellGroups {
    numbers: HashMap<String, u32>,
    of_cells: Vec<u32>,
}

impl CellGroups {
    /// Add the names of the next cells' groups.
    pub(crate) fn add(&mut self, names: Vec<String>) {
        for name in names {
            // At most as many groups as cells, which fit a u32.
            #[allow(clippy::cast_possible_truncation)]
            let next = self.numbers.len() as u32;
            self.of_cells
                .push(*self.numbers.entry(name).or_insert(next));
        }
    }
}

/// The cells kept of those at the store positions `cells`, of each of `groups` if the step
/// has groups; in no order.
pub(crate) fn draw(sample: &SampleCells, cells: &[u64], groups: Option<&CellGroups>) -> Vec<u64> {
    let seed = key_seed(sample);
    let group = |row: usize| groups.map_or(0, |groups| groups.of_cells[row]);
    let mut keyed: Vec<(u32, u64, u64)> = cells
        .iter()
        .enumerate()
        .map(|(row, &cell)| (group(row), Draws::new(seed, cell).next_u64(), cell))
        .collect();
    keyed.sort_unstable();
    let mut kept = Vec::new();
    for group in keyed.chunk_by(|left, right| left.0 == right.0) {
        let n = usize::try_from(sample.size().of(group.len() as u64)).unwrap_or(usize::MAX);
        kept.extend(group.iter().take(n).map(|&(_, _, cell)| cell));
    }
    kept
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;

    use super::*;

    fn sample(size: SampleSize, by: Option<&str>, seed: u64) -> SampleCells {
        SampleCells::new(size, by.map(str::to_owned), seed)
    }

    #[test]
    fn every_cell_is_as_likely_as_any_other() {
        let mut counts = [0_u32; 10];
        for seed in 0..10_000 {
            let kept = draw(
                &sample(SampleSize::Count(3), None, seed),
                &(0..10).collect::<Vec<_>>(),
                None,
            );
            assert_eq!(kept.iter().collect::<BTreeSet<_>>().len(), 3);
            for cell in kept {
                counts[cell as usize] += 1;
            }
        }
        // 3,000 each, with a standard deviation of 46.
        assert!(
            counts.iter().all(|count| (2_770..3_230).contains(count)),
            "{counts:?}"
        );
    }

    #[test]
    fn a_group_keeps_its_number_whatever_the_others() {
        let cells: Vec<u64> = (0..90).collect();
        let labels = |rare: &str| -> CellGroups {
            let mut groups = CellGroups::default();
            let names = cells
                .iter()
                .map(|cell| if cell % 9 == 0 { rare } else { "b" }.to_owned())
                .collect();
            groups.add(names);
            groups
        };
        let sizes = |size, labels: &CellGroups| {
            let kept = draw(&sample(size, Some("g"), 1), &cells, Some(labels));
            let rare = kept.iter().filter(|&cell| cell % 9 == 0).count();
            (rare, kept.len() - rare)
        };
        // 10 and 80 cells: a small group is kept whole, a share is rounded down.
        assert_eq!(sizes(SampleSize::Count(20), &labels("a")), (10, 20));
        assert_eq!(sizes(SampleSize::Fraction(0.29), &labels("a")), (2, 23));
        assert_eq!(sizes(SampleSize::Fraction(0.01), &labels("a")), (0, 0));
        assert_eq!(sizes(SampleSize::Fraction(1.0), &labels("a")), (10, 80));
        assert!(draw(&sample(SampleSize::Count(1), None, 0), &[], None).is_empty());
        let of = |labels: &CellGroups| -> BTreeSet<u64> {
            draw(
                &sample(SampleSize::Count(20), Some("g"), 1),
                &cells,
                Some(labels),
            )
            .into_iter()
            .filter(|cell| cell % 9 != 0)
            .collect()
        };
        assert_eq!(of(&labels("a")), of(&labels("z")));
    }

    #[test]
    fn the_arguments_and_the_seed_change_the_draw() {
        let cells: Vec<u64> = (0..1_000).collect();
        let kept = |size, by, seed| -> BTreeSet<u64> {
            draw(&sample(size, by, seed), &cells, None)
                .into_iter()
                .collect()
        };
        let first = kept(SampleSize::Count(100), None, 0);
        for other in [
            kept(SampleSize::Count(100), None, 1),
            kept(SampleSize::Count(100), Some("g"), 0),
            kept(SampleSize::Fraction(0.1), None, 0),
        ] {
            // 10 in common on average, with a standard deviation of 3.
            assert!(first.intersection(&other).count() < 30);
        }
    }
}
