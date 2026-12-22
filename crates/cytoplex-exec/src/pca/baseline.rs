//! The baseline of a layer almost without zeros (issue #29): the value each feature holds
//! in most cells, so that `pca` can read the layer as sparse differences from it.
//!
//! A centred `scale` turns every zero of a feature into one value (clipped or not), so its
//! output stores nearly every entry although only the few that were not zero differ. A
//! PCA does not change when a feature is shifted by a constant: it centres each feature
//! anyway.
//!
//! Does: find each feature's most frequent value among the first [`SAMPLE_CELLS`] cells
//! that reach the node ([`Baseline::find`]), only if those cells store most entries and
//! most of them are at the baseline; and write a block's rows without the
//! entries equal to it ([`Baseline::differing`]). There an absent entry means the
//! baseline, not 0, and the values kept are the layer's own, so nothing is rounded: the
//! fold subtracts the baseline in `f64`. The baseline depends on the first cells alone,
//! not on threads, blocks or the memory limit (R11).
//! Does not: know of `scale` (a stored scaled layer has a baseline too), or change a
//! sparse layer's rows (it has none).

use std::ops::Range;

use cytoplex_error::CytoplexError;
use cytoplex_store::{CellBlock, CellBlockParts, CellData, CellValues, ValueDtype};

/// Cells the baseline is looked for in: a feature's most frequent value need only turn up
/// twice among them. A wrong one costs speed, never correctness.
pub(crate) const SAMPLE_CELLS: usize = 64;

/// Each feature's most frequent value, by position in the stream.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Baseline {
    values: Vec<f32>,
}

impl Baseline {
    /// The baseline of the layer whose first blocks are `blocks`, from their first
    /// [`SAMPLE_CELLS`] rows. `None` if reading it as differences would not at
    /// least halve the entries of a layer that stores more than half of them, or for
    /// `uint32` values. Only the features `computed` is true for count in that choice, so a
    /// feature set gets the one a filter of its features would.
    pub(crate) fn find<'a>(
        blocks: impl IntoIterator<Item = &'a CellBlock>,
        computed: impl Fn(usize) -> bool,
    ) -> Option<Self> {
        let mut rows: Vec<(&[u32], &[f32])> = Vec::new();
        let mut n_features = 0;
        for block in blocks {
            let CellValues::F32(values) = block.data() else {
                return None;
            };
            n_features = usize::try_from(block.n_features()).ok()?;
            for row in block.indptr().windows(2) {
                if rows.len() == SAMPLE_CELLS {
                    break;
                }
                let entries = row[0] as usize..row[1] as usize;
                rows.push((&block.indices()[entries.clone()], &values[entries]));
            }
        }
        let stored = rows
            .iter()
            .flat_map(|(features, _)| *features)
            .filter(|&&feature| computed(feature as usize))
            .count();
        if stored * 2 <= rows.len() * (0..n_features).filter(|&feature| computed(feature)).count() {
            return None;
        }
        // Feature by feature, its value in every sampled row.
        let mut sample = vec![0.0_f32; rows.len() * n_features];
        for (row, (features, values)) in rows.iter().enumerate() {
            for (&feature, &value) in features.iter().zip(*values) {
                sample[feature as usize * rows.len() + row] = value;
            }
        }
        let mut differing = 0;
        let values = sample
            .chunks_mut(rows.len())
            .enumerate()
            .map(|(feature, sample)| {
                let (value, count) = most_frequent(sample);
                if computed(feature) {
                    differing += sample.len() - count;
                }
                value
            })
            .collect();
        (differing * 2 <= stored).then_some(Self { values })
    }

    /// Each feature's value, by position in the stream.
    pub(crate) fn values(&self) -> &[f32] {
        &self.values
    }

    /// Rows `rows` of `block` (`float32`, over the baseline's features) with only the
    /// entries that differ from it, 0 written out where the baseline is not 0.
    ///
    /// # Errors
    /// `CP-E117` if the block is not one (a cytoplex bug, reported).
    pub(crate) fn differing(
        &self,
        block: &CellBlock,
        rows: Range<usize>,
    ) -> Result<CellBlock, CytoplexError> {
        let (CellValues::F32(values), true) = (
            block.data(),
            block.n_features() as usize == self.values.len(),
        ) else {
            return Err(CytoplexError::InvalidCellBlock {
                context: "pca statistics pass".to_owned(),
                problem: format!(
                    "a float32 baseline of {} features, a {:?} block of {} features",
                    self.values.len(),
                    block.dtype(),
                    block.n_features()
                ),
            });
        };
        let mut parts = CellBlockParts::new(ValueDtype::F32);
        let CellData::F32(data) = &mut parts.data else {
            unreachable!("the parts have the dtype asked for")
        };
        parts.indptr.push(0);
        for row in block.indptr()[rows.start..=rows.end].windows(2) {
            let entries = row[0] as usize..row[1] as usize;
            let mut stored = block.indices()[entries.clone()]
                .iter()
                .zip(&values[entries])
                .peekable();
            for (feature, &baseline) in (0_u32..).zip(&self.values) {
                let value = stored
                    .next_if(|&(&index, _)| index == feature)
                    .map_or(0.0, |(_, &value)| value);
                // A NaN differs, so it is kept and reported as in any layer.
                if value != baseline {
                    parts.indices.push(feature);
                    data.push(value);
                }
            }
            parts.indptr.push(parts.indices.len() as u64);
        }
        CellBlock::from_parts(parts, block.n_features())
    }
}

/// The finite value most of `values` hold and how many do (the smallest such value on
/// ties); 0 if none turns up twice. Sorts `values`.
fn most_frequent(values: &mut [f32]) -> (f32, usize) {
    // -0 and 0 are one value.
    for value in values.iter_mut() {
        *value += 0.0;
    }
    values.sort_unstable_by(f32::total_cmp);
    let (mut best, mut count) = (0.0, 1);
    for run in values.chunk_by(|left, right| left == right) {
        if run.len() > count && run[0].is_finite() {
            (best, count) = (run[0], run.len());
        }
    }
    if count == 1 {
        count = values.iter().filter(|&&value| value == 0.0).count();
    }
    (best, count)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(rows: &[&[f32]]) -> CellBlock {
        let (mut indptr, mut indices, mut data) = (vec![0], vec![], vec![]);
        for row in rows {
            for (feature, &value) in (0..).zip(*row) {
                if value != 0.0 {
                    indices.push(feature);
                    data.push(value);
                }
            }
            indptr.push(indices.len() as u64);
        }
        CellBlock::from_f32(indptr, indices, data, rows[0].len() as u64).unwrap()
    }

    #[test]
    fn finds_the_most_frequent_values_and_keeps_the_rest() {
        let rows: [&[f32]; 4] = [
            &[-1.0, 2.0, 0.5, 7.0],
            &[-1.0, 2.0, 0.5, 8.0],
            &[-1.0, 0.0, 0.5, 9.0],
            &[3.0, 2.0, 0.5, f32::NAN],
        ];
        let block = block(&rows);
        let baseline = Baseline::find([&block], |_| true).unwrap();
        assert_eq!(baseline.values(), [-1.0, 2.0, 0.5, 0.0]);
        let kept = baseline.differing(&block, 0..4).unwrap();
        assert_eq!(kept.indptr(), [0, 1, 2, 4, 6]);
        assert_eq!(kept.indices(), [3, 3, 1, 3, 0, 3]);
        let CellValues::F32(values) = kept.data() else {
            panic!("float32 in, float32 out")
        };
        assert_eq!(&values[..5], [7.0, 8.0, 0.0, 9.0, 3.0]);
        assert!(values[5].is_nan());
        // Some of its rows, as the streamed passes cut them.
        let part = baseline.differing(&block, 2..4).unwrap();
        assert_eq!(part.indptr(), [0, 2, 4]);
        assert_eq!(part.indices(), [1, 3, 0, 3]);
    }

    #[test]
    fn the_split_into_blocks_does_not_change_it() {
        let rows: Vec<Vec<f32>> = (0..90_u8)
            .map(|row| vec![if row % 3 == 0 { f32::from(row) } else { -0.25 }, 1.5])
            .collect();
        let rows: Vec<&[f32]> = rows.iter().map(Vec::as_slice).collect();
        let whole = Baseline::find([&block(&rows)], |_| true).unwrap();
        let (first, second, third) = (block(&rows[..1]), block(&rows[1..50]), block(&rows[50..]));
        assert_eq!(
            Baseline::find([&first, &second, &third], |_| true),
            Some(whole)
        );
    }

    #[test]
    fn sparse_counts_and_truly_dense_layers_have_none() {
        assert_eq!(
            Baseline::find([&block(&[&[0.0, 1.0, 0.0], &[0.0, 1.0, 0.0]])], |_| true),
            None
        );
        assert_eq!(
            Baseline::find([&block(&[&[1.0, 2.0], &[3.0, 4.0], &[5.0, 6.0]])], |_| true),
            None
        );
        let counts = CellBlock::from_u32(vec![0, 1, 2], vec![0, 0], vec![5, 5], 1).unwrap();
        assert_eq!(Baseline::find([&counts], |_| true), None);
        assert_eq!(Baseline::find([], |_| true), None);
        // Full in the features computed over, sparse in all of them.
        let layer = block(&[&[2.0, 0.0, 0.0], &[2.0, 0.0, 0.0]]);
        assert_eq!(Baseline::find([&layer], |_| true), None);
        let found = Baseline::find([&layer], |feature| feature == 0).unwrap();
        assert_eq!(found.values(), [2.0, 0.0, 0.0]);
    }
}
