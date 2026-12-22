//! Per-feature QC metrics (task 6.13): computes the resolved [`FeatureQcMetric`] leaves of
//! a feature step from one pass over the cells present at that step.
//!
//! Does: count, for each feature present, the cells with a non-zero value and sum its
//! values in `f64` over the blocks of one layer ([`FeatureCounts`]), as a leaf of a
//! deterministic reduction (5.6: one leaf per store cell block, rows folded in cell
//! order, leaves combined in a fixed tree, so the same bits on any thread count and
//! block size, R11); and turn the counts into each metric's column as
//! `scanpy.pp.calculate_qc_metrics` defines it per feature: `n_cells_by_counts`,
//! `total_counts`, `mean_counts = total / cells` and
//! `pct_dropout_by_counts = (1 - detected / cells) * 100` (both `NaN` without cells).
//! Does not: run the pass (`feature_steps.rs` does, with the step's cell profiles), pick
//! the layer (the resolver did, at plan build), or compute the `log1p_` variants
//! (`.log1p()` on the expression does).

use cytoplex_core::FeatureQcMetric;
use cytoplex_error::CytoplexError;
use cytoplex_store::{CellBlock, CellValues};
use polars::prelude::{NamedFrom, Series};

/// What one layer's rows give each feature present: the cells seen, and per feature the
/// cells with a non-zero value and the sum of its values.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FeatureCounts {
    cells: u64,
    detected: Vec<u64>,
    totals: Vec<f64>,
}

impl FeatureCounts {
    /// No cells yet, over `n_features` features.
    pub(crate) fn empty(n_features: usize) -> Self {
        Self {
            cells: 0,
            detected: vec![0; n_features],
            totals: vec![0.0; n_features],
        }
    }

    /// Add the rows of `block`, in cell order. A stored `NaN` counts as non-zero, as
    /// the per-cell `features_detected()` and numpy's `count_nonzero`.
    ///
    /// # Errors
    /// `CP-E117` if `block` is not over this many features (a cytoplex bug).
    pub(crate) fn fold(&mut self, block: &CellBlock) -> Result<(), CytoplexError> {
        if block.n_features() != self.totals.len() as u64 {
            return Err(CytoplexError::InvalidCellBlock {
                context: "per-feature QC metrics".to_owned(),
                problem: format!(
                    "a block of {} features reaches counts over {}",
                    block.n_features(),
                    self.totals.len()
                ),
            });
        }
        self.cells += block.n_rows() as u64;
        let indices = block.indices();
        match block.data() {
            CellValues::F32(values) => {
                for (feature, value) in indices.iter().zip(values) {
                    self.add(*feature, f64::from(*value));
                }
            }
            CellValues::U32(values) => {
                for (feature, value) in indices.iter().zip(values) {
                    self.add(*feature, f64::from(*value));
                }
            }
        }
        Ok(())
    }

    fn add(&mut self, feature: u32, value: f64) {
        let feature = feature as usize;
        self.detected[feature] += u64::from(value != 0.0);
        self.totals[feature] += value;
    }

    /// The counts of `self`'s cells followed by `right`'s.
    pub(crate) fn combine(mut self, right: Self) -> Self {
        self.cells += right.cells;
        for (left, right) in self.detected.iter_mut().zip(right.detected) {
            *left += right;
        }
        for (left, right) in self.totals.iter_mut().zip(right.totals) {
            *left += right;
        }
        self
    }

    /// `metric` of each feature, as `Float64` (the dtype every numeric leaf takes part in
    /// arithmetic with; a plain read of detected cells is cast to its declared
    /// `UInt32`).
    pub(crate) fn values(&self, metric: FeatureQcMetric) -> Series {
        let cells = self.cells as f64;
        let values: Vec<f64> = match metric {
            FeatureQcMetric::CellsDetected => self.detected.iter().map(|n| *n as f64).collect(),
            FeatureQcMetric::TotalCounts => self.totals.clone(),
            FeatureQcMetric::MeanCounts => self.totals.iter().map(|total| total / cells).collect(),
            FeatureQcMetric::PercentDropout => self
                .detected
                .iter()
                .map(|n| (1.0 - *n as f64 / cells) * 100.0)
                .collect(),
        };
        Series::new("".into(), values)
    }
}

#[cfg(test)]
mod tests {
    use cytoplex_core::FeatureQcMetric;
    use cytoplex_store::CellBlock;

    use super::FeatureCounts;

    fn block(indptr: Vec<u64>, indices: Vec<u32>, data: Vec<f32>) -> CellBlock {
        CellBlock::from_f32(indptr, indices, data, 3).unwrap()
    }

    fn floats(counts: &FeatureCounts, metric: FeatureQcMetric) -> Vec<f64> {
        let values = counts.values(metric);
        values.f64().unwrap().iter().map(Option::unwrap).collect()
    }

    #[test]
    fn metrics_follow_scanpy_per_feature() {
        // 4 cells x 3 features: [[1, 0, 2], [0, 0, 3], [4, 0, 0], [0, 0, 0]].
        let mut left = FeatureCounts::empty(3);
        left.fold(&block(vec![0, 2, 3], vec![0, 2, 2], vec![1.0, 2.0, 3.0]))
            .unwrap();
        let mut right = FeatureCounts::empty(3);
        right
            .fold(&block(vec![0, 1, 1], vec![0], vec![4.0]))
            .unwrap();
        let counts = left.combine(right);
        assert_eq!(
            floats(&counts, FeatureQcMetric::CellsDetected),
            [2.0, 0.0, 2.0]
        );
        assert_eq!(
            floats(&counts, FeatureQcMetric::TotalCounts),
            [5.0, 0.0, 5.0]
        );
        assert_eq!(
            floats(&counts, FeatureQcMetric::MeanCounts),
            [1.25, 0.0, 1.25]
        );
        assert_eq!(
            floats(&counts, FeatureQcMetric::PercentDropout),
            [50.0, 100.0, 50.0]
        );
    }

    #[test]
    fn no_cells_give_nan_means_and_percentages() {
        let counts = FeatureCounts::empty(2);
        assert_eq!(floats(&counts, FeatureQcMetric::CellsDetected), [0.0, 0.0]);
        assert!(
            floats(&counts, FeatureQcMetric::MeanCounts)
                .iter()
                .all(|value| value.is_nan())
        );
        assert!(
            floats(&counts, FeatureQcMetric::PercentDropout)
                .iter()
                .all(|value| value.is_nan())
        );
    }

    #[test]
    fn a_block_over_other_features_is_refused() {
        let mut counts = FeatureCounts::empty(2);
        let error = counts
            .fold(&block(vec![0, 1], vec![0], vec![1.0]))
            .unwrap_err();
        assert_eq!(error.code(), "CP-E117");
    }
}
