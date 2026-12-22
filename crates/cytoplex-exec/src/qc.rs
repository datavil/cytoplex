//! Per-cell QC metrics (task 6.1): computes a resolved [`QcMetric`] leaf on each
//! streamed block, so the values always follow the rows and features being read.
//!
//! Does: turn a feature-set predicate into a mask over the store's features
//! ([`FeatureSet::read`], a metadata read of `features.parquet`), and compute each cell's
//! `total_counts`, `features_detected`, `total_counts_in`, `percent_counts_in` or
//! `percent_counts_in_top_features` (task 6.22) from one layer's [`CellBlock`]
//! ([`CellQc::evaluate`]), as `scanpy.pp.calculate_qc_metrics` defines them per cell.
//! A top-n share sums the row's n highest values in `f64`, highest first (so the bits
//! depend only on the row's values), over the row's total; with n or fewer values,
//! every value. Sums are `f64` through the 5.3 row-sum kernel (same bits on
//! every ISA, R11); a feature-set sum is the same kernel over the row with the other
//! features' values set to zero, so a feature set of every feature gives the total's exact
//! bits. On a GPU (task 9.10, [`CellQc::on_gpu`]) the row sums and nnz run through 9.2's
//! kernels ([`DeviceKernels`]): counts give the CPU's bits (integer sums), `float32`
//! sums are within about 1e-11 relative (a compensated `float32` pair); a row whose
//! GPU sum is not finite (NaN, an infinity, or a pair that overflows `float32`), or is
//! 0 while the row holds a nonzero value (subnormals a GPU flushed to zero, bug-hunter
//! 9.10), is summed again on the CPU, so such rows keep the CPU's value. The feature-set
//! mask, the percentage and everything after stay on the host.
//! Lives in cytoplex-exec since task 5.8, which computes the metric inside the stream
//! (`with_cells`, `filter_cells`) with the feature set taken over the features present at
//! that step; cytoplex-algo re-exports it.
//! Does not: pick the layer or check the predicate (the resolver does, at plan build),
//! or compute scanpy's per-feature metrics or `log1p_` variants (deviations.md). The
//! top-n selection runs on the host, also when the totals run on a GPU.

use std::path::Path;

use cytoplex_core::{FeatureAxis, FeatureExpr, QcMetric};
use cytoplex_error::CytoplexError;
use cytoplex_gpu::{DeviceKernels, RowValues};
use cytoplex_store::{CellBlock, CellValues, TableAxis, read_table};
use polars::prelude::{ChunkExpandAtIndex, DataFrame, IntoLazy};

use crate::compare_categories::compare_categories;
use crate::kernels::{KernelValue, Kernels};

/// The features of a feature set: one flag per feature of the store, in table order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FeatureSet {
    mask: Vec<bool>,
}

impl FeatureSet {
    /// The features whose flag in `mask` is set (one per feature, in table order).
    pub fn from_mask(mask: Vec<bool>) -> Self {
        Self { mask }
    }

    /// The features of the store at `store` where the resolved metadata predicate
    /// `features` is true (null counts as false, as a filter keeps only true rows, R9).
    /// Reads `features.parquet` only (R1).
    ///
    /// # Errors
    /// - `CP-E110` or `CP-E113` if the feature table cannot be read
    ///   ([`cytoplex_store::read_table`]).
    /// - `CP-E113` if the predicate does not evaluate to one boolean per feature (an
    ///   unresolved predicate, or a table that changed since the plan was built).
    pub fn read(store: &Path, features: &FeatureExpr) -> Result<Self, CytoplexError> {
        let table = read_table(store, TableAxis::Features)?;
        let path = store.join("features.parquet").display().to_string();
        Self::evaluate(&table, features, &path)
    }

    /// The features of the feature table `table` where `features` is true; `path` names the
    /// table in errors.
    ///
    /// # Errors
    /// `CP-E205` if `features` orders a categorical column against a label it does not
    /// have;
    /// `CP-E113` if `features` does not lower to Polars or does not give one boolean per
    /// row of `table`.
    pub fn evaluate(
        table: &DataFrame,
        features: &FeatureExpr,
        path: &str,
    ) -> Result<Self, CytoplexError> {
        let corrupt = |problem: String| CytoplexError::CorruptTable {
            path: path.to_owned(),
            problem,
        };
        let predicate = features.to_polars().ok_or_else(|| {
            corrupt(format!(
                "the feature set {features} reads more than feature-table columns"
            ))
        })?;
        let predicate = compare_categories::<FeatureAxis>(features.node(), predicate, table)?;
        let frame = table
            .clone()
            .lazy()
            .select([predicate.alias("features")])
            .collect()
            .map_err(|error| corrupt(format!("the feature set {features} fails: {error}")))?;
        let flags = frame
            .column("features")
            .and_then(|column| column.bool())
            .map_err(|error| {
                corrupt(format!(
                    "the feature set {features} is not boolean: {error}"
                ))
            })?;
        // A feature set without a column (a literal) gives one value: it holds for every
        // feature.
        let flags = if flags.len() == 1 && table.height() != 1 {
            flags.new_from_index(0, table.height())
        } else {
            flags.clone()
        };
        if flags.len() != table.height() {
            return Err(corrupt(format!(
                "the feature set {features} gives {} values for {} features",
                flags.len(),
                table.height()
            )));
        }
        Ok(Self::from_mask(
            flags.iter().map(|flag| flag == Some(true)).collect(),
        ))
    }

    /// One flag per feature of the store, in table order.
    pub fn mask(&self) -> &[bool] {
        &self.mask
    }

    /// The number of features in the set.
    pub fn len(&self) -> usize {
        self.mask.iter().filter(|&&flag| flag).count()
    }

    /// Whether the set holds no feature.
    pub fn is_empty(&self) -> bool {
        !self.mask.contains(&true)
    }
}

/// The values of a QC metric for the rows of one block.
#[derive(Debug, Clone, PartialEq)]
pub enum QcValues {
    /// Sums and percentages (`total_counts`, `total_counts_in`, `percent_counts_in`).
    Float64(Vec<f64>),
    /// Counts of features (`features_detected`).
    UInt32(Vec<u32>),
}

/// What [`CellQc::evaluate`] computes, with its feature set read.
#[derive(Debug, Clone, PartialEq)]
enum Computation {
    TotalCounts,
    FeaturesDetected,
    TotalCountsIn(FeatureSet),
    PercentCountsIn(FeatureSet),
    PercentCountsInTopFeatures(usize),
}

/// A per-cell QC metric ready to compute on blocks of one layer.
#[derive(Debug, Clone)]
pub struct CellQc {
    computation: Computation,
    kernels: Kernels,
    /// The GPU its row sums and nnz run on (task 9.10), `None` for the CPU.
    gpu: Option<DeviceKernels>,
    /// The metric's name (`total_counts`, ...), as GPU errors name the step.
    operation: &'static str,
}

impl CellQc {
    /// `metric` (resolved), with the feature set of a feature-set metric read from the
    /// store at `store` ([`FeatureSet::read`]).
    ///
    /// # Errors
    /// Those of [`FeatureSet::read`].
    pub fn read(store: &Path, metric: &QcMetric) -> Result<Self, CytoplexError> {
        let feature_set = metric
            .features()
            .map(|features| FeatureSet::read(store, features))
            .transpose()?;
        Ok(Self::new(metric, feature_set))
    }

    /// `metric` with the feature set `feature_set` (used by the feature-set metrics,
    /// ignored by the others; a feature-set metric without one has an empty set).
    pub fn new(metric: &QcMetric, feature_set: Option<FeatureSet>) -> Self {
        let feature_set = || {
            feature_set
                .clone()
                .unwrap_or_else(|| FeatureSet::from_mask(Vec::new()))
        };
        let computation = match metric {
            QcMetric::TotalCounts => Computation::TotalCounts,
            QcMetric::FeaturesDetected => Computation::FeaturesDetected,
            QcMetric::TotalCountsIn { .. } => Computation::TotalCountsIn(feature_set()),
            QcMetric::PercentCountsIn { .. } => Computation::PercentCountsIn(feature_set()),
            QcMetric::PercentCountsInTopFeatures { n } => {
                Computation::PercentCountsInTopFeatures(usize::try_from(*n).unwrap_or(usize::MAX))
            }
        };
        Self {
            computation,
            kernels: Kernels::detected(),
            gpu: None,
            operation: metric.function(),
        }
    }

    /// The same metric with its row sums and nnz on the GPU of `gpu` (`None`: the
    /// CPU), as the plan placed its step (task 9.10).
    #[must_use]
    pub fn on_gpu(self, gpu: Option<DeviceKernels>) -> Self {
        Self { gpu, ..self }
    }

    /// The same metric computed with `kernels` (for checking that every ISA gives the
    /// same bits).
    #[must_use]
    pub fn with_kernels(self, kernels: Kernels) -> Self {
        Self { kernels, ..self }
    }

    /// The metric of each row of `block`, in row order. The block's feature positions
    /// index the feature set.
    ///
    /// # Errors
    /// - `CP-E117` if a feature-set metric's set does not have one flag per feature of the
    ///   block.
    /// - `CP-E505` if a GPU kernel or copy fails (on a GPU).
    pub fn evaluate(&self, block: &CellBlock) -> Result<QcValues, CytoplexError> {
        let indptr = block.indptr();
        match &self.computation {
            Computation::TotalCounts => Ok(QcValues::Float64(self.sums(block, None)?)),
            Computation::FeaturesDetected => {
                let mut counts = Vec::new();
                match (block.data(), &self.gpu) {
                    (CellValues::F32(values), None) => {
                        self.kernels.row_nnz(indptr, values, &mut counts);
                    }
                    (CellValues::U32(values), None) => {
                        self.kernels.row_nnz(indptr, values, &mut counts);
                    }
                    (CellValues::F32(values), Some(gpu)) => {
                        counts = gpu.row_nnz(indptr, RowValues::F32(values), self.operation)?;
                    }
                    (CellValues::U32(values), Some(gpu)) => {
                        counts = gpu.row_nnz(indptr, RowValues::U32(values), self.operation)?;
                    }
                }
                // A row has at most n_features values, and n_features fits u32 (format.md §4.3).
                Ok(QcValues::UInt32(
                    counts
                        .into_iter()
                        .map(|count| u32::try_from(count).unwrap_or(u32::MAX))
                        .collect(),
                ))
            }
            Computation::TotalCountsIn(feature_set) => {
                Ok(QcValues::Float64(self.sums(block, Some(feature_set))?))
            }
            Computation::PercentCountsIn(feature_set) => {
                let totals = self.sums(block, None)?;
                let in_set = self.sums(block, Some(feature_set))?;
                // scanpy: total_counts_<set> / total_counts * 100 (0 / 0 is NaN).
                Ok(QcValues::Float64(
                    in_set
                        .iter()
                        .zip(&totals)
                        .map(|(part, total)| part / total * 100.0)
                        .collect(),
                ))
            }
            Computation::PercentCountsInTopFeatures(n) => {
                let totals = self.sums(block, None)?;
                let mut row = Vec::new();
                let top = indptr.windows(2).map(|range| {
                    // A checked CellBlock's row pointer ascends and ends at its nnz.
                    let range = range[0] as usize..range[1] as usize;
                    row.clear();
                    match block.data() {
                        CellValues::F32(values) => {
                            row.extend(values[range].iter().map(|&value| f64::from(value)));
                        }
                        CellValues::U32(values) => {
                            row.extend(values[range].iter().map(|&value| f64::from(value)));
                        }
                    }
                    top_sum(&mut row, *n)
                });
                // scanpy: (sum of the top n) / total_counts * 100 (0 / 0 is NaN).
                Ok(QcValues::Float64(
                    top.zip(&totals)
                        .map(|(part, total)| part / total * 100.0)
                        .collect(),
                ))
            }
        }
    }

    /// Each row's sum over every feature, or over the features of `feature_set`.
    fn sums(
        &self,
        block: &CellBlock,
        feature_set: Option<&FeatureSet>,
    ) -> Result<Vec<f64>, CytoplexError> {
        let indptr = block.indptr();
        match (block.data(), feature_set) {
            (CellValues::F32(values), None) => {
                self.row_sums(indptr, values, RowValues::F32(values))
            }
            (CellValues::U32(values), None) => {
                self.row_sums(indptr, values, RowValues::U32(values))
            }
            (CellValues::F32(values), Some(set)) => {
                let masked = masked(block, values, set, 0.0)?;
                self.row_sums(indptr, &masked, RowValues::F32(&masked))
            }
            (CellValues::U32(values), Some(set)) => {
                let masked = masked(block, values, set, 0)?;
                self.row_sums(indptr, &masked, RowValues::U32(&masked))
            }
        }
    }

    /// Each row's sum of `values` (the same values as `on_device`), on the GPU when the
    /// metric has one, else with the CPU kernel. A row whose GPU sum is not finite is
    /// summed again on the CPU (module docs).
    fn row_sums<T: KernelValue>(
        &self,
        indptr: &[u64],
        values: &[T],
        on_device: RowValues<'_>,
    ) -> Result<Vec<f64>, CytoplexError> {
        let Some(gpu) = &self.gpu else {
            let mut sums = Vec::new();
            self.kernels.row_sums(indptr, values, &mut sums);
            return Ok(sums);
        };
        let mut sums = gpu.row_sums(indptr, on_device, self.operation)?;
        let mut row_sum = Vec::new();
        for (sum, range) in sums.iter_mut().zip(indptr.windows(2)) {
            // A checked CellBlock's row pointer starts at 0, ascends and ends at its nnz.
            let row = &values[range[0] as usize..range[1] as usize];
            // Not finite, or 0 from nonzero values (a GPU flushes subnormals to zero):
            // the CPU's sum.
            let flushed = *sum == 0.0 && row.iter().any(|value| value.to_f64() != 0.0);
            if !sum.is_finite() || flushed {
                self.kernels
                    .row_sums(&[0, row.len() as u64], row, &mut row_sum);
                *sum = row_sum[0];
            }
        }
        Ok(sums)
    }
}

/// The sum of the `n` highest of `row` (all of them when it holds `n` or fewer),
/// added highest first in `f64`, so the result depends only on the values (`row` is
/// reordered).
fn top_sum(row: &mut [f64], n: usize) -> f64 {
    let descending = |a: &f64, b: &f64| b.total_cmp(a);
    let top = if row.len() > n {
        row.select_nth_unstable_by(n, descending);
        &mut row[..n]
    } else {
        row
    };
    top.sort_unstable_by(descending);
    top.iter().sum()
}

/// `values` with every value of a feature outside `set` replaced by `zero`, so the row-sum
/// kernel keeps each value's lane.
fn masked<T: KernelValue>(
    block: &CellBlock,
    values: &[T],
    set: &FeatureSet,
    zero: T,
) -> Result<Vec<T>, CytoplexError> {
    let n_features = block.n_features();
    if u64::try_from(set.mask.len()).ok() != Some(n_features) {
        return Err(CytoplexError::InvalidCellBlock {
            context: "QC feature set".to_owned(),
            problem: format!(
                "the block has {n_features} features but the feature set has {} flags",
                set.mask.len()
            ),
        });
    }
    // Feature positions are below n_features (a checked CellBlock), so indexing is in
    // range.
    Ok(values
        .iter()
        .zip(block.indices())
        .map(|(&value, &feature)| {
            if set.mask[feature as usize] {
                value
            } else {
                zero
            }
        })
        .collect())
}
