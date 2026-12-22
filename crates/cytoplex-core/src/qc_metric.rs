//! Per-cell QC metrics as expression leaves (task 6.1): what `total_counts()`,
//! `features_detected()`, `total_counts_in(features)`, `percent_counts_in(features)` and
//! `percent_counts_in_top_features(n)` (task 6.22) read.
//!
//! Does: name the metrics a [`crate::Source::Qc`] leaf computes from one layer of the
//! cells' rows, and hold the feature set of the two feature-set metrics as a boolean
//! metadata predicate over the feature table
//! (`feature_column('symbol').str.starts_with('MT-')`), so the metric is computed when the
//! plan is read, over the features present then, and never goes stale (3.8).
//! Does not: compute anything (`cytoplex-algo`'s `qc` module does, on each block), or check
//! the layer or the predicate's columns (the resolver does, at plan build, R6).

use cytoplex_error::CytoplexError;

use crate::expr::{CellExpr, ExprNode, FeatureExpr};
use crate::expr_dtype::ExprDtype;
use crate::expr_source::Source;

/// A per-cell QC metric of one layer, as `scanpy.pp.calculate_qc_metrics` computes it
/// per cell.
#[derive(Debug, Clone, PartialEq)]
pub enum QcMetric {
    /// The sum of the cell's values over every feature: scanpy's `total_counts`.
    TotalCounts,
    /// The number of features with a non-zero value in the cell: scanpy's
    /// `n_genes_by_counts`.
    FeaturesDetected,
    /// The sum of the cell's values over the features where `features` is true: scanpy's
    /// `total_counts_<qc_var>`.
    TotalCountsIn {
        /// The feature set: a boolean predicate on feature-table columns.
        features: FeatureExpr,
    },
    /// `100 * total_counts_in(features) / total_counts()`: scanpy's `pct_counts_<qc_var>`
    /// (`NaN` for a cell without counts, as scanpy's `0 / 0`).
    PercentCountsIn {
        /// The feature set: a boolean predicate on feature-table columns.
        features: FeatureExpr,
    },
    /// `100 * (sum of the cell's n highest values) / total_counts()`: scanpy's
    /// `pct_counts_in_top_<n>_genes` (task 6.22; every feature when the cell has n features
    /// or fewer, `NaN` for a cell without counts).
    PercentCountsInTopFeatures {
        /// How many of the cell's highest values, at least 1.
        n: u64,
    },
}

impl QcMetric {
    /// The Python constructor that builds this metric: `total_counts`, ...
    pub fn function(&self) -> &'static str {
        match self {
            Self::TotalCounts => "total_counts",
            Self::FeaturesDetected => "features_detected",
            Self::TotalCountsIn { .. } => "total_counts_in",
            Self::PercentCountsIn { .. } => "percent_counts_in",
            Self::PercentCountsInTopFeatures { .. } => "percent_counts_in_top_features",
        }
    }

    /// The feature set of a feature-set metric.
    pub fn features(&self) -> Option<&FeatureExpr> {
        match self {
            Self::TotalCounts
            | Self::FeaturesDetected
            | Self::PercentCountsInTopFeatures { .. } => None,
            Self::TotalCountsIn { features } | Self::PercentCountsIn { features } => Some(features),
        }
    }

    /// The same metric over the feature set `features` (a feature-set metric) or as it is.
    pub(crate) fn with_features(&self, features: FeatureExpr) -> Self {
        match self {
            Self::TotalCounts
            | Self::FeaturesDetected
            | Self::PercentCountsInTopFeatures { .. } => self.clone(),
            Self::TotalCountsIn { .. } => Self::TotalCountsIn { features },
            Self::PercentCountsIn { .. } => Self::PercentCountsIn { features },
        }
    }
}

impl CellExpr {
    /// The QC metric `metric` of each cell, computed from `layer` (`None`: the plan's
    /// default layer) when the plan is read. Numeric.
    ///
    /// # Errors
    /// - `CP-E205` if a feature-set metric's feature set is not a boolean expression (a
    ///   column of unknown dtype is accepted and checked when the plan is built).
    /// - `CP-E215` if `percent_counts_in_top_features` is given `n = 0`.
    pub fn qc(layer: Option<String>, metric: QcMetric) -> Result<Self, CytoplexError> {
        if let QcMetric::PercentCountsInTopFeatures { n: 0 } = metric {
            return Err(CytoplexError::InvalidArgument {
                function: metric.function().to_owned(),
                parameter: "n".to_owned(),
                value: "0".to_owned(),
                problem: "n counts the cell's highest values, so it must be at least 1".to_owned(),
                accepted: "an integer, 1 or more".to_owned(),
            });
        }
        let mut depth = 1;
        if let Some(features) = metric.features() {
            if !matches!(features.dtype(), ExprDtype::Boolean | ExprDtype::Unknown) {
                return Err(feature_set_error(&metric, features));
            }
            depth = Self::deeper(metric.function(), features.depth())?;
        }
        Ok(Self::with_depth(
            ExprNode::Source(Source::Qc { layer, metric }),
            ExprDtype::Numeric,
            depth,
        ))
    }
}

/// `CP-E205` for a feature set that is not a boolean predicate on feature-table columns.
pub(crate) fn feature_set_error(metric: &QcMetric, features: &FeatureExpr) -> CytoplexError {
    let got = if features.dtype() == ExprDtype::Boolean {
        "a boolean expression that reads matrix or embedding values".to_owned()
    } else {
        format!("a {} expression", features.dtype().name())
    };
    CytoplexError::ExpressionOperand {
        operation: metric.function().to_owned(),
        accepted: "a boolean expression on feature-table columns, such as \
                   feature_column('symbol').str.starts_with('MT-')"
            .to_owned(),
        got,
        operand: features.to_string(),
    }
}
