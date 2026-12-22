//! Per-feature QC metrics as expression leaves (task 6.13): what `cells_detected()`,
//! `feature_total_counts()`, `feature_mean_counts()` and `percent_dropout()` read.
//!
//! Does: name the metrics a [`crate::Source::FeatureQc`] leaf computes from one layer over
//! the cells present where the feature step runs (the per-feature columns of
//! `scanpy.pp.calculate_qc_metrics`), so `filter(cells_detected() >= 3)` is scanpy's
//! `filter_genes(min_cells=3)` inside a plan, and the values never go stale (3.8).
//! Does not: compute anything (`cytoplex-exec`'s `feature_qc` module does, in the feature
//! step's one pass over the stream), or check the layer (the resolver does, at plan
//! build, R6).

use serde::{Deserialize, Serialize};

use crate::expr::{ExprNode, FeatureExpr};
use crate::expr_dtype::ExprDtype;
use crate::expr_source::Source;

/// A per-feature QC metric of one layer, as `scanpy.pp.calculate_qc_metrics` computes it
/// per feature. In plan JSON a metric is written as its constructor's name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FeatureQcMetric {
    /// The number of cells with a non-zero value of the feature: scanpy's
    /// `n_cells_by_counts`.
    #[serde(rename = "cells_detected")]
    CellsDetected,
    /// The sum of the feature's values over the cells: scanpy's per-feature `total_counts`.
    #[serde(rename = "feature_total_counts")]
    TotalCounts,
    /// The feature's total divided by the number of cells: scanpy's `mean_counts` (`NaN`
    /// without cells, as `0 / 0`).
    #[serde(rename = "feature_mean_counts")]
    MeanCounts,
    /// `(1 - cells_detected / cells) * 100`: scanpy's `pct_dropout_by_counts` (`NaN`
    /// without cells).
    #[serde(rename = "percent_dropout")]
    PercentDropout,
}

impl FeatureQcMetric {
    /// Every metric, in the order of scanpy's columns.
    pub const ALL: [Self; 4] = [
        Self::CellsDetected,
        Self::TotalCounts,
        Self::MeanCounts,
        Self::PercentDropout,
    ];

    /// The Python constructor that builds this metric: `cells_detected`, ...
    pub fn function(self) -> &'static str {
        match self {
            Self::CellsDetected => "cells_detected",
            Self::TotalCounts => "feature_total_counts",
            Self::MeanCounts => "feature_mean_counts",
            Self::PercentDropout => "percent_dropout",
        }
    }

    /// The metric the constructor `function` builds, if it names one.
    pub fn from_function(function: &str) -> Option<Self> {
        Self::ALL
            .into_iter()
            .find(|metric| metric.function() == function)
    }
}

impl FeatureExpr {
    /// The QC metric `metric` of each feature, computed from `layer` (`None`: the plan's
    /// default layer) over the cells present when the plan is read. Numeric.
    pub fn qc(layer: Option<String>, metric: FeatureQcMetric) -> Self {
        Self::from_node(
            ExprNode::Source(Source::FeatureQc { layer, metric }),
            ExprDtype::Numeric,
        )
    }
}
