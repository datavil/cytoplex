//! What the statistics passes of cross-cell nodes compute (task 5.4): the results a
//! run keeps, by node.
//!
//! Does: hold, for each cross-cell node of the optimized plan that ran its statistics
//! passes, what they gave: the median `normalize_total`'s target (the median of the
//! positive cell totals) and `highly_variable_genes`' per-feature moments (sums and sums
//! of squares, `f64`, over every cell and, with a `batch_key`, over each batch), with
//! `seurat_v3`'s clip fit and the clipped moments of its second pass, and the feature
//! columns task 6.3 computes from them ([`HvgValues`]). Means and variances follow
//! scanpy's `fast_array_utils` `mean_var` (variance with `ddof=1`).
//! Does not: compute anything itself (see `cross_cell.rs` and `hvg.rs`).

use std::collections::BTreeMap;

use std::sync::Arc;

use cytoplex_plan::{GivenValues, HvgFlavor};

use crate::ambient_rna::AmbientStatistics;
use crate::annotate::CellTypeStatistics;
use crate::clr::ClrStatistics;
use crate::diffmap::{DiffmapStatistics, DptStatistics};
use crate::downsample::DownsampleStatistics;
use crate::dsb::DsbStatistics;
use crate::gene_scores::GeneScoreStatistics;
use crate::harmony::HarmonyStatistics;
use crate::leiden::ClusterStatistics;
use crate::metacells::MetacellStatistics;
use crate::neighbors::NeighborStatistics;
use crate::pca::PcaStatistics;
use crate::pearson::PearsonStatistics;
use crate::regress_out::RegressionStatistics;
use crate::scrublet_pass::ScrubletStatistics;
use crate::tfidf::TfidfStatistics;
use crate::transfer_labels::TransferStatistics;
use crate::tsne::TsneStatistics;
use crate::umap::UmapStatistics;
use crate::velocity::VelocityStatistics;
use crate::weighted_neighbors::WeightedNeighborStatistics;

pub use crate::scale::ScaleStatistics;

/// Per-feature sums and sums of squares of a layer over a group of cells.
#[derive(Debug, Clone, PartialEq)]
pub struct FeatureMoments {
    pub(crate) n_cells: u64,
    pub(crate) sums: Vec<f64>,
    pub(crate) sums_of_squares: Vec<f64>,
    /// Cells with a positive value, per feature (scanpy's `filter_genes(min_cells=1)`).
    pub(crate) positives: Vec<u64>,
    /// Welford's moments of the stored values, for `seurat_v3` with batches (scanpy's
    /// `aggregate(..., func=["mean", "var"])`); `None` otherwise.
    pub(crate) welford: Option<Welford>,
}

/// Welford's running moments of each feature's stored (non-zero) values.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Welford {
    pub(crate) counts: Vec<u64>,
    pub(crate) means: Vec<f64>,
    pub(crate) squared_deviations: Vec<f64>,
}

impl Welford {
    fn new(n_features: usize) -> Self {
        Self {
            counts: vec![0; n_features],
            means: vec![0.0; n_features],
            squared_deviations: vec![0.0; n_features],
        }
    }

    /// Add `value` to feature `feature` (scanpy's `mean_var_csr` loop).
    pub(crate) fn add(&mut self, feature: usize, value: f64) {
        let count = self.counts[feature] + 1;
        self.counts[feature] = count;
        let mean = self.means[feature];
        let delta = value - mean;
        let mean = mean + delta / count as f64;
        self.means[feature] = mean;
        self.squared_deviations[feature] += delta * (value - mean);
    }

    /// `self` (the cells before) and `right` combined (Chan et al.'s parallel update).
    fn combine(&mut self, right: &Self) {
        for feature in 0..self.counts.len() {
            let (left_count, right_count) = (self.counts[feature], right.counts[feature]);
            if right_count == 0 {
                continue;
            }
            if left_count == 0 {
                self.counts[feature] = right_count;
                self.means[feature] = right.means[feature];
                self.squared_deviations[feature] = right.squared_deviations[feature];
                continue;
            }
            let count = left_count + right_count;
            let delta = right.means[feature] - self.means[feature];
            let (left_n, right_n, n) = (left_count as f64, right_count as f64, count as f64);
            self.means[feature] += delta * (right_n / n);
            self.squared_deviations[feature] +=
                right.squared_deviations[feature] + delta * delta * (left_n * right_n / n);
            self.counts[feature] = count;
        }
    }
}

impl FeatureMoments {
    /// Zero moments of `n_features` features over no cells, with Welford's moments if
    /// `welford`.
    pub(crate) fn new(n_features: usize, welford: bool) -> Self {
        Self {
            n_cells: 0,
            sums: vec![0.0; n_features],
            sums_of_squares: vec![0.0; n_features],
            positives: vec![0; n_features],
            welford: welford.then(|| Welford::new(n_features)),
        }
    }

    /// `self` (the cells before) and `right` as the moments of both.
    pub(crate) fn combine(&mut self, right: &Self) {
        self.n_cells += right.n_cells;
        for (sum, right) in self.sums.iter_mut().zip(&right.sums) {
            *sum += right;
        }
        for (squares, right) in self.sums_of_squares.iter_mut().zip(&right.sums_of_squares) {
            *squares += right;
        }
        for (positives, right) in self.positives.iter_mut().zip(&right.positives) {
            *positives += right;
        }
        if let (Some(welford), Some(right)) = (&mut self.welford, &right.welford) {
            welford.combine(right);
        }
    }

    /// The cells summed over (every cell of the group, zeros included).
    pub fn n_cells(&self) -> u64 {
        self.n_cells
    }

    /// Each feature's sum over the cells.
    pub fn sums(&self) -> &[f64] {
        &self.sums
    }

    /// Each feature's sum of squares over the cells (each value squared in `float32`, as
    /// scanpy's numba kernel squares `float32` data, for the first pass).
    pub fn sums_of_squares(&self) -> &[f64] {
        &self.sums_of_squares
    }

    /// Each feature's number of cells with a positive value.
    pub fn positives(&self) -> &[u64] {
        &self.positives
    }

    /// Each feature's mean over the cells (NaN without cells).
    pub fn means(&self) -> Vec<f64> {
        let n = self.n_cells as f64;
        self.sums.iter().map(|sum| sum / n).collect()
    }

    /// Each feature's variance over the cells with `ddof=1`, as `fast_array_utils`'
    /// `mean_var(correction=1)`: `(sum_of_squares / n - mean^2) * (n / (n - 1))`, not
    /// scaled for one cell, NaN without cells.
    pub fn variances(&self) -> Vec<f64> {
        let n = self.n_cells as f64;
        self.sums
            .iter()
            .zip(&self.sums_of_squares)
            .map(|(sum, squares)| {
                let mean = sum / n;
                let variance = squares / n - mean * mean;
                if self.n_cells == 1 {
                    variance
                } else {
                    variance * (n / (n - 1.0))
                }
            })
            .collect()
    }
}

/// What `highly_variable_genes`' statistics passes computed, and the feature columns
/// computed from them.
#[derive(Debug, Clone, PartialEq)]
pub struct HighlyVariableGeneStatistics {
    pub(crate) flavor: HvgFlavor,
    pub(crate) moments: FeatureMoments,
    pub(crate) clipped: Option<ClippedMoments>,
    pub(crate) residuals: Option<FeatureMoments>,
    pub(crate) batches: Vec<BatchStatistics>,
    pub(crate) columns: Vec<(String, HvgValues)>,
}

/// One batch's statistics (`batch_key` given).
#[derive(Debug, Clone, PartialEq)]
pub struct BatchStatistics {
    pub(crate) label: String,
    pub(crate) moments: FeatureMoments,
    pub(crate) clipped: Option<ClippedMoments>,
    pub(crate) residuals: Option<FeatureMoments>,
}

impl BatchStatistics {
    /// The batch: the `batch_key` column's value as text.
    pub fn label(&self) -> &str {
        &self.label
    }

    /// The first pass's moments over the batch's cells.
    pub fn moments(&self) -> &FeatureMoments {
        &self.moments
    }

    /// The moments of the batch's clipped Pearson residuals (`pearson_residuals`' second
    /// pass); `None` for other flavours.
    pub fn residuals(&self) -> Option<&FeatureMoments> {
        self.residuals.as_ref()
    }

    /// `seurat_v3`'s second pass over the batch's cells; `None` for other flavours.
    pub fn clipped(&self) -> Option<&ClippedMoments> {
        self.clipped.as_ref()
    }
}

/// `seurat_v3`'s second pass: each feature's moments of `min(value, clip)`.
#[derive(Debug, Clone, PartialEq)]
pub struct ClippedMoments {
    pub(crate) clip: Vec<f64>,
    pub(crate) regularized_std: Vec<f64>,
    /// The means the fit used (`mean_var`'s, or Welford's with batches).
    pub(crate) means: Vec<f64>,
    pub(crate) moments: FeatureMoments,
}

impl ClippedMoments {
    /// Each feature's clip value, from the first pass: `mean + sqrt(n) * reg_std`.
    pub fn clip(&self) -> &[f64] {
        &self.clip
    }

    /// Each feature's regularized standard deviation, `sqrt(10^loess(log10 mean))`
    /// (scanpy's `reg_std`; 1 for a feature of variance 0).
    pub fn regularized_std(&self) -> &[f64] {
        &self.regularized_std
    }

    /// The moments of the clipped values.
    pub fn moments(&self) -> &FeatureMoments {
        &self.moments
    }
}

/// The values of one feature column `highly_variable_genes` writes, one per feature.
#[derive(Debug, Clone, PartialEq)]
pub enum HvgValues {
    /// A `Boolean` column.
    Boolean(Vec<bool>),
    /// A `Float64` column.
    Float64(Vec<f64>),
    /// An `Int64` column.
    Int64(Vec<i64>),
}

impl HighlyVariableGeneStatistics {
    /// The flavour the statistics are for.
    pub fn flavor(&self) -> HvgFlavor {
        self.flavor
    }

    /// The first pass over every cell: moments of `expm1(value)` for `seurat` (scanpy
    /// undoes the log first), of the values as they are for `cell_ranger` and
    /// `seurat_v3`. With batches, the batches' moments added in label order.
    pub fn moments(&self) -> &FeatureMoments {
        &self.moments
    }

    /// `seurat_v3`'s second pass without batches; `None` for the other flavours and
    /// with batches (see [`HighlyVariableGeneStatistics::batches`]).
    pub fn clipped(&self) -> Option<&ClippedMoments> {
        self.clipped.as_ref()
    }

    /// The moments of the clipped Pearson residuals (`pearson_residuals`' second pass)
    /// without batches; `None` for the other flavours and with batches.
    pub fn residuals(&self) -> Option<&FeatureMoments> {
        self.residuals.as_ref()
    }

    /// Each batch's statistics, in label order; empty without `batch_key`.
    pub fn batches(&self) -> &[BatchStatistics] {
        &self.batches
    }

    /// The feature columns computed, in the order the plan's schema lists them
    /// (`cytoplex_plan::hvg_columns`), one value per feature present.
    pub fn columns(&self) -> &[(String, HvgValues)] {
        &self.columns
    }

    /// The feature column `name`, if computed.
    pub fn column(&self, name: &str) -> Option<&HvgValues> {
        self.columns
            .iter()
            .find(|(column, _)| column == name)
            .map(|(_, values)| values)
    }
}

/// What one cross-cell node's statistics passes computed.
#[derive(Debug, Clone, PartialEq)]
#[non_exhaustive]
pub enum NodeStatistics {
    /// A median `normalize_total`: the target every cell was scaled to.
    MedianTotal(f64),
    /// `highly_variable_genes`.
    HighlyVariableGenes(Box<HighlyVariableGeneStatistics>),
    /// `scale`: each feature's mean and standard deviation (task 6.4).
    Scale(Box<ScaleStatistics>),
    /// `normalize_pearson_residuals`: the features' totals and the clip (issue #40).
    PearsonResiduals(Box<PearsonStatistics>),
    /// `regress_out`: what the cell columns explain of each feature (issue #87).
    RegressOut(Box<RegressionStatistics>),
    /// `tfidf`: each feature's weight (issue #46).
    Tfidf(Box<TfidfStatistics>),
    /// `normalize_clr`: each feature's geometric mean (issue #60).
    Clr(Box<ClrStatistics>),
    /// `normalize_dsb`: the background of each cell and the features' slopes (issue #61).
    Dsb(Box<DsbStatistics>),
    /// `downsample_counts`: the counts of the matrix before it (issue #86).
    Downsample(Box<DownsampleStatistics>),
    /// `pca`: the embedding, loadings and variances (task 6.5); `lsi`'s too (issue #46).
    Pca(Box<PcaStatistics>),
    /// `neighbors`: the distance and connectivity graphs (tasks 6.6, 6.7; no statistics
    /// passes, it searches the embedding after the passes of the node that wrote it).
    Neighbors(Box<NeighborStatistics>),
    /// A `weighted_neighbors` node (issue #62): its graphs and the modalities' weights.
    WeightedNeighbors(Box<WeightedNeighborStatistics>),
    /// `leiden`/`louvain`: the clustering of the graph's cells (task 6.8; no
    /// statistics passes, it clusters the graph of the `neighbors` node below it).
    Cluster(Box<ClusterStatistics>),
    /// `umap`: the layout of a `neighbors` node's connectivities (task 6.9; no
    /// statistics passes, it runs after that node's search).
    Umap(Box<UmapStatistics>),
    /// `tsne`: the layout of a cell embedding (issue #43; no statistics passes).
    Tsne(Box<TsneStatistics>),
    /// `diffmap`: the diffusion map of a cell graph (issue #41; no statistics passes).
    Diffmap(Box<DiffmapStatistics>),
    /// `dpt`: each cell's diffusion pseudotime (issue #41; no statistics passes).
    Dpt(Box<DptStatistics>),
    /// `scrublet`: doublet scores and calls (task 6.12; one pass gathers its input).
    Scrublet(Box<ScrubletStatistics>),
    /// `score_genes`/`score_gene_sets`: the features scored over (issue #37).
    GeneScores(Box<GeneScoreStatistics>),
    /// `annotate_cell_types`: the features scored over and the clusters' votes (issue #38;
    /// no statistics pass without clusters).
    CellTypes(Box<CellTypeStatistics>),
    /// `velocity`: the features' rates and fits (issue #90).
    Velocity(Box<VelocityStatistics>),
    /// `remove_ambient`: the contamination (issue #39).
    Ambient(Box<AmbientStatistics>),
    /// `transfer_labels`: the projected cells and their labels (issue #88).
    TransferLabels(Box<TransferStatistics>),
    /// `with_embedding`: the given rows, keyed to the cells that reached the node
    /// (task 6.11; no statistics passes, one pass to find the cells after a cell filter).
    WithEmbedding(Box<GivenEmbedding>),
    /// `metacells`: the e-means grouping of the cells reaching it (task 6.16; no
    /// statistics passes, it groups the embedding once its producer ran).
    Metacells(Box<MetacellStatistics>),
    /// `harmony_integrate`: the corrected embedding of the cells reaching it (task
    /// 6.21; no statistics passes, it corrects the embedding once its producer ran).
    Harmony(Box<HarmonyStatistics>),
}

/// What a `with_embedding` node holds when the plan runs: its values, row `r` for the
/// cell at store position `cells()[r]`.
#[derive(Debug, Clone, PartialEq)]
pub struct GivenEmbedding {
    pub(crate) cells: Arc<Vec<u64>>,
    pub(crate) width: usize,
    pub(crate) values: Arc<GivenValues>,
}

impl GivenEmbedding {
    /// The store table position of each row.
    pub fn cells(&self) -> &[u64] {
        &self.cells
    }

    /// The values a row.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The values, row-major, as given (copied from nothing: shared with the plan).
    pub fn values(&self) -> &GivenValues {
        &self.values
    }
}

/// The statistics of every cross-cell node a run computed, by the node's index in the
/// optimized plan (`OptimizedPlan::nodes`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Statistics {
    pub(crate) nodes: BTreeMap<usize, NodeStatistics>,
}

impl Statistics {
    /// The statistics of optimized node `node`, if it ran statistics passes.
    pub fn get(&self, node: usize) -> Option<&NodeStatistics> {
        self.nodes.get(&node)
    }

    /// Every node's statistics, by node index.
    pub fn iter(&self) -> impl Iterator<Item = (usize, &NodeStatistics)> {
        self.nodes
            .iter()
            .map(|(node, statistics)| (*node, statistics))
    }
}
