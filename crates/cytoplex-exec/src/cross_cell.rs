//! Cross-cell nodes in the executor (task 5.4): statistics passes over the whole
//! input stream, then, for a node with an apply pass, a per-cell map with what they
//! found.
//!
//! Does: lower a median `normalize_total` (alone, or first in a fused pass) and
//! `highly_variable_genes` (with or without batches, task 6.3) to a [`CrossCellStage`]
//! that runs exactly the statistics passes the physical plan gives the node (task
//! 4.5); fold the blocks of a pass into leaves ([`Partial`], one per store cell block,
//! in cell order) that combine into the pass's result in a fixed tree in block order
//! (task 5.6, `reduction.rs`, R11), kept by an [`Accumulator`]; and turn the result
//! into [`NodeStatistics`] and, for `normalize_total`, the maps of its apply pass with
//! the median as their target. Median `normalize_total`: one pass of cell totals
//! (`f64`, [`Kernels::row_sums`], rounded to `f32` as scanpy keeps them, task 6.2),
//! target = median of the positive totals as `np.median(counts[counts > 0])` on
//! `float32` (NaN when there is none, as numpy). HVG: see `hvg_pass.rs` (what its
//! passes sum: `seurat` and `cell_ranger` one pass, `seurat_v3` and
//! `pearson_residuals` two) and `hvg.rs`
//! (the feature columns, computed by the pipeline once the passes ended).
//! `scale` (task 6.4): one pass of per-feature moments, then its apply pass (see
//! `scale.rs`).
//! `normalize_pearson_residuals` (issue #40): one pass of feature totals, then its apply
//! pass (see `pearson.rs`).
//! `pca` (task 6.5): a sketch pass, the Krylov product passes and a projection pass
//! (see `pca.rs`); a product pass after its basis stopped growing is skipped.
//! `tfidf` (issue #46): one pass of feature totals, then its apply pass (see `tfidf.rs`).
//! `normalize_clr` (issue #60): one pass of the features' log sums with a mean per feature,
//! none with one per cell, then its apply pass (see `clr.rs`).
//! `normalize_dsb` (issue #61): one pass of the cells' backgrounds and their products with
//! the features, none without `denoise`, then its apply pass (see `dsb.rs`).
//! `downsample_counts` (issue #86): one pass of cell totals with a target for the matrix,
//! none with one per cell, then its apply pass (see `downsample.rs`).
//! `lsi` (issue #46): `pca`'s passes without the centring.
//! `remove_ambient` (issue #39): the clusters' sums, the tests of its markers and the
//! passes that find the cells' shares, then its apply pass (see `ambient_rna.rs`).
//! `scrublet` (task 6.12): one pass gathering its input's rows, then Scrublet on them
//! (see `scrublet_pass.rs`; run by the pipeline, which holds the thread pool).
//! `score_genes` and `score_gene_sets` (issue #37): one pass of feature sums, then the
//! scores of each block's cells (see `gene_scores.rs`; the pipeline gives it the features).
//! `annotate_cell_types` (issue #38): with clusters, one pass of votes, then the labels of
//! each block's cells (see `annotate.rs`; the pipeline makes and finishes its accumulator).
//! `transfer_labels` (issue #88): one pass that projects the cells into a reference's PCA
//! (see `transfer_labels.rs`; the pipeline makes and finishes its accumulator).
//! `velocity_moments` (issue #90): one pass gathering the rows of its two layers, then the
//! means over each cell's neighbours (see `velocity_moments.rs`; the pipeline gives it the
//! graph).
//! `velocity` (issue #90): three passes that fit each feature's line, then its apply pass (see
//! `velocity.rs`; the pipeline adds the feature columns).
//! Does not: run passes (see `reduction.rs`).

use std::collections::BTreeSet;
use std::sync::Arc;

use cytoplex_core::FeatureExpr;
use cytoplex_error::CytoplexError;
use cytoplex_plan::{
    AMBIENT_PASSES, AmbientRna, AnnotateCellTypes, ClrPer, CountTarget, Dsb, ElementwiseOp,
    HvgFlavor, Lsi, MapElementwise, PearsonResiduals, Regressors, Scrublet, Tfidf, TransferLabels,
    VELOCITY_PASSES, Velocity, VelocityMoments,
};
use cytoplex_store::{CellBlock, CellValues};
use polars::prelude::DataFrame;

use crate::ambient_rna::{AmbientAccumulator, AmbientPartial};
use crate::annotate::{VoteTable, Votes, combine_votes};
use crate::clr::{ClrMap, LogSums};
use crate::downsample::{CellCounts, DownsampleMap};
use crate::dsb::{DsbAccumulator, DsbSums};
use crate::elementwise::{ElementwiseMaps, cell_totals};
use crate::finite::check_finite;
use crate::gene_scores::{FeatureSums, GeneScores};
use crate::hvg_pass::{BatchColumn, GroupPartial, HvgAccumulator};
use crate::kernels::Kernels;
use crate::operator::Operator;
use crate::pca::{Baseline, PCA_PASSES, PcaAccumulator, PcaPartial};
use crate::pearson::{CountTotals, PearsonMap, PearsonStatistics};
use crate::pipeline_block::PipelineBlock;
use crate::regress_out::{RegressionAccumulator, RegressionSums, RegressorColumns};
use crate::run_members::GraphSource;
use crate::scale::{ScaleMap, ScaleStatistics, fold_moments};
use crate::scrublet_pass::{GatheredRows, ScrubletAccumulator};
use crate::statistics::{FeatureMoments, NodeStatistics};
use crate::tfidf::{FeatureTotals, TfidfMap, TfidfStatistics};
use crate::transfer_labels::{ProjectedRows, TransferAccumulator};
use crate::velocity::{VelocityAccumulator, VelocityPartial};
use crate::velocity_moments::{MomentAccumulator, MomentRows};

/// A cross-cell node of the stream, with the statistics passes the physical plan
/// gives it.
#[derive(Debug, Clone)]
pub(crate) struct CrossCellStage {
    /// The node's index in the optimized plan.
    pub(crate) node: usize,
    /// The physical plan's statistics passes for the node.
    pub(crate) passes: u32,
    pub(crate) kind: CrossCellKind,
}

/// What a cross-cell node computes.
#[derive(Debug, Clone)]
pub(crate) enum CrossCellKind {
    /// A median `normalize_total`, then (fused) maps after it; `keep` as
    /// [`ElementwiseMaps::new`].
    MedianNormalize {
        maps: Vec<MapElementwise>,
        keep: Option<BTreeSet<String>>,
        /// The GPU its apply pass runs on (task 9.2), `None` for the CPU. The
        /// statistics pass's totals run on the CPU.
        gpu: Option<cytoplex_gpu::DeviceKernels>,
    },
    /// `highly_variable_genes` of `layer`, per batch of the cell column `batch_key`.
    HighlyVariableGenes {
        layer: String,
        flavor: HvgFlavor,
        n_top_genes: Option<u64>,
        batch_key: Option<String>,
        /// The null model of flavour `pearson_residuals`.
        residuals: Option<PearsonResiduals>,
    },
    /// `normalize_pearson_residuals` of `layer` into layer `into`.
    Pearson {
        layer: String,
        into: String,
        residuals: PearsonResiduals,
    },
    /// `scale` of `layer` into layer `into`.
    Scale {
        layer: String,
        into: String,
        zero_center: bool,
        max_value: Option<f64>,
    },
    /// `regress_out` of `layer` into layer `into`.
    RegressOut {
        layer: String,
        into: String,
        regressors: Regressors,
    },
    /// `tfidf` of `layer` into layer `into`.
    Tfidf {
        layer: String,
        into: String,
        weights: Tfidf,
    },
    /// `normalize_clr` of `layer` into layer `into`.
    Clr {
        layer: String,
        into: String,
        per: ClrPer,
    },
    /// `normalize_dsb` of `layer` into layer `into`.
    Dsb {
        layer: String,
        into: String,
        params: Dsb,
    },
    /// `downsample_counts` of `layer` into layer `into`.
    Downsample {
        layer: String,
        into: String,
        target: CountTarget,
        seed: u64,
    },
    /// `pca` of `layer`, or its `lsi`.
    Pca {
        layer: String,
        n_components: Option<u64>,
        seed: u64,
        /// The features the components are computed over (task 6.14), if not all.
        features: Option<FeatureExpr>,
        /// The GPU its products run on (task 9.8), `None` on the CPU.
        gpu: Option<cytoplex_gpu::DeviceKernels>,
        /// What an `lsi` writes, `None` for a `pca`.
        lsi: Option<Lsi>,
    },
    /// `scrublet` of `layer`.
    Scrublet { layer: String, params: Scrublet },
    /// `score_genes` or `score_gene_sets` of `layer`.
    GeneScores { layer: String, scores: GeneScores },
    /// `annotate_cell_types` of `layer`.
    CellTypes {
        layer: String,
        params: AnnotateCellTypes,
    },
    /// `transfer_labels` of `layer`.
    Transfer {
        layer: String,
        params: TransferLabels,
    },
    /// `remove_ambient` of `layer` into layer `into`.
    Ambient {
        layer: String,
        into: String,
        params: AmbientRna,
    },
    /// `velocity_moments` over the neighbours in the graph from `graph`.
    Moments {
        params: VelocityMoments,
        graph: GraphSource,
    },
    /// `velocity`.
    Velocity { params: Velocity },
}

impl CrossCellStage {
    /// A stage for optimized node `node` with the plan's `passes`.
    ///
    /// # Panics
    /// If `passes` is not the number the node's statistics need: the physical plan
    /// (cytoplex-plan) and the executor disagree, a cytoplex bug.
    pub(crate) fn new(node: usize, passes: u32, kind: CrossCellKind) -> Self {
        let needed = match &kind {
            CrossCellKind::MedianNormalize { .. }
            | CrossCellKind::Scale { .. }
            | CrossCellKind::Pearson { .. }
            | CrossCellKind::RegressOut { .. }
            | CrossCellKind::Tfidf { .. }
            | CrossCellKind::GeneScores { .. }
            | CrossCellKind::Transfer { .. }
            | CrossCellKind::Moments { .. }
            | CrossCellKind::Scrublet { .. } => 1,
            CrossCellKind::Velocity { .. } => VELOCITY_PASSES,
            CrossCellKind::CellTypes { params, .. } => u32::from(params.clusters.is_some()),
            CrossCellKind::HighlyVariableGenes { flavor, .. } => match flavor {
                HvgFlavor::Seurat | HvgFlavor::CellRanger => 1,
                HvgFlavor::SeuratV3 | HvgFlavor::PearsonResiduals => 2,
            },
            CrossCellKind::Clr { per, .. } => match per {
                ClrPer::Cell => 0,
                ClrPer::Feature => 1,
            },
            CrossCellKind::Dsb { params, .. } => u32::from(params.denoise),
            CrossCellKind::Downsample { target, .. } => match target {
                CountTarget::PerCell(_) => 0,
                CountTarget::Total(_) => 1,
            },
            CrossCellKind::Pca { .. } => PCA_PASSES,
            CrossCellKind::Ambient { .. } => AMBIENT_PASSES,
        };
        assert_eq!(
            passes, needed,
            "the physical plan gives node {node} {passes} statistics passes, its statistics need {needed}"
        );
        Self { node, passes, kind }
    }

    /// The layer each statistics pass reads from the stream.
    pub(crate) fn input_layer(&self) -> &str {
        match &self.kind {
            CrossCellKind::MedianNormalize { maps, .. } => {
                maps.first().map_or("", MapElementwise::layer)
            }
            CrossCellKind::HighlyVariableGenes { layer, .. }
            | CrossCellKind::Scale { layer, .. }
            | CrossCellKind::Pearson { layer, .. }
            | CrossCellKind::RegressOut { layer, .. }
            | CrossCellKind::Tfidf { layer, .. }
            | CrossCellKind::Clr { layer, .. }
            | CrossCellKind::Dsb { layer, .. }
            | CrossCellKind::Downsample { layer, .. }
            | CrossCellKind::Pca { layer, .. }
            | CrossCellKind::GeneScores { layer, .. }
            | CrossCellKind::CellTypes { layer, .. }
            | CrossCellKind::Transfer { layer, .. }
            | CrossCellKind::Ambient { layer, .. }
            | CrossCellKind::Scrublet { layer, .. } => layer,
            CrossCellKind::Moments { params, .. } => &params.spliced,
            CrossCellKind::Velocity { params } => &params.spliced,
        }
    }

    /// Every layer each statistics pass reads from the stream: [`Self::input_layer`], and
    /// the second of a step with two.
    pub(crate) fn input_layers(&self) -> BTreeSet<String> {
        let second = match &self.kind {
            CrossCellKind::Moments { params, .. } => Some(&params.unspliced),
            CrossCellKind::Velocity { params } => Some(&params.unspliced),
            _ => None,
        };
        (second.into_iter().cloned())
            .chain([self.input_layer().to_owned()])
            .collect()
    }

    /// The cell columns the passes read (`batch_key`, or `regress_out`'s keys).
    pub(crate) fn cell_columns(&self) -> Vec<&str> {
        match &self.kind {
            CrossCellKind::HighlyVariableGenes { batch_key, .. } => {
                batch_key.as_deref().into_iter().collect()
            }
            CrossCellKind::Scrublet { params, .. } => {
                params.batch_key.as_deref().into_iter().collect()
            }
            CrossCellKind::RegressOut { regressors, .. } => {
                regressors.keys.iter().map(String::as_str).collect()
            }
            CrossCellKind::Ambient { params, .. } => vec![params.clusters.as_str()],
            CrossCellKind::CellTypes { params, .. } => {
                params.clusters.as_deref().into_iter().collect()
            }
            CrossCellKind::MedianNormalize { .. }
            | CrossCellKind::Scale { .. }
            | CrossCellKind::Pearson { .. }
            | CrossCellKind::Tfidf { .. }
            | CrossCellKind::Clr { .. }
            | CrossCellKind::Dsb { .. }
            | CrossCellKind::GeneScores { .. }
            | CrossCellKind::Downsample { .. }
            | CrossCellKind::Transfer { .. }
            | CrossCellKind::Moments { .. }
            | CrossCellKind::Velocity { .. }
            | CrossCellKind::Pca { .. } => Vec::new(),
        }
    }

    /// The feature set of a `pca` or `velocity` over some of the features (task 6.14).
    pub(crate) fn feature_set(&self) -> Option<&FeatureExpr> {
        match &self.kind {
            CrossCellKind::Pca { features, .. } => features.as_ref(),
            CrossCellKind::Velocity { params } => params.features.as_ref(),
            _ => None,
        }
    }

    /// An empty accumulator for a stream of `n_features` features; `cells` is the store's
    /// cell table (`store` its path), which the cell columns are read from; `feature_set`
    /// flags the features of [`CrossCellStage::feature_set`] among the stream's.
    pub(crate) fn accumulator(
        &self,
        n_features: usize,
        cells: Option<Arc<DataFrame>>,
        store: &str,
        feature_set: Option<&[bool]>,
    ) -> Accumulator {
        match &self.kind {
            CrossCellKind::MedianNormalize { .. } => Accumulator::Totals(Vec::new()),
            CrossCellKind::Scale { .. } => {
                Accumulator::Moments(Box::new(FeatureMoments::new(n_features, false)))
            }
            CrossCellKind::Pearson { layer, .. } => {
                Accumulator::Counts(layer.clone(), Box::new(CountTotals::new(n_features)))
            }
            CrossCellKind::RegressOut { regressors, .. } => {
                let columns = RegressorColumns {
                    regressors: regressors.clone(),
                    table: cells.unwrap_or_default(),
                    store: store.to_owned(),
                };
                Accumulator::Regression(Box::new(RegressionAccumulator::new(columns, n_features)))
            }
            CrossCellKind::Tfidf { layer, .. } => {
                Accumulator::Tfidf(layer.clone(), Box::new(FeatureTotals::new(n_features)))
            }
            CrossCellKind::Clr { layer, .. } => {
                Accumulator::LogSums(layer.clone(), Box::new(LogSums::new(n_features)))
            }
            CrossCellKind::Dsb {
                layer,
                into,
                params,
            } => Accumulator::Dsb(Box::new(DsbAccumulator::new(
                layer, into, params, n_features,
            ))),
            CrossCellKind::CellTypes { .. } => {
                unreachable!("the pipeline makes the votes itself (Votes::new)")
            }
            CrossCellKind::Transfer { .. } => {
                unreachable!("the pipeline makes it itself (TransferAccumulator::new)")
            }
            CrossCellKind::GeneScores { .. } => {
                Accumulator::Sums(Box::new(FeatureSums::new(n_features)))
            }
            CrossCellKind::Downsample { layer, .. } => {
                Accumulator::CellCounts(layer.clone(), Box::default())
            }
            CrossCellKind::Pca {
                layer,
                n_components,
                seed,
                gpu,
                lsi,
                ..
            } => Accumulator::Pca(Box::new(PcaAccumulator::new(
                layer,
                *n_components,
                *seed,
                n_features,
                feature_set,
                gpu.clone(),
                *lsi,
            ))),
            CrossCellKind::HighlyVariableGenes {
                layer,
                flavor,
                batch_key,
                residuals,
                ..
            } => {
                let batch = batch_key
                    .as_ref()
                    .zip(cells)
                    .map(|(name, table)| BatchColumn {
                        name: name.clone(),
                        table,
                        store: store.to_owned(),
                    });
                Accumulator::Features(Box::new(HvgAccumulator::new(
                    layer, *flavor, *residuals, n_features, batch,
                )))
            }
            CrossCellKind::Ambient {
                layer,
                into,
                params,
            } => {
                let column = BatchColumn {
                    name: params.clusters.clone(),
                    table: cells.unwrap_or_default(),
                    store: store.to_owned(),
                };
                Accumulator::Ambient(Box::new(AmbientAccumulator::new(
                    layer, into, params, n_features, column,
                )))
            }
            CrossCellKind::Moments { params, .. } => {
                Accumulator::NeighborMoments(Box::new(MomentAccumulator::new(params, n_features)))
            }
            CrossCellKind::Velocity { params } => Accumulator::Velocity(Box::new(
                VelocityAccumulator::new(params, n_features, feature_set),
            )),
            CrossCellKind::Scrublet { params, .. } => {
                let batch = params
                    .batch_key
                    .as_ref()
                    .zip(cells)
                    .map(|(name, table)| BatchColumn {
                        name: name.clone(),
                        table,
                        store: store.to_owned(),
                    });
                Accumulator::Rows(Box::new(ScrubletAccumulator::new(
                    params, n_features, batch,
                )))
            }
        }
    }

    /// The node's statistics (for HVG without its feature columns, which need the feature
    /// table: see `hvg::columns`), and the operator of its apply pass if it has one.
    pub(crate) fn finish(&self, accumulator: Accumulator) -> (NodeStatistics, Option<Operator>) {
        match (accumulator, &self.kind) {
            (
                Accumulator::Totals(mut totals),
                CrossCellKind::MedianNormalize { maps, keep, gpu },
            ) => {
                let median = median(&mut totals);
                let apply = ElementwiseMaps::new(maps.clone(), keep.as_ref())
                    .with_median(median)
                    .on_gpu(gpu.clone());
                (
                    NodeStatistics::MedianTotal(median),
                    Some(Operator::Maps(apply)),
                )
            }
            (Accumulator::Features(features), _) => (
                NodeStatistics::HighlyVariableGenes(Box::new(features.finish())),
                None,
            ),
            (
                Accumulator::Moments(moments),
                CrossCellKind::Scale {
                    layer,
                    into,
                    zero_center,
                    max_value,
                },
            ) => {
                let statistics = ScaleStatistics::from_moments(&moments);
                let apply = ScaleMap::new(
                    layer.clone(),
                    into.clone(),
                    *zero_center,
                    *max_value,
                    statistics.clone(),
                );
                (
                    NodeStatistics::Scale(Box::new(statistics)),
                    Some(Operator::Scale(apply)),
                )
            }
            (
                Accumulator::Counts(_, totals),
                CrossCellKind::Pearson {
                    layer,
                    into,
                    residuals,
                },
            ) => {
                let model = totals.model(*residuals);
                let apply = PearsonMap::new(layer.clone(), into.clone(), model.clone());
                (
                    NodeStatistics::PearsonResiduals(Box::new(PearsonStatistics { model })),
                    Some(Operator::Pearson(apply)),
                )
            }
            (
                Accumulator::Tfidf(_, totals),
                CrossCellKind::Tfidf {
                    layer,
                    into,
                    weights,
                },
            ) => {
                let idf = Arc::new(totals.idf(weights.log_idf));
                let apply = TfidfMap::new(layer.clone(), into.clone(), *weights, Arc::clone(&idf));
                (
                    NodeStatistics::Tfidf(Box::new(TfidfStatistics { idf })),
                    Some(Operator::Tfidf(apply)),
                )
            }
            (Accumulator::LogSums(_, sums), CrossCellKind::Clr { layer, into, per }) => {
                let sums = match per {
                    ClrPer::Cell => None,
                    ClrPer::Feature => Some(&*sums),
                };
                let (apply, statistics) = ClrMap::new(layer.clone(), into.clone(), sums);
                (
                    NodeStatistics::Clr(Box::new(statistics)),
                    Some(Operator::Clr(apply)),
                )
            }
            (
                Accumulator::CellCounts(_, totals),
                CrossCellKind::Downsample {
                    layer,
                    into,
                    target,
                    seed,
                },
            ) => {
                let (apply, statistics) =
                    DownsampleMap::new(layer.clone(), into.clone(), *target, *seed, *totals);
                (
                    NodeStatistics::Downsample(Box::new(statistics)),
                    Some(Operator::Downsample(apply)),
                )
            }
            (
                Accumulator::Regression(regression),
                CrossCellKind::RegressOut { layer, into, .. },
            ) => {
                let (statistics, apply) = regression.finish(layer, into);
                (
                    NodeStatistics::RegressOut(Box::new(statistics)),
                    Some(Operator::RegressOut(apply)),
                )
            }
            (Accumulator::Pca(pca), _) => (NodeStatistics::Pca(Box::new(pca.finish())), None),
            (
                Accumulator::Totals(_)
                | Accumulator::Moments(_)
                | Accumulator::Counts(..)
                | Accumulator::Regression(_)
                | Accumulator::Tfidf(..)
                | Accumulator::LogSums(..)
                | Accumulator::CellCounts(..),
                _,
            ) => {
                unreachable!("a stage's accumulator comes from CrossCellStage::accumulator")
            }
            (Accumulator::Sums(_), _) => {
                unreachable!("the pipeline finishes gene scores itself (FeatureSums::finish)")
            }
            (Accumulator::Votes(_), _) => {
                unreachable!("the pipeline finishes the votes itself (Votes::finish)")
            }
            (Accumulator::Transfer(_), _) => {
                unreachable!("the pipeline finishes it itself (TransferAccumulator::finish)")
            }
            (Accumulator::Ambient(_), _) => {
                unreachable!("the pipeline finishes it itself (AmbientAccumulator::finish)")
            }
            (Accumulator::Dsb(_), _) => {
                unreachable!("the pipeline finishes it itself (DsbAccumulator::finish)")
            }
            (Accumulator::NeighborMoments(_), _) => {
                unreachable!("the pipeline finishes it itself (MomentAccumulator::finish)")
            }
            (Accumulator::Velocity(_), _) => {
                unreachable!("the pipeline finishes it itself (VelocityAccumulator::finish)")
            }
            (Accumulator::Rows(_), _) => {
                unreachable!("the pipeline runs scrublet itself (ScrubletAccumulator::finish)")
            }
        }
    }
}

/// What a stage's passes have summed so far: the result of every pass that ended.
#[derive(Debug, Clone)]
pub(crate) enum Accumulator {
    /// The positive cell totals, in cell order.
    Totals(Vec<f64>),
    /// `highly_variable_genes`' moments and fits.
    Features(Box<HvgAccumulator>),
    /// `scale`'s per-feature moments.
    Moments(Box<FeatureMoments>),
    /// The layer `normalize_pearson_residuals` reads and its features' totals.
    Counts(String, Box<CountTotals>),
    /// `regress_out`'s sums.
    Regression(Box<RegressionAccumulator>),
    /// The layer `tfidf` reads and its features' totals.
    Tfidf(String, Box<FeatureTotals>),
    /// The layer `normalize_clr` reads and its features' log sums.
    LogSums(String, Box<LogSums>),
    /// The layer `downsample_counts` reads and its cells' totals.
    CellCounts(String, Box<CellCounts>),
    /// `pca`'s sketch, basis and rows.
    Pca(Box<PcaAccumulator>),
    /// The feature sums of `score_genes` and `score_gene_sets`.
    Sums(Box<FeatureSums>),
    /// The model of `annotate_cell_types` and its clusters' votes.
    Votes(Box<Votes>),
    /// `transfer_labels`' reference and projected rows.
    Transfer(Box<TransferAccumulator>),
    /// `scrublet`'s gathered rows.
    Rows(Box<ScrubletAccumulator>),
    /// `normalize_dsb`'s background and sums.
    Dsb(Box<DsbAccumulator>),
    /// `remove_ambient`'s sums, estimate and shares.
    Ambient(Box<AmbientAccumulator>),
    /// `velocity_moments`' gathered rows.
    NeighborMoments(Box<MomentAccumulator>),
    /// `velocity`'s sums, percentiles and rates.
    Velocity(Box<VelocityAccumulator>),
}

/// What one leaf of a pass's reduction holds (task 5.6): the sums over one store cell
/// block, in cell order, or two leaves' sums combined (`reduction.rs`).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Partial {
    /// The positive cell totals, in cell order.
    Totals(Vec<f64>),
    /// Per-feature moments per group of cells.
    Groups(GroupPartial),
    /// Per-feature moments of every cell (`scale`).
    Moments(Box<FeatureMoments>),
    /// Each feature's total count (`normalize_pearson_residuals`).
    Counts(Box<CountTotals>),
    /// The columns' and features' products (`regress_out`).
    Regression(Box<RegressionSums>),
    /// Each feature's total (`tfidf`).
    Tfidf(Box<FeatureTotals>),
    /// Each feature's log sum (`normalize_clr`).
    LogSums(Box<LogSums>),
    /// Each cell's total count (`downsample_counts`).
    CellCounts(Box<CellCounts>),
    /// A leaf of a `pca` pass.
    Pca(Box<PcaPartial>),
    /// Feature sums (`score_genes`, `score_gene_sets`).
    Sums(Box<FeatureSums>),
    /// Votes (`annotate_cell_types`).
    Votes(VoteTable),
    /// Projected rows (`transfer_labels`).
    Transfer(Box<ProjectedRows>),
    /// Gathered rows (`scrublet`).
    Rows(Box<GatheredRows>),
    /// The sums of `normalize_dsb`.
    Dsb(Box<DsbSums>),
    /// A leaf of a `remove_ambient` pass.
    Ambient(Box<AmbientPartial>),
    /// Gathered rows (`velocity_moments`).
    NeighborMoments(Box<MomentRows>),
    /// A leaf of a `velocity` pass.
    Velocity(Box<VelocityPartial>),
}

impl Partial {
    /// `self` (the cells before) and `right` (the cells after) as one partial: totals
    /// one after the other, moments added feature by feature.
    pub(crate) fn combine(self, right: Self) -> Self {
        match (self, right) {
            (Self::Totals(mut left), Self::Totals(right)) => {
                left.extend(right);
                Self::Totals(left)
            }
            (Self::Groups(left), Self::Groups(right)) => Self::Groups(left.combine(right)),
            (Self::Moments(mut left), Self::Moments(right)) => {
                left.combine(&right);
                Self::Moments(left)
            }
            (Self::Counts(mut left), Self::Counts(right)) => {
                left.combine(&right);
                Self::Counts(left)
            }
            (Self::Regression(mut left), Self::Regression(right)) => {
                left.combine(*right);
                Self::Regression(left)
            }
            (Self::Tfidf(mut left), Self::Tfidf(right)) => {
                left.combine(&right);
                Self::Tfidf(left)
            }
            (Self::LogSums(mut left), Self::LogSums(right)) => {
                left.combine(&right);
                Self::LogSums(left)
            }
            (Self::Sums(mut left), Self::Sums(right)) => {
                left.combine(&right);
                Self::Sums(left)
            }
            (Self::CellCounts(mut left), Self::CellCounts(right)) => {
                left.combine(*right);
                Self::CellCounts(left)
            }
            (Self::Votes(mut left), Self::Votes(right)) => {
                combine_votes(&mut left, right);
                Self::Votes(left)
            }
            (Self::Dsb(mut left), Self::Dsb(right)) => {
                left.combine(*right);
                Self::Dsb(left)
            }
            (Self::Ambient(mut left), Self::Ambient(right)) => {
                left.combine(*right);
                Self::Ambient(left)
            }
            (Self::NeighborMoments(mut left), Self::NeighborMoments(right)) => {
                left.combine(*right);
                Self::NeighborMoments(left)
            }
            (Self::Velocity(mut left), Self::Velocity(right)) => {
                left.combine(*right);
                Self::Velocity(left)
            }
            (Self::Pca(left), Self::Pca(right)) => Self::Pca(Box::new(left.combine(*right))),
            (Self::Transfer(left), Self::Transfer(right)) => {
                Self::Transfer(Box::new(left.combine(*right)))
            }
            (Self::Rows(left), Self::Rows(right)) => Self::Rows(Box::new(left.combine(*right))),
            _ => unreachable!("one pass's partials come from Accumulator::leaf"),
        }
    }
}

impl Accumulator {
    /// An empty leaf of pass `pass`'s reduction.
    pub(crate) fn leaf(&self, pass: u32) -> Partial {
        match self {
            Self::Totals(_) => Partial::Totals(Vec::new()),
            Self::Features(features) => Partial::Groups(features.leaf()),
            Self::Moments(moments) => {
                Partial::Moments(Box::new(FeatureMoments::new(moments.sums.len(), false)))
            }
            Self::Counts(_, totals) => {
                Partial::Counts(Box::new(CountTotals::new(totals.n_features())))
            }
            Self::Tfidf(_, totals) => {
                Partial::Tfidf(Box::new(FeatureTotals::new(totals.n_features())))
            }
            Self::LogSums(_, sums) => Partial::LogSums(Box::new(LogSums::new(sums.n_features()))),
            Self::Regression(regression) => Partial::Regression(Box::new(regression.leaf())),
            Self::Sums(sums) => Partial::Sums(Box::new(FeatureSums::new(sums.n_features()))),
            Self::CellCounts(..) => Partial::CellCounts(Box::default()),
            Self::Votes(_) => Partial::Votes(VoteTable::new()),
            Self::Pca(pca) => Partial::Pca(Box::new(pca.leaf(pass))),
            Self::Transfer(_) => Partial::Transfer(Box::default()),
            Self::Rows(rows) => Partial::Rows(Box::new(rows.leaf())),
            Self::Dsb(dsb) => Partial::Dsb(Box::new(dsb.leaf())),
            Self::Ambient(ambient) => Partial::Ambient(Box::new(ambient.leaf(pass))),
            Self::NeighborMoments(_) => Partial::NeighborMoments(Box::default()),
            Self::Velocity(velocity) => Partial::Velocity(Box::new(velocity.leaf(pass))),
        }
    }

    /// Whether pass `pass` must fold every block into one leaf, in cell order (its sums
    /// depend on the order of the cells: `seurat_v3`'s Welford moments with batches).
    pub(crate) fn sequential(&self, pass: u32) -> bool {
        match self {
            Self::Totals(_)
            | Self::Moments(_)
            | Self::Counts(..)
            | Self::Regression(_)
            | Self::Tfidf(..)
            | Self::LogSums(..)
            | Self::Dsb(_)
            | Self::Sums(_)
            | Self::CellCounts(..)
            | Self::Votes(_)
            | Self::Transfer(_)
            | Self::Pca(_)
            | Self::Ambient(_)
            | Self::NeighborMoments(_)
            | Self::Velocity(_)
            | Self::Rows(_) => false,
            Self::Features(features) => features.sequential(pass),
        }
    }

    /// Whether pass `pass` has nothing to do and is not run (`pca`'s product passes
    /// after its basis stopped growing).
    pub(crate) fn skips(&self, pass: u32) -> bool {
        match self {
            Self::Pca(pca) => pca.skips(pass),
            Self::Ambient(ambient) => ambient.skips(pass),
            Self::Totals(_)
            | Self::Moments(_)
            | Self::Counts(..)
            | Self::Regression(_)
            | Self::Tfidf(..)
            | Self::LogSums(..)
            | Self::Dsb(_)
            | Self::Sums(_)
            | Self::CellCounts(..)
            | Self::Votes(_)
            | Self::Transfer(_)
            | Self::Features(_)
            | Self::NeighborMoments(_)
            | Self::Velocity(_)
            | Self::Rows(_) => false,
        }
    }

    /// Check, in the first pass, that `block` of the input layer `layer` holds finite values,
    /// for the steps that have no rule of their own for what they read.
    ///
    /// # Errors
    /// `CP-E215` for a value that is `NaN` or infinite.
    pub(crate) fn check_finite(
        &self,
        pass: u32,
        layer: &str,
        block: &CellBlock,
    ) -> Result<(), CytoplexError> {
        let function = match self {
            _ if pass > 0 => return Ok(()),
            Self::Moments(_) => "scale",
            Self::Features(features) if !features.reads_counts() => "highly_variable_genes",
            Self::Regression(_) => "regress_out",
            Self::Rows(_) => "scrublet",
            Self::Ambient(_) => "remove_ambient",
            // The map that follows refuses the value (`elementwise.rs`).
            Self::Totals(_)
            // Checked where they are read.
            | Self::Features(_)
            | Self::Counts(..)
            | Self::Tfidf(..)
            | Self::LogSums(..)
            | Self::CellCounts(..)
            | Self::Pca(_)
            | Self::Sums(_)
            | Self::Votes(_)
            | Self::Transfer(_)
            | Self::NeighborMoments(_)
            | Self::Velocity(_)
            | Self::Dsb(_) => return Ok(()),
        };
        check_finite(function, layer, block)
    }

    /// Add `layer` (the stream's input layer of `block`, rows of one cell block) to
    /// `leaf`, a leaf of pass `pass` (0-based); a leaf's blocks come in cell order.
    ///
    /// # Errors
    /// `CP-E117` if the block's features are not the accumulator's (a stream that
    /// changed shape: a cytoplex bug, reported, never a panic); HVG's batch errors.
    pub(crate) fn fold(
        &self,
        pass: u32,
        leaf: &mut Partial,
        layer: &CellBlock,
        block: &PipelineBlock,
    ) -> Result<(), CytoplexError> {
        match (self, leaf) {
            (Self::Totals(_), Partial::Totals(totals)) => {
                let mut row_totals = Vec::new();
                let kernels = Kernels::detected();
                match layer.data() {
                    CellValues::F32(values) => {
                        cell_totals(kernels, layer.indptr(), values, &mut row_totals);
                    }
                    CellValues::U32(values) => {
                        cell_totals(kernels, layer.indptr(), values, &mut row_totals);
                    }
                }
                // scanpy keeps the totals in the data's float32 (task 6.2); NaN is not
                // positive, as numpy's `counts > 0`.
                totals.extend(
                    row_totals
                        .into_iter()
                        .map(|total| f64::from(total as f32))
                        .filter(|total| *total > 0.0),
                );
                Ok(())
            }
            (Self::Features(features), Partial::Groups(groups)) => {
                features.fold(pass, groups, layer, block)
            }
            (Self::Moments(_), Partial::Moments(moments)) => fold_moments(moments, layer),
            (Self::Counts(..), Partial::Counts(totals)) => totals.fold(layer),
            (Self::Regression(regression), Partial::Regression(sums)) => {
                regression.fold(sums, layer, block)
            }
            (Self::Tfidf(..), Partial::Tfidf(totals)) => totals.fold(layer),
            (Self::LogSums(..), Partial::LogSums(sums)) => sums.fold(layer),
            (Self::Sums(_), Partial::Sums(sums)) => sums.fold(layer),
            (Self::CellCounts(..), Partial::CellCounts(totals)) => {
                totals.fold(layer, block);
                Ok(())
            }
            (Self::Votes(votes), Partial::Votes(partial)) => votes.fold(partial, layer, block),
            (Self::Pca(pca), Partial::Pca(partial)) => pca.fold(partial, &[(layer, block)]),
            (Self::Transfer(transfer), Partial::Transfer(partial)) => {
                transfer.fold(partial, layer, block)
            }
            (Self::Rows(rows), Partial::Rows(partial)) => rows.fold(partial, layer, block),
            (Self::Dsb(dsb), Partial::Dsb(sums)) => dsb.fold(sums, layer, block),
            (Self::Ambient(ambient), Partial::Ambient(partial)) => {
                ambient.fold(pass, partial, layer, block)
            }
            (Self::NeighborMoments(moments), Partial::NeighborMoments(rows)) => {
                moments.fold(rows, block)
            }
            (Self::Velocity(velocity), Partial::Velocity(partial)) => velocity.fold(partial, block),
            _ => unreachable!("a pass's leaves come from Accumulator::leaf"),
        }
    }

    /// Whether the passes can read the input as differences from a baseline (issue #29).
    pub(crate) fn takes_baseline(&self) -> bool {
        matches!(self, Self::Pca(pca) if pca.takes_baseline())
    }

    /// The baseline of the input whose first blocks are `blocks`, if it has one.
    pub(crate) fn find_baseline<'a>(
        &self,
        blocks: impl IntoIterator<Item = &'a CellBlock>,
    ) -> Option<Baseline> {
        match self {
            Self::Pca(pca) => pca.find_baseline(blocks),
            _ => None,
        }
    }

    /// Read the input less `baseline` in every pass ([`Self::takes_baseline`]).
    pub(crate) fn set_baseline(&mut self, baseline: Baseline) {
        if let Self::Pca(pca) = self {
            pca.set_baseline(baseline);
        }
    }

    /// Add a run of held blocks to `leaf` (`group`: each block's input layer, the block
    /// and whether the layer holds only what differs from the baseline, in cell order), as folding them one by one with [`Self::fold`]; `pca` splits the
    /// whole run over the pool's threads (task 5.15).
    ///
    /// # Errors
    /// Those of [`Self::fold`].
    pub(crate) fn fold_group(
        &self,
        pass: u32,
        leaf: &mut Partial,
        group: &[(&CellBlock, &PipelineBlock, bool)],
    ) -> Result<(), CytoplexError> {
        match (self, leaf) {
            (Self::Pca(pca), Partial::Pca(partial)) => pca.fold_held(partial, group),
            (_, leaf) => {
                for &(layer, block, _) in group {
                    self.fold(pass, leaf, layer, block)?;
                }
                Ok(())
            }
        }
    }

    /// End pass `pass` with its reduction over every leaf (`None` for a stream without
    /// cells): keep it, and for `seurat_v3`'s first pass fit the second pass's clip.
    ///
    /// # Errors
    /// `CP-E215` if `seurat_v3` read a value that is not a count.
    pub(crate) fn end_pass(
        &mut self,
        pass: u32,
        reduced: Option<Partial>,
    ) -> Result<(), CytoplexError> {
        match (self, reduced) {
            (Self::Totals(totals), Some(Partial::Totals(reduced))) => *totals = reduced,
            (Self::Totals(totals), None) => totals.clear(),
            (Self::Features(features), Some(Partial::Groups(reduced))) => {
                features.end_pass(pass, Some(reduced))?;
            }
            (Self::Features(features), None) => features.end_pass(pass, None)?,
            (Self::Moments(moments), Some(Partial::Moments(reduced))) => *moments = reduced,
            (Self::Moments(moments), None) => {
                **moments = FeatureMoments::new(moments.sums.len(), false);
            }
            (Self::Counts(layer, totals), Some(Partial::Counts(reduced))) => {
                reduced.check_counts(layer)?;
                *totals = reduced;
            }
            (Self::Counts(_, totals), None) => **totals = CountTotals::new(totals.n_features()),
            (Self::Regression(regression), Some(Partial::Regression(reduced))) => {
                regression.end_pass(Some(*reduced));
            }
            (Self::Regression(regression), None) => regression.end_pass(None),
            (Self::Tfidf(layer, totals), Some(Partial::Tfidf(reduced))) => {
                reduced.check_values(layer)?;
                *totals = reduced;
            }
            (Self::Tfidf(_, totals), None) => **totals = FeatureTotals::new(totals.n_features()),
            (Self::LogSums(layer, sums), Some(Partial::LogSums(reduced))) => {
                reduced.check_values(layer)?;
                *sums = reduced;
            }
            (Self::LogSums(_, sums), None) => **sums = LogSums::new(sums.n_features()),
            (Self::Sums(sums), Some(Partial::Sums(reduced))) => *sums = reduced,
            (Self::Sums(sums), None) => **sums = FeatureSums::new(sums.n_features()),
            (Self::CellCounts(layer, totals), Some(Partial::CellCounts(reduced))) => {
                reduced.check_values(layer)?;
                *totals = reduced;
            }
            (Self::CellCounts(_, totals), None) => **totals = CellCounts::default(),
            (Self::Votes(votes), Some(Partial::Votes(reduced))) => votes.table = reduced,
            (Self::Votes(votes), None) => votes.table = VoteTable::new(),
            (Self::Pca(pca), Some(Partial::Pca(reduced))) => pca.end_pass(pass, Some(*reduced))?,
            (Self::Pca(pca), None) => pca.end_pass(pass, None)?,
            (Self::Transfer(transfer), Some(Partial::Transfer(reduced))) => {
                transfer.end_pass(Some(*reduced));
            }
            (Self::Transfer(transfer), None) => transfer.end_pass(None),
            (Self::Rows(rows), Some(Partial::Rows(reduced))) => rows.end_pass(Some(*reduced)),
            (Self::Rows(rows), None) => rows.end_pass(None),
            (Self::Dsb(dsb), Some(Partial::Dsb(reduced))) => dsb.end_pass(Some(*reduced))?,
            (Self::Dsb(dsb), None) => dsb.end_pass(None)?,
            (Self::Ambient(ambient), Some(Partial::Ambient(reduced))) => {
                ambient.end_pass(pass, Some(*reduced))?;
            }
            (Self::Ambient(ambient), None) => ambient.end_pass(pass, None)?,
            (Self::NeighborMoments(moments), Some(Partial::NeighborMoments(rows))) => {
                moments.end_pass(Some(*rows));
            }
            (Self::NeighborMoments(moments), None) => moments.end_pass(None),
            (Self::Velocity(velocity), Some(Partial::Velocity(reduced))) => {
                velocity.end_pass(Some(*reduced));
            }
            (Self::Velocity(velocity), None) => velocity.end_pass(None),
            _ => unreachable!("a pass's reduction comes from Accumulator::leaf"),
        }
        Ok(())
    }
}

/// `np.median` of `values` (`float32` values held as `f64`, sorted here): the middle
/// value, or the mean of the two middle values in `float32` as numpy's `float32` mean
/// (`f32(f32(a + b) / 2)`, task 6.2); NaN for none.
pub(crate) fn median(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let n = values.len();
    match n {
        0 => f64::NAN,
        _ if n % 2 == 1 => values[n / 2],
        _ => f64::from((values[n / 2 - 1] as f32 + values[n / 2] as f32) / 2.0),
    }
}

/// The maps of a fused pass or a single map, with whether the first one is a median
/// `normalize_total` (the node is then cross-cell).
pub(crate) fn starts_with_median(maps: &[MapElementwise]) -> bool {
    maps.first()
        .is_some_and(|map| matches!(map.op(), ElementwiseOp::NormalizeTotal { target_sum: None }))
}

#[cfg(test)]
mod tests {
    use polars::prelude::DataFrame;

    use super::*;

    /// A stream block holding `layer` alone, over cells `0..rows`.
    fn pipeline_block(layer: &CellBlock) -> PipelineBlock {
        let rows = layer.indptr().len() - 1;
        PipelineBlock {
            cell_block: 0,
            cells: (0..rows as u64).collect(),
            layers: std::collections::BTreeMap::new(),
            columns: DataFrame::empty_with_height(rows),
        }
    }

    /// Run every pass of `stage` over `block`, one leaf a pass.
    fn run_passes(stage: &CrossCellStage, n_features: usize, block: &CellBlock) -> Accumulator {
        let mut accumulator = stage.accumulator(n_features, None, "store", None);
        let rows = pipeline_block(block);
        for pass in 0..stage.passes {
            let mut leaf = accumulator.leaf(0);
            accumulator.fold(pass, &mut leaf, block, &rows).unwrap();
            accumulator.end_pass(pass, Some(leaf)).unwrap();
        }
        accumulator
    }

    fn hvg(flavor: HvgFlavor) -> CrossCellKind {
        CrossCellKind::HighlyVariableGenes {
            layer: "counts".to_owned(),
            flavor,
            n_top_genes: None,
            batch_key: None,
            residuals: None,
        }
    }

    #[test]
    fn median_is_numpys() {
        assert!(median(&mut []).is_nan());
        assert_eq!(median(&mut [3.0]), 3.0);
        assert_eq!(median(&mut [4.0, 1.0, 3.0]), 3.0);
        assert_eq!(median(&mut [4.0, 1.0, 3.0, 2.0]), 2.5);
        // float32 mean of the two middle values: 2^24 + 1 is not a float32.
        assert_eq!(
            median(&mut [16_777_216.0, 2.0, 1.0, 16_777_218.0]),
            8_388_609.0
        );
        assert_eq!(
            median(&mut [16_777_218.0, 16_777_216.0]),
            16_777_216.0,
            "(2^24 + 2^24 + 2) / 2 in float32"
        );
    }

    #[test]
    fn feature_moments_follow_mean_var() {
        // Cells: [1, 0] [3, 2]
        let block = CellBlock::from_u32(vec![0, 1, 3], vec![0, 0, 1], vec![1, 3, 2], 2).unwrap();
        let stage = CrossCellStage::new(0, 1, hvg(HvgFlavor::CellRanger));
        let accumulator = run_passes(&stage, 2, &block);
        let (NodeStatistics::HighlyVariableGenes(statistics), None) = stage.finish(accumulator)
        else {
            panic!("expected HVG statistics and no apply pass")
        };
        let moments = statistics.moments();
        assert_eq!(moments.n_cells(), 2);
        assert_eq!(moments.sums(), [4.0, 2.0]);
        assert_eq!(moments.sums_of_squares(), [10.0, 4.0]);
        assert_eq!(moments.positives(), [2, 1]);
        assert_eq!(moments.means(), [2.0, 1.0]);
        assert_eq!(moments.variances(), [2.0, 2.0]);
        assert!(statistics.clipped().is_none());
    }

    #[test]
    fn seurat_v3_clips_in_its_second_pass() {
        // 8 cells, 25 features: feature 0 is 1 in every cell (variance 0, so reg_std 1 and
        // clip 1 + sqrt(8)); features 1..25 vary, enough points for
        // the loess (skmisc refuses fewer).
        let (n_cells, n_features) = (8_u32, 25_u32);
        let (mut indptr, mut indices, mut values) = (vec![0], Vec::new(), Vec::new());
        for cell in 0..n_cells {
            for feature in 0..n_features {
                let value = if feature == 0 {
                    1
                } else {
                    (cell * feature + feature) % (feature + 3)
                };
                if value != 0 {
                    indices.push(feature);
                    values.push(value);
                }
            }
            indptr.push(indices.len() as u64);
        }
        let block = CellBlock::from_u32(indptr, indices, values, u64::from(n_features)).unwrap();
        let stage = CrossCellStage::new(0, 2, hvg(HvgFlavor::SeuratV3));
        let accumulator = run_passes(&stage, n_features as usize, &block);
        let (NodeStatistics::HighlyVariableGenes(statistics), None) = stage.finish(accumulator)
        else {
            panic!("expected HVG statistics")
        };
        let clipped = statistics.clipped().unwrap();
        assert_eq!(clipped.clip()[0], 1.0 + 8_f64.sqrt());
        assert_eq!(clipped.regularized_std()[0], 1.0);
        assert_eq!(clipped.moments().sums()[0], 8.0);
        assert_eq!(clipped.moments().n_cells(), 8);
        assert!(clipped.clip()[1..].iter().all(|clip| clip.is_finite()));
    }

    #[test]
    fn seurat_v3_refuses_values_that_are_not_counts() {
        let block = CellBlock::from_f32(vec![0, 1], vec![0], vec![1.5], 1).unwrap();
        let stage = CrossCellStage::new(0, 2, hvg(HvgFlavor::SeuratV3));
        let mut accumulator = stage.accumulator(1, None, "store", None);
        let mut leaf = accumulator.leaf(0);
        accumulator
            .fold(0, &mut leaf, &block, &pipeline_block(&block))
            .unwrap();
        let error = accumulator.end_pass(0, Some(leaf)).unwrap_err();
        assert_eq!(error.code(), "CP-E215");
        assert!(error.to_string().contains("1.5"), "{error}");
    }

    #[test]
    fn seurat_moments_are_of_expm1_in_float32() {
        let block = CellBlock::from_f32(vec![0, 1], vec![0], vec![1.0], 1).unwrap();
        let stage = CrossCellStage::new(0, 1, hvg(HvgFlavor::Seurat));
        let accumulator = run_passes(&stage, 1, &block);
        let (NodeStatistics::HighlyVariableGenes(statistics), _) = stage.finish(accumulator) else {
            panic!("expected HVG statistics")
        };
        let expm1 = 1.0_f64.exp_m1() as f32;
        assert_eq!(statistics.moments().sums(), [f64::from(expm1)]);
        assert_eq!(
            statistics.moments().sums_of_squares(),
            [f64::from(expm1 * expm1)]
        );
    }

    #[test]
    #[should_panic(expected = "statistics passes")]
    fn a_pass_count_the_statistics_do_not_need_is_a_bug() {
        let _ = CrossCellStage::new(3, 1, hvg(HvgFlavor::SeuratV3));
    }
}
