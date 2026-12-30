//! The plan JSON (task 4.3): a versioned text form of a plan, read back into an equal
//! plan.
//!
//! Does: write a plan as `{"format": "cytoplex-plan", "version": 2, "nodes": [...]}`, its
//! nodes from the scan up, each with its stable [`NodeId`] (`id`, the position from
//! the scan), the ID of its input (`input`, `null` for the scan) and its step: the plan
//! method that builds it (`method`) and that method's arguments as the plan stored them,
//! names resolved in full (R6). The scan carries the snapshot the plan was built on:
//! the store location, its `schema.json` and its feature IDs and symbols, so reading the
//! text back needs no store (and reads none). Expressions are [`ExprJson`] lists.
//! Read it back by replaying each step through its builder on the plan read so far:
//! every check of 4.2 runs again, so text that was edited into an invalid plan is
//! refused with the builder's own error, and a plan written by [`Plan::to_json`]
//! comes back equal, writing the same text again.
//! Does not: open or check the store (the executor does when the plan runs), or carry
//! state derived from the steps (output schemas, removed features: rebuilt by replay).
//!
//! A scan of an `.h5ad` file also has the key `h5ad`, how the file is read (task 2.10).
//! It is left out for a store, and a file's scan without it reads with the defaults. A
//! cytoplex older than the key refuses it as unknown (`CP-E217`); such a version could
//! not run the plan either, so the version did not change.
//!
//! A `collect` step (issue #26) is in the plan a sink records after `collect()`: the steps
//! before it, then the snapshot (schema, feature IDs and symbols) of the temporary store it
//! wrote, on which the steps after it were built. [`Plan::to_json`] of the collected atlas
//! itself still scans that store. A cytoplex older than the step refuses it as an unknown
//! method (`CP-E217`); the version did not change, since the other plans read there as before.
//!
//! Versions: [`PLAN_JSON_VERSION`] is the one version written and read. Version 1 called
//! the second axis `features` (issue #74). Another version is
//! `CP-E218`, checked first, as soon as the text parses as a JSON object. Any other
//! problem with the text is `CP-E217`, naming the line and column or the node.
//!
//! What is checked: every step, by its builder; a scan's or a collect's snapshot only as far as the
//! store reader checks a `schema.json` (no modalities, positive block sizes), plus
//! unique names and feature IDs matching the schema. The rest of the snapshot is trusted,
//! as a scan trusts the store it reads; the executor checks the store when it runs.
//!
//! `input` makes each node's edge explicit, so a plan with joins (none planned, 4.1
//! Open (9)) can be written in the same shape; this version accepts only chains:
//! node `i` has ID `i` and input `i - 1`.

use std::sync::Arc;

use cytoplex_core::{AtlasSchema, Axis, ExprJson, FeatureExpr, FeatureIds, FloatDtype, H5adScan};
use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::aggregate::AggregateHow;
use crate::ambient_rna::AmbientRna;
use crate::annotate::{AnnotateCellTypes, CellTypeModel, CellTypeScores};
use crate::clr::ClrPer;
use crate::cluster::{Cluster, ClusterMethod, RestrictTo};
use crate::cross_cell::{CrossCellOp, HvgFlavor};
use crate::device_placement::DeviceRequest;
use crate::diffmap::Diffmap;
use crate::downsample::CountTarget;
use crate::dpt::Dpt;
use crate::dsb::Dsb;
use crate::filter::Predicate;
use crate::gene_scores::{CellCycle, GeneSet, GeneSetMethod, ScoreGeneSets, ScoreGenes};
use crate::harmony::HarmonyIntegrate;
use crate::join_table::JoinTable;
use crate::join_table_json::{JoinedColumnJson, read_join};
use crate::lsi::Lsi;
use crate::map_elementwise::ElementwiseOp;
use crate::metacells::Metacells;
use crate::names::one_of;
use crate::neighbors::{Metric, NeighborSearch, Neighbors};
use crate::node::NodeId;
use crate::pearson::PearsonResiduals;
use crate::plan::Plan;
use crate::sample::SampleSize;
use crate::scrublet::Scrublet;
use crate::sink::Sink;
use crate::tfidf::Tfidf;
use crate::transfer_labels::{LabelReference, TransferLabels};
use crate::tsne::{Tsne, TsneInit};
use crate::umap::{Umap, UmapInit};
use crate::velocity::Velocity;
use crate::velocity_moments::VelocityMoments;
use crate::weighted_neighbors::{ModalityEmbedding, WeightedNeighbors};
use crate::with_columns::Columns;
use crate::with_embedding::{GivenValues, WithEmbedding};

/// The `format` value of every plan JSON.
pub const PLAN_JSON_FORMAT: &str = "cytoplex-plan";

/// The plan JSON version this cytoplex writes and reads.
pub const PLAN_JSON_VERSION: u64 = 2;

/// The whole text.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct PlanJson {
    format: String,
    version: u64,
    nodes: Vec<NodeJson>,
}

/// What is read first: the version and format, of any JSON type, whatever else the
/// text holds (so another version's shape cannot hide that it is another version).
#[derive(Deserialize)]
struct Header {
    version: Option<serde_json::Value>,
    format: Option<serde_json::Value>,
}

/// One node: its ID, its input's ID and its step.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct NodeJson {
    id: NodeId,
    input: Option<NodeId>,
    step: Step,
}

/// A step: the plan method that builds the node, and its arguments as stored.
#[derive(Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case", deny_unknown_fields)]
enum Step {
    Scan {
        source: String,
        schema: AtlasSchema,
        feature_ids: Vec<String>,
        /// One per feature (`null` for none), or `null` when the store has no symbols.
        symbols: Option<Vec<Option<String>>>,
        /// How an `.h5ad` source is read (task 2.10). Only written for one, so a
        /// store's plan reads in a cytoplex without the key.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        h5ad: Option<H5adScan>,
    },
    WithDefaultLayer {
        layer: String,
    },
    /// `on(device=...)`: the device's name, read back through
    /// [`DeviceRequest::parse`].
    On {
        device: String,
    },
    FilterCells {
        predicate: ExprJson,
    },
    FilterFeatures {
        predicate: ExprJson,
    },
    SelectFeatures {
        feature_ids: Vec<String>,
    },
    TakeCells {
        cell_ids: Vec<String>,
    },
    Sample {
        /// Cells drawn; `null` or absent with `fraction`.
        n: Option<u64>,
        /// The share of the cells drawn; `null` or absent with `n`.
        fraction: Option<f64>,
        /// The cell column of the groups; `null` or absent for all cells as one.
        by: Option<String>,
        seed: u64,
    },
    NormalizeTotal {
        layer: String,
        into: String,
        target_sum: Option<f64>,
    },
    Log1p {
        layer: String,
        into: String,
    },
    Scale {
        layer: String,
        into: String,
        zero_center: bool,
        max_value: Option<f64>,
    },
    HighlyVariableGenes {
        layer: String,
        flavor: HvgFlavor,
        n_top_genes: Option<u64>,
        batch_key: Option<String>,
        /// Only written for flavour `pearson_residuals`.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        residuals: Option<PearsonResiduals>,
    },
    NormalizePearsonResiduals {
        layer: String,
        into: String,
        theta: f64,
        /// `null` or absent for the square root of the number of cells.
        clip: Option<f64>,
    },
    RegressOut {
        layer: String,
        into: String,
        keys: Vec<String>,
    },
    Tfidf {
        layer: String,
        into: String,
        scale_factor: f64,
        log_tf: bool,
        log_idf: bool,
        log_tfidf: bool,
    },
    NormalizeClr {
        layer: String,
        into: String,
        per: ClrPer,
    },
    /// `normalize_dsb` (issue #61): the background by value, `means[i]` and `stds[i]` of
    /// `feature_ids[i]`.
    NormalizeDsb {
        layer: String,
        into: String,
        feature_ids: Vec<String>,
        means: Vec<f64>,
        stds: Vec<f64>,
        denoise: bool,
        isotype_controls: Vec<String>,
    },
    DownsampleCounts {
        layer: String,
        into: String,
        /// `null` or absent with `total_counts`.
        counts_per_cell: Option<u64>,
        /// `null` or absent with `counts_per_cell`.
        total_counts: Option<u64>,
        seed: u64,
    },
    Lsi {
        layer: String,
        into: String,
        /// `null` or absent for the default.
        n_components: Option<u64>,
        seed: u64,
        scale_embeddings: bool,
        drop_first: bool,
    },
    Pca {
        layer: String,
        into: String,
        /// `null` or absent for the default.
        n_components: Option<u64>,
        seed: u64,
        /// The feature set, a feature expression (`null` or absent for every feature).
        features: Option<ExprJson>,
    },
    Scrublet {
        layer: String,
        batch_key: Option<String>,
        sim_doublet_ratio: f64,
        expected_doublet_rate: f64,
        stdev_doublet_rate: f64,
        n_prin_comps: u64,
        n_neighbors: Option<u64>,
        threshold: Option<f64>,
        seed: u64,
        score_into: String,
        predicted_into: String,
    },
    /// `score_genes` (issue #37).
    ScoreGenes {
        layer: String,
        gene_list: Vec<String>,
        /// `null` or absent for every feature.
        gene_pool: Option<Vec<String>>,
        ctrl_as_ref: bool,
        ctrl_size: u64,
        n_bins: u64,
        seed: u64,
        into: String,
        /// Only for `score_genes_cell_cycle` (issue #83).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        cell_cycle: Option<CellCycle>,
    },
    /// `score_gene_sets` (issue #37): the sets by value, their targets as feature IDs.
    ScoreGeneSets {
        layer: String,
        sets: Vec<GeneSet>,
        scoring: GeneSetMethod,
        min_targets: u64,
        into: String,
    },
    /// `annotate_cell_types` (issue #38): the model by value, its features as IDs.
    AnnotateCellTypes {
        layer: String,
        model: CellTypeModel,
        clusters: Option<String>,
        min_proportion: f64,
        min_probability: Option<f64>,
        scores: Option<CellTypeScores>,
        prefix: String,
    },
    /// `transfer_labels` (issue #88): the reference by its path, with what the plan was
    /// built on.
    TransferLabels {
        layer: String,
        reference: LabelReference,
        n_neighbors: u64,
        /// `null` for all.
        n_components: Option<u64>,
        metric: Metric,
        min_overlap: f64,
        into: String,
        embedding_into: String,
    },
    /// `velocity_moments` (issue #90).
    VelocityMoments {
        spliced: String,
        unspliced: String,
        graph: String,
        spliced_into: String,
        unspliced_into: String,
    },
    /// `velocity` (issue #90).
    Velocity {
        spliced: String,
        unspliced: String,
        into: String,
        percentile: f64,
        min_r2: f64,
        min_ratio: f64,
        /// The feature set, a feature expression (`null` or absent for every feature).
        features: Option<ExprJson>,
    },
    /// `remove_ambient` (issue #39): the profile by value, `ambient_counts[i]` of
    /// `feature_ids[i]`.
    RemoveAmbient {
        layer: String,
        into: String,
        feature_ids: Vec<String>,
        ambient_counts: Vec<f64>,
        clusters: String,
        /// `null` to estimate it.
        contamination: Option<f64>,
        contamination_into: String,
    },
    WithCells {
        columns: Vec<ColumnJson>,
    },
    WithFeatures {
        columns: Vec<ColumnJson>,
    },
    /// `join_cells` (issue #21): the frame by value, `columns[k].values[i]` of the cell
    /// `ids[i]`.
    JoinCells {
        ids: Vec<String>,
        columns: Vec<JoinedColumnJson>,
    },
    JoinFeatures {
        ids: Vec<String>,
        columns: Vec<JoinedColumnJson>,
    },
    Neighbors {
        embedding: String,
        n_components: Option<u64>,
        n_neighbors: u64,
        metric: Metric,
        search: NeighborSearch,
        seed: u64,
        key: Option<String>,
    },
    /// `weighted_neighbors` (issue #62).
    WeightedNeighbors {
        modalities: Vec<ModalityEmbedding>,
        n_neighbors: u64,
        n_candidates: u64,
        key: Option<String>,
    },
    Leiden {
        graph: String,
        resolution: f64,
        /// Not written without a limit, so an older plan means what it meant.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        n_iterations: Option<u64>,
        seed: u64,
        into: String,
        /// Only written for a restricted clustering.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        restrict_to: Option<RestrictTo>,
    },
    Louvain {
        graph: String,
        resolution: f64,
        seed: u64,
        into: String,
        /// Only written for a restricted clustering.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        restrict_to: Option<RestrictTo>,
    },
    Umap {
        graph: String,
        n_components: u64,
        min_dist: f64,
        spread: f64,
        n_epochs: Option<u64>,
        alpha: f64,
        gamma: f64,
        negative_sample_rate: u64,
        init: UmapInit,
        seed: u64,
        into: String,
    },
    /// `diffmap` (issue #41).
    Diffmap {
        graph: String,
        n_components: u64,
        seed: u64,
        into: String,
    },
    /// `dpt` (issue #41).
    Dpt {
        root: String,
        graph: String,
        embedding: String,
        n_components: u64,
        into: String,
    },
    /// `tsne` (issue #43).
    Tsne {
        embedding: String,
        n_components: u64,
        perplexity: f64,
        metric: Metric,
        search: NeighborSearch,
        early_exaggeration: f64,
        learning_rate: Option<f64>,
        n_epochs: u64,
        init: TsneInit,
        seed: u64,
        into: String,
    },
    /// `with_embedding` (task 6.11): the values row-major, each written as the
    /// `float64` equal to it (a `float32` value exactly), read back in `dtype`.
    WithEmbedding {
        name: String,
        dtype: FloatDtype,
        width: u64,
        values: Vec<f64>,
    },
    /// `metacells` (task 6.16).
    Metacells {
        embedding: String,
        n_components: Option<u64>,
        n_metacells: u64,
        epochs: u64,
        seed: u64,
        into: String,
    },
    /// `harmony_integrate` (task 6.21).
    HarmonyIntegrate {
        key: String,
        embedding: String,
        n_clusters: Option<u64>,
        theta: f64,
        sigma: f64,
        alpha: f64,
        block_size: f64,
        max_iter_harmony: u64,
        max_iter_kmeans: u64,
        epsilon_cluster: f64,
        epsilon_harmony: f64,
        seed: u64,
        into: String,
    },
    /// `aggregate` (task 6.19): the root of the plan above it. `by` is one column's
    /// name, or a list of several (task 6.20).
    Aggregate {
        by: AggregateBy,
        layer: String,
        how: AggregateHow,
    },
    /// A `collect()` whose store a run writes again (issue #26): the root of the plan
    /// above it, with the snapshot of that store.
    Collect {
        schema: AtlasSchema,
        feature_ids: Vec<String>,
        /// As the scan's.
        symbols: Option<Vec<Option<String>>>,
    },
    SinkZarr {
        path: String,
    },
    SinkH5ad {
        path: String,
    },
}

/// A named column of `with_cells` / `with_features`.
/// `aggregate`'s `by` in the JSON: a name (one column, as task 6.19 wrote it) or a
/// list of names.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum AggregateBy {
    One(String),
    Several(Vec<String>),
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct ColumnJson {
    name: String,
    expr: ExprJson,
}

impl Step {
    /// The step of `node` (its parameters only).
    fn of(node: &Plan) -> Self {
        match node {
            Plan::Scan(scan) if let Some(origin) = scan.params().aggregated() => Self::Aggregate {
                by: match origin.by() {
                    [one] => AggregateBy::One(one.clone()),
                    several => AggregateBy::Several(several.to_vec()),
                },
                layer: origin.layer().to_owned(),
                how: origin.how(),
            },
            Plan::Scan(scan) => {
                let scan = scan.params();
                let schema = AtlasSchema::clone(scan.schema());
                let feature_ids = scan.feature_ids().ordered().to_vec();
                let symbols = scan.feature_ids().symbols().map(|symbols| {
                    symbols
                        .into_iter()
                        .map(|symbol| symbol.map(str::to_owned))
                        .collect()
                });
                if scan.collected().is_some() {
                    return Self::Collect {
                        schema,
                        feature_ids,
                        symbols,
                    };
                }
                Self::Scan {
                    source: scan.source().to_owned(),
                    schema,
                    feature_ids,
                    symbols,
                    h5ad: scan.h5ad().cloned(),
                }
            }
            Plan::WithDefaultLayer(node) => Self::WithDefaultLayer {
                layer: node.params().layer().to_owned(),
            },
            Plan::OnDevice(node) => Self::On {
                device: node.params().device().name().to_owned(),
            },
            Plan::Filter(node) => match node.params().predicate() {
                Predicate::Cells(predicate) => Self::FilterCells {
                    predicate: ExprJson::from_expr(predicate),
                },
                Predicate::Features(predicate) => Self::FilterFeatures {
                    predicate: ExprJson::from_expr(predicate),
                },
            },
            Plan::SelectFeatures(node) => Self::SelectFeatures {
                feature_ids: node.params().feature_ids().to_vec(),
            },
            Plan::SampleCells(node) => {
                let (n, fraction) = match node.params().size() {
                    SampleSize::Count(n) => (Some(n), None),
                    SampleSize::Fraction(fraction) => (None, Some(fraction)),
                };
                Self::Sample {
                    n,
                    fraction,
                    by: node.params().by().map(str::to_owned),
                    seed: node.params().seed(),
                }
            }
            Plan::TakeCells(node) => Self::TakeCells {
                cell_ids: node.params().cell_ids().to_vec(),
            },
            Plan::MapElementwise(node) => {
                let params = node.params();
                let layer = params.layer().to_owned();
                let into = params.output_layer().to_owned();
                match params.op() {
                    ElementwiseOp::NormalizeTotal { target_sum } => Self::NormalizeTotal {
                        layer,
                        into,
                        target_sum,
                    },
                    ElementwiseOp::Log1p => Self::Log1p { layer, into },
                }
            }
            Plan::CrossCell(node) => match node.params().op().clone() {
                CrossCellOp::Scale {
                    layer,
                    into,
                    zero_center,
                    max_value,
                } => Self::Scale {
                    layer,
                    into,
                    zero_center,
                    max_value,
                },
                CrossCellOp::HighlyVariableGenes {
                    layer,
                    flavor,
                    n_top_genes,
                    batch_key,
                    residuals,
                } => Self::HighlyVariableGenes {
                    layer,
                    flavor,
                    n_top_genes,
                    batch_key,
                    residuals,
                },
                CrossCellOp::NormalizePearsonResiduals {
                    layer,
                    into,
                    residuals,
                } => Self::NormalizePearsonResiduals {
                    layer,
                    into,
                    theta: residuals.theta,
                    clip: residuals.clip,
                },
                CrossCellOp::RegressOut {
                    layer,
                    into,
                    regressors,
                } => Self::RegressOut {
                    layer,
                    into,
                    keys: regressors.keys,
                },
                CrossCellOp::Tfidf {
                    layer,
                    into,
                    weights,
                } => Self::Tfidf {
                    layer,
                    into,
                    scale_factor: weights.scale_factor,
                    log_tf: weights.log_tf,
                    log_idf: weights.log_idf,
                    log_tfidf: weights.log_tfidf,
                },
                CrossCellOp::NormalizeClr { layer, into, per } => {
                    Self::NormalizeClr { layer, into, per }
                }
                CrossCellOp::NormalizeDsb {
                    layer,
                    into,
                    params,
                } => Self::NormalizeDsb {
                    layer,
                    into,
                    feature_ids: params.feature_ids.to_vec(),
                    means: params.means.to_vec(),
                    stds: params.stds.to_vec(),
                    denoise: params.denoise,
                    isotype_controls: params.isotype_controls.to_vec(),
                },
                CrossCellOp::DownsampleCounts {
                    layer,
                    into,
                    target,
                    seed,
                } => {
                    let (counts_per_cell, total_counts) = match target {
                        CountTarget::PerCell(counts) => (Some(counts), None),
                        CountTarget::Total(counts) => (None, Some(counts)),
                    };
                    Self::DownsampleCounts {
                        layer,
                        into,
                        counts_per_cell,
                        total_counts,
                        seed,
                    }
                }
                CrossCellOp::Lsi {
                    layer,
                    into,
                    n_components,
                    seed,
                    output,
                } => Self::Lsi {
                    layer,
                    into,
                    n_components,
                    seed,
                    scale_embeddings: output.scale_embeddings,
                    drop_first: output.drop_first,
                },
                CrossCellOp::Pca {
                    layer,
                    into,
                    n_components,
                    seed,
                    features,
                } => Self::Pca {
                    layer,
                    into,
                    n_components,
                    seed,
                    features: features.as_ref().map(ExprJson::from_expr),
                },
                CrossCellOp::Scrublet { layer, params } => {
                    let Scrublet {
                        batch_key,
                        sim_doublet_ratio,
                        expected_doublet_rate,
                        stdev_doublet_rate,
                        n_prin_comps,
                        n_neighbors,
                        threshold,
                        seed,
                        score_into,
                        predicted_into,
                    } = params;
                    Self::Scrublet {
                        layer,
                        batch_key,
                        sim_doublet_ratio,
                        expected_doublet_rate,
                        stdev_doublet_rate,
                        n_prin_comps,
                        n_neighbors,
                        threshold,
                        seed,
                        score_into,
                        predicted_into,
                    }
                }
                CrossCellOp::ScoreGenes { layer, params } => Self::ScoreGenes {
                    layer,
                    gene_list: params.gene_list.to_vec(),
                    gene_pool: params.gene_pool.as_deref().map(<[String]>::to_vec),
                    ctrl_as_ref: params.ctrl_as_ref,
                    ctrl_size: params.ctrl_size,
                    n_bins: params.n_bins,
                    seed: params.seed,
                    into: params.into,
                    cell_cycle: params.cell_cycle,
                },
                CrossCellOp::VelocityMoments { params } => Self::VelocityMoments {
                    spliced: params.spliced,
                    unspliced: params.unspliced,
                    graph: params.graph,
                    spliced_into: params.spliced_into,
                    unspliced_into: params.unspliced_into,
                },
                CrossCellOp::Velocity { params } => Self::Velocity {
                    spliced: params.spliced,
                    unspliced: params.unspliced,
                    into: params.into,
                    percentile: params.percentile,
                    min_r2: params.min_r2,
                    min_ratio: params.min_ratio,
                    features: params.features.as_ref().map(ExprJson::from_expr),
                },
                CrossCellOp::RemoveAmbient {
                    layer,
                    into,
                    params,
                } => Self::RemoveAmbient {
                    layer,
                    into,
                    feature_ids: params.feature_ids.to_vec(),
                    ambient_counts: params.ambient_counts.to_vec(),
                    clusters: params.clusters,
                    contamination: params.contamination,
                    contamination_into: params.contamination_into,
                },
                CrossCellOp::ScoreGeneSets { layer, params } => Self::ScoreGeneSets {
                    layer,
                    sets: params.sets.to_vec(),
                    scoring: params.method,
                    min_targets: params.min_targets,
                    into: params.into,
                },
                CrossCellOp::AnnotateCellTypes { layer, params } => Self::AnnotateCellTypes {
                    layer,
                    model: params.model.as_ref().clone(),
                    clusters: params.clusters,
                    min_proportion: params.min_proportion,
                    min_probability: params.min_probability,
                    scores: params.scores,
                    prefix: params.prefix,
                },
                CrossCellOp::TransferLabels { layer, params } => Self::TransferLabels {
                    layer,
                    reference: params.reference.as_ref().clone(),
                    n_neighbors: params.n_neighbors,
                    n_components: params.n_components,
                    metric: params.metric,
                    min_overlap: params.min_overlap,
                    into: params.into,
                    embedding_into: params.embedding_into,
                },
            },
            Plan::WithColumns(node) => match node.params().columns() {
                Columns::Cells(columns) => Self::WithCells {
                    columns: columns_json(columns),
                },
                Columns::Features(columns) => Self::WithFeatures {
                    columns: columns_json(columns),
                },
            },
            Plan::JoinTable(node) => {
                let join = node.params();
                let ids = join.ids().to_vec();
                let columns = join.columns().iter().map(JoinedColumnJson::of).collect();
                match join.axis() {
                    Axis::Cells => Self::JoinCells { ids, columns },
                    Axis::Features => Self::JoinFeatures { ids, columns },
                }
            }
            Plan::Neighbors(node) => {
                let Neighbors {
                    embedding,
                    n_components,
                    n_neighbors,
                    metric,
                    search,
                    seed,
                    key,
                } = node.params().clone();
                Self::Neighbors {
                    embedding,
                    n_components,
                    n_neighbors,
                    metric,
                    search,
                    seed,
                    key,
                }
            }
            Plan::WeightedNeighbors(node) => {
                let WeightedNeighbors {
                    modalities,
                    n_neighbors,
                    n_candidates,
                    key,
                } = node.params().clone();
                Self::WeightedNeighbors {
                    modalities,
                    n_neighbors,
                    n_candidates,
                    key,
                }
            }
            Plan::Cluster(node) => {
                let Cluster {
                    method,
                    graph,
                    resolution,
                    n_iterations,
                    seed,
                    into,
                    restrict_to,
                } = node.params().clone();
                match method {
                    ClusterMethod::Leiden => Self::Leiden {
                        graph,
                        resolution,
                        n_iterations,
                        seed,
                        into,
                        restrict_to,
                    },
                    ClusterMethod::Louvain => Self::Louvain {
                        graph,
                        resolution,
                        seed,
                        into,
                        restrict_to,
                    },
                }
            }
            Plan::Umap(node) => {
                let Umap {
                    graph,
                    n_components,
                    min_dist,
                    spread,
                    n_epochs,
                    alpha,
                    gamma,
                    negative_sample_rate,
                    init,
                    seed,
                    into,
                } = node.params().clone();
                Self::Umap {
                    graph,
                    n_components,
                    min_dist,
                    spread,
                    n_epochs,
                    alpha,
                    gamma,
                    negative_sample_rate,
                    init,
                    seed,
                    into,
                }
            }
            Plan::Diffmap(node) => {
                let Diffmap {
                    graph,
                    n_components,
                    seed,
                    into,
                } = node.params().clone();
                Self::Diffmap {
                    graph,
                    n_components,
                    seed,
                    into,
                }
            }
            Plan::Dpt(node) => {
                let Dpt {
                    root,
                    graph,
                    embedding,
                    n_components,
                    into,
                } = node.params().clone();
                Self::Dpt {
                    root,
                    graph,
                    embedding,
                    n_components,
                    into,
                }
            }
            Plan::Tsne(node) => {
                let Tsne {
                    embedding,
                    n_components,
                    perplexity,
                    metric,
                    search,
                    early_exaggeration,
                    learning_rate,
                    n_epochs,
                    init,
                    seed,
                    into,
                } = node.params().clone();
                Self::Tsne {
                    embedding,
                    n_components,
                    perplexity,
                    metric,
                    search,
                    early_exaggeration,
                    learning_rate,
                    n_epochs,
                    init,
                    seed,
                    into,
                }
            }
            Plan::WithEmbedding(node) => {
                let params = node.params();
                let values = match &**params.values() {
                    GivenValues::Float32(values) => {
                        values.iter().map(|&value| f64::from(value)).collect()
                    }
                    GivenValues::Float64(values) => values.clone(),
                };
                Self::WithEmbedding {
                    name: params.name().to_owned(),
                    dtype: params.values().dtype(),
                    width: params.width(),
                    values,
                }
            }
            Plan::Metacells(node) => {
                let Metacells {
                    embedding,
                    n_components,
                    n_metacells,
                    epochs,
                    seed,
                    into,
                } = node.params().clone();
                Self::Metacells {
                    embedding,
                    n_components,
                    n_metacells,
                    epochs,
                    seed,
                    into,
                }
            }
            Plan::HarmonyIntegrate(node) => {
                let HarmonyIntegrate {
                    key,
                    embedding,
                    n_clusters,
                    theta,
                    sigma,
                    alpha,
                    block_size,
                    max_iter_harmony,
                    max_iter_kmeans,
                    epsilon_cluster,
                    epsilon_harmony,
                    seed,
                    into,
                } = node.params().clone();
                Self::HarmonyIntegrate {
                    key,
                    embedding,
                    n_clusters,
                    theta,
                    sigma,
                    alpha,
                    block_size,
                    max_iter_harmony,
                    max_iter_kmeans,
                    epsilon_cluster,
                    epsilon_harmony,
                    seed,
                    into,
                }
            }
            Plan::Sink(node) => match node.params().clone() {
                Sink::Zarr { path } => Self::SinkZarr { path },
                Sink::H5ad { path } => Self::SinkH5ad { path },
            },
        }
    }

    /// The plan method, as `method` in the text.
    fn method(&self) -> &'static str {
        match self {
            Self::Scan { .. } => "scan",
            Self::WithDefaultLayer { .. } => "with_default_layer",
            Self::On { .. } => "on",
            Self::FilterCells { .. } => "filter_cells",
            Self::FilterFeatures { .. } => "filter_features",
            Self::SelectFeatures { .. } => "select_features",
            Self::TakeCells { .. } => "take_cells",
            Self::Sample { .. } => "sample",
            Self::NormalizeTotal { .. } => "normalize_total",
            Self::Log1p { .. } => "log1p",
            Self::Scale { .. } => "scale",
            Self::HighlyVariableGenes { .. } => "highly_variable_genes",
            Self::NormalizePearsonResiduals { .. } => "normalize_pearson_residuals",
            Self::RegressOut { .. } => "regress_out",
            Self::Tfidf { .. } => "tfidf",
            Self::NormalizeClr { .. } => "normalize_clr",
            Self::NormalizeDsb { .. } => "normalize_dsb",
            Self::DownsampleCounts { .. } => "downsample_counts",
            Self::Lsi { .. } => "lsi",
            Self::Pca { .. } => "pca",
            Self::Scrublet { .. } => "scrublet",
            Self::ScoreGenes { .. } => "score_genes",
            Self::ScoreGeneSets { .. } => "score_gene_sets",
            Self::AnnotateCellTypes { .. } => "annotate_cell_types",
            Self::TransferLabels { .. } => "transfer_labels",
            Self::VelocityMoments { .. } => "velocity_moments",
            Self::Velocity { .. } => "velocity",
            Self::RemoveAmbient { .. } => "remove_ambient",
            Self::WithCells { .. } => "with_cells",
            Self::WithFeatures { .. } => "with_features",
            Self::JoinCells { .. } => "join_cells",
            Self::JoinFeatures { .. } => "join_features",
            Self::Neighbors { .. } => "neighbors",
            Self::WeightedNeighbors { .. } => "weighted_neighbors",
            Self::Leiden { .. } => "leiden",
            Self::Louvain { .. } => "louvain",
            Self::Umap { .. } => "umap",
            Self::Tsne { .. } => "tsne",
            Self::Diffmap { .. } => "diffmap",
            Self::Dpt { .. } => "dpt",
            Self::WithEmbedding { .. } => "with_embedding",
            Self::Metacells { .. } => "metacells",
            Self::HarmonyIntegrate { .. } => "harmony_integrate",
            Self::Aggregate { .. } => "aggregate",
            Self::Collect { .. } => "collect",
            Self::SinkZarr { .. } => "sink_zarr",
            Self::SinkH5ad { .. } => "sink_h5ad",
        }
    }

    /// `input` extended by this step, through its builder (every check runs again).
    /// `node` names the node in `CP-E217` messages. An error is located within the
    /// step (`/predicate` for its expression, empty for the builder's own errors).
    fn apply(self, input: &Arc<Plan>, node: &str) -> Result<Arc<Plan>, Located> {
        let built = match self {
            Self::Scan { .. } => {
                return Err(Located::new(
                    "/method",
                    invalid(node, "only the first node is a scan"),
                ));
            }
            Self::WithDefaultLayer { layer } => input.with_default_layer(&layer),
            Self::On { device } => {
                DeviceRequest::parse(&device).and_then(|device| input.on_device(device))
            }
            Self::FilterCells { predicate: text } => input.filter_cells(&predicate(&text, node)?),
            Self::FilterFeatures { predicate: text } => {
                input.filter_features(&predicate(&text, node)?)
            }
            Self::SelectFeatures { feature_ids } => input.select_features(feature_ids),
            Self::TakeCells { cell_ids } => input.take_cells(cell_ids),
            Self::Sample {
                n,
                fraction,
                by,
                seed,
            } => {
                let size = Located::at(
                    "",
                    one_of(
                        "sample",
                        ("n", n.map(SampleSize::Count)),
                        ("fraction", fraction.map(SampleSize::Fraction)),
                    ),
                )?;
                input.sample(size, by.as_deref(), seed)
            }
            Self::NormalizeTotal {
                layer,
                into,
                target_sum,
            } => input.normalize_total(target_sum, Some(&layer), &into),
            Self::Log1p { layer, into } => input.log1p(Some(&layer), &into),
            Self::Scale {
                layer,
                into,
                zero_center,
                max_value,
            } => input.scale(Some(&layer), &into, zero_center, max_value),
            Self::HighlyVariableGenes {
                layer,
                flavor,
                n_top_genes,
                batch_key,
                residuals,
            } => residuals
                .map(|given| {
                    PearsonResiduals::new("highly_variable_genes", given.theta, given.clip)
                })
                .transpose()
                .and_then(|residuals| {
                    input.highly_variable_genes_of(
                        Some(&layer),
                        flavor,
                        n_top_genes,
                        batch_key.as_deref(),
                        residuals,
                    )
                }),
            Self::NormalizePearsonResiduals {
                layer,
                into,
                theta,
                clip,
            } => input.normalize_pearson_residuals(Some(&layer), &into, theta, clip),
            Self::RegressOut { layer, into, keys } => input.regress_out(&keys, Some(&layer), &into),
            Self::Tfidf {
                layer,
                into,
                scale_factor,
                log_tf,
                log_idf,
                log_tfidf,
            } => {
                let weights = Tfidf {
                    scale_factor,
                    log_tf,
                    log_idf,
                    log_tfidf,
                };
                input.tfidf(Some(&layer), &into, weights)
            }
            Self::NormalizeClr { layer, into, per } => {
                input.normalize_clr(Some(&layer), &into, per)
            }
            Self::NormalizeDsb {
                layer,
                into,
                feature_ids,
                means,
                stds,
                denoise,
                isotype_controls,
            } => input.normalize_dsb(
                Some(&layer),
                &into,
                Dsb {
                    feature_ids: feature_ids.into(),
                    means: means.into(),
                    stds: stds.into(),
                    denoise,
                    isotype_controls: isotype_controls.into(),
                },
            ),
            Self::DownsampleCounts {
                layer,
                into,
                counts_per_cell,
                total_counts,
                seed,
            } => {
                let target = Located::at(
                    "",
                    one_of(
                        "downsample_counts",
                        ("counts_per_cell", counts_per_cell.map(CountTarget::PerCell)),
                        ("total_counts", total_counts.map(CountTarget::Total)),
                    ),
                )?;
                input.downsample_counts(Some(&layer), &into, target, seed)
            }
            Self::Lsi {
                layer,
                into,
                n_components,
                seed,
                scale_embeddings,
                drop_first,
            } => {
                let output = Lsi {
                    scale_embeddings,
                    drop_first,
                };
                input.lsi(Some(&layer), &into, n_components, seed, output)
            }
            Self::Pca {
                layer,
                into,
                n_components,
                seed,
                features,
            } => {
                let features = feature_set(features, node)?;
                input.pca(Some(&layer), &into, n_components, seed, features.as_ref())
            }
            Self::Scrublet {
                layer,
                batch_key,
                sim_doublet_ratio,
                expected_doublet_rate,
                stdev_doublet_rate,
                n_prin_comps,
                n_neighbors,
                threshold,
                seed,
                score_into,
                predicted_into,
            } => input.scrublet(
                Some(&layer),
                Scrublet {
                    batch_key,
                    sim_doublet_ratio,
                    expected_doublet_rate,
                    stdev_doublet_rate,
                    n_prin_comps,
                    n_neighbors,
                    threshold,
                    seed,
                    score_into,
                    predicted_into,
                },
            ),
            Self::ScoreGenes {
                layer,
                gene_list,
                gene_pool,
                ctrl_as_ref,
                ctrl_size,
                n_bins,
                seed,
                into,
                cell_cycle,
            } => input.score_genes(
                Some(&layer),
                ScoreGenes {
                    gene_list: gene_list.into(),
                    gene_pool: gene_pool.map(Into::into),
                    ctrl_as_ref,
                    ctrl_size,
                    n_bins,
                    seed,
                    into,
                    cell_cycle,
                },
            ),
            Self::ScoreGeneSets {
                layer,
                sets,
                scoring,
                min_targets,
                into,
            } => input.score_gene_sets(
                Some(&layer),
                ScoreGeneSets {
                    sets: sets.into(),
                    method: scoring,
                    min_targets,
                    into,
                },
            ),
            Self::AnnotateCellTypes {
                layer,
                model,
                clusters,
                min_proportion,
                min_probability,
                scores,
                prefix,
            } => input.annotate_cell_types(
                Some(&layer),
                AnnotateCellTypes {
                    model: Arc::new(model),
                    clusters,
                    min_proportion,
                    min_probability,
                    scores,
                    prefix,
                },
            ),
            Self::TransferLabels {
                layer,
                reference,
                n_neighbors,
                n_components,
                metric,
                min_overlap,
                into,
                embedding_into,
            } => input.transfer_labels(
                Some(&layer),
                TransferLabels {
                    n_neighbors,
                    n_components,
                    metric,
                    min_overlap,
                    into,
                    embedding_into,
                    ..TransferLabels::new(Arc::new(reference))
                },
            ),
            Self::VelocityMoments {
                spliced,
                unspliced,
                graph,
                spliced_into,
                unspliced_into,
            } => input.velocity_moments(VelocityMoments {
                spliced,
                unspliced,
                graph,
                spliced_into,
                unspliced_into,
            }),
            Self::Velocity {
                spliced,
                unspliced,
                into,
                percentile,
                min_r2,
                min_ratio,
                features,
            } => input.velocity(Velocity {
                spliced,
                unspliced,
                into,
                percentile,
                min_r2,
                min_ratio,
                features: feature_set(features, node)?,
            }),
            Self::RemoveAmbient {
                layer,
                into,
                feature_ids,
                ambient_counts,
                clusters,
                contamination,
                contamination_into,
            } => input.remove_ambient(
                Some(&layer),
                &into,
                AmbientRna {
                    feature_ids: feature_ids.into(),
                    ambient_counts: ambient_counts.into(),
                    clusters,
                    contamination,
                    contamination_into,
                },
            ),
            Self::WithCells { columns } => {
                input.with_cells(columns_from_json::<cytoplex_core::CellAxis>(columns, node)?)
            }
            Self::WithFeatures { columns } => input.with_features(columns_from_json::<
                cytoplex_core::FeatureAxis,
            >(columns, node)?),
            Self::JoinCells { ids, columns } => {
                input.join_table(joined_table(Axis::Cells, ids, columns, node)?)
            }
            Self::JoinFeatures { ids, columns } => {
                input.join_table(joined_table(Axis::Features, ids, columns, node)?)
            }
            Self::Neighbors {
                embedding,
                n_components,
                n_neighbors,
                metric,
                search,
                seed,
                key,
            } => input.neighbors(Neighbors {
                embedding,
                n_components,
                n_neighbors,
                metric,
                search,
                seed,
                key,
            }),
            Self::WeightedNeighbors {
                modalities,
                n_neighbors,
                n_candidates,
                key,
            } => input.weighted_neighbors(WeightedNeighbors {
                modalities,
                n_neighbors,
                n_candidates,
                key,
            }),
            Self::Leiden {
                graph,
                resolution,
                n_iterations,
                seed,
                into,
                restrict_to,
            } => input.cluster(Cluster {
                method: ClusterMethod::Leiden,
                graph,
                resolution,
                n_iterations,
                seed,
                into,
                restrict_to,
            }),
            Self::Louvain {
                graph,
                resolution,
                seed,
                into,
                restrict_to,
            } => input.cluster(Cluster {
                method: ClusterMethod::Louvain,
                graph,
                resolution,
                n_iterations: None,
                seed,
                into,
                restrict_to,
            }),
            Self::Diffmap {
                graph,
                n_components,
                seed,
                into,
            } => input.diffmap(Diffmap {
                graph,
                n_components,
                seed,
                into,
            }),
            Self::Dpt {
                root,
                graph,
                embedding,
                n_components,
                into,
            } => input.dpt(Dpt {
                root,
                graph,
                embedding,
                n_components,
                into,
            }),
            Self::Tsne {
                embedding,
                n_components,
                perplexity,
                metric,
                search,
                early_exaggeration,
                learning_rate,
                n_epochs,
                init,
                seed,
                into,
            } => input.tsne(Tsne {
                embedding,
                n_components,
                perplexity,
                metric,
                search,
                early_exaggeration,
                learning_rate,
                n_epochs,
                init,
                seed,
                into,
            }),
            Self::Umap {
                graph,
                n_components,
                min_dist,
                spread,
                n_epochs,
                alpha,
                gamma,
                negative_sample_rate,
                init,
                seed,
                into,
            } => input.umap(Umap {
                graph,
                n_components,
                min_dist,
                spread,
                n_epochs,
                alpha,
                gamma,
                negative_sample_rate,
                init,
                seed,
                into,
            }),
            Self::WithEmbedding {
                name,
                dtype,
                width,
                values,
            } => {
                let values = match dtype {
                    // A value that is not a float32 is rounded to nearest, as NumPy's
                    // astype (text that cytoplex wrote holds exact float32 values).
                    #[allow(clippy::cast_possible_truncation)]
                    FloatDtype::Float32 => {
                        GivenValues::Float32(values.iter().map(|&value| value as f32).collect())
                    }
                    FloatDtype::Float64 => GivenValues::Float64(values),
                };
                input.with_embedding(WithEmbedding::new(name, width, values))
            }
            Self::Metacells {
                embedding,
                n_components,
                n_metacells,
                epochs,
                seed,
                into,
            } => input.metacells(Metacells {
                embedding,
                n_components,
                n_metacells,
                epochs,
                seed,
                into,
            }),
            Self::HarmonyIntegrate {
                key,
                embedding,
                n_clusters,
                theta,
                sigma,
                alpha,
                block_size,
                max_iter_harmony,
                max_iter_kmeans,
                epsilon_cluster,
                epsilon_harmony,
                seed,
                into,
            } => input.harmony_integrate(HarmonyIntegrate {
                key,
                embedding,
                n_clusters,
                theta,
                sigma,
                alpha,
                block_size,
                max_iter_harmony,
                max_iter_kmeans,
                epsilon_cluster,
                epsilon_harmony,
                seed,
                into,
            }),
            Self::Aggregate { by, layer, how } => {
                let by: Vec<&str> = match &by {
                    AggregateBy::One(one) => vec![one.as_str()],
                    AggregateBy::Several(several) => several.iter().map(String::as_str).collect(),
                };
                input.aggregate_by(&by, Some(&layer), how)
            }
            Self::Collect {
                schema,
                feature_ids,
                symbols,
            } => {
                let feature_ids = snapshot(node, &schema, feature_ids, symbols)?;
                input.collect_root(schema, feature_ids)
            }
            Self::SinkZarr { path } => input.sink(Sink::Zarr { path }),
            Self::SinkH5ad { path } => input.sink(Sink::H5ad { path }),
        };
        Located::at("", built)
    }
}

/// The expression of a filter step, an error located at `/predicate`.
fn predicate<A: cytoplex_core::ExprAxis>(
    predicate: &ExprJson,
    node: &str,
) -> Result<cytoplex_core::Expr<A>, Located> {
    let context = format!("{node}, predicate");
    predicate
        .to_expr(&context)
        .map_err(|error| Located::in_expression("/predicate", &context, error))
}

fn columns_json<A: cytoplex_core::ExprAxis>(
    columns: &[(String, cytoplex_core::Expr<A>)],
) -> Vec<ColumnJson> {
    columns
        .iter()
        .map(|(name, expr)| ColumnJson {
            name: name.clone(),
            expr: ExprJson::from_expr(expr),
        })
        .collect()
}

fn columns_from_json<A: cytoplex_core::ExprAxis>(
    columns: Vec<ColumnJson>,
    node: &str,
) -> Result<Vec<(String, cytoplex_core::Expr<A>)>, Located> {
    columns
        .into_iter()
        .enumerate()
        .map(|(index, column)| {
            let context = format!("{node}, column '{}'", column.name);
            let expr = column.expr.to_expr(&context).map_err(|error| {
                Located::in_expression(&format!("/columns/{index}/expr"), &context, error)
            })?;
            Ok((column.name, expr))
        })
        .collect()
}

/// The feature set of a `pca` or `velocity` step (`features`), of the node `node` names.
fn feature_set(features: Option<ExprJson>, node: &str) -> Result<Option<FeatureExpr>, Located> {
    let context = format!("{node}, features");
    features
        .map(|features| features.to_expr(&context))
        .transpose()
        .map_err(|error| Located::in_expression("/features", &context, error))
}

/// The join a `join_cells` or `join_features` step holds, `CP-E217` if a value is not of
/// its column's dtype.
fn joined_table(
    axis: Axis,
    ids: Vec<String>,
    columns: Vec<JoinedColumnJson>,
    node: &str,
) -> Result<JoinTable, Located> {
    read_join(axis, ids, columns)
        .map_err(|(pointer, problem)| Located::new(pointer, invalid(node.to_owned(), problem)))
}

/// An error reading a plan JSON and where it is: a JSON Pointer (RFC 6901) into the
/// text, the empty pointer for the whole text (task 8.4's diagnostics carry it;
/// `from_json` drops it).
pub(crate) struct Located {
    pub(crate) pointer: String,
    /// Boxed: a `Result` carrying it stays small.
    pub(crate) error: Box<CytoplexError>,
}

impl Located {
    fn new(pointer: impl Into<String>, error: CytoplexError) -> Self {
        Self {
            pointer: pointer.into(),
            error: Box::new(error),
        }
    }

    /// `result` with its error located at `pointer`.
    fn at<T>(pointer: impl Into<String>, result: Result<T, CytoplexError>) -> Result<T, Self> {
        result.map_err(|error| Self::new(pointer, error))
    }

    /// An error reading the expression at `pointer` (written in messages as
    /// `context`), located at its entry when the error names one: `ExprJson` writes
    /// `{context} entry 3`, and `{context} entry 3, features entry 1` for an entry of a QC
    /// metric's feature set (`/3/features/1`).
    fn in_expression(pointer: &str, context: &str, error: CytoplexError) -> Self {
        let mut pointer = pointer.to_owned();
        if let CytoplexError::InvalidPlanJson { location, .. } = &error
            && let Some(mut rest) = location.strip_prefix(context)
        {
            let mut entries = String::new();
            let mut first = true;
            loop {
                let marker = if first {
                    " entry "
                } else {
                    ", features entry "
                };
                let Some(after) = rest.strip_prefix(marker) else {
                    break;
                };
                let digits =
                    after.len() - after.trim_start_matches(|c: char| c.is_ascii_digit()).len();
                if digits == 0 {
                    break;
                }
                if !first {
                    entries.push_str("/features");
                }
                entries.push('/');
                entries.push_str(&after[..digits]);
                rest = &after[digits..];
                first = false;
            }
            if rest.is_empty() {
                pointer.push_str(&entries);
            }
        }
        Self::new(pointer, error)
    }

    /// `CP-E217` for a `serde_json` error, for the whole text.
    pub(crate) fn syntax(error: &serde_json::Error) -> Self {
        Self::new("", syntax(error))
    }

    /// This error, located under `prefix`.
    fn under(mut self, prefix: &str) -> Self {
        self.pointer.insert_str(0, prefix);
        self
    }
}

/// `CP-E217` at `location`.
fn invalid(location: impl Into<String>, problem: impl Into<String>) -> CytoplexError {
    CytoplexError::InvalidPlanJson {
        location: location.into(),
        problem: problem.into(),
    }
}

/// `CP-E217` for a `serde_json` error: its line and column, and its reason.
fn syntax(error: &serde_json::Error) -> CytoplexError {
    let mut problem = error.to_string();
    // serde_json appends " at line L column C"; the location says it once.
    if let Some(cut) = problem.rfind(" at line ") {
        problem.truncate(cut);
    }
    invalid(
        format!("line {} column {}", error.line(), error.column()),
        problem,
    )
}

/// The feature IDs and symbols of the store snapshot of the step at `location` (a scan or a
/// collect), checked against its schema. Errors are located within the step.
fn snapshot(
    location: &str,
    schema: &AtlasSchema,
    feature_ids: Vec<String>,
    symbols: Option<Vec<Option<String>>>,
) -> Result<FeatureIds, Located> {
    if let Some((pointer, problem)) = schema_problem(schema) {
        return Err(Located::new(
            format!("/schema{pointer}"),
            invalid(location, problem),
        ));
    }
    let n_features = feature_ids.len() as u64;
    if n_features != schema.n_features {
        return Err(Located::new(
            "/feature_ids",
            invalid(
                location,
                format!(
                    "it lists {n_features} feature IDs, and its schema has n_features = {}",
                    schema.n_features
                ),
            ),
        ));
    }
    if let Some(symbols) = &symbols
        && symbols.len() != feature_ids.len()
    {
        return Err(Located::new(
            "/symbols",
            invalid(
                location,
                format!(
                    "it lists {} symbols for {} features; write one per feature (null for none)",
                    symbols.len(),
                    feature_ids.len()
                ),
            ),
        ));
    }
    let mut ids = FeatureIds::new(feature_ids);
    if ids.len() as u64 != n_features {
        return Err(Located::new(
            "/feature_ids",
            invalid(location, "its feature IDs are not unique"),
        ));
    }
    if let Some(symbols) = symbols {
        ids = ids.with_symbols(symbols);
    }
    Ok(ids)
}

/// What makes `schema` one no store has: the checks the store reader makes beyond
/// serde (a store that lists modalities has no matrix, block sizes are positive), and names that
/// repeat within a member group or a table (the writers refuse them; a plan built on
/// them would resolve a name to whichever came first). With the problem, where it is
/// within the schema (a JSON Pointer).
fn schema_problem(schema: &AtlasSchema) -> Option<(String, String)> {
    if let Some(problem) = schema.modalities_problem() {
        return Some((
            "/modalities".to_owned(),
            format!("of its schema, {problem}"),
        ));
    }
    if let Some(problem) = schema.images_problem() {
        return Some(("/images".to_owned(), format!("of its schema, {problem}")));
    }
    for (name, size) in [
        ("cell_block_size", schema.tiling.cell_block_size),
        ("feature_block_size", schema.tiling.feature_block_size),
    ] {
        if size == 0 {
            return Some((
                format!("/tiling/{name}"),
                format!("its schema has {name} = 0; block sizes are positive"),
            ));
        }
    }
    if let Some((position, name)) = schema.marked_cell_column() {
        return Some((
            format!("/cells/columns/{position}/from_cells"),
            format!("its cell column '{name}' has from_cells, which only feature columns can have"),
        ));
    }
    if let Some(name) = schema.unknown_default_layer() {
        return Some((
            "/default_layer".to_owned(),
            format!("its schema's default_layer '{name}' is none of its layers"),
        ));
    }
    let groups: [(&str, &str, Vec<&str>); 5] = [
        (
            "layer",
            "/layers",
            schema
                .layers
                .iter()
                .map(|layer| layer.name.as_str())
                .collect(),
        ),
        (
            "embedding",
            "/embeddings",
            schema
                .embeddings
                .iter()
                .map(|embedding| embedding.name.as_str())
                .collect(),
        ),
        (
            "graph",
            "/graphs",
            schema
                .graphs
                .iter()
                .map(|graph| graph.name.as_str())
                .collect(),
        ),
        (
            "cell column",
            "/cells/columns",
            schema
                .cells
                .columns
                .iter()
                .map(|column| column.name.as_str())
                .collect(),
        ),
        (
            "feature column",
            "/features/columns",
            schema
                .features
                .columns
                .iter()
                .map(|column| column.name.as_str())
                .collect(),
        ),
    ];
    for (kind, pointer, names) in groups {
        let mut seen = std::collections::HashSet::new();
        if let Some((index, name)) = names
            .into_iter()
            .enumerate()
            .find(|(_, name)| !seen.insert(*name))
        {
            return Some((
                format!("{pointer}/{index}/name"),
                format!("its schema lists the {kind} '{name}' twice"),
            ));
        }
    }
    None
}

impl Plan {
    /// The plan JSON of this plan: one line of text, the same for equal plans (see the
    /// module documentation for the format). [`Plan::from_json`] reads it back.
    ///
    /// After a `collect()` on the joint level of a store with modalities it is the longer plan
    /// a sink records ([`Plan::recorded`]): the temporary store does not say that there are
    /// modalities, so a plan that only scans it could be written without them unnoticed.
    pub fn to_json(self: &Arc<Self>) -> String {
        if !self.schema().modalities.is_empty()
            && self.root().writer().is_some()
            && let Ok(recorded) = self.recorded()
        {
            return recorded.to_json();
        }
        let mut nodes: Vec<&Self> = self.staged_nodes().collect();
        nodes.reverse();
        let nodes = nodes
            .into_iter()
            .map(|node| NodeJson {
                id: node.id(),
                input: node.staged_input().map(|input| input.id()),
                step: Step::of(node),
            })
            .collect();
        let json = PlanJson {
            format: PLAN_JSON_FORMAT.to_owned(),
            version: PLAN_JSON_VERSION,
            nodes,
        };
        // Every key is a string and every float written is finite (builders refuse
        // others; float literals use `ExprJson`'s text form), so this cannot fail.
        serde_json::to_string(&json)
            .unwrap_or_else(|error| unreachable!("a plan always serializes to JSON: {error}"))
    }

    /// The plan that `text` (written by [`Plan::to_json`]) describes, rebuilt step by
    /// step through the plan's builders, so every build-time check runs again. Reads no
    /// store.
    ///
    /// # Errors
    /// `CP-E218` if the text's `version` is not [`PLAN_JSON_VERSION`]; `CP-E217` if it
    /// is not JSON, is not a plan JSON, breaks the format (unknown or missing keys,
    /// wrong types, an unknown `method`, IDs or inputs out of order, a scan anywhere
    /// but first, feature IDs that do not match the scan's schema, a malformed
    /// expression); and any error a step's builder raises for its arguments (such as
    /// `CP-E109`, `CP-E205` or `CP-E215`), as when the plan was built.
    pub fn from_json(text: &str) -> Result<Arc<Self>, CytoplexError> {
        read_plan_json(text).map_err(|located| *located.error)
    }
}

/// `input` extended by `node`'s step, through its builder (task 6.19: the steps above
/// an aggregate replayed onto the store it wrote; issue #26: the steps after a `collect()`).
///
/// # Errors
/// Any error the step's builder raises on `input`.
pub(crate) fn replay_node(node: &Plan, input: &Arc<Plan>) -> Result<Arc<Plan>, CytoplexError> {
    // Shares the joined frame instead of copying it through the JSON form.
    if let Plan::JoinTable(join) = node {
        return input.join_table(join.params().clone());
    }
    Step::of(node)
        .apply(input, node.node().method())
        .map_err(|located| *located.error)
}

/// The plan `text` describes ([`Plan::from_json`]), or the first error and where it is.
pub(crate) fn read_plan_json(text: &str) -> Result<Arc<Plan>, Located> {
    check_header(text)?;
    let json: PlanJson =
        serde_json::from_str(text).map_err(|error| Located::new("", syntax(&error)))?;
    replay(json)
}

/// `CP-E218` for another version, `CP-E217` for a missing or malformed `version` or
/// `format`, checked before anything else in the text; `CP-E217` for text that is not
/// a JSON object.
pub(crate) fn check_header(text: &str) -> Result<(), Located> {
    let header: Header =
        serde_json::from_str(text).map_err(|error| Located::new("", syntax(&error)))?;
    match header.version.as_ref().map(serde_json::Value::as_u64) {
        Some(Some(PLAN_JSON_VERSION)) => {}
        Some(Some(found)) => {
            return Err(Located::new(
                "/version",
                CytoplexError::PlanJsonVersion {
                    found,
                    supported: PLAN_JSON_VERSION,
                },
            ));
        }
        Some(None) => {
            return Err(Located::new(
                "/version",
                invalid(
                    "key 'version'",
                    format!(
                        "it is {}, and a plan JSON version is a non-negative integer",
                        header.version.unwrap_or_default()
                    ),
                ),
            ));
        }
        None => {
            return Err(Located::new(
                "/version",
                invalid("key 'version'", "it is missing"),
            ));
        }
    }
    if header.format.as_ref().and_then(serde_json::Value::as_str) != Some(PLAN_JSON_FORMAT) {
        let found = header
            .format
            .map_or_else(|| "missing".to_owned(), |format| format!("{format}"));
        return Err(Located::new(
            "/format",
            invalid(
                "key 'format'",
                format!("it is {found}, and a plan JSON has \"{PLAN_JSON_FORMAT}\""),
            ),
        ));
    }
    Ok(())
}

/// The plan of `json`, each step replayed through its builder.
fn replay(json: PlanJson) -> Result<Arc<Plan>, Located> {
    let mut plan: Option<Arc<Plan>> = None;
    for (position, node) in json.nodes.into_iter().enumerate() {
        let location = format!("node {position} ({})", node.step.method());
        let pointer = format!("/nodes/{position}");
        let id = position as u64;
        if node.id != NodeId(id) {
            return Err(Located::new(
                format!("{pointer}/id"),
                invalid(
                    location,
                    format!(
                        "its id is {}; nodes are listed from the scan up, node i has id i",
                        node.id
                    ),
                ),
            ));
        }
        let expected_input = id.checked_sub(1).map(NodeId);
        if node.input != expected_input {
            let expected = expected_input.map_or_else(|| "null".to_owned(), |id| id.to_string());
            let found = node
                .input
                .map_or_else(|| "null".to_owned(), |id| id.to_string());
            return Err(Located::new(
                format!("{pointer}/input"),
                invalid(
                    location,
                    format!(
                        "its input is {found}, and this version reads chains only: the input of node i is node i - 1 ({expected})"
                    ),
                ),
            ));
        }
        let step_pointer = format!("{pointer}/step");
        plan = Some(match (plan, node.step) {
            (
                None,
                Step::Scan {
                    source,
                    schema,
                    feature_ids,
                    symbols,
                    h5ad,
                },
            ) => {
                let feature_ids = snapshot(&location, &schema, feature_ids, symbols)
                    .map_err(|located| located.under(&step_pointer))?;
                Plan::scan_h5ad(source, schema, feature_ids, h5ad)
            }
            (None, _) => {
                return Err(Located::new(
                    format!("{step_pointer}/method"),
                    invalid(location, "the first node of a plan is a scan"),
                ));
            }
            (Some(input), step) => step
                .apply(&input, &location)
                .map_err(|located| located.under(&step_pointer))?,
        });
    }
    plan.ok_or_else(|| {
        Located::new(
            "/nodes",
            invalid("key 'nodes'", "a plan has at least one node, its scan"),
        )
    })
}
