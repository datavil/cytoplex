//! The node for steps that need statistics over all cells first: `scale`,
//! `highly_variable_genes` and `pca`.
//!
//! Does: hold the operation and its parameters, checked when built, with the input
//! layer written in full (R6). Each one's output schema follows from its parameters:
//! - `scale` writes layer `into` (`float32`); zero-centred it is dense, so its `nnz`
//!   has the bound `n_cells x n_features` (a value equal to its feature's mean becomes 0,
//!   so never exact), otherwise it keeps the input's `nnz`. Writing a
//!   layer that exists makes stored columns computed from it stale (`CP-E301`).
//! - `highly_variable_genes` adds scanpy's feature columns for its flavour (replacing
//!   columns of the same name): `highly_variable`, `means`, `dispersions` and
//!   `dispersions_norm` (`seurat`, `cell_ranger`), or `highly_variable`,
//!   `highly_variable_rank`, `means`, `variances` and `variances_norm` (`seurat_v3`;
//!   `residual_variances` instead of the last for `pearson_residuals`);
//!   with a `batch_key` also `highly_variable_nbatches` and (not `seurat_v3`)
//!   `highly_variable_intersection`.
//! - `normalize_pearson_residuals` writes layer `into`, dense as a centred `scale`'s (see
//!   `pearson.rs`).
//! - `regress_out` writes layer `into`, dense too (see `regress_out.rs`).
//! - `pca` adds the cell embedding `into` (`n_components` wide) and the feature embedding
//!   `<into>_loadings` (scanpy's `varm['PCs']`), both `float32`. With `features` (scanpy's
//!   `mask_var`, task 6.14) the components are computed over the features where that
//!   boolean predicate on feature-table columns holds; the plan keeps every feature. The
//!   binding's default, `features="auto"`, is [`Plan::pca_auto_features`], resolved when
//!   the step is built (issue #73).
//! - `tfidf` writes layer `into` with the input's `nnz` (see `tfidf.rs`); `lsi` adds the same
//!   two embeddings as `pca` (see `lsi.rs`; issue #46).
//! - `normalize_clr` writes layer `into` with the input's `nnz`, and is per-cell with a mean
//!   per cell (issue #60, see `clr.rs`).
//! - `normalize_dsb` writes layer `into`, dense, and is per-cell without `denoise` (issue #61,
//!   see `dsb.rs`).
//! - `velocity_moments` writes two dense layers and `velocity` one, with feature columns
//!   (issue #90, see `velocity_moments.rs` and `velocity.rs`).
//! - `scrublet` adds the cell columns of its doublet scores (`Float64`) and calls
//!   (`Boolean`), replacing columns of the same names (task 6.12, see `scrublet.rs`).
//! - `downsample_counts` writes layer `into` (`uint32`) with at most the input's `nnz`, and is
//!   per-cell with a target per cell (issue #86, see `downsample.rs`).
//!
//! None changes an axis; all others are cross-cell (statistics pass, then output).
//! Does not: compute anything (6.3, 6.4, 6.5), or check what only data shows (that
//! `seurat_v3` and Pearson residuals read counts).

use std::fmt;
use std::sync::Arc;

use cytoplex_core::{
    Axis, CellExpr, ColumnDtype, ColumnSchema, EmbeddingSchema, ExprNode, FeatureExpr, FloatDtype,
    LayerDtype, LayerSchema, Source,
};
use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::ambient_rna::AmbientRna;
use crate::annotate::AnnotateCellTypes;
use crate::clr::ClrPer;
use crate::downsample::CountTarget;
use crate::dsb::Dsb;
use crate::gene_scores::{ScoreGeneSets, ScoreGenes};
use crate::lsi::Lsi;
use crate::names::MemberGroup;
use crate::node::{CellScope, LogicalNode, Transform};
use crate::pearson::PearsonResiduals;
use crate::plan::Plan;
use crate::plan_schema::{PlanSchema, SparseMember};
use crate::regress_out::Regressors;
use crate::scrublet::Scrublet;
use crate::tfidf::Tfidf;
use crate::transfer_labels::TransferLabels;
use crate::velocity::Velocity;
use crate::velocity_moments::VelocityMoments;

/// The flavour of `highly_variable_genes` (scanpy's `flavor`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum HvgFlavor {
    /// Seurat's dispersion-based method on log data.
    Seurat,
    /// Cell Ranger's dispersion-based method.
    CellRanger,
    /// Seurat v3's variance-stabilising method on counts.
    SeuratV3,
    /// The variance of analytic Pearson residuals of counts (scanpy's `experimental.pp`,
    /// issue #40).
    PearsonResiduals,
}

impl HvgFlavor {
    /// The name scanpy and the Python API use.
    pub fn name(self) -> &'static str {
        match self {
            Self::Seurat => "seurat",
            Self::CellRanger => "cell_ranger",
            Self::SeuratV3 => "seurat_v3",
            Self::PearsonResiduals => "pearson_residuals",
        }
    }
}

/// A step that needs statistics over all cells.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "op")]
pub enum CrossCellOp {
    /// Z-score each feature of `layer` into layer `into`.
    Scale {
        /// The input layer.
        layer: String,
        /// The output layer.
        into: String,
        /// Whether to subtract each feature's mean (densifies).
        zero_center: bool,
        /// Clip scaled values to at most this, if set.
        max_value: Option<f64>,
    },
    /// Flag the highly variable genes of `layer`.
    HighlyVariableGenes {
        /// The input layer.
        layer: String,
        /// The method.
        flavor: HvgFlavor,
        /// How many features to flag; `None` uses the flavour's cutoffs.
        n_top_genes: Option<u64>,
        /// A cell column: features are ranked per batch, then combined.
        batch_key: Option<String>,
        /// The null model of flavour `pearson_residuals`, `None` for the others.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        residuals: Option<PearsonResiduals>,
    },
    /// The analytic Pearson residuals of the counts in `layer`, as layer `into`.
    NormalizePearsonResiduals {
        /// The input layer (counts).
        layer: String,
        /// The output layer.
        into: String,
        /// The null model.
        residuals: PearsonResiduals,
    },
    /// `layer` less what cell columns explain of each feature, as layer `into` (issue #87).
    RegressOut {
        /// The input layer.
        layer: String,
        /// The output layer.
        into: String,
        /// The cell columns.
        regressors: Regressors,
    },
    /// Principal components of `layer`.
    Pca {
        /// The input layer.
        layer: String,
        /// The cell embedding written (scanpy's `X_pca`).
        into: String,
        /// The number of components; `None` for scanpy's default, which depends on the
        /// cells and features that reach the step ([`pca_components`]).
        n_components: Option<u64>,
        /// The random seed (R7: required, never global).
        seed: u64,
        /// The features the components are computed over (scanpy's `mask_var`): a
        /// resolved boolean predicate on feature-table columns; `None` for every feature.
        #[serde(
            default,
            skip_serializing_if = "Option::is_none",
            with = "feature_set_json"
        )]
        features: Option<FeatureExpr>,
    },
    /// The TF-IDF of `layer`, as layer `into`.
    Tfidf {
        /// The input layer.
        layer: String,
        /// The output layer.
        into: String,
        /// muon's parameters.
        weights: Tfidf,
    },
    /// The centred log-ratio of `layer`, as layer `into`.
    NormalizeClr {
        /// The input layer.
        layer: String,
        /// The output layer.
        into: String,
        /// What each geometric mean is of.
        per: ClrPer,
    },
    /// The dsb values of `layer`, as layer `into`.
    NormalizeDsb {
        /// The input layer (counts).
        layer: String,
        /// The output layer.
        into: String,
        /// The background and what is removed.
        params: Dsb,
    },
    /// Counts of `layer` drawn at random until `target` are left, as layer `into`.
    DownsampleCounts {
        /// The input layer (counts).
        layer: String,
        /// The output layer.
        into: String,
        /// How many counts are kept.
        target: CountTarget,
        /// The random seed (R7: required, never global).
        seed: u64,
    },
    /// The truncated SVD of `layer`, not centred.
    Lsi {
        /// The input layer.
        layer: String,
        /// The cell embedding written (muon's `X_lsi`).
        into: String,
        /// The number of components computed, as `Pca`'s.
        n_components: Option<u64>,
        /// The random seed (R7: required, never global).
        seed: u64,
        /// What is written of them.
        output: Lsi,
    },
    /// Doublet scores and calls of the counts in `layer` (Scrublet).
    Scrublet {
        /// The input layer (counts).
        layer: String,
        /// scanpy's arguments and the columns written.
        params: Scrublet,
    },
    /// Each cell's score of one list of genes in `layer` (issue #37), or of the two of the
    /// cell cycle with its phase (issue #83).
    ScoreGenes {
        /// The input layer.
        layer: String,
        /// The genes, scanpy's arguments and the columns written.
        params: ScoreGenes,
    },
    /// Each cell's score of every set of a network in `layer` (issue #37).
    ScoreGeneSets {
        /// The input layer.
        layer: String,
        /// The sets, the method and the columns written.
        params: ScoreGeneSets,
    },
    /// Each cell's type by a pretrained classifier from `layer` (issue #38).
    AnnotateCellTypes {
        /// The input layer.
        layer: String,
        /// The model, CellTypist's arguments and the columns written.
        params: AnnotateCellTypes,
    },
    /// Each cell's label by its nearest cells in an annotated reference store, from `layer`
    /// projected into the reference's PCA (issue #88).
    TransferLabels {
        /// The input layer.
        layer: String,
        /// The reference, the search and the names written.
        params: TransferLabels,
    },
    /// The means of two layers over each cell's neighbours, as two layers (issue #90).
    VelocityMoments {
        /// The layers read, the graph and the layers written.
        params: VelocityMoments,
    },
    /// RNA velocities of the steady-state model from two layers of moments (issue #90).
    Velocity {
        /// The layers read, scVelo's arguments and the layer written.
        params: Velocity,
    },
    /// The counts of `layer` less the ambient ones, as layer `into` (issue #39).
    RemoveAmbient {
        /// The input layer (counts).
        layer: String,
        /// The output layer.
        into: String,
        /// The profile, the clusters, the contamination and the column written.
        params: AmbientRna,
    },
}

/// `pca`'s feature set as JSON: the expression's entries ([`ExprJson`]), as the plan JSON
/// writes it.
pub(crate) mod feature_set_json {
    use cytoplex_core::{ExprJson, FeatureExpr};
    use serde::{Deserialize, Deserializer, Serialize, Serializer, de::Error};

    pub(crate) fn serialize<S: Serializer>(
        features: &Option<FeatureExpr>,
        serializer: S,
    ) -> Result<S::Ok, S::Error> {
        features
            .as_ref()
            .map(ExprJson::from_expr)
            .serialize(serializer)
    }

    pub(crate) fn deserialize<'de, D: Deserializer<'de>>(
        deserializer: D,
    ) -> Result<Option<FeatureExpr>, D::Error> {
        Option::<ExprJson>::deserialize(deserializer)?
            .map(|features| features.to_expr("pca, features").map_err(D::Error::custom))
            .transpose()
    }
}

/// A step that needs statistics over all cells before it outputs anything.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CrossCell {
    op: CrossCellOp,
}

impl CrossCell {
    /// The operation and its parameters.
    pub fn op(&self) -> &CrossCellOp {
        &self.op
    }
}

/// The components of a PCA without `n_components`, where the data has enough (scanpy's
/// `settings.N_PCS`).
const PCA_DEFAULT_COMPONENTS: u64 = 50;

/// The components a PCA computes where `limit` is the smaller of the cells and the features
/// it is computed over: `n_components`, or scanpy's default, 50 or one less than `limit`
/// if that is 50 or less (issue #66). At least 1, which scanpy refuses for a `limit` of 1.
pub fn pca_components(n_components: Option<u64>, limit: u64) -> u64 {
    n_components.unwrap_or(if limit > PCA_DEFAULT_COMPONENTS {
        PCA_DEFAULT_COMPONENTS
    } else {
        limit.saturating_sub(1).max(1)
    })
}

/// The most cells or features that can reach a step with input `schema`, whichever is
/// fewer.
pub(crate) fn pca_limit(schema: &PlanSchema) -> u64 {
    schema
        .axis_len_bound(Axis::Cells)
        .min(schema.axis_len_bound(Axis::Features))
}

/// The name of the feature embedding a PCA into `into` writes its loadings to.
pub fn loadings_name(into: &str) -> String {
    format!("{into}_loadings")
}

/// The feature column `highly_variable_genes` flags the highly variable genes in, which
/// `pca(features="auto")` uses when the plan has it.
pub const HIGHLY_VARIABLE: &str = "highly_variable";

/// The feature columns `highly_variable_genes` writes, in order, with their dtypes, each
/// marked as computed from the cells (`from_cells`, format.md §8, issue #16).
pub fn hvg_columns(flavor: HvgFlavor, batched: bool) -> Vec<ColumnSchema> {
    let float = |name: &str| ColumnSchema::new(name, ColumnDtype::Float64);
    let mut columns = vec![ColumnSchema::new(HIGHLY_VARIABLE, ColumnDtype::Boolean)];
    match flavor {
        HvgFlavor::Seurat | HvgFlavor::CellRanger => {
            columns.extend([
                float("means"),
                float("dispersions"),
                float("dispersions_norm"),
            ]);
        }
        HvgFlavor::SeuratV3 => {
            columns.extend([
                float("highly_variable_rank"),
                float("means"),
                float("variances"),
                float("variances_norm"),
            ]);
        }
        HvgFlavor::PearsonResiduals => {
            columns.extend([
                float("highly_variable_rank"),
                float("means"),
                float("variances"),
                float("residual_variances"),
            ]);
        }
    }
    if batched {
        columns.push(ColumnSchema::new(
            "highly_variable_nbatches",
            ColumnDtype::Int64,
        ));
        if flavor != HvgFlavor::SeuratV3 {
            columns.push(ColumnSchema::new(
                "highly_variable_intersection",
                ColumnDtype::Boolean,
            ));
        }
    }
    columns
        .into_iter()
        .map(ColumnSchema::computed_from_cells)
        .collect()
}

impl LogicalNode for CrossCell {
    fn name(&self) -> &'static str {
        match self.op {
            CrossCellOp::Scale { .. } => "SCALE",
            CrossCellOp::HighlyVariableGenes { .. } => "HIGHLY_VARIABLE_GENES",
            CrossCellOp::Pca { .. } => "PCA",
            CrossCellOp::Tfidf { .. } => "TFIDF",
            CrossCellOp::NormalizeClr { .. } => "NORMALIZE_CLR",
            CrossCellOp::NormalizeDsb { .. } => "NORMALIZE_DSB",
            CrossCellOp::DownsampleCounts { .. } => "DOWNSAMPLE_COUNTS",
            CrossCellOp::Lsi { .. } => "LSI",
            CrossCellOp::Scrublet { .. } => "SCRUBLET",
            CrossCellOp::ScoreGenes { ref params, .. } if params.cell_cycle.is_some() => {
                "SCORE_GENES_CELL_CYCLE"
            }
            CrossCellOp::ScoreGenes { .. } => "SCORE_GENES",
            CrossCellOp::ScoreGeneSets { .. } => "SCORE_GENE_SETS",
            CrossCellOp::AnnotateCellTypes { .. } => "ANNOTATE_CELL_TYPES",
            CrossCellOp::TransferLabels { .. } => "TRANSFER_LABELS",
            CrossCellOp::RemoveAmbient { .. } => "REMOVE_AMBIENT",
            CrossCellOp::VelocityMoments { .. } => "VELOCITY_MOMENTS",
            CrossCellOp::Velocity { .. } => "VELOCITY",
            CrossCellOp::NormalizePearsonResiduals { .. } => "NORMALIZE_PEARSON_RESIDUALS",
            CrossCellOp::RegressOut { .. } => "REGRESS_OUT",
        }
    }

    fn method(&self) -> &'static str {
        match self.op {
            CrossCellOp::Scale { .. } => "scale",
            CrossCellOp::HighlyVariableGenes { .. } => "highly_variable_genes",
            CrossCellOp::Pca { .. } => "pca",
            CrossCellOp::Tfidf { .. } => "tfidf",
            CrossCellOp::NormalizeClr { .. } => "normalize_clr",
            CrossCellOp::NormalizeDsb { .. } => "normalize_dsb",
            CrossCellOp::DownsampleCounts { .. } => "downsample_counts",
            CrossCellOp::Lsi { .. } => "lsi",
            CrossCellOp::Scrublet { .. } => "scrublet",
            CrossCellOp::ScoreGenes { .. } => "score_genes",
            CrossCellOp::ScoreGeneSets { .. } => "score_gene_sets",
            CrossCellOp::AnnotateCellTypes { .. } => "annotate_cell_types",
            CrossCellOp::TransferLabels { .. } => "transfer_labels",
            CrossCellOp::RemoveAmbient { .. } => "remove_ambient",
            CrossCellOp::VelocityMoments { .. } => "velocity_moments",
            CrossCellOp::Velocity { .. } => "velocity",
            CrossCellOp::NormalizePearsonResiduals { .. } => "normalize_pearson_residuals",
            CrossCellOp::RegressOut { .. } => "regress_out",
        }
    }

    fn changes_axis(&self) -> Option<Axis> {
        None
    }

    fn cell_scope(&self) -> CellScope {
        match self.op {
            CrossCellOp::DownsampleCounts {
                target: CountTarget::PerCell(_),
                ..
            }
            | CrossCellOp::NormalizeClr {
                per: ClrPer::Cell, ..
            }
            | CrossCellOp::NormalizeDsb {
                params: Dsb { denoise: false, .. },
                ..
            } => CellScope::PerCell,
            _ => CellScope::CrossCell,
        }
    }

    fn describe(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.op {
            CrossCellOp::Scale {
                layer,
                into,
                zero_center,
                max_value,
            } => {
                write!(formatter, "{layer:?} -> {into:?} zero_center={zero_center}")?;
                if let Some(max_value) = max_value {
                    write!(formatter, " max_value={max_value}")?;
                }
                Ok(())
            }
            CrossCellOp::HighlyVariableGenes {
                layer,
                flavor,
                n_top_genes,
                batch_key,
                residuals,
            } => {
                write!(formatter, "{layer:?} flavor={}", flavor.name())?;
                if let Some(n_top_genes) = n_top_genes {
                    write!(formatter, " n_top_genes={n_top_genes}")?;
                }
                if let Some(batch_key) = batch_key {
                    write!(formatter, " batch_key={batch_key:?}")?;
                }
                if let Some(residuals) = residuals {
                    write!(formatter, " {residuals}")?;
                }
                Ok(())
            }
            CrossCellOp::NormalizePearsonResiduals {
                layer,
                into,
                residuals,
            } => write!(formatter, "{layer:?} -> {into:?} {residuals}"),
            CrossCellOp::RegressOut {
                layer,
                into,
                regressors,
            } => write!(formatter, "{layer:?} -> {into:?} {regressors}"),
            CrossCellOp::Pca {
                layer,
                into,
                n_components,
                seed,
                features,
            } => {
                write!(formatter, "{layer:?} -> {into:?} n_components=")?;
                match n_components {
                    Some(n_components) => write!(formatter, "{n_components}")?,
                    None => formatter.write_str("auto")?,
                }
                write!(formatter, " seed={seed}")?;
                if let Some(features) = features {
                    write!(formatter, " features={features}")?;
                }
                Ok(())
            }
            CrossCellOp::Tfidf {
                layer,
                into,
                weights,
            } => write!(formatter, "{layer:?} -> {into:?} {weights}"),
            CrossCellOp::NormalizeClr { layer, into, per } => {
                write!(formatter, "{layer:?} -> {into:?} {per}")
            }
            CrossCellOp::NormalizeDsb {
                layer,
                into,
                params,
            } => write!(formatter, "{layer:?} -> {into:?} {params}"),
            CrossCellOp::DownsampleCounts {
                layer,
                into,
                target,
                seed,
            } => write!(formatter, "{layer:?} -> {into:?} {target} seed={seed}"),
            CrossCellOp::Lsi {
                layer,
                into,
                n_components,
                seed,
                output,
            } => {
                write!(formatter, "{layer:?} -> {into:?} n_components=")?;
                match n_components {
                    Some(n_components) => write!(formatter, "{n_components}")?,
                    None => formatter.write_str("auto")?,
                }
                write!(
                    formatter,
                    " seed={seed} scale_embeddings={} drop_first={}",
                    output.scale_embeddings, output.drop_first
                )
            }
            CrossCellOp::VelocityMoments { params } => write!(formatter, "{params}"),
            CrossCellOp::Velocity { params } => write!(formatter, "{params}"),
            CrossCellOp::Scrublet { layer, params } => write!(formatter, "{layer:?} {params}"),
            CrossCellOp::ScoreGenes { layer, params } => write!(formatter, "{layer:?} {params}"),
            CrossCellOp::ScoreGeneSets { layer, params } => write!(formatter, "{layer:?} {params}"),
            CrossCellOp::AnnotateCellTypes { layer, params } => {
                write!(formatter, "{layer:?} {params}")
            }
            CrossCellOp::TransferLabels { layer, params } => {
                write!(formatter, "{layer:?} {params}")
            }
            CrossCellOp::RemoveAmbient {
                layer,
                into,
                params,
            } => write!(formatter, "{layer:?} -> {into:?} {params}"),
        }
    }
}

/// `input` with the cell embedding `into` and its loadings, `width` components each.
fn with_decomposition(input: &PlanSchema, into: &str, width: u64) -> PlanSchema {
    let embedding = |name: String, axis: Axis| EmbeddingSchema {
        name,
        axis,
        width,
        dtype: FloatDtype::Float32,
    };
    input
        .clone()
        .with_embedding(embedding(into.to_owned(), Axis::Cells))
        .with_embedding(embedding(loadings_name(into), Axis::Features))
}

/// `input` with `columns` added to (or replaced in) its cell table.
fn with_cell_columns(
    input: &PlanSchema,
    columns: impl IntoIterator<Item = ColumnSchema>,
) -> PlanSchema {
    columns.into_iter().fold(input.clone(), |schema, column| {
        schema.with_column(Axis::Cells, column)
    })
}

impl Transform for CrossCell {
    fn output_schema(&self, input: &PlanSchema) -> PlanSchema {
        match &self.op {
            CrossCellOp::Scale {
                layer,
                into,
                zero_center,
                ..
            } => {
                let (nnz, exact) = if *zero_center {
                    let bound = input
                        .axis_len_bound(Axis::Cells)
                        .saturating_mul(input.axis_len_bound(Axis::Features));
                    // A bound: a value equal to its feature's mean scales to 0.
                    (bound, false)
                } else {
                    let source = SparseMember::Layer(layer.clone());
                    let nnz = input.layer(layer).map_or(0, |layer| layer.nnz);
                    (nnz, input.nnz_is_exact(&source))
                };
                let layer = LayerSchema {
                    name: into.clone(),
                    dtype: LayerDtype::Float32,
                    nnz,
                };
                input.clone().with_layer(layer, exact)
            }
            CrossCellOp::Tfidf { layer, into, .. }
            | CrossCellOp::NormalizeClr { layer, into, .. } => {
                let source = SparseMember::Layer(layer.clone());
                let nnz = input.layer(layer).map_or(0, |layer| layer.nnz);
                let exact = input.nnz_is_exact(&source);
                let layer = LayerSchema {
                    name: into.clone(),
                    dtype: LayerDtype::Float32,
                    nnz,
                };
                input.clone().with_layer(layer, exact)
            }
            CrossCellOp::DownsampleCounts {
                layer,
                into,
                target,
                ..
            } => {
                let nnz = input.layer(layer).map_or(0, |layer| layer.nnz);
                let layer = LayerSchema {
                    name: into.clone(),
                    dtype: LayerDtype::Uint32,
                    nnz: nnz.min(target.most_counts(input.axis_len_bound(Axis::Cells))),
                };
                input.clone().with_layer(layer, false)
            }
            CrossCellOp::NormalizePearsonResiduals { into, .. }
            | CrossCellOp::NormalizeDsb { into, .. }
            | CrossCellOp::RegressOut { into, .. } => {
                let layer = LayerSchema {
                    name: into.clone(),
                    dtype: LayerDtype::Float32,
                    // A bound: a feature without counts, or one explained in full, has none.
                    nnz: input
                        .axis_len_bound(Axis::Cells)
                        .saturating_mul(input.axis_len_bound(Axis::Features)),
                };
                input.clone().with_layer(layer, false)
            }
            CrossCellOp::HighlyVariableGenes {
                flavor, batch_key, ..
            } => hvg_columns(*flavor, batch_key.is_some())
                .into_iter()
                .fold(input.clone(), |schema, column| {
                    schema.with_column(Axis::Features, column)
                }),
            CrossCellOp::Pca {
                into, n_components, ..
            } => {
                // A bound for the default, as the cells and features are: a filter, a
                // feature set or an aggregate may leave fewer.
                let width = pca_components(*n_components, pca_limit(input));
                with_decomposition(input, into, width)
            }
            CrossCellOp::Lsi {
                into,
                n_components,
                output,
                ..
            } => {
                let width = pca_components(*n_components, pca_limit(input));
                with_decomposition(input, into, width.saturating_sub(output.dropped()))
            }
            CrossCellOp::VelocityMoments { params } => params.output_schema(input),
            CrossCellOp::Velocity { params } => params.output_schema(input),
            CrossCellOp::Scrublet { params, .. } => with_cell_columns(input, params.columns()),
            CrossCellOp::ScoreGenes { params, .. } => with_cell_columns(input, params.columns()),
            CrossCellOp::ScoreGeneSets { params, .. } => with_cell_columns(input, params.columns()),
            CrossCellOp::AnnotateCellTypes { params, .. } => {
                with_cell_columns(input, params.columns())
            }
            CrossCellOp::TransferLabels { params, .. } => {
                with_cell_columns(input, params.columns()).with_embedding(params.embedding())
            }
            CrossCellOp::RemoveAmbient {
                layer,
                into,
                params,
            } => {
                let layer = LayerSchema {
                    name: into.clone(),
                    dtype: LayerDtype::Float32,
                    // A bound: a count that is all ambient is not stored.
                    nnz: input.layer(layer).map_or(0, |layer| layer.nnz),
                };
                with_cell_columns(input, params.columns()).with_layer(layer, false)
            }
        }
    }

    fn writes_layer(&self) -> Option<&str> {
        match &self.op {
            CrossCellOp::Scale { into, .. }
            | CrossCellOp::NormalizePearsonResiduals { into, .. }
            | CrossCellOp::DownsampleCounts { into, .. }
            | CrossCellOp::RegressOut { into, .. }
            | CrossCellOp::RemoveAmbient { into, .. }
            | CrossCellOp::Tfidf { into, .. }
            | CrossCellOp::NormalizeClr { into, .. }
            | CrossCellOp::NormalizeDsb { into, .. } => Some(into),
            // `writes_side_layers`.
            CrossCellOp::VelocityMoments { .. }
            | CrossCellOp::Velocity { .. }
            | CrossCellOp::HighlyVariableGenes { .. }
            | CrossCellOp::Pca { .. }
            | CrossCellOp::Lsi { .. }
            | CrossCellOp::Scrublet { .. }
            | CrossCellOp::ScoreGenes { .. }
            | CrossCellOp::ScoreGeneSets { .. }
            | CrossCellOp::AnnotateCellTypes { .. }
            | CrossCellOp::TransferLabels { .. } => None,
        }
    }

    fn writes_side_layers(&self) -> Vec<&str> {
        match &self.op {
            CrossCellOp::VelocityMoments { params } => params.layers_into().to_vec(),
            CrossCellOp::Velocity { params } => vec![&params.into],
            _ => Vec::new(),
        }
    }

    fn writes_representation(&self) -> Option<&str> {
        match &self.op {
            CrossCellOp::Pca { into, .. } | CrossCellOp::Lsi { into, .. } => Some(into),
            CrossCellOp::Scale { .. }
            | CrossCellOp::Tfidf { .. }
            | CrossCellOp::NormalizeClr { .. }
            | CrossCellOp::NormalizeDsb { .. }
            | CrossCellOp::DownsampleCounts { .. }
            | CrossCellOp::NormalizePearsonResiduals { .. }
            | CrossCellOp::RegressOut { .. }
            | CrossCellOp::HighlyVariableGenes { .. }
            | CrossCellOp::Scrublet { .. }
            | CrossCellOp::ScoreGenes { .. }
            | CrossCellOp::RemoveAmbient { .. }
            | CrossCellOp::VelocityMoments { .. }
            | CrossCellOp::Velocity { .. }
            | CrossCellOp::ScoreGeneSets { .. }
            | CrossCellOp::AnnotateCellTypes { .. }
            | CrossCellOp::TransferLabels { .. } => None,
        }
    }
}

impl Plan {
    /// This plan with each feature of `layer` (or the default layer) z-scored into layer
    /// `into`: centred when `zero_center` (dense), then clipped to `max_value` if set.
    ///
    /// # Errors
    /// `CP-E109` for a layer not in the plan; `CP-E211` for no layer and no default
    /// layer; `CP-E215` for a `max_value` that is not a positive finite number or an
    /// `into` that breaks format.md §2.1 or differs from a layer of the plan only in
    /// case; `CP-E216` if this plan ends in a sink.
    pub fn scale(
        self: &Arc<Self>,
        layer: Option<&str>,
        into: &str,
        zero_center: bool,
        max_value: Option<f64>,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.check_open("scale")?;
        let layer = self.input_layer("scale", layer)?;
        self.check_member_name("scale", "into", into, MemberGroup::Layers, into)?;
        if let Some(max_value) = max_value {
            Self::check_positive("scale", "max_value", max_value)?;
        }
        self.cross_cell(CrossCellOp::Scale {
            layer,
            into: into.to_owned(),
            zero_center,
            max_value,
        })
    }

    /// This plan with the highly variable genes of `layer` (or the default layer)
    /// flagged in new feature columns (see the module doc for which); flavour
    /// `pearson_residuals` with its default null model.
    ///
    /// # Errors
    /// `CP-E109` and `CP-E211` for the layer as [`Plan::scale`]; `CP-E215` for
    /// `n_top_genes = 0`; any error of [`Plan::resolve`] for
    /// `cell_column(batch_key)`; `CP-E216` if this plan ends in a sink.
    pub fn highly_variable_genes(
        self: &Arc<Self>,
        layer: Option<&str>,
        flavor: HvgFlavor,
        n_top_genes: Option<u64>,
        batch_key: Option<&str>,
    ) -> Result<Arc<Self>, CytoplexError> {
        let residuals = (flavor == HvgFlavor::PearsonResiduals).then(PearsonResiduals::default);
        self.highly_variable_genes_of(layer, flavor, n_top_genes, batch_key, residuals)
    }

    /// [`Plan::highly_variable_genes`] with the null model of flavour `pearson_residuals`.
    ///
    /// # Errors
    /// Those of [`Plan::highly_variable_genes`]; `CP-E215` for `residuals` with another
    /// flavour, and for `pearson_residuals` without `n_top_genes` (scanpy requires it too).
    pub fn highly_variable_genes_of(
        self: &Arc<Self>,
        layer: Option<&str>,
        flavor: HvgFlavor,
        n_top_genes: Option<u64>,
        batch_key: Option<&str>,
        residuals: Option<PearsonResiduals>,
    ) -> Result<Arc<Self>, CytoplexError> {
        let method = "highly_variable_genes";
        self.check_open(method)?;
        let is_pearson = flavor == HvgFlavor::PearsonResiduals;
        if !is_pearson && let Some(residuals) = residuals {
            let (parameter, value) = match residuals.clip {
                Some(clip) => ("clip", clip),
                None => ("theta", residuals.theta),
            };
            return Err(Self::invalid_argument(
                method,
                parameter,
                &value.to_string(),
                &format!("flavor '{}' does not use it", flavor.name()),
                "flavor='pearson_residuals' with theta or clip, or neither of them",
            ));
        }
        if is_pearson && n_top_genes.is_none() {
            return Err(Self::invalid_argument(
                method,
                "n_top_genes",
                "None",
                "flavor 'pearson_residuals' ranks the features and has no cutoff",
                "a positive int, such as 2000",
            ));
        }
        let residuals = is_pearson.then(|| residuals.unwrap_or_default());
        let layer = self.input_layer(method, layer)?;
        if n_top_genes == Some(0) {
            return Err(Self::invalid_argument(
                method,
                "n_top_genes",
                "0",
                "no feature would be flagged",
                "a positive int, or None for the flavour's cutoffs",
            ));
        }
        let batch_key = match batch_key {
            Some(name) => {
                let resolved = self.resolve(&CellExpr::column(name))?;
                match resolved.node().as_ref() {
                    ExprNode::Source(Source::Column { name }) => Some(name.clone()),
                    _ => Some(name.to_owned()),
                }
            }
            None => None,
        };
        self.cross_cell(CrossCellOp::HighlyVariableGenes {
            layer,
            flavor,
            n_top_genes,
            batch_key,
            residuals,
        })
    }

    /// This plan with `n_components` principal components of `layer` (or the default
    /// layer) as the cell embedding `into`, and their loadings as the feature embedding
    /// `<into>_loadings`. `None` components is [`pca_components`]' default for the cells
    /// and features that reach the step, known when the plan runs (issue #66). `seed` is
    /// required (R7). With `features` (scanpy's `mask_var`) the components are computed
    /// over the features where it is true (false and null leave a feature out), as
    /// `filter_features(features)` before the PCA would, but the plan keeps every feature:
    /// a feature outside the set has loadings of 0. It is resolved against this plan now
    /// (R6).
    ///
    /// # Errors
    /// `CP-E109` and `CP-E211` for the layer as [`Plan::scale`]; `CP-E215` for
    /// `n_components` of 0 or above the plan's bound of `min(n_cells, n_features)`, or an
    /// `into` such that `into` or `<into>_loadings` breaks format.md §2.1 or differs
    /// from an embedding of the plan only in case; any error of [`Plan::resolve`] for
    /// `features`, and `CP-E205` if it is not a boolean expression on feature-table columns
    /// alone; `CP-E216` if this plan ends in a sink.
    pub fn pca(
        self: &Arc<Self>,
        layer: Option<&str>,
        into: &str,
        n_components: impl Into<Option<u64>>,
        seed: u64,
        features: Option<&FeatureExpr>,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.check_open("pca")?;
        let layer = self.input_layer("pca", layer)?;
        let features = match features {
            Some(features) => Some(self.resolve_feature_set("pca", features)?),
            None => None,
        };
        let n_components = n_components.into();
        self.check_decomposition("pca", into, n_components)?;
        self.cross_cell(CrossCellOp::Pca {
            layer,
            into: into.to_owned(),
            n_components,
            seed,
            features,
        })
    }

    /// Check the names `method` (`pca`, `lsi`) writes for `into`, and `n_components`
    /// against the most cells and features that can reach it.
    ///
    /// # Errors
    /// `CP-E215` for either.
    pub(crate) fn check_decomposition(
        &self,
        method: &str,
        into: &str,
        n_components: Option<u64>,
    ) -> Result<(), CytoplexError> {
        for name in [into.to_owned(), loadings_name(into)] {
            self.check_member_name(method, "into", into, MemberGroup::Embeddings, &name)?;
        }
        let limit = pca_limit(self.output_schema());
        let most = pca_components(n_components, limit);
        if most == 0 || most > limit {
            let problem = if most == 0 {
                "at least one component is needed".to_owned()
            } else {
                format!(
                    "the plan has at most {limit} cells or features, the most components it has"
                )
            };
            return Err(Self::invalid_argument(
                method,
                "n_components",
                &n_components.map_or_else(|| "None".to_owned(), |n| n.to_string()),
                &problem,
                &format!("an int from 1 to {limit}"),
            ));
        }
        Ok(())
    }

    /// The features `pca(features="auto")` stands for on this plan, scanpy's default
    /// `mask_var` (issue #73): `feature_column("highly_variable")` when the plan's feature
    /// table has that column at this step, else `None` (every feature). Resolved when the
    /// step is built and passed to [`Plan::pca`] as if typed, so `explain` and the plan
    /// JSON show it, and a saved plan replays the same features whatever the feature
    /// columns are then. A column of a `highly_variable_genes` step that an `aggregate`
    /// left out is not found (#16).
    pub fn pca_auto_features(&self) -> Option<FeatureExpr> {
        let columns = &self.schema().features.columns;
        columns
            .iter()
            .any(|column| column.name == HIGHLY_VARIABLE)
            .then(|| FeatureExpr::column(HIGHLY_VARIABLE))
    }

    /// This plan with Scrublet's doublet scores and calls of the counts in `layer` (or
    /// the default layer) as the cell columns `params.score_into` (`Float64`) and
    /// `params.predicted_into` (`Boolean`), each batch of `params.batch_key` scored on
    /// its own cells. `params.seed` is required (R7).
    ///
    /// # Errors
    /// `CP-E109` and `CP-E211` for the layer as [`Plan::scale`]; any error of
    /// [`Plan::resolve`] for `cell_column(batch_key)`; `CP-E215` for a
    /// `sim_doublet_ratio` that is not positive and finite, an `expected_doublet_rate`
    /// outside `(0, 1)`, a `stdev_doublet_rate` that is negative or not finite,
    /// `n_prin_comps` or `n_neighbors` of 0, a `threshold` that is not finite, or column
    /// names that break format.md §5.6, are reserved or are the same; `CP-E216` if this
    /// plan ends in a sink.
    pub fn scrublet(
        self: &Arc<Self>,
        layer: Option<&str>,
        params: Scrublet,
    ) -> Result<Arc<Self>, CytoplexError> {
        let method = "scrublet";
        self.check_open(method)?;
        let layer = self.input_layer(method, layer)?;
        let mut params = params;
        if let Some(name) = &params.batch_key {
            let resolved = self.resolve(&CellExpr::column(name))?;
            if let ExprNode::Source(Source::Column { name }) = resolved.node().as_ref() {
                params.batch_key = Some(name.clone());
            }
        }
        Self::check_positive(method, "sim_doublet_ratio", params.sim_doublet_ratio)?;
        let rate = params.expected_doublet_rate;
        if !(rate > 0.0 && rate < 1.0) {
            return Err(Self::invalid_argument(
                method,
                "expected_doublet_rate",
                &rate.to_string(),
                "it is a fraction of the cells, strictly between 0 and 1",
                "a float in (0, 1)",
            ));
        }
        let stdev = params.stdev_doublet_rate;
        if !(stdev.is_finite() && stdev >= 0.0) {
            return Err(Self::invalid_argument(
                method,
                "stdev_doublet_rate",
                &stdev.to_string(),
                "it is not a non-negative finite number",
                "a finite float of at least 0",
            ));
        }
        for (parameter, value) in [
            ("n_prin_comps", Some(params.n_prin_comps)),
            ("n_neighbors", params.n_neighbors),
        ] {
            if value == Some(0) {
                return Err(Self::invalid_argument(
                    method,
                    parameter,
                    "0",
                    "it must be at least 1",
                    if parameter == "n_neighbors" {
                        "a positive int, or None for round(0.5 * sqrt(n_cells))"
                    } else {
                        "a positive int"
                    },
                ));
            }
        }
        if let Some(threshold) = params.threshold
            && !threshold.is_finite()
        {
            return Err(Self::invalid_argument(
                method,
                "threshold",
                &threshold.to_string(),
                "it is not finite",
                "a finite float, or None for the automatic threshold",
            ));
        }
        Self::check_column_name(method, "into", Axis::Cells, &params.score_into)?;
        Self::check_column_name(method, "into", Axis::Cells, &params.predicted_into)?;
        if params.score_into == params.predicted_into {
            return Err(Self::invalid_argument(
                method,
                "into",
                &format!("({:?}, {:?})", params.score_into, params.predicted_into),
                "the score and the call need two different columns",
                "two different cell column names",
            ));
        }
        self.cross_cell(CrossCellOp::Scrublet { layer, params })
    }

    pub(crate) fn cross_cell(
        self: &Arc<Self>,
        op: CrossCellOp,
    ) -> Result<Arc<Self>, CytoplexError> {
        Ok(self.extend(CrossCell { op }, Self::CrossCell))
    }
}
