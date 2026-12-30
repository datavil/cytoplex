//! Labels taken over from an annotated reference store (issue #88): the parameters of
//! `transfer_labels`, scanpy's `tl.ingest`.
//!
//! Does: name the reference by its path and hold what the plan was built on (its label's
//! categories, the shape of its embedding, the layer and scaling its PCA was computed on,
//! the features that PCA uses: [`LabelReference`]); find that layer in the plan that wrote
//! the reference ([`OriginSearch`]); check the arguments, the share of the
//! reference's features this plan has ([`LabelReference::check_overlap`]) and the names of
//! the cell columns and the cell embedding written. A cross-cell step (`CrossCellOp`): one
//! pass over the layer projects the cells, then their neighbours among the reference's
//! cells vote.
//! Does not: read the reference (cytoplex-exec's `transfer_reference.rs`), project cells or
//! search neighbours (its `transfer_labels.rs`).

use std::collections::{BTreeSet, HashSet};
use std::fmt;
use std::sync::Arc;

use cytoplex_core::{Axis, ColumnDtype, ColumnSchema, EmbeddingSchema, FileStamp, FloatDtype};
use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::clr::ClrPer;
use crate::cross_cell::CrossCellOp;
use crate::dsb::Dsb;
use crate::members::{Member, node_writes};
use crate::names::MemberGroup;
use crate::neighbors::Metric;
use crate::plan::Plan;
use crate::scan::StoreVersion;
use crate::select_features::quoted;

const METHOD: &str = "transfer_labels";

/// How the reference's `scale` was called: its PCA was computed on the scaled values.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ReferenceScaling {
    /// Whether each feature's mean was subtracted.
    pub zero_center: bool,
    /// The clip, if there was one.
    pub max_value: Option<f64>,
}

/// An annotated store and what a plan that takes its labels was built on. A run reads the
/// store again, and refuses one that differs from this.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LabelReference {
    /// The store's path, as given.
    pub path: String,
    /// Its cells.
    pub n_cells: u64,
    /// Its features.
    pub n_features: u64,
    /// The cell column of labels.
    pub label: String,
    /// The label's categories, in order.
    pub categories: Vec<String>,
    /// The cell embedding of its PCA.
    pub embedding: String,
    /// The feature embedding of that PCA's loadings.
    pub loadings: String,
    /// The components of both.
    pub width: u64,
    /// The layer the PCA was computed on, or the one its `scale` read.
    pub layer: String,
    /// The scaling between that layer and the PCA, if there was one.
    pub scaling: Option<ReferenceScaling>,
    /// The IDs of the features the PCA uses: those with a loading other than 0.
    pub features: Vec<String>,
    /// The stored values of the layer's largest cell block, for the estimate.
    pub largest_block: u64,
    /// Which version of the store this describes, in memory only.
    #[serde(skip)]
    pub(crate) version: StoreVersion,
}

impl LabelReference {
    /// What the store at `path`, of `n_cells` cells and `n_features` features, holds: its
    /// label column and categories; its embedding, the loadings and their components; the
    /// layer and scaling of its PCA and the features that PCA uses; and the stored values of
    /// the layer's largest cell block.
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        path: String,
        n_cells: u64,
        n_features: u64,
        (label, categories): (String, Vec<String>),
        (embedding, loadings, width): (String, String, u64),
        (layer, scaling): (String, Option<ReferenceScaling>),
        features: Vec<String>,
        largest_block: u64,
    ) -> Self {
        Self {
            path,
            n_cells,
            n_features,
            label,
            categories,
            embedding,
            loadings,
            width,
            layer,
            scaling,
            features,
            largest_block,
            version: StoreVersion::default(),
        }
    }

    /// This reference read from the store's version `stamp`.
    #[must_use]
    pub fn with_version(self, stamp: FileStamp) -> Self {
        self.version.get_or(|| Some(stamp));
        self
    }

    /// The version of the store it was read from, or for a plan that says none (from its
    /// JSON) what `now` gives the first time it is asked.
    pub fn version(&self, now: impl FnOnce() -> Option<FileStamp>) -> Option<FileStamp> {
        self.version.get_or(now)
    }

    /// How many of its features are `present`, or `CP-E224` for a share below
    /// `min_overlap` or none at all.
    ///
    /// # Errors
    /// `CP-E224`.
    pub fn check_overlap(
        &self,
        min_overlap: f64,
        present: impl Fn(&str) -> bool,
    ) -> Result<u64, CytoplexError> {
        let missing: Vec<&str> = (self.features.iter())
            .map(String::as_str)
            .filter(|id| !present(id))
            .collect();
        let found = self.features.len() - missing.len();
        if found > 0 && found as f64 >= min_overlap * self.features.len() as f64 {
            return Ok(found as u64);
        }
        let mut names = missing[..missing.len().min(3)].join("', '");
        if missing.len() > 3 {
            names.push_str("', ...");
        } else {
            names.push('\'');
        }
        Err(CytoplexError::ReferenceOverlap {
            reference: self.path.clone(),
            found: found as u64,
            features: self.features.len() as u64,
            min_overlap: min_overlap.to_string(),
            missing: format!("'{names}"),
        })
    }

    /// Why its parts do not fit each other, if they do not (text cytoplex did not write).
    fn problem(&self) -> Option<&'static str> {
        let distinct = |names: &[String]| {
            let mut seen = HashSet::with_capacity(names.len());
            names.iter().all(|name| seen.insert(name))
        };
        if self.n_cells == 0 || self.width == 0 || self.features.is_empty() {
            Some("it has no cells, components or features")
        } else if self.categories.is_empty() {
            Some("its label has no categories")
        } else if !distinct(&self.categories) || !distinct(&self.features) {
            Some("it has a category or a feature twice")
        } else {
            None
        }
    }
}

/// Without its features: a reference has thousands.
impl fmt::Debug for LabelReference {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "LabelReference({}, {} cells, {} features)",
            quoted(&self.path),
            self.n_cells,
            self.features.len()
        )
    }
}

/// The parameters of [`Plan::transfer_labels`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TransferLabels {
    /// The annotated store.
    pub reference: Arc<LabelReference>,
    /// The reference cells that vote on each cell's label.
    pub n_neighbors: u64,
    /// How many leading components the search uses; `None` for all.
    pub n_components: Option<u64>,
    /// The distance.
    pub metric: Metric,
    /// The least share of the reference's features the plan must have.
    pub min_overlap: f64,
    /// The cell column of labels.
    pub into: String,
    /// The cell embedding of the projected cells.
    pub embedding_into: String,
    /// How many of the reference's features the plan has; set by [`Plan::transfer_labels`].
    pub n_present: u64,
}

impl TransferLabels {
    /// scanpy's defaults over `reference`, written to its names.
    pub fn new(reference: Arc<LabelReference>) -> Self {
        Self {
            n_neighbors: 15,
            n_components: None,
            metric: Metric::Euclidean,
            min_overlap: 0.8,
            into: reference.label.clone(),
            embedding_into: reference.embedding.clone(),
            n_present: 0,
            reference,
        }
    }

    /// The cell column of the share of the neighbours that have the label.
    pub fn confidence_into(&self) -> String {
        format!("{}_confidence", self.into)
    }

    /// The cell columns written: the labels and their confidence.
    pub fn columns(&self) -> [ColumnSchema; 2] {
        let labels = ColumnDtype::Enum {
            n_categories: Some(self.reference.categories.len() as u64),
            ordered: false,
        };
        [
            ColumnSchema::new(self.into.clone(), labels),
            ColumnSchema::new(self.confidence_into(), ColumnDtype::Float32),
        ]
    }

    /// The cell embedding written.
    pub fn embedding(&self) -> EmbeddingSchema {
        EmbeddingSchema {
            name: self.embedding_into.clone(),
            axis: Axis::Cells,
            width: self.reference.width,
            dtype: FloatDtype::Float32,
        }
    }
}

impl fmt::Display for TransferLabels {
    /// The arguments as `explain` prints them.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let reference = &self.reference;
        write!(
            formatter,
            "-> {:?} reference={:?} label={:?} embedding={:?} n_neighbors={}",
            self.into, reference.path, reference.label, reference.embedding, self.n_neighbors
        )?;
        if let Some(n_components) = self.n_components {
            write!(formatter, " n_components={n_components}")?;
        }
        write!(
            formatter,
            " metric={:?} scaled={} features={}/{}",
            self.metric,
            reference.scaling.is_some(),
            self.n_present,
            reference.features.len()
        )
    }
}

/// The layer an embedding was computed from ([`OriginSearch`]).
#[derive(Debug, Clone, PartialEq)]
pub struct EmbeddingInput {
    /// The layer the PCA read, or the one its `scale` read.
    pub layer: String,
    /// The scaling between them.
    pub scaling: Option<ReferenceScaling>,
}

/// What the PCA behind a cell embedding was computed from ([`OriginSearch`]).
#[derive(Debug, Clone, PartialEq)]
pub enum EmbeddingOrigin {
    /// No step wrote the embedding, or the user gave its values.
    NotRecorded,
    /// Its PCA was computed from this.
    Pca(EmbeddingInput),
    /// New cells cannot be projected into it: why, as text.
    NotProjectable(String),
}

/// The search for what the PCA behind a cell embedding was computed from: through one
/// plan, then the plan that wrote the store it scans, and so on. A PCA and its `scale` may
/// be steps of different plans.
#[derive(Debug, Clone)]
pub struct OriginSearch {
    /// The embedding, until its PCA is found.
    embedding: String,
    /// The layer that PCA read, whose writer is searched next.
    layer: Option<String>,
    /// What the steps after the current one wrote.
    later: BTreeSet<Member>,
}

/// Who wrote a layer of a plan ([`Plan::layer_origin`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LayerOrigin {
    /// A step that fits values to the cells it sees: its method.
    Fitted(String),
    /// A step that does not, or an aggregation.
    CellByCell,
    /// It is in the store the plan scans.
    InStore,
}

/// Whether the step `node` fits values to the cells it sees, so that the same step on
/// other cells gives values that do not compare.
fn fitted_to_its_cells(node: &Plan) -> bool {
    matches!(
        node,
        Plan::CrossCell(step) if matches!(
            step.params().op(),
            CrossCellOp::Scale { .. }
                | CrossCellOp::RegressOut { .. }
                | CrossCellOp::NormalizePearsonResiduals { .. }
                | CrossCellOp::Tfidf { .. }
                | CrossCellOp::VelocityMoments { .. }
                | CrossCellOp::Velocity { .. }
                | CrossCellOp::NormalizeClr {
                    per: ClrPer::Feature,
                    ..
                }
                | CrossCellOp::NormalizeDsb {
                    params: Dsb { denoise: true, .. },
                    ..
                }
        )
    )
}

impl OriginSearch {
    /// A search for the origin of the cell embedding `embedding`.
    pub fn new(embedding: &str) -> Self {
        Self {
            embedding: embedding.to_owned(),
            layer: None,
            later: BTreeSet::new(),
        }
    }

    /// The member searched for: the embedding, or the layer its PCA read.
    pub fn wanted(&self) -> Member {
        match &self.layer {
            Some(layer) => Member::Layer(layer.clone()),
            None => Member::Embedding(self.embedding.clone()),
        }
    }

    /// The layer the embedding's PCA read, once that PCA is found.
    pub fn layer(&self) -> Option<&str> {
        self.layer.as_deref()
    }

    /// Search `plan`. `None` if the store it scans already had what is searched for: go on
    /// with the plan that wrote that store.
    pub fn through(&mut self, plan: &Plan) -> Option<EmbeddingOrigin> {
        for node in plan.staged_nodes() {
            if let Plan::Scan(scan) = node {
                if scan.params().aggregated().is_some() {
                    // The aggregation wrote what is above it: its input has other cells.
                    return Some(match self.layer.take() {
                        Some(layer) => EmbeddingOrigin::Pca(EmbeddingInput {
                            layer,
                            scaling: None,
                        }),
                        None => EmbeddingOrigin::NotRecorded,
                    });
                }
                // A store, or a `collect()`, which writes nothing of its own.
                continue;
            }
            let writes = node_writes(node);
            if writes.contains(&self.wanted()) {
                if let Some(layer) = &self.layer {
                    return Some(scaled_input(node, layer, &self.later));
                }
                match self.pca_layer(node) {
                    Ok(layer) => self.layer = Some(layer),
                    Err(settled) => return Some(settled),
                }
            }
            self.later.extend(writes);
        }
        None
    }

    /// The layer read by `node`, which wrote the embedding, if it is a PCA.
    fn pca_layer(&self, node: &Plan) -> Result<String, EmbeddingOrigin> {
        let layer = match node {
            Plan::CrossCell(step) => match step.params().op() {
                CrossCellOp::Pca { layer, .. } => Some(layer),
                _ => None,
            },
            // Given by the user: what computed it is not in the plan.
            Plan::WithEmbedding(_) => return Err(EmbeddingOrigin::NotRecorded),
            _ => None,
        };
        let problem = match layer {
            Some(layer) if self.later.contains(&Member::Layer(layer.clone())) => {
                format!("its pca read the layer '{layer}', which a later step replaced")
            }
            Some(layer) => return Ok(layer.clone()),
            None => format!(
                "its embedding '{}' was written by {}, and only a pca has loadings that project \
                 new cells",
                self.embedding,
                node.node().method()
            ),
        };
        Err(EmbeddingOrigin::NotProjectable(problem))
    }
}

impl Plan {
    /// Who wrote the layer `layer` of this plan's output.
    ///
    /// # Errors
    /// Those of [`Plan::recorded`].
    pub fn layer_origin(self: &Arc<Self>, layer: &str) -> Result<LayerOrigin, CytoplexError> {
        let member = Member::Layer(layer.to_owned());
        for node in self.recorded()?.staged_nodes() {
            if let Self::Scan(scan) = node {
                if scan.params().aggregated().is_some() {
                    return Ok(LayerOrigin::CellByCell);
                }
            } else if node_writes(node).contains(&member) {
                return Ok(if fitted_to_its_cells(node) {
                    LayerOrigin::Fitted(node.node().method().to_owned())
                } else {
                    LayerOrigin::CellByCell
                });
            }
        }
        Ok(LayerOrigin::InStore)
    }

    /// The `CP-E215` of `transfer_labels` for a `layer` of the new cells that the step `by`
    /// fitted to them.
    pub fn layer_fitted_to_new_cells(layer: &str, by: &str) -> CytoplexError {
        Self::invalid_argument(
            METHOD,
            "layer",
            &quoted(layer),
            &format!("{by} fitted its values to the new cells, not to the reference's"),
            "the layer before it; a scaled reference's own scaling is applied to the new cells",
        )
    }

    /// This plan with labels taken over from `params.reference`: each cell is projected from
    /// `layer` (or the layer of the chain) into the reference's PCA, and its nearest
    /// `n_neighbors` reference cells vote. Writes the cell columns
    /// [`TransferLabels::columns`] and the cell embedding [`TransferLabels::embedding`].
    /// Features of the reference that the plan lacks count as their mean in the reference.
    ///
    /// # Errors
    /// `CP-E109` and `CP-E211` for the layer as [`Plan::scale`]; `CP-E224` if the plan has
    /// too few of the reference's features; `CP-E215` for a layer a step fitted to this
    /// plan's cells, a reference whose parts do not fit each other, a number out of range or
    /// an output name that is not valid; `CP-E216` if this plan ends in a sink.
    pub fn transfer_labels(
        self: &Arc<Self>,
        layer: Option<&str>,
        mut params: TransferLabels,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.check_open(METHOD)?;
        let layer = self.input_layer(METHOD, layer)?;
        let reference = Arc::clone(&params.reference);
        if let Some(problem) = reference.problem() {
            return Err(Self::invalid_argument(
                METHOD,
                "reference",
                &quoted(&reference.path),
                problem,
                "a store read by cytoplex",
            ));
        }
        if let LayerOrigin::Fitted(by) = self.layer_origin(&layer)? {
            return Err(Self::layer_fitted_to_new_cells(&layer, &by));
        }
        for (parameter, value, most, what) in [
            (
                "n_neighbors",
                Some(params.n_neighbors),
                reference.n_cells,
                "cells",
            ),
            (
                "n_components",
                params.n_components,
                reference.width,
                "components",
            ),
        ] {
            if let Some(value) = value
                && !(1..=most).contains(&value)
            {
                return Err(Self::invalid_argument(
                    METHOD,
                    parameter,
                    &value.to_string(),
                    &format!("the reference has {most} {what}"),
                    &format!("an int from 1 to {most}"),
                ));
            }
        }
        if !(0.0..=1.0).contains(&params.min_overlap) {
            return Err(Self::invalid_argument(
                METHOD,
                "min_overlap",
                &params.min_overlap.to_string(),
                "it is not from 0 to 1",
                "a float from 0 to 1",
            ));
        }
        for name in [params.into.clone(), params.confidence_into()] {
            Self::check_column_name(METHOD, "into", Axis::Cells, &name)?;
        }
        self.check_member_name(
            METHOD,
            "embedding_into",
            &params.embedding_into,
            MemberGroup::Embeddings,
            &params.embedding_into,
        )?;
        let state = self.state();
        params.n_present = reference.check_overlap(params.min_overlap, |id| {
            state.feature_ids.contains(id) && state.removed_features.removed_by(id).is_none()
        })?;
        self.cross_cell(CrossCellOp::TransferLabels { layer, params })
    }

    /// The names `transfer_labels` writes: `into` and `embedding_into`, or for `None` the
    /// reference's own names if this plan has no such member.
    ///
    /// # Errors
    /// `CP-E220` for a label or confidence column the plan has, `CP-E215` for an embedding
    /// it has.
    pub fn transferred_names(
        &self,
        reference: &LabelReference,
        into: Option<&str>,
        embedding_into: Option<&str>,
    ) -> Result<(String, String), CytoplexError> {
        self.check_open(METHOD)?;
        let schema = self.schema();
        let label = &reference.label;
        if into.is_none() {
            let written = [label.clone(), format!("{label}_confidence")];
            for column in &schema.cells.columns {
                if let Some(name) = written
                    .iter()
                    .find(|name| name.eq_ignore_ascii_case(&column.name))
                {
                    return Err(CytoplexError::DefaultNameTaken {
                        method: METHOD.to_owned(),
                        kind: "cell column".to_owned(),
                        name: name.clone(),
                        existing: column.name.clone(),
                    });
                }
            }
        }
        let embedding = &reference.embedding;
        if embedding_into.is_none()
            && let Some(existing) = schema
                .embeddings
                .iter()
                .find(|member| member.name.eq_ignore_ascii_case(embedding))
        {
            return Err(Self::invalid_argument(
                METHOD,
                "embedding_into",
                "None",
                &format!(
                    "the projected cells would be the embedding '{embedding}', and the plan \
                     already has an embedding '{}'",
                    existing.name
                ),
                &format!(
                    "a new name (such as '{embedding}_transferred'), or '{}' to replace it,",
                    existing.name
                ),
            ));
        }
        Ok((
            into.unwrap_or(label).to_owned(),
            embedding_into.unwrap_or(embedding).to_owned(),
        ))
    }
}

/// The input of a PCA of `layer`, which `writer` wrote; `later` holds what steps after the
/// writer wrote.
fn scaled_input(writer: &Plan, layer: &str, later: &BTreeSet<Member>) -> EmbeddingOrigin {
    if let Plan::CrossCell(step) = writer
        && let CrossCellOp::Scale {
            layer: input,
            zero_center,
            max_value,
            ..
        } = step.params().op()
    {
        if input == layer || later.contains(&Member::Layer(input.clone())) {
            return EmbeddingOrigin::NotProjectable(format!(
                "its pca read values that scale computed from the layer '{input}', and that \
                 layer was replaced, so the means and deviations are gone"
            ));
        }
        return EmbeddingOrigin::Pca(EmbeddingInput {
            layer: input.clone(),
            scaling: Some(ReferenceScaling {
                zero_center: *zero_center,
                max_value: *max_value,
            }),
        });
    }
    if fitted_to_its_cells(writer) {
        return EmbeddingOrigin::NotProjectable(format!(
            "its pca read the layer '{layer}', which {} fitted to the reference's own cells, so \
             new cells have no such values",
            writer.node().method()
        ));
    }
    EmbeddingOrigin::Pca(EmbeddingInput {
        layer: layer.to_owned(),
        scaling: None,
    })
}
