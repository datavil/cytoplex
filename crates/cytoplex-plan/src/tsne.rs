//! The node that lays out a cell embedding in two or three dimensions: t-SNE (issue #43).
//!
//! Does: hold scanpy's `tl.tsne` arguments: the embedding (a cell embedding of the plan:
//! `CP-E109` otherwise), the layout's dimensions, the perplexity, the metric and search of
//! its neighbours, the early exaggeration, the learning rate (`None`: from the number of
//! cells), the epochs, the start (the embedding's principal components or random), the seed
//! and the cell embedding written. Its output schema adds the `float32` cell embedding
//! `into`, `n_components` wide, replacing one of that name. Changes no axis; cross-cell.
//! Does not: lay out (cytoplex-exec), or place new cells in a layout (openTSNE's
//! `transform`).

use std::fmt;
use std::sync::Arc;

use cytoplex_core::{Axis, EmbeddingSchema, FloatDtype};
use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::names::MemberGroup;
use crate::neighbors::{Metric, NeighborSearch};
use crate::node::{CellScope, LogicalNode, Transform};
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;

/// The first epochs, whose attraction is multiplied by the early exaggeration
/// (scikit-learn's and openTSNE's 250).
pub const TSNE_EXAGGERATED_EPOCHS: u64 = 250;

/// The largest perplexity, early exaggeration and learning rate: far above any use, and
/// low enough that no step overflows.
const LARGEST_FACTOR: f64 = 1e12;

/// Where the layout starts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TsneInit {
    /// The embedding's first principal components, scaled down (scikit-learn's default).
    Pca,
    /// Normal random positions.
    Random,
}

/// The parameters of a t-SNE layout.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tsne {
    /// The cell embedding laid out.
    pub embedding: String,
    /// The dimensions of the layout: 2 or 3.
    pub n_components: u64,
    /// The effective number of neighbours of a cell.
    pub perplexity: f64,
    /// The distance between cells of the embedding.
    pub metric: Metric,
    /// Exact or approximate search of the neighbours.
    pub search: NeighborSearch,
    /// The factor of the attraction in the first epochs.
    pub early_exaggeration: f64,
    /// The learning rate, on scikit-learn's scale; `None`: the cells divided by 4 times
    /// the exaggeration of the epoch, at least 50.
    pub learning_rate: Option<f64>,
    /// The epochs of the optimisation, [`TSNE_EXAGGERATED_EPOCHS`] of them exaggerated.
    pub n_epochs: u64,
    /// Where the layout starts.
    pub init: TsneInit,
    /// The random seed (R7).
    pub seed: u64,
    /// The cell embedding written (scanpy's `X_tsne`).
    pub into: String,
}

impl Tsne {
    /// The layout of `embedding` into `X_tsne` with seed 0 and the defaults: scanpy's, but
    /// for the learning rate and the epochs, which are openTSNE's.
    pub fn new(embedding: &str) -> Self {
        Self {
            embedding: embedding.to_owned(),
            n_components: 2,
            perplexity: 30.0,
            metric: Metric::Euclidean,
            search: NeighborSearch::Exact,
            early_exaggeration: 12.0,
            learning_rate: None,
            n_epochs: 750,
            init: TsneInit::Pca,
            seed: 0,
            into: "X_tsne".to_owned(),
        }
    }

    /// The neighbours of each cell, itself not counted, among `n_cells`: scikit-learn's
    /// `3 perplexity + 1`.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    pub fn n_neighbors(&self, n_cells: u64) -> u64 {
        ((3.0 * self.perplexity + 1.0) as u64).min(n_cells.saturating_sub(1))
    }
}

impl LogicalNode for Tsne {
    fn name(&self) -> &'static str {
        "TSNE"
    }

    fn method(&self) -> &'static str {
        "tsne"
    }

    fn changes_axis(&self) -> Option<Axis> {
        None
    }

    fn cell_scope(&self) -> CellScope {
        CellScope::CrossCell
    }

    fn describe(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:?} -> {:?} n_components={} perplexity={} metric={:?} search={:?} \
             early_exaggeration={} learning_rate=",
            self.embedding,
            self.into,
            self.n_components,
            self.perplexity,
            self.metric,
            self.search,
            self.early_exaggeration
        )?;
        match self.learning_rate {
            Some(rate) => write!(formatter, "{rate}")?,
            None => write!(formatter, "auto")?,
        }
        write!(
            formatter,
            " n_epochs={} init={:?} seed={}",
            self.n_epochs, self.init, self.seed
        )
    }
}

impl Transform for Tsne {
    fn output_schema(&self, input: &PlanSchema) -> PlanSchema {
        input.clone().with_embedding(EmbeddingSchema {
            name: self.into.clone(),
            axis: Axis::Cells,
            width: self.n_components,
            dtype: FloatDtype::Float32,
        })
    }
}

impl Plan {
    /// This plan with the t-SNE layout of the cell embedding `params.embedding` as the cell
    /// embedding `params.into`.
    ///
    /// # Errors
    /// `CP-E109` if the plan has no cell embedding of that name; `CP-E215` for
    /// `n_components` other than 2 or 3, a `perplexity` or `early_exaggeration` below 1
    /// or above 1e12, a `learning_rate` not above 0 or above 1e12, `n_epochs`
    /// below [`TSNE_EXAGGERATED_EPOCHS`], or an `into` that breaks format.md §2.1 or
    /// differs from an embedding of the plan only in case; `CP-E216` if this plan ends in a
    /// sink.
    pub fn tsne(self: &Arc<Self>, params: Tsne) -> Result<Arc<Self>, CytoplexError> {
        self.check_open("tsne")?;
        self.output_schema()
            .embedding(&params.embedding)
            .filter(|embedding| embedding.axis == Axis::Cells)
            .ok_or_else(|| self.missing_member("cell embedding", &params.embedding))?;
        if !(2..=3).contains(&params.n_components) {
            return Err(Self::invalid_argument(
                "tsne",
                "n_components",
                &params.n_components.to_string(),
                "a t-SNE layout has 2 or 3 dimensions",
                "2 or 3",
            ));
        }
        for (parameter, value) in [
            ("perplexity", params.perplexity),
            ("early_exaggeration", params.early_exaggeration),
        ] {
            if !(1.0..=LARGEST_FACTOR).contains(&value) {
                return Err(Self::invalid_argument(
                    "tsne",
                    parameter,
                    &value.to_string(),
                    "it is not between 1 and 1e12",
                    "a float from 1 to 1e12",
                ));
            }
        }
        if let Some(rate) = params.learning_rate
            && !(rate > 0.0 && rate <= LARGEST_FACTOR)
        {
            return Err(Self::invalid_argument(
                "tsne",
                "learning_rate",
                &rate.to_string(),
                "it is not above 0 and at most 1e12",
                "a float above 0, or None",
            ));
        }
        if params.n_epochs < TSNE_EXAGGERATED_EPOCHS {
            return Err(Self::invalid_argument(
                "tsne",
                "n_epochs",
                &params.n_epochs.to_string(),
                &format!("the first {TSNE_EXAGGERATED_EPOCHS} epochs only gather the clusters"),
                &format!("an int of at least {TSNE_EXAGGERATED_EPOCHS}"),
            ));
        }
        self.check_member_name(
            "tsne",
            "into",
            &params.into,
            MemberGroup::Embeddings,
            &params.into,
        )?;
        Ok(self.extend(params, Self::Tsne))
    }
}
