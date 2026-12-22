//! The node that corrects a cell embedding for batch effects with Harmony (task 6.21).
//!
//! Does: hold the cell embedding corrected (a cell embedding of the plan: `CP-E109`
//! otherwise), the cell column naming each cell's batch (`key`, resolved to its full
//! name now, R6), harmonypy's parameters (the number of clusters, `theta`, `sigma`,
//! `alpha` of the ridge penalty, the block size and the iterations with their
//! tolerances), the seed and the cell embedding written. Its output schema adds the
//! `float32` cell embedding `into`, as wide as the input, replacing one of that name.
//! Changes no axis; cross-cell.
//! Does not: correct (cytoplex-exec's `harmony.rs` runs it), take several batch columns, a
//! fixed ridge penalty (`lamb`) or `tau` (harmonypy's options beyond its defaults), or
//! get inserted by any other step.

use std::fmt;
use std::sync::Arc;

use cytoplex_core::{Axis, CellExpr, EmbeddingSchema, ExprNode, FloatDtype, Source};
use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::names::MemberGroup;
use crate::node::{CellScope, LogicalNode, Transform};
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;

/// The most iterations of either Harmony loop: harmonypy stops at 10 and 4 by default,
/// and its objective settles well before this.
pub const HARMONY_MAX_ITERATIONS: u64 = 1000;

/// The parameters of a Harmony correction (harmonypy's `run_harmony`, its defaults).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HarmonyIntegrate {
    /// The cell column naming each cell's batch (scanpy's `key`).
    pub key: String,
    /// The cell embedding corrected (scanpy's `basis`, a `pca` embedding typically).
    pub embedding: String,
    /// The number of soft clusters; `None` for harmonypy's `min(round(n / 30), 100)`.
    pub n_clusters: Option<u64>,
    /// The diversity penalty, one for every batch (harmonypy's `theta`, 2).
    pub theta: f64,
    /// The width of the soft clustering's kernel (harmonypy's `sigma`, 0.1).
    pub sigma: f64,
    /// The ridge penalty per cluster and batch is `alpha` times the batch's expected
    /// weight in the cluster (harmonypy's `alpha`, 0.2, with `lamb=None`).
    pub alpha: f64,
    /// The share of the cells reassigned at once (harmonypy's `block_size`, 0.05).
    pub block_size: f64,
    /// The most correction rounds (harmonypy's `max_iter_harmony`, 10).
    pub max_iter_harmony: u64,
    /// The most clustering rounds per correction (harmonypy's `max_iter_kmeans`, 4).
    pub max_iter_kmeans: u64,
    /// The clustering's relative tolerance (harmonypy's `epsilon_cluster`, 1e-3).
    pub epsilon_cluster: f64,
    /// The correction's relative tolerance (harmonypy's `epsilon_harmony`, 1e-2).
    pub epsilon_harmony: f64,
    /// The random seed (R7): the initial centroids and the update order.
    pub seed: u64,
    /// The cell embedding written (scanpy's `adjusted_basis`, `X_pca_harmony`).
    pub into: String,
}

impl HarmonyIntegrate {
    /// harmonypy's defaults for batch column `key` on `embedding`, seed 0, into
    /// `X_pca_harmony`.
    pub fn new(key: &str, embedding: &str) -> Self {
        Self {
            key: key.to_owned(),
            embedding: embedding.to_owned(),
            n_clusters: None,
            theta: 2.0,
            sigma: 0.1,
            alpha: 0.2,
            block_size: 0.05,
            max_iter_harmony: 10,
            max_iter_kmeans: 4,
            epsilon_cluster: 1e-3,
            epsilon_harmony: 1e-2,
            seed: 0,
            into: "X_pca_harmony".to_owned(),
        }
    }
}

impl LogicalNode for HarmonyIntegrate {
    fn name(&self) -> &'static str {
        "HARMONY"
    }

    fn method(&self) -> &'static str {
        "harmony_integrate"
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
            "{:?} by {:?} -> {:?} n_clusters=",
            self.embedding, self.key, self.into
        )?;
        match self.n_clusters {
            Some(n_clusters) => write!(formatter, "{n_clusters}")?,
            None => write!(formatter, "auto")?,
        }
        write!(
            formatter,
            " theta={} sigma={} alpha={} block_size={} max_iter_harmony={} \
             max_iter_kmeans={} epsilon_cluster={} epsilon_harmony={} seed={}",
            self.theta,
            self.sigma,
            self.alpha,
            self.block_size,
            self.max_iter_harmony,
            self.max_iter_kmeans,
            self.epsilon_cluster,
            self.epsilon_harmony,
            self.seed
        )
    }
}

impl Transform for HarmonyIntegrate {
    fn output_schema(&self, input: &PlanSchema) -> PlanSchema {
        let width = input
            .embedding(&self.embedding)
            .map_or(1, |embedding| embedding.width);
        input.clone().with_embedding(EmbeddingSchema {
            name: self.into.clone(),
            axis: Axis::Cells,
            width,
            dtype: FloatDtype::Float32,
        })
    }
}

impl Plan {
    /// This plan with the cell embedding `params.embedding` corrected for the batches
    /// of the cell column `params.key` by Harmony, as the cell embedding
    /// `params.into`. `key` is resolved now (R6); `seed` is required (R7).
    ///
    /// # Errors
    /// `CP-E109` if the plan has no cell embedding `embedding`; any error of
    /// [`Plan::resolve`] for `cell_column(key)`; `CP-E215` for `n_clusters` of 0 or
    /// above the plan's cell count (when it is known), a `theta` or `alpha` that is
    /// negative or not finite, a `sigma` that is not positive and finite, a
    /// `block_size` outside `(0, 1]`, iterations of 0 or above
    /// [`HARMONY_MAX_ITERATIONS`], a tolerance that is negative or not finite, a `seed`
    /// above `2^32 - 1` (harmonypy's generator takes 32 bits), or an `into` that breaks
    /// format.md §2.1, differs from an embedding of the plan only in case or names a
    /// feature embedding; `CP-E216`
    /// if this plan ends in a sink.
    pub fn harmony_integrate(
        self: &Arc<Self>,
        params: HarmonyIntegrate,
    ) -> Result<Arc<Self>, CytoplexError> {
        const METHOD: &str = "harmony_integrate";
        self.check_open(METHOD)?;
        let mut params = params;
        let schema = self.output_schema();
        schema
            .embedding(&params.embedding)
            .filter(|embedding| embedding.axis == Axis::Cells)
            .ok_or_else(|| self.missing_member("cell embedding", &params.embedding))?;
        let resolved = self.resolve(&CellExpr::column(&params.key))?;
        if let ExprNode::Source(Source::Column { name }) = resolved.node().as_ref() {
            params.key = name.clone();
        }
        let n_cells = schema.n_cells();
        if let Some(n_clusters) = params.n_clusters
            && (n_clusters == 0 || n_cells.is_some_and(|n| n_clusters > n))
        {
            let accepted = match n_cells {
                Some(n) => format!("an int from 1 to {n}, or None for min(n / 30, 100)"),
                None => "an int of at least 1, or None for min(n / 30, 100)".to_owned(),
            };
            return Err(Self::invalid_argument(
                METHOD,
                "n_clusters",
                &n_clusters.to_string(),
                "each cluster starts at a cell, so there are 1 to n_cells of them",
                &accepted,
            ));
        }
        for (parameter, value) in [
            ("theta", params.theta),
            ("alpha", params.alpha),
            ("epsilon_cluster", params.epsilon_cluster),
            ("epsilon_harmony", params.epsilon_harmony),
        ] {
            if !(value.is_finite() && value >= 0.0) {
                return Err(Self::invalid_argument(
                    METHOD,
                    parameter,
                    &value.to_string(),
                    "it is not a non-negative finite number",
                    "a finite float of at least 0",
                ));
            }
        }
        Self::check_positive(METHOD, "sigma", params.sigma)?;
        if !(params.block_size > 0.0 && params.block_size <= 1.0) {
            return Err(Self::invalid_argument(
                METHOD,
                "block_size",
                &params.block_size.to_string(),
                "it is the share of the cells reassigned at once",
                "a float in (0, 1]",
            ));
        }
        for (parameter, value) in [
            ("max_iter_harmony", params.max_iter_harmony),
            ("max_iter_kmeans", params.max_iter_kmeans),
        ] {
            if value == 0 || value > HARMONY_MAX_ITERATIONS {
                return Err(Self::invalid_argument(
                    METHOD,
                    parameter,
                    &value.to_string(),
                    "Harmony runs at least one round of each loop",
                    &format!("an int from 1 to {HARMONY_MAX_ITERATIONS}"),
                ));
            }
        }
        if params.seed > u64::from(u32::MAX) {
            return Err(Self::invalid_argument(
                METHOD,
                "seed",
                &params.seed.to_string(),
                "Harmony's generator (harmonypy's mt19937) takes a 32-bit seed",
                &format!("an int from 0 to {}", u32::MAX),
            ));
        }
        self.check_member_name(
            METHOD,
            "into",
            &params.into,
            MemberGroup::Embeddings,
            &params.into,
        )?;
        if schema
            .embedding(&params.into)
            .is_some_and(|existing| existing.axis != Axis::Cells)
        {
            return Err(Self::invalid_argument(
                METHOD,
                "into",
                &format!("'{}'", params.into),
                "it names a feature embedding (such as pca's loadings); a cell embedding \
                 cannot replace it",
                "a new name, or the name of a cell embedding",
            ));
        }
        Ok(self.extend(params, Self::HarmonyIntegrate))
    }
}
