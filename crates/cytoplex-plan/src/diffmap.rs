//! The node that computes a diffusion map of a cell graph.
//!
//! Does: hold scanpy's `tl.diffmap` arguments: the graph (a cell graph of the plan:
//! `CP-E109` otherwise), `n_components` (scanpy's `n_comps`, the steady state included),
//! the seed of the eigensolver's start and the cell embedding written. Its output schema
//! adds the `float32` cell embedding `into`, `n_components` wide, replacing one of that
//! name. Changes no axis; cross-cell.
//! Does not: compute the map (cytoplex-exec does), or keep its eigenvalues (the store has
//! no place for them; `dpt` finds them again from the graph and the embedding).

use std::fmt;
use std::sync::Arc;

use cytoplex_core::{Axis, EmbeddingSchema, FloatDtype};
use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::names::MemberGroup;
use crate::node::{CellScope, LogicalNode, Transform};
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;

/// The fewest components of a diffusion map (scanpy refuses 2 or fewer: the first is the
/// steady state).
pub const DIFFMAP_MIN_COMPONENTS: u64 = 3;

/// The most components of a diffusion map: the eigensolver holds about three times as
/// many `float64` vectors over the cells.
pub const DIFFMAP_MAX_COMPONENTS: u64 = 100;

/// The `float64` vectors over the cells the eigensolver holds at most for a map of
/// `n_components`: a run holds no more, so the estimate prices these.
pub fn diffmap_basis_columns(n_components: u64) -> u64 {
    n_components.saturating_mul(2).saturating_add(30)
}

/// The parameters of a diffusion map.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Diffmap {
    /// The cell graph (scanpy's `obsp['connectivities']` by default).
    pub graph: String,
    /// The components kept, the steady state (column 0) included.
    pub n_components: u64,
    /// The seed of the eigensolver's start vectors (R7).
    pub seed: u64,
    /// The cell embedding written (scanpy's `X_diffmap`).
    pub into: String,
}

impl Default for Diffmap {
    /// scanpy's defaults: the `connectivities` graph into `X_diffmap`, seed 0.
    fn default() -> Self {
        Self {
            graph: "connectivities".to_owned(),
            n_components: 15,
            seed: 0,
            into: "X_diffmap".to_owned(),
        }
    }
}

impl LogicalNode for Diffmap {
    fn name(&self) -> &'static str {
        "DIFFMAP"
    }

    fn method(&self) -> &'static str {
        "diffmap"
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
            "{:?} -> {:?} n_components={} seed={}",
            self.graph, self.into, self.n_components, self.seed
        )
    }
}

impl Transform for Diffmap {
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
    /// This plan with the diffusion map of the cell graph `params.graph` as the cell
    /// embedding `params.into`.
    ///
    /// # Errors
    /// `CP-E109` if the plan has no cell graph of that name; `CP-E215` for
    /// `n_components` outside [`DIFFMAP_MIN_COMPONENTS`] to [`DIFFMAP_MAX_COMPONENTS`],
    /// or an `into` that breaks format.md §2.1 or
    /// differs from an embedding of the plan only in case; `CP-E216` if this plan ends in
    /// a sink.
    pub fn diffmap(self: &Arc<Self>, params: Diffmap) -> Result<Arc<Self>, CytoplexError> {
        self.check_open("diffmap")?;
        self.output_schema()
            .graph(&params.graph)
            .filter(|graph| graph.axis == Axis::Cells)
            .ok_or_else(|| self.missing_member("cell graph", &params.graph))?;
        let accepted = format!("an int from {DIFFMAP_MIN_COMPONENTS} to {DIFFMAP_MAX_COMPONENTS}");
        if !(DIFFMAP_MIN_COMPONENTS..=DIFFMAP_MAX_COMPONENTS).contains(&params.n_components) {
            return Err(Self::invalid_argument(
                "diffmap",
                "n_components",
                &params.n_components.to_string(),
                "a diffusion map has the steady state and at least two components",
                &accepted,
            ));
        }
        self.check_member_name(
            "diffmap",
            "into",
            &params.into,
            MemberGroup::Embeddings,
            &params.into,
        )?;
        Ok(self.extend(params, Self::Diffmap))
    }
}
