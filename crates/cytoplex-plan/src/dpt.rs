//! The node that orders cells by diffusion pseudotime from a root cell.
//!
//! Does: hold scanpy's `tl.dpt` arguments without branchings: the root cell's ID
//! (scanpy's `uns['iroot']`), the graph and its diffusion map (`CP-E109` for one the plan
//! does not have), `n_components` (scanpy's `n_dcs`) and the cell column written. Its
//! output schema adds the `float32` cell column `into`, replacing one of that name.
//! Changes no axis; cross-cell.
//! Does not: compute the pseudotime (cytoplex-exec does), look the root cell up (the run
//! does, `CP-E210`), or detect branchings (scanpy's `n_branchings`; its docs send users
//! to PAGA for that).

use std::fmt;
use std::sync::Arc;

use cytoplex_core::{Axis, ColumnDtype, ColumnSchema};
use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::node::{CellScope, LogicalNode, Transform};
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;

/// The parameters of a diffusion pseudotime.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Dpt {
    /// The `cell_id` of the root cell, at pseudotime 0.
    pub root: String,
    /// The cell graph the diffusion map was computed on.
    pub graph: String,
    /// The diffusion map (a `diffmap` step's embedding).
    pub embedding: String,
    /// The leading components used, the steady state included.
    pub n_components: u64,
    /// The cell column written (scanpy's `dpt_pseudotime`).
    pub into: String,
}

impl Dpt {
    /// scanpy's defaults from the root cell `root`: 10 components of `X_diffmap` on the
    /// `connectivities` graph, into `dpt_pseudotime`.
    pub fn new(root: impl Into<String>) -> Self {
        Self {
            root: root.into(),
            graph: "connectivities".to_owned(),
            embedding: "X_diffmap".to_owned(),
            n_components: 10,
            into: "dpt_pseudotime".to_owned(),
        }
    }
}

impl LogicalNode for Dpt {
    fn name(&self) -> &'static str {
        "DPT"
    }

    fn method(&self) -> &'static str {
        "dpt"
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
            "{:?} on {:?} -> {:?} root={:?} n_components={}",
            self.embedding, self.graph, self.into, self.root, self.n_components
        )
    }
}

impl Transform for Dpt {
    fn output_schema(&self, input: &PlanSchema) -> PlanSchema {
        input.clone().with_column(
            Axis::Cells,
            ColumnSchema::new(self.into.clone(), ColumnDtype::Float32),
        )
    }
}

impl Plan {
    /// This plan with each cell's diffusion pseudotime from `params.root` as the cell
    /// column `params.into`.
    ///
    /// # Errors
    /// `CP-E109` if the plan has no cell graph or cell embedding of those names;
    /// `CP-E210` for an empty root ID; `CP-E215` for `n_components` of 0 or above the
    /// embedding's width, or an `into` that is no valid column name; `CP-E216` if this
    /// plan ends in a sink.
    pub fn dpt(self: &Arc<Self>, params: Dpt) -> Result<Arc<Self>, CytoplexError> {
        self.check_open("dpt")?;
        if params.root.is_empty() {
            return Err(CytoplexError::UnknownName {
                kind: "cell".to_owned(),
                name: String::new(),
                expression: "dpt(root='')".to_owned(),
                problem: "cell IDs are never empty".to_owned(),
                suggestions: Box::default(),
            });
        }
        self.output_schema()
            .graph(&params.graph)
            .filter(|graph| graph.axis == Axis::Cells)
            .ok_or_else(|| self.missing_member("cell graph", &params.graph))?;
        let width = self
            .output_schema()
            .embedding(&params.embedding)
            .filter(|embedding| embedding.axis == Axis::Cells)
            .ok_or_else(|| self.missing_member("cell embedding", &params.embedding))?
            .width;
        if !(1..=width).contains(&params.n_components) {
            return Err(Self::invalid_argument(
                "dpt",
                "n_components",
                &params.n_components.to_string(),
                &format!(
                    "the diffusion map '{}' has {width} components",
                    params.embedding
                ),
                &format!("an int from 1 to {width}, or a diffmap() with more components"),
            ));
        }
        Self::check_column_name("dpt", "into", Axis::Cells, &params.into)?;
        Ok(self.extend(params, Self::Dpt))
    }
}
