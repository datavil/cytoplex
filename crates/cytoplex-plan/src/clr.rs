//! Centred log-ratio of protein counts (issue #60): the direction, and the step
//! `normalize_clr`.
//!
//! Does: hold what the geometric mean is taken over, a cell's features or a feature's cells
//! (Seurat's `margin`, muon's `axis`), checked when the step is built. A mean per cell needs
//! no other cell; one per feature first needs every cell that reaches the step.
//! Does not: compute anything (cytoplex-exec's `clr.rs`), check that the layer holds finite
//! values of at least 0 (only the data shows it), or offer muon's flavours whose zeros do
//! not stay 0 (deviations.md).

use std::fmt;
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::cross_cell::CrossCellOp;
use crate::names::MemberGroup;
use crate::plan::Plan;

/// What `normalize_clr` takes one geometric mean of.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClrPer {
    /// Each cell, over its features (Seurat's `margin = 2`, muon's `axis=1`).
    Cell,
    /// Each feature, over its cells (Seurat's `margin = 1`, muon's `axis=0`).
    Feature,
}

impl ClrPer {
    /// The name the Python API and plan JSON use.
    pub fn name(self) -> &'static str {
        match self {
            Self::Cell => "cell",
            Self::Feature => "feature",
        }
    }
}

/// `per=cell` or `per=feature`.
impl fmt::Display for ClrPer {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "per={}", self.name())
    }
}

impl Plan {
    /// This plan with the centred log-ratio of `layer` (or the default layer) as layer
    /// `into`, over the cells and features that reach the step. A zero stays 0, so the layer
    /// is as sparse as its input.
    ///
    /// # Errors
    /// `CP-E109` and `CP-E211` for the layer as [`Plan::scale`]; `CP-E215` for an `into` that
    /// breaks format.md §2.1 or differs from a layer of the plan only in case; `CP-E216` if
    /// this plan ends in a sink.
    pub fn normalize_clr(
        self: &Arc<Self>,
        layer: Option<&str>,
        into: &str,
        per: ClrPer,
    ) -> Result<Arc<Self>, CytoplexError> {
        let method = "normalize_clr";
        self.check_open(method)?;
        let layer = self.input_layer(method, layer)?;
        self.check_member_name(method, "into", into, MemberGroup::Layers, into)?;
        self.cross_cell(CrossCellOp::NormalizeClr {
            layer,
            into: into.to_owned(),
            per,
        })
    }
}
