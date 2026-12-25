//! Fewer counts, drawn at random (issue #86): the target, and the step `downsample_counts`.
//!
//! Does: hold how many counts are kept, of each cell or of the whole matrix (scanpy's
//! `counts_per_cell` and `total_counts`), checked when the step is built, and bound the
//! entries left. A target per cell needs no other cell; one for the matrix first needs the
//! total of every cell that reaches the step.
//! Does not: draw anything (cytoplex-exec's `downsample.rs`), or check that the layer holds
//! counts (only the data shows it).

use std::fmt;
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::cross_cell::CrossCellOp;
use crate::names::MemberGroup;
use crate::plan::Plan;

/// How many counts `downsample_counts` keeps.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CountTarget {
    /// This many of each cell with more; a cell with fewer keeps its own.
    PerCell(u64),
    /// This many of the whole matrix, or all of them if it has fewer.
    Total(u64),
}

impl CountTarget {
    /// The most counts left over `n_cells` cells.
    pub fn most_counts(self, n_cells: u64) -> u64 {
        match self {
            Self::PerCell(counts) => counts.saturating_mul(n_cells),
            Self::Total(counts) => counts,
        }
    }
}

/// `counts_per_cell=1000` or `total_counts=1000000`.
impl fmt::Display for CountTarget {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::PerCell(counts) => write!(formatter, "counts_per_cell={counts}"),
            Self::Total(counts) => write!(formatter, "total_counts={counts}"),
        }
    }
}

impl Plan {
    /// This plan with counts of `layer` (or the default layer) drawn at random without
    /// replacement until `target` are left, as the `uint32` layer `into`.
    ///
    /// # Errors
    /// `CP-E109` and `CP-E211` for the layer as [`Plan::scale`]; `CP-E215` for a target of 0
    /// or an `into` that breaks format.md §2.1 or differs from a layer of the plan only in
    /// case; `CP-E216` if this plan ends in a sink.
    pub fn downsample_counts(
        self: &Arc<Self>,
        layer: Option<&str>,
        into: &str,
        target: CountTarget,
        seed: u64,
    ) -> Result<Arc<Self>, CytoplexError> {
        let method = "downsample_counts";
        self.check_open(method)?;
        let layer = self.input_layer(method, layer)?;
        self.check_member_name(method, "into", into, MemberGroup::Layers, into)?;
        let (parameter, counts) = match target {
            CountTarget::PerCell(counts) => ("counts_per_cell", counts),
            CountTarget::Total(counts) => ("total_counts", counts),
        };
        if counts == 0 {
            return Err(Self::invalid_argument(
                method,
                parameter,
                "0",
                "no count would be left",
                "an int of 1 or more",
            ));
        }
        self.cross_cell(CrossCellOp::DownsampleCounts {
            layer,
            into: into.to_owned(),
            target,
            seed,
        })
    }
}
