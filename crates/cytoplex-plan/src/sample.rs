//! The node that keeps cells drawn at random (issue #86).
//!
//! Does: hold how many cells are drawn, a number or a share, of all cells or of each group of
//! a cell column, and the seed; checked when built (`by` is resolved against the input, R6).
//! Changes the cell axis as `take_cells` does; without `by` the number of cells left is
//! known if the input's is. Cross-cell: which cells reach the step is found by a pass.
//! Does not: draw anything (cytoplex-exec's `sample_cells.rs`), or draw with replacement or
//! with weights: a cell ID names one cell.

use std::fmt;
use std::sync::Arc;

use cytoplex_core::{Axis, CellExpr, ExprNode, Source};
use cytoplex_error::CytoplexError;

use crate::node::{CellScope, LogicalNode, Transform};
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;

/// How many cells of a group of cells are drawn.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SampleSize {
    /// This many, or all of a group with fewer.
    Count(u64),
    /// This share, rounded down, as scanpy's `int(fraction * n)`.
    Fraction(f64),
}

impl SampleSize {
    /// The cells drawn of `n_cells`.
    pub fn of(self, n_cells: u64) -> u64 {
        match self {
            Self::Count(count) => count.min(n_cells),
            // The share is at most 1.
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            Self::Fraction(fraction) => ((fraction * n_cells as f64) as u64).min(n_cells),
        }
    }
}

/// `n=500` or `fraction=0.1`.
impl fmt::Display for SampleSize {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Count(count) => write!(formatter, "n={count}"),
            Self::Fraction(fraction) => write!(formatter, "fraction={fraction}"),
        }
    }
}

/// Keeps cells drawn at random.
#[derive(Debug, Clone, PartialEq)]
pub struct SampleCells {
    size: SampleSize,
    by: Option<String>,
    seed: u64,
}

impl SampleCells {
    /// A draw of `size` cells, of each group of `by` if given; [`Plan::sample`] checks it.
    pub fn new(size: SampleSize, by: Option<String>, seed: u64) -> Self {
        Self { size, by, seed }
    }

    /// The cells drawn, of each group if there are groups.
    pub fn size(&self) -> SampleSize {
        self.size
    }

    /// The cell column whose values are the groups, if any.
    pub fn by(&self) -> Option<&str> {
        self.by.as_deref()
    }

    /// The seed of the draw.
    pub fn seed(&self) -> u64 {
        self.seed
    }
}

impl LogicalNode for SampleCells {
    fn name(&self) -> &'static str {
        "SAMPLE"
    }

    fn method(&self) -> &'static str {
        "sample"
    }

    fn changes_axis(&self) -> Option<Axis> {
        Some(Axis::Cells)
    }

    fn cell_scope(&self) -> CellScope {
        CellScope::CrossCell
    }

    fn describe(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "{}", self.size)?;
        if let Some(by) = &self.by {
            write!(formatter, " by={by:?}")?;
        }
        write!(formatter, " seed={}", self.seed)
    }
}

impl Transform for SampleCells {
    fn output_schema(&self, input: &PlanSchema) -> PlanSchema {
        let most = input.axis_len_bound(Axis::Cells);
        let (exact, bound) = match (&self.by, self.size) {
            (None, size) => (
                input.axis_len(Axis::Cells).map(|n_cells| size.of(n_cells)),
                size.of(most),
            ),
            // The shares of the groups are rounded down, so they add up to no more than the share
            // of all cells, itself up to a rounding error below a whole number.
            (Some(_), SampleSize::Fraction(fraction)) => {
                let share = SampleSize::Fraction(fraction * (1.0 + 4.0 * f64::EPSILON));
                (None, share.of(most))
            }
            (Some(_), SampleSize::Count(_)) => (None, most),
        };
        input.clone().with_axis_changed(Axis::Cells, exact, bound)
    }
}

impl Plan {
    /// This plan keeping only cells drawn at random without replacement: `size` of all the
    /// cells that reach the step, or of each group of the cell column `by`.
    ///
    /// # Errors
    /// `CP-E215` for a count of 0 or a share that is not above 0 and at most 1; any error of
    /// [`Plan::resolve`] for `by`; `CP-E216` if this plan ends in a sink.
    pub fn sample(
        self: &Arc<Self>,
        size: SampleSize,
        by: Option<&str>,
        seed: u64,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.check_open("sample")?;
        let refused = match size {
            SampleSize::Count(0) => Some(("n", "0".to_owned(), "an int of 1 or more")),
            SampleSize::Fraction(share) if !(share > 0.0 && share <= 1.0) => Some((
                "fraction",
                format!("{share:?}"),
                "a float above 0 and at most 1",
            )),
            _ => None,
        };
        if let Some((parameter, value, accepted)) = refused {
            return Err(Self::invalid_argument(
                "sample",
                parameter,
                &value,
                "it is not a number or share of cells to draw",
                accepted,
            ));
        }
        let by = match by {
            Some(name) => {
                let resolved = self.resolve(&CellExpr::column(name))?;
                match resolved.node().as_ref() {
                    ExprNode::Source(Source::Column { name }) => Some(name.clone()),
                    _ => Some(name.to_owned()),
                }
            }
            None => None,
        };
        Ok(self.extend(SampleCells::new(size, by, seed), Self::SampleCells))
    }
}
