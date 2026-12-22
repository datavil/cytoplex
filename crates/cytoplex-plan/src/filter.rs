//! The node that keeps the cells, or the features, where a boolean predicate is true.
//!
//! Does: hold a [`CellExpr`] or a [`FeatureExpr`] predicate, resolved against the input
//! when the node is built (R6) and checked to be boolean (`CP-E205`). Changes the
//! predicate's axis: its output schema keeps every member and column, the axis length
//! becomes an upper bound, and every `nnz` over that axis a bound. Downstream, stored
//! derived columns of the other table are stale (`CP-E301`). Per-cell, except a feature
//! predicate that reads more than feature metadata (`cell_profile` needs one cell's
//! values before it keeps any feature; a feature embedding is counted the same way, to be
//! safe), which is cross-cell.
//! Does not: evaluate the predicate (the executor, 5.x) or know which rows it keeps,
//! so it adds nothing to `Plan::removed_features` (task 3.7); a feature removed this way
//! raises `CP-E203` from the executor.

use std::fmt;
use std::sync::Arc;

use cytoplex_core::{Axis, CellExpr, Expr, ExprAxis, ExprDtype, FeatureExpr, holds_outlier};
use cytoplex_error::CytoplexError;

use crate::node::{CellScope, LogicalNode, Transform};
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;

/// The predicate of a [`Filter`], on one axis.
#[derive(Debug, Clone, PartialEq)]
pub enum Predicate {
    /// Keep the cells where it is true.
    Cells(CellExpr),
    /// Keep the features where it is true.
    Features(FeatureExpr),
}

/// Keeps the cells or the features where a boolean predicate is true (rows where it is
/// false or null are dropped).
#[derive(Debug, Clone, PartialEq)]
pub struct Filter {
    predicate: Predicate,
}

impl Filter {
    /// The resolved predicate.
    pub fn predicate(&self) -> &Predicate {
        &self.predicate
    }

    /// The axis it filters.
    pub fn axis(&self) -> Axis {
        match self.predicate {
            Predicate::Cells(_) => Axis::Cells,
            Predicate::Features(_) => Axis::Features,
        }
    }
}

impl LogicalNode for Filter {
    fn name(&self) -> &'static str {
        match self.axis() {
            Axis::Cells => "FILTER_CELLS",
            Axis::Features => "FILTER_FEATURES",
        }
    }

    fn method(&self) -> &'static str {
        match self.axis() {
            Axis::Cells => "filter_cells",
            Axis::Features => "filter_features",
        }
    }

    fn changes_axis(&self) -> Option<Axis> {
        Some(self.axis())
    }

    fn cell_scope(&self) -> CellScope {
        match &self.predicate {
            Predicate::Features(predicate) if !predicate.is_metadata_only() => CellScope::CrossCell,
            // An outlier flag needs the medians over every cell first (task 6.22).
            Predicate::Cells(predicate) if holds_outlier(predicate.node()) => CellScope::CrossCell,
            Predicate::Cells(_) | Predicate::Features(_) => CellScope::PerCell,
        }
    }

    fn describe(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.predicate {
            Predicate::Cells(predicate) => write!(formatter, "{predicate}"),
            Predicate::Features(predicate) => write!(formatter, "{predicate}"),
        }
    }
}

impl Transform for Filter {
    fn output_schema(&self, input: &PlanSchema) -> PlanSchema {
        let axis = self.axis();
        let bound = input.axis_len_bound(axis);
        input.clone().with_axis_changed(axis, None, bound)
    }
}

impl Plan {
    /// This plan keeping only the cells where `predicate` is true (a new plan; `self`
    /// is unchanged). The predicate is resolved against this plan now (R6) and must be
    /// boolean. Which cells it keeps is known only when the plan runs; every stored
    /// derived feature column read downstream is stale from here on (`CP-E301`).
    ///
    /// # Errors
    /// Any error of [`Plan::resolve`] for `predicate`; `CP-E205` if the resolved
    /// predicate is not boolean; `CP-E216` if this plan ends in a sink.
    pub fn filter_cells(
        self: &Arc<Self>,
        predicate: &CellExpr,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.check_open("filter_cells")?;
        let predicate = self.boolean_predicate(predicate, "filter_cells", "cell")?;
        self.filter(Predicate::Cells(predicate))
    }

    /// This plan keeping only the features where `predicate` is true (a new plan; `self`
    /// is unchanged). The predicate is resolved against this plan now (R6) and must be
    /// boolean. Which features it keeps is known only when the plan runs, but every
    /// stored derived cell column read downstream is stale from here on (`CP-E301`).
    ///
    /// # Errors
    /// Any error of [`Plan::resolve`] for `predicate`; `CP-E205` if the resolved
    /// predicate is not boolean; `CP-E216` if this plan ends in a sink.
    pub fn filter_features(
        self: &Arc<Self>,
        predicate: &FeatureExpr,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.check_open("filter_features")?;
        let predicate = self.boolean_predicate(predicate, "filter_features", "feature")?;
        self.filter(Predicate::Features(predicate))
    }

    fn filter(self: &Arc<Self>, predicate: Predicate) -> Result<Arc<Self>, CytoplexError> {
        Ok(self.extend(Filter { predicate }, Self::Filter))
    }

    /// `predicate` resolved against this plan, checked to be boolean.
    fn boolean_predicate<A: ExprAxis>(
        &self,
        predicate: &Expr<A>,
        method: &str,
        axis_word: &str,
    ) -> Result<Expr<A>, CytoplexError> {
        let predicate = self.resolve(predicate)?;
        if predicate.dtype() != ExprDtype::Boolean {
            return Err(CytoplexError::ExpressionOperand {
                operation: method.to_owned(),
                accepted: format!("a boolean {axis_word} expression"),
                got: format!("a {} expression", predicate.dtype().name()),
                operand: predicate.to_string(),
            });
        }
        Ok(predicate)
    }
}
