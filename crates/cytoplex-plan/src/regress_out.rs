//! The step `regress_out` (issue #87): what cell columns explain of each feature, removed.
//!
//! Does: hold the cell columns, resolved when the step is built (R6), and whether they are
//! one column of categories or numbers, as scanpy's `pp.regress_out` tells them apart; write
//! the residuals as a dense `float32` layer (a bound: a feature the columns explain
//! completely has none).
//! Does not: compute anything (cytoplex-exec's `regress_out.rs`), or check that the columns
//! hold no null (only the data shows it).

use std::fmt;
use std::sync::Arc;

use cytoplex_core::{CellExpr, ColumnDtype, ExprNode, Source};
use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::cross_cell::CrossCellOp;
use crate::names::MemberGroup;
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;

const METHOD: &str = "regress_out";

/// The categories counted for a column whose number only the run finds (`leiden`), in
/// memory estimates.
const ASSUMED_CATEGORIES: u64 = 100;

/// The cell columns whose effect is removed.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Regressors {
    /// The cell columns: one of categories, or any number of numeric or boolean ones.
    pub keys: Vec<String>,
    /// Whether the one column holds categories: each category's mean is removed.
    pub categorical: bool,
}

/// `keys=["total_counts", "pct_counts_mt"]`.
impl fmt::Display for Regressors {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "keys={:?}", self.keys)
    }
}

impl Regressors {
    /// The sums a feature has in one leaf of the statistics pass, of 8 bytes each.
    pub(crate) fn sums_per_feature(&self, input: &PlanSchema) -> u64 {
        if !self.categorical {
            return self.keys.len() as u64 + 1;
        }
        let column = (input.atlas().cells.columns.iter())
            .find(|column| self.keys.first() == Some(&column.name));
        match column.map(|column| &column.dtype) {
            Some(ColumnDtype::Enum {
                n_categories: Some(n_categories),
                ..
            }) => *n_categories,
            _ => ASSUMED_CATEGORIES,
        }
    }
}

impl Plan {
    /// This plan with the residuals of a linear regression of each feature of `layer` (or
    /// the default layer) on the cell columns `keys` as layer `into`: the feature less what
    /// the columns and an intercept explain. One column of categories removes each
    /// category's mean instead. The fit is over the cells that reach the step. Every cell
    /// has a residual for every feature, so the layer is dense, as a centred `scale`'s.
    ///
    /// # Errors
    /// `CP-E109` and `CP-E211` for the layer as [`Plan::scale`]; any error of
    /// [`Plan::resolve`] for a key (`CP-E210` if the plan has no such column); `CP-E215` for no key, a column of categories beside
    /// other keys, a column of text without categories (cell IDs), or an `into` that breaks
    /// format.md §2.1 or differs from a layer of the plan only in case; `CP-E216` if this
    /// plan ends in a sink.
    pub fn regress_out(
        self: &Arc<Self>,
        keys: &[String],
        layer: Option<&str>,
        into: &str,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.check_open(METHOD)?;
        let layer = self.input_layer(METHOD, layer)?;
        self.check_member_name(METHOD, "into", into, MemberGroup::Layers, into)?;
        let refuse = |value: &str, problem: &str| {
            Self::invalid_argument(
                METHOD,
                "keys",
                value,
                problem,
                "numeric cell columns, such as ['total_counts', 'pct_counts_mt'], or one \
                 column of categories, such as 'batch'",
            )
        };
        if keys.is_empty() {
            return Err(refuse("[]", "there is nothing to regress out"));
        }
        let mut resolved = Vec::with_capacity(keys.len());
        let mut categorical = false;
        for key in keys {
            let column = self.resolve(&CellExpr::column(key))?;
            let name = match column.node().as_ref() {
                ExprNode::Source(Source::Column { name }) => name.clone(),
                _ => key.clone(),
            };
            let schema = self.output_schema().atlas();
            let dtype = (schema.cells.columns.iter())
                .find(|column| column.name == name)
                .map(|column| &column.dtype);
            match dtype {
                Some(ColumnDtype::Enum { .. }) if keys.len() > 1 => {
                    return Err(refuse(
                        &format!("{keys:?}"),
                        &format!(
                            "'{name}' holds categories, which are regressed out alone, not \
                             beside other columns"
                        ),
                    ));
                }
                Some(ColumnDtype::Enum { .. }) => categorical = true,
                Some(ColumnDtype::String) | None => {
                    return Err(refuse(
                        &format!("'{name}'"),
                        "it holds a text of its own for each cell, so nothing would be left",
                    ));
                }
                Some(_) => {}
            }
            resolved.push(name);
        }
        self.cross_cell(CrossCellOp::RegressOut {
            layer,
            into: into.to_owned(),
            regressors: Regressors {
                keys: resolved,
                categorical,
            },
        })
    }
}
