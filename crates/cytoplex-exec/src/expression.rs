//! Evaluating resolved expressions in the executor (task 5.8): the predicates of
//! filters and the columns of `with_cells`/`with_features`.
//!
//! Does: run a resolved expression tree through Polars over a frame holding the table
//! columns it reads, with every other leaf (a feature's values in a block, a QC metric, a
//! cell's profile, a per-feature QC metric) given as a column of values computed
//! beforehand; turn a boolean result into a row mask (null is false, R9); cast a column to
//! its declared dtype (task 4.1: the plan declares it, the executor casts).
//! Does not: compute the leaves (the cell and feature steps do), or check names and
//! dtypes (the resolver did, when the plan was built).

use std::sync::Arc;

use cytoplex_core::{ColumnDtype, ExprAxis, ExprNode, Outlier, Source};
use cytoplex_error::CytoplexError;
use polars::prelude::{DataFrame, DataType, IntoLazy, Series, col};

use crate::compare_categories::compare_categories;
use crate::replaced_labels::with_categories;

/// A resolved expression and the table columns it reads.
#[derive(Debug, Clone)]
pub(crate) struct Prepared {
    pub(crate) node: Arc<ExprNode>,
    /// The table columns it reads, in first-read order, without repeats.
    pub(crate) columns: Vec<String>,
    /// Its other leaves, in first-read order, without repeats.
    pub(crate) leaves: Vec<Source>,
}

impl Prepared {
    /// `node` with its leaves listed.
    pub(crate) fn new(node: &Arc<ExprNode>) -> Self {
        let mut columns = Vec::new();
        let mut leaves: Vec<Source> = Vec::new();
        for source in sources(node) {
            match source {
                Source::Column { name } => {
                    if !columns.contains(name) {
                        columns.push(name.clone());
                    }
                }
                other => {
                    if !leaves.contains(other) {
                        leaves.push(other.clone());
                    }
                }
            }
        }
        Self {
            node: Arc::clone(node),
            columns,
            leaves,
        }
    }

    /// Its outlier leaves (task 6.22), in first-read order.
    pub(crate) fn outliers(&self) -> impl Iterator<Item = &Outlier> {
        self.leaves.iter().filter_map(|leaf| match leaf {
            Source::Outlier(outlier) => Some(outlier.as_ref()),
            _ => None,
        })
    }

    /// Its leaves, then those of the expressions its outlier leaves judge (their group
    /// columns are table columns, not leaves).
    pub(crate) fn nested_leaves(&self) -> Vec<Source> {
        let mut leaves = self.leaves.clone();
        for outlier in self.outliers() {
            leaves.extend(Prepared::new(outlier.input.node()).leaves);
        }
        leaves
    }

    /// Whether a value it computes comes from the blocks' layers: what
    /// `CellStep::reads_layers` gives once the step is built.
    pub(crate) fn reads_layers(&self) -> bool {
        self.nested_leaves().iter().any(|leaf| {
            !matches!(
                leaf,
                Source::Column { .. }
                    | Source::Col { .. }
                    | Source::Embedding { .. }
                    | Source::Outlier(_)
            )
        })
    }

    /// The values over `frame`'s rows, `frame` holding the columns it reads and
    /// `leaf_values` one series per leaf of [`Prepared::leaves`], in that order. `table`
    /// names the table in errors and `A` is its axis.
    ///
    /// # Errors
    /// `CP-E205` if it orders an `Enum` column against a label or a column its categories
    /// do not cover ([`compare_categories`]); `CP-E113` if Polars cannot evaluate it over the frame (a table that changed
    /// since the plan was built), or the result does not have one value per row.
    pub(crate) fn evaluate<A: ExprAxis>(
        &self,
        mut frame: DataFrame,
        leaf_values: Vec<Series>,
        table: &str,
    ) -> Result<Series, CytoplexError> {
        let corrupt = |problem: String| CytoplexError::CorruptTable {
            path: table.to_owned(),
            problem,
        };
        let height = frame.height();
        for (position, values) in leaf_values.into_iter().enumerate() {
            frame
                .with_column(values.with_name(leaf_name(position).into()).into())
                .map_err(|error| corrupt(error.to_string()))?;
        }
        let leaves = &self.leaves;
        let lowered = self
            .node
            .to_polars_with(&|source| match source {
                Source::Column { name } => Some(col(name.as_str())),
                other => leaves
                    .iter()
                    .position(|leaf| leaf == other)
                    .map(|position| col(leaf_name(position))),
            })
            .ok_or_else(|| corrupt("the expression does not lower to Polars".to_owned()))?;
        let lowered = compare_categories::<A>(&self.node, lowered, &frame)?;
        // Polars runs a one-row column as a scalar, through other float kernels than
        // longer columns (`x / c` rather than `x * (1 / c)`), so a block of one row
        // would give other bits (R11). One row is evaluated as two equal rows.
        if height == 1 {
            frame = frame
                .vstack(&frame)
                .map_err(|error| corrupt(error.to_string()))?;
        }
        let result = frame
            .clone()
            .lazy()
            .with_column(lowered.alias(VALUE))
            .select([col(VALUE)])
            .collect()
            .map_err(|error| corrupt(error.to_string()))?;
        let mut values = result
            .column(VALUE)
            .map_err(|error| corrupt(error.to_string()))?
            .as_materialized_series()
            .clone();
        if height == 1 {
            values = values.head(Some(1));
        }
        if values.len() != height {
            return Err(corrupt(format!(
                "the expression gave {} values for {height} rows",
                values.len()
            )));
        }
        with_categories(&self.node, values, &frame).map_err(|error| corrupt(error.to_string()))
    }
}

/// The column every evaluation writes its result to.
const VALUE: &str = "__cytoplex_value";

fn leaf_name(position: usize) -> String {
    format!("__cytoplex_leaf{position}")
}

/// Every source leaf of `node`, in depth-first order (with repeats). Iterative: plan
/// JSON allows 1000-deep trees (memory/plan_json_floats_and_depth.md).
fn sources(node: &ExprNode) -> Vec<&Source> {
    let mut found = Vec::new();
    let mut stack = vec![node];
    while let Some(node) = stack.pop() {
        match node {
            ExprNode::Source(source) => found.push(source),
            ExprNode::Literal(_) => {}
            ExprNode::Binary { left, right, .. } => {
                stack.push(right);
                stack.push(left);
            }
            ExprNode::Not(input)
            | ExprNode::Str { input, .. }
            | ExprNode::Null { input, .. }
            | ExprNode::Log1p(input)
            | ExprNode::IsIn { input, .. }
            | ExprNode::Replace { input, .. } => {
                stack.push(input);
            }
        }
    }
    found
}

/// The rows where `values` is true; null and false rows are dropped (R9).
///
/// # Errors
/// `CP-E113` if `values` is not boolean (`table` names the table).
pub(crate) fn mask(values: &Series, table: &str) -> Result<Vec<bool>, CytoplexError> {
    let values = values.bool().map_err(|error| CytoplexError::CorruptTable {
        path: table.to_owned(),
        problem: format!("a filter predicate gave {error}"),
    })?;
    Ok(values.iter().map(|value| value == Some(true)).collect())
}

/// `values` as a column of the declared `dtype`, named `name`. A string result stays as
/// it is for a declared `String` or `Enum` (a plain read of an `Enum` column keeps its
/// categories).
///
/// # Errors
/// `CP-E113` if Polars cannot cast it.
pub(crate) fn cast(
    values: Series,
    name: &str,
    dtype: &ColumnDtype,
    table: &str,
) -> Result<Series, CytoplexError> {
    let target = match dtype {
        ColumnDtype::Boolean => DataType::Boolean,
        ColumnDtype::Int8 => DataType::Int8,
        ColumnDtype::Int16 => DataType::Int16,
        ColumnDtype::Int32 => DataType::Int32,
        ColumnDtype::Int64 => DataType::Int64,
        ColumnDtype::UInt8 => DataType::UInt8,
        ColumnDtype::UInt16 => DataType::UInt16,
        ColumnDtype::UInt32 => DataType::UInt32,
        ColumnDtype::UInt64 => DataType::UInt64,
        ColumnDtype::Float32 => DataType::Float32,
        ColumnDtype::Float64 => DataType::Float64,
        ColumnDtype::String | ColumnDtype::Enum { .. } => {
            if matches!(
                values.dtype(),
                DataType::String | DataType::Enum(..) | DataType::Categorical(..)
            ) {
                return Ok(values.with_name(name.into()));
            }
            DataType::String
        }
    };
    let cast = values
        .cast(&target)
        .map_err(|error| CytoplexError::CorruptTable {
            path: table.to_owned(),
            problem: format!("column '{name}' cannot be cast to {target}: {error}"),
        })?;
    Ok(cast.with_name(name.into()))
}
