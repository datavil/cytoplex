//! The node that adds or replaces columns of the cell or the feature table, each
//! computed from an expression (Polars' `with_columns`).
//!
//! Does: hold the named expressions, each resolved against the input when built (R6;
//! an expression sees the input's columns, not its siblings', as in Polars). Names
//! must be distinct, valid column names (format.md §5.6: non-empty, no `:`) and not
//! reserved (`cell_id` and `feature_id` in either table, `symbol` in the feature table:
//! `CP-E215`). Its output schema replaces a column of the same name in place and
//! appends the others, each with no lineage (computed by this plan, so never stale)
//! and the dtype [`column_dtype`] declares (Polars' own inference). A feature column whose
//! expression reads values of the cells is marked `from_cells` (format.md §8, issue #16).
//! Changes no axis.
//! Cell columns are
//! per-cell; feature columns are cross-cell when they read more than feature metadata
//! (one cell's values, feature embeddings), per-cell otherwise.
//! Does not: evaluate anything (the executor, which casts each result to its declared
//! dtype so data and schema agree).

use std::cell::RefCell;
use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

use cytoplex_core::{
    Axis, CellExpr, ColumnDtype, ColumnSchema, Expr, ExprAxis, ExprNode, FeatureExpr,
    FeatureQcMetric, FloatDtype, LayerDtype, QcMetric, Source, holds_outlier,
};
use cytoplex_error::CytoplexError;
use polars::prelude::{DataFrame, DataType, IntoLazy, Series, col};

use crate::members::for_each_leaf;
use crate::node::{CellScope, LogicalNode, Transform};
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;
use crate::select_features::quoted;

/// The named expressions of a [`WithColumns`], on one axis.
#[derive(Debug, Clone, PartialEq)]
pub enum Columns {
    /// Cell table columns.
    Cells(Vec<(String, CellExpr)>),
    /// Feature table columns.
    Features(Vec<(String, FeatureExpr)>),
}

/// Adds or replaces table columns computed from expressions.
#[derive(Debug, Clone, PartialEq)]
pub struct WithColumns {
    columns: Columns,
}

impl WithColumns {
    /// The named, resolved expressions.
    pub fn columns(&self) -> &Columns {
        &self.columns
    }

    /// The table it writes to.
    pub fn axis(&self) -> Axis {
        match self.columns {
            Columns::Cells(_) => Axis::Cells,
            Columns::Features(_) => Axis::Features,
        }
    }
}

impl LogicalNode for WithColumns {
    fn name(&self) -> &'static str {
        match self.axis() {
            Axis::Cells => "WITH_CELLS",
            Axis::Features => "WITH_FEATURES",
        }
    }

    fn method(&self) -> &'static str {
        match self.axis() {
            Axis::Cells => "with_cells",
            Axis::Features => "with_features",
        }
    }

    fn changes_axis(&self) -> Option<Axis> {
        None
    }

    fn cell_scope(&self) -> CellScope {
        match &self.columns {
            Columns::Features(columns)
                if columns.iter().any(|(_, expr)| !expr.is_metadata_only()) =>
            {
                CellScope::CrossCell
            }
            // An outlier flag needs the medians over every cell first (task 6.22).
            Columns::Cells(columns)
                if columns.iter().any(|(_, expr)| holds_outlier(expr.node())) =>
            {
                CellScope::CrossCell
            }
            Columns::Cells(_) | Columns::Features(_) => CellScope::PerCell,
        }
    }

    fn describe(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.columns {
            Columns::Cells(columns) => write_columns(formatter, columns),
            Columns::Features(columns) => write_columns(formatter, columns),
        }
    }
}

fn write_columns<A: ExprAxis>(
    formatter: &mut fmt::Formatter<'_>,
    columns: &[(String, Expr<A>)],
) -> fmt::Result {
    for (position, (name, expr)) in columns.iter().enumerate() {
        if position > 0 {
            formatter.write_str(", ")?;
        }
        write!(formatter, "{name:?} = {expr}")?;
    }
    Ok(())
}

impl Transform for WithColumns {
    fn output_schema(&self, input: &PlanSchema) -> PlanSchema {
        fn add<A: ExprAxis>(schema: PlanSchema, columns: &[(String, Expr<A>)]) -> PlanSchema {
            let input = schema.clone();
            columns.iter().fold(schema, |schema, (name, expr)| {
                let dtype = column_dtype(&input, A::AXIS, expr.node());
                let mut column = ColumnSchema::new(name.clone(), dtype);
                column.from_cells = A::AXIS == Axis::Features && reads_cells(&input, expr.node());
                schema.with_column(A::AXIS, column)
            })
        }
        match &self.columns {
            Columns::Cells(columns) => add(input.clone(), columns),
            Columns::Features(columns) => add(input.clone(), columns),
        }
    }
}

/// Whether the feature expression `node` reads values computed from the cells: a layer, a
/// feature embedding (only `pca` computes one), or a feature column that itself describes
/// the cells. Feature metadata alone (`feature_column("chromosome") == "MT"`) does not.
fn reads_cells(schema: &PlanSchema, node: &ExprNode) -> bool {
    let mut found = false;
    for_each_leaf(node, &mut |source| {
        found |= match source {
            Source::Column { name } => schema
                .column(Axis::Features, name)
                .is_some_and(ColumnSchema::describes_cells),
            _ => true,
        };
    });
    found
}

/// The dtype a column computed by `node` on the table of `axis` is declared with.
///
/// A plain read keeps its dtype: a column's (`Enum` included), a matrix read the
/// layer's (`float32` is `Float32`, `uint32` is `UInt32`), an embedding component its
/// dtype. The replaced labels of an `Enum` column are an `Enum`, their number not known
/// (issue 81). Any other expression gets the dtype Polars infers for it, asked of Polars
/// itself with one empty stand-in column per leaf (`Enum` and `String` leaves stand in
/// as `String`; `uint32` matrix reads, detected features and detected cells as `Float64`,
/// so arithmetic on counts does not wrap, task 5.8), so supertypes, literals that adapt or
/// widen, and true division follow Polars exactly (`tests/it/column_dtype_polars.rs`). The
/// executor casts each result to the declared dtype. `Float64` if Polars cannot say
/// (resolution refuses such expressions first).
pub fn column_dtype(schema: &PlanSchema, axis: Axis, node: &ExprNode) -> ColumnDtype {
    match node {
        ExprNode::Source(source) => source_dtype(schema, axis, source),
        // Renamed labels are labels: how many are left is known once the plan runs. A
        // replaced copy of the IDs stays text, as the copy.
        ExprNode::Replace { input, .. } => match column_dtype(schema, axis, input) {
            ColumnDtype::Enum { .. } => ColumnDtype::LABELS,
            _ => ColumnDtype::String,
        },
        _ => inferred_dtype(schema, axis, node).unwrap_or(ColumnDtype::Float64),
    }
}

/// The dtype Polars infers for `node`, each leaf read as an empty column of its dtype.
fn inferred_dtype(schema: &PlanSchema, axis: Axis, node: &ExprNode) -> Option<ColumnDtype> {
    let leaves: RefCell<Vec<(Source, DataType)>> = RefCell::new(Vec::new());
    let leaf = |source: &Source| {
        let mut leaves = leaves.borrow_mut();
        let position = match leaves.iter().position(|(known, _)| known == source) {
            Some(position) => position,
            None => {
                let dtype =
                    polars_dtype(arithmetic_dtype(source, source_dtype(schema, axis, source)));
                leaves.push((source.clone(), dtype));
                leaves.len() - 1
            }
        };
        Some(col(format!("leaf{position}")))
    };
    let lowered = node.to_polars_with(&leaf)?.alias("out");
    let columns = leaves
        .into_inner()
        .into_iter()
        .enumerate()
        .map(|(position, (_, dtype))| {
            Series::new_empty(format!("leaf{position}").into(), &dtype).into()
        })
        .collect();
    let mut frame = DataFrame::new(0, columns).ok()?.lazy().select([lowered]);
    let schema = frame.collect_schema().ok()?;
    column_dtype_of(schema.get("out")?)
}

/// The dtype a leaf takes part in arithmetic with: a `uint32` matrix read (a feature's
/// values or a feature's profile) and detected features are `Float64`, so `counts - 10`
/// does not wrap as Polars' `UInt32` would (user decision, Nov 12, 2026; deviations.md,
/// task
/// 5.8). Table columns keep their dtype.
fn arithmetic_dtype(source: &Source, dtype: ColumnDtype) -> ColumnDtype {
    match (source, dtype) {
        (
            Source::FeatureValues { .. }
            | Source::CellValues { .. }
            | Source::Qc { .. }
            | Source::FeatureQc { .. },
            ColumnDtype::UInt32,
        ) => ColumnDtype::Float64,
        _ => dtype,
    }
}

fn polars_dtype(dtype: ColumnDtype) -> DataType {
    match dtype {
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
        ColumnDtype::String | ColumnDtype::Enum { .. } => DataType::String,
    }
}

fn column_dtype_of(dtype: &DataType) -> Option<ColumnDtype> {
    Some(match dtype {
        DataType::Boolean => ColumnDtype::Boolean,
        DataType::Int8 => ColumnDtype::Int8,
        DataType::Int16 => ColumnDtype::Int16,
        DataType::Int32 => ColumnDtype::Int32,
        DataType::Int64 => ColumnDtype::Int64,
        DataType::UInt8 => ColumnDtype::UInt8,
        DataType::UInt16 => ColumnDtype::UInt16,
        DataType::UInt32 => ColumnDtype::UInt32,
        DataType::UInt64 => ColumnDtype::UInt64,
        DataType::Float32 => ColumnDtype::Float32,
        DataType::Float64 => ColumnDtype::Float64,
        DataType::String => ColumnDtype::String,
        _ => return None,
    })
}

fn source_dtype(schema: &PlanSchema, axis: Axis, source: &Source) -> ColumnDtype {
    match source {
        Source::Column { name } | Source::Recompute { name } => schema
            .column(axis, name)
            .map_or(ColumnDtype::Float64, |column| column.dtype),
        Source::FeatureValues { layer, .. } | Source::CellValues { layer, .. } => {
            match layer.as_deref().and_then(|layer| schema.layer(layer)) {
                Some(layer) => match layer.dtype {
                    LayerDtype::Float32 => ColumnDtype::Float32,
                    LayerDtype::Uint32 => ColumnDtype::UInt32,
                },
                None => ColumnDtype::Float32,
            }
        }
        Source::Embedding { name, .. } => match schema.embedding(name).map(|e| e.dtype) {
            Some(FloatDtype::Float64) => ColumnDtype::Float64,
            Some(FloatDtype::Float32) | None => ColumnDtype::Float32,
        },
        // Counts and percentages in `f64` (scanpy: `float32`), detected features as
        // `UInt32` (scanpy: `int32`); deviations.md, task 6.1.
        Source::Qc { metric, .. } => match metric {
            QcMetric::FeaturesDetected => ColumnDtype::UInt32,
            QcMetric::TotalCounts
            | QcMetric::TotalCountsIn { .. }
            | QcMetric::PercentCountsIn { .. }
            | QcMetric::PercentCountsInTopFeatures { .. } => ColumnDtype::Float64,
        },
        // A flag, null for a null or `NaN` value (task 6.22).
        Source::Outlier(_) => ColumnDtype::Boolean,
        // As the per-cell metrics: detected cells as `UInt32` (scanpy: `int64`), sums,
        // means and percentages in `f64`; deviations.md, task 6.13.
        Source::FeatureQc { metric, .. } => match metric {
            FeatureQcMetric::CellsDetected => ColumnDtype::UInt32,
            FeatureQcMetric::TotalCounts
            | FeatureQcMetric::MeanCounts
            | FeatureQcMetric::PercentDropout => ColumnDtype::Float64,
        },
        // Resolved expressions hold no name left to resolve.
        Source::Col { .. } => ColumnDtype::Float32,
    }
}

impl Plan {
    /// This plan with cell columns added or replaced, each computed by its expression,
    /// resolved against this plan now (R6).
    ///
    /// # Errors
    /// Any error of [`Plan::resolve`]; `CP-E215` for a name that breaks format.md
    /// §5.6 (empty, or with `:`), is reserved or is repeated; `CP-E216` if this plan
    /// ends in a sink.
    pub fn with_cells(
        self: &Arc<Self>,
        columns: impl IntoIterator<Item = (String, CellExpr)>,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.check_open("with_cells")?;
        let columns = self.resolve_columns("with_cells", columns)?;
        Ok(self.extend(
            WithColumns {
                columns: Columns::Cells(columns),
            },
            Self::WithColumns,
        ))
    }

    /// This plan with feature columns added or replaced; as [`Plan::with_cells`].
    ///
    /// # Errors
    /// As [`Plan::with_cells`].
    pub fn with_features(
        self: &Arc<Self>,
        columns: impl IntoIterator<Item = (String, FeatureExpr)>,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.check_open("with_features")?;
        let columns = self.resolve_columns("with_features", columns)?;
        Ok(self.extend(
            WithColumns {
                columns: Columns::Features(columns),
            },
            Self::WithColumns,
        ))
    }

    fn resolve_columns<A: ExprAxis>(
        &self,
        method: &str,
        columns: impl IntoIterator<Item = (String, Expr<A>)>,
    ) -> Result<Vec<(String, Expr<A>)>, CytoplexError> {
        let mut names = HashSet::new();
        columns
            .into_iter()
            .map(|(name, expr)| {
                Self::check_column_name(method, "name", A::AXIS, &name)?;
                if !names.insert(name.clone()) {
                    return Err(Self::invalid_argument(
                        method,
                        "name",
                        &quoted(&name),
                        &format!("'{name}' is written twice"),
                        "a name used once per call",
                    ));
                }
                Ok((name, self.resolve(&expr)?))
            })
            .collect()
    }
}
