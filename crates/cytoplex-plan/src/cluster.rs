//! The node that clusters cells on a graph: Leiden or Louvain.
//!
//! Does: hold the method, the graph (a cell graph of the plan: `CP-E109` otherwise),
//! the resolution (positive and finite: `CP-E215`), Leiden's limit on its iterations, the
//! seed and the output column.
//! Its output schema adds the cell column `into` (replacing one of that name) as
//! an unordered `Enum`, with no lineage: scanpy stores cluster labels as categorical
//! strings (`'0'`, `'1'`, ...). How many there are is known only when the plan runs, so
//! the schema has no category count (`ColumnDtype::LABELS`). Changes no axis; cross-cell.
//! With [`RestrictTo`] (issue #84, scanpy's `restrict_to`) only the cells with some labels
//! of a cell column are clustered; the others keep that column's label.
//! Does not: cluster (cytoplex-exec's `leiden.rs`, task 6.8, which hands the column to the
//! stream as an `Enum` of the clusters' numbers).

use std::fmt;
use std::sync::Arc;

use cytoplex_core::{Axis, CellExpr, ColumnDtype, ColumnSchema, ExprNode, Source};
use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::node::{CellScope, LogicalNode, Transform};
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;

/// The community detection method.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClusterMethod {
    /// Leiden.
    Leiden,
    /// Louvain.
    Louvain,
}

impl ClusterMethod {
    /// The method's name, also the plan method and scanpy's default column.
    pub fn name(self) -> &'static str {
        match self {
            Self::Leiden => "leiden",
            Self::Louvain => "louvain",
        }
    }
}

/// The cells a clustering is restricted to (scanpy's `restrict_to`): those whose label in
/// `column` is one of `groups`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RestrictTo {
    /// The cell column holding the labels, resolved to its full name (R6).
    pub column: String,
    /// The labels clustered again, together, in the order the new labels name them.
    pub groups: Vec<String>,
}

/// The parameters of a clustering.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Cluster {
    /// Leiden or Louvain.
    pub method: ClusterMethod,
    /// The cell graph clustered (scanpy's `obsp['connectivities']` by default).
    pub graph: String,
    /// Higher values give more clusters.
    pub resolution: f64,
    /// The most iterations of Leiden, at least 1; `None` until one moves no cell (scanpy's
    /// -1). Louvain has none and takes only `None`.
    pub n_iterations: Option<u64>,
    /// The random seed (R7).
    pub seed: u64,
    /// The cell column written (scanpy's `key_added`).
    pub into: String,
    /// The cells clustered; `None` for every cell.
    pub restrict_to: Option<RestrictTo>,
}

impl LogicalNode for Cluster {
    fn name(&self) -> &'static str {
        match self.method {
            ClusterMethod::Leiden => "LEIDEN",
            ClusterMethod::Louvain => "LOUVAIN",
        }
    }

    fn method(&self) -> &'static str {
        self.method.name()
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
            "{:?} -> {:?} resolution={} seed={}",
            self.graph, self.into, self.resolution, self.seed
        )?;
        if let Some(n_iterations) = self.n_iterations {
            write!(formatter, " n_iterations={n_iterations}")?;
        }
        match &self.restrict_to {
            Some(RestrictTo { column, groups }) => {
                write!(formatter, " restrict_to={column:?} in {groups:?}")
            }
            None => Ok(()),
        }
    }
}

impl Transform for Cluster {
    fn output_schema(&self, input: &PlanSchema) -> PlanSchema {
        input.clone().with_column(
            Axis::Cells,
            ColumnSchema::new(self.into.clone(), ColumnDtype::LABELS),
        )
    }
}

impl Plan {
    /// This plan with the cells clustered on `params.graph` into cell column
    /// `params.into`.
    ///
    /// # Errors
    /// `CP-E109` if the plan has no cell graph of that name; `CP-E215` for a
    /// resolution that is not positive and finite, 0 iterations, a limit on Louvain's, or an `into` that breaks
    /// format.md §5.6 (empty, or with `:`) or is reserved (`cell_id`, `feature_id`), or
    /// a `restrict_to` whose column does not hold labels or whose groups are empty or
    /// repeated; any error of [`Plan::resolve`] for its column; `CP-E216` if this plan ends
    /// in a sink.
    pub fn cluster(self: &Arc<Self>, mut params: Cluster) -> Result<Arc<Self>, CytoplexError> {
        let method = params.method.name();
        self.check_open(method)?;
        self.output_schema()
            .graph(&params.graph)
            .filter(|graph| graph.axis == Axis::Cells)
            .ok_or_else(|| self.missing_member("cell graph", &params.graph))?;
        Self::check_positive(method, "resolution", params.resolution)?;
        if let Some(n_iterations) = params.n_iterations
            && (n_iterations == 0 || params.method == ClusterMethod::Louvain)
        {
            let (problem, accepted) = match params.method {
                ClusterMethod::Leiden => (
                    "it is not at least 1",
                    "an int of at least 1, or -1 to repeat until no cell moves",
                ),
                ClusterMethod::Louvain => ("louvain has no such limit", "no n_iterations"),
            };
            let value = n_iterations.to_string();
            return Err(Self::invalid_argument(
                method,
                "n_iterations",
                &value,
                problem,
                accepted,
            ));
        }
        Self::check_column_name(method, "into", Axis::Cells, &params.into)?;
        if let Some(restrict_to) = &mut params.restrict_to {
            self.check_restrict_to(method, restrict_to)?;
        }
        Ok(self.extend(params, Self::Cluster))
    }

    /// Resolve the column of `restrict_to` (R6) and check it and the groups.
    fn check_restrict_to(
        self: &Arc<Self>,
        method: &str,
        restrict_to: &mut RestrictTo,
    ) -> Result<(), CytoplexError> {
        let resolved = self.resolve(&CellExpr::column(&restrict_to.column))?;
        if let ExprNode::Source(Source::Column { name }) = resolved.node().as_ref() {
            restrict_to.column.clone_from(name);
        }
        let RestrictTo { column, groups } = restrict_to;
        let refuse = |value: &str, problem: &str, accepted: &str| {
            Err(Self::invalid_argument(
                method,
                "restrict_to",
                value,
                problem,
                accepted,
            ))
        };
        let dtype = self.output_schema().column(Axis::Cells, column);
        if let Some(dtype) = dtype.map(|column| column.dtype)
            && !matches!(dtype, ColumnDtype::String | ColumnDtype::Enum { .. })
        {
            return refuse(
                &format!("('{column}', ...)"),
                &format!("the column is {}, not labels", dtype.name()),
                "a cell column of labels (Enum or String) and a list of its labels",
            );
        }
        if groups.is_empty() {
            return refuse(
                &format!("('{column}', [])"),
                "it names no group",
                "a cell column and at least one of its labels",
            );
        }
        let repeated =
            (groups.iter().enumerate()).find(|(at, group)| groups[..*at].contains(group));
        if let Some((_, group)) = repeated {
            return refuse(
                &format!("('{column}', {groups:?})"),
                &format!("it names the group '{group}' twice"),
                "a cell column and a list of different labels",
            );
        }
        Ok(())
    }
}
