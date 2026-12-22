//! The node that adds cell or feature columns computed outside cytoplex, matched by ID:
//! `join_cells` and `join_features` (issue #21).
//!
//! Does: hold the joined frame by value (its IDs and its other columns), shared behind an
//! `Arc` so plans built on it copy nothing. A left join: the axis does not change, a cell
//! or feature whose ID the frame does not have gets null, and an ID the store does not have
//! is ignored. Its output schema replaces a column of the same name in place and appends
//! the others, as `with_cells` does, each without lineage. Per-cell: a value depends on
//! the cell's own ID alone, so cell filters may move across the node. `join_features`
//! refuses a frame none of whose IDs the scanned store has (a plan holds the feature IDs).
//! Does not: look a cell ID up (a plan holds none; the executor does, and refuses a frame
//! without a match when the plan runs), or read a Python frame (cytoplex-py).

use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

use cytoplex_core::{Axis, ColumnDtype, ColumnSchema};
use cytoplex_error::CytoplexError;

use crate::node::{CellScope, LogicalNode, Transform};
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;
use crate::select_features::quoted;

/// What a joined column may hold, for error messages.
const ACCEPTED_DTYPES: &str = "columns of dtype Boolean, Int8 to Int64, UInt8 to UInt64, \
                               Float32, Float64, String, Categorical or Enum (cast the others)";

/// The values of a joined column, `None` for null, in the widest type of their kind.
#[derive(Debug, Clone)]
pub enum JoinedValues {
    /// `Boolean`.
    Boolean(Vec<Option<bool>>),
    /// `Int8` to `Int64`.
    Integer(Vec<Option<i64>>),
    /// `UInt8` to `UInt64`.
    Unsigned(Vec<Option<u64>>),
    /// `Float32` (each value exactly) and `Float64`.
    Float(Vec<Option<f64>>),
    /// `Enum`: positions in the category list.
    Enum {
        /// The categories, used or not, in order.
        categories: Vec<String>,
        /// Each row's position in `categories`.
        codes: Vec<Option<u32>>,
    },
}

impl JoinedValues {
    /// Text values as an `Enum` whose categories are the distinct ones in byte order, as
    /// a store holds a text column (format.md §5.4).
    pub fn from_text(values: &[Option<String>]) -> Self {
        let mut categories: Vec<&str> = values.iter().flatten().map(String::as_str).collect();
        categories.sort_unstable();
        categories.dedup();
        let codes = values
            .iter()
            .map(|value| {
                let found = categories.binary_search(&value.as_deref()?).ok()?;
                u32::try_from(found).ok()
            })
            .collect();
        Self::Enum {
            categories: categories.into_iter().map(str::to_owned).collect(),
            codes,
        }
    }

    /// The number of values.
    pub fn len(&self) -> usize {
        match self {
            Self::Boolean(values) => values.len(),
            Self::Integer(values) => values.len(),
            Self::Unsigned(values) => values.len(),
            Self::Float(values) => values.len(),
            Self::Enum { codes, .. } => codes.len(),
        }
    }

    /// Whether there are no values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Why they cannot be a column of `dtype`, or `None` if they can.
    fn problem(&self, dtype: ColumnDtype) -> Option<String> {
        use ColumnDtype as D;
        let outside = |found: Option<String>| {
            found.map(|value| format!("the value {value} is outside {}", dtype.name()))
        };
        match (self, dtype) {
            (Self::Boolean(_), D::Boolean) | (Self::Float(_), D::Float32 | D::Float64) => None,
            (Self::Integer(values), D::Int8 | D::Int16 | D::Int32 | D::Int64) => {
                let fits = |value: i64| match dtype {
                    D::Int8 => i8::try_from(value).is_ok(),
                    D::Int16 => i16::try_from(value).is_ok(),
                    D::Int32 => i32::try_from(value).is_ok(),
                    _ => true,
                };
                let found = values.iter().flatten().find(|value| !fits(**value));
                outside(found.map(ToString::to_string))
            }
            (Self::Unsigned(values), D::UInt8 | D::UInt16 | D::UInt32 | D::UInt64) => {
                let fits = |value: u64| match dtype {
                    D::UInt8 => u8::try_from(value).is_ok(),
                    D::UInt16 => u16::try_from(value).is_ok(),
                    D::UInt32 => u32::try_from(value).is_ok(),
                    _ => true,
                };
                let found = values.iter().flatten().find(|value| !fits(**value));
                outside(found.map(ToString::to_string))
            }
            (Self::Enum { categories, codes }, D::Enum { .. }) => {
                let mut seen = HashSet::new();
                if let Some(twice) = categories.iter().find(|name| !seen.insert(name.as_str())) {
                    return Some(format!("the category {} is listed twice", quoted(twice)));
                }
                let found = codes
                    .iter()
                    .flatten()
                    .find(|code| **code as usize >= categories.len());
                found.map(|code| {
                    format!(
                        "the code {code} names none of {} categories",
                        categories.len()
                    )
                })
            }
            _ => Some(format!("its values are not of dtype {}", dtype.name())),
        }
    }
}

/// Equal when every value is, floats by their bits (as `GivenValues`: sub-plan reuse must
/// not merge plans whose outputs differ).
impl PartialEq for JoinedValues {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Boolean(left), Self::Boolean(right)) => left == right,
            (Self::Integer(left), Self::Integer(right)) => left == right,
            (Self::Unsigned(left), Self::Unsigned(right)) => left == right,
            (Self::Float(left), Self::Float(right)) => left
                .iter()
                .map(|value| value.map(f64::to_bits))
                .eq(right.iter().map(|value| value.map(f64::to_bits))),
            (
                Self::Enum { categories, codes },
                Self::Enum {
                    categories: other_categories,
                    codes: other_codes,
                },
            ) => categories == other_categories && codes == other_codes,
            _ => false,
        }
    }
}

/// One column a join adds.
#[derive(Debug, Clone, PartialEq)]
pub struct JoinedColumn {
    /// Its name, in the frame and in the plan.
    pub name: String,
    /// Its dtype.
    pub dtype: ColumnDtype,
    /// One value per ID of the frame.
    pub values: JoinedValues,
}

/// The frame a join holds.
#[derive(Debug, PartialEq)]
struct JoinedFrame {
    ids: Vec<String>,
    columns: Vec<JoinedColumn>,
}

/// The parameters of `join_cells` and `join_features`: a frame given by value.
#[derive(Debug, Clone)]
pub struct JoinTable {
    axis: Axis,
    frame: Arc<JoinedFrame>,
}

impl JoinTable {
    /// `columns`, whose `i`-th values belong to the cell or feature `ids[i]`. Checked by
    /// [`Plan::join_table`].
    pub fn new(axis: Axis, ids: Vec<String>, columns: Vec<JoinedColumn>) -> Self {
        Self {
            axis,
            frame: Arc::new(JoinedFrame { ids, columns }),
        }
    }

    /// The table it writes to.
    pub fn axis(&self) -> Axis {
        self.axis
    }

    /// The frame's cell or feature IDs, in its order.
    pub fn ids(&self) -> &[String] {
        &self.frame.ids
    }

    /// The columns it adds, in the frame's order.
    pub fn columns(&self) -> &[JoinedColumn] {
        &self.frame.columns
    }

    /// `CP-E215`: none of the frame's IDs is one of the store's, of which `known` is the
    /// first.
    pub fn no_match(&self, known: Option<&str>) -> CytoplexError {
        let kind = match self.axis {
            Axis::Cells => "cell",
            Axis::Features => "feature",
        };
        let problem = match (self.frame.ids.first(), known) {
            (None, _) => "it has no row, so it matches nothing".to_owned(),
            (Some(given), Some(known)) => format!(
                "none of its IDs is a {kind} of the scanned store: its first is {}, the \
                 store's is {}",
                quoted(given),
                quoted(known)
            ),
            (Some(_), None) => format!("the scanned store has no {kind}"),
        };
        Plan::invalid_argument(
            self.method(),
            "frame",
            &format!("{} IDs", self.frame.ids.len()),
            &problem,
            &format!("a frame whose IDs are written as the store's {kind}_id column writes them"),
        )
    }
}

impl PartialEq for JoinTable {
    fn eq(&self, other: &Self) -> bool {
        self.axis == other.axis
            && (Arc::ptr_eq(&self.frame, &other.frame) || self.frame == other.frame)
    }
}

impl LogicalNode for JoinTable {
    fn name(&self) -> &'static str {
        match self.axis {
            Axis::Cells => "JOIN_CELLS",
            Axis::Features => "JOIN_FEATURES",
        }
    }

    fn method(&self) -> &'static str {
        match self.axis {
            Axis::Cells => "join_cells",
            Axis::Features => "join_features",
        }
    }

    fn changes_axis(&self) -> Option<Axis> {
        None
    }

    fn cell_scope(&self) -> CellScope {
        CellScope::PerCell
    }

    fn describe(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (position, column) in self.frame.columns.iter().enumerate() {
            if position > 0 {
                formatter.write_str(", ")?;
            }
            write!(formatter, "{:?}", column.name)?;
        }
        write!(formatter, " ({} IDs)", self.frame.ids.len())
    }
}

impl Transform for JoinTable {
    fn output_schema(&self, input: &PlanSchema) -> PlanSchema {
        self.frame
            .columns
            .iter()
            .fold(input.clone(), |schema, column| {
                schema.with_column(
                    self.axis,
                    ColumnSchema::new(column.name.clone(), column.dtype),
                )
            })
    }
}

impl Plan {
    /// This plan with the columns of `params` added to its cell or feature table, or
    /// replacing those of the same name, each row matched by ID (a left join).
    ///
    /// # Errors
    /// `CP-E215` for a frame without rows, without a column besides its IDs or with a
    /// repeated ID; for a column name that breaks format.md §5.6, is reserved or is
    /// repeated; for values that do not fit their dtype or the number of IDs; and for
    /// feature IDs none of which the scanned store has. `CP-E216` if this plan ends in a
    /// sink.
    pub fn join_table(self: &Arc<Self>, params: JoinTable) -> Result<Arc<Self>, CytoplexError> {
        let method = params.method();
        self.check_open(method)?;
        let (ids, columns) = (params.ids(), params.columns());
        let invalid = |value: &str, problem: &str, accepted: &str| {
            Self::invalid_argument(method, "frame", value, problem, accepted)
        };
        if columns.is_empty() {
            return Err(invalid(
                "a frame of IDs only",
                "it has no column to add",
                "a frame with at least one column besides the IDs",
            ));
        }
        let mut names = HashSet::new();
        for column in columns {
            let name = quoted(&column.name);
            Self::check_column_name(method, "frame", params.axis, &column.name)?;
            if !names.insert(column.name.as_str()) {
                return Err(invalid(
                    &name,
                    "it names two columns",
                    "distinct column names",
                ));
            }
            if let Some(problem) = column.values.problem(column.dtype) {
                return Err(invalid(&name, &problem, ACCEPTED_DTYPES));
            }
            if column.values.len() != ids.len() {
                return Err(invalid(
                    &name,
                    &format!(
                        "it has {} values for {} IDs",
                        column.values.len(),
                        ids.len()
                    ),
                    "one value per ID",
                ));
            }
        }
        if ids.is_empty() {
            return Err(params.no_match(None));
        }
        let mut seen = HashSet::with_capacity(ids.len());
        if let Some(id) = ids.iter().find(|id| !seen.insert(id.as_str())) {
            return Err(invalid(
                &quoted(id),
                "this ID is in more than one row",
                "a frame with one row per ID (such as frame.unique(subset=...))",
            ));
        }
        if params.axis == Axis::Features {
            let known = self.state().feature_ids.ordered();
            if !known.iter().any(|id| seen.contains(id.as_str())) {
                return Err(params.no_match(known.first().map(String::as_str)));
            }
        }
        Ok(self.extend(params, Self::JoinTable))
    }

    /// `CP-E215`: `column` of a joined frame has the Polars dtype `dtype`, which no
    /// store holds.
    pub fn joined_dtype_error(method: &str, column: &str, dtype: &str) -> CytoplexError {
        Self::invalid_argument(
            method,
            "frame",
            &quoted(column),
            &format!("it has dtype {dtype}, which a store does not hold"),
            ACCEPTED_DTYPES,
        )
    }
}
