//! The columns of `join_cells` and `join_features` at run time (issue #21).
//!
//! Does: turn a join's columns into Polars series of their dtypes, find the frame's row of
//! each ID of a table ([`JoinedColumns::new`]; `CP-E215` when no row matches), and give
//! the columns at chosen positions of that table, null where the frame has no row.
//! Does not: change the rows of a block or a table.

use std::collections::HashMap;
use std::sync::Arc;

use cytoplex_core::ColumnDtype;
use cytoplex_error::CytoplexError;
use cytoplex_plan::{JoinTable, JoinedColumn, JoinedValues};
use polars::prelude::{
    DataType, FrozenCategories, IdxCa, IdxSize, NamedFrom, NewChunkedArray, PolarsError, Series,
    StringChunked,
};

use crate::expression::cast;

/// A join's columns and the row of each ID of the table it joins.
#[derive(Debug, Clone)]
pub(crate) struct JoinedColumns {
    columns: Arc<Vec<Series>>,
    /// The frame's row of the cell or feature at each position of the table.
    rows: Arc<Vec<Option<IdxSize>>>,
    path: Arc<str>,
}

impl JoinedColumns {
    /// `join` for the table at `path` whose IDs are `ids`.
    ///
    /// # Errors
    /// `CP-E215` if none of the frame's IDs is among `ids` (unless the table has no row
    /// to match); `CP-E113` if Polars cannot hold a column.
    pub(crate) fn new(
        join: &JoinTable,
        ids: &StringChunked,
        path: &str,
    ) -> Result<Self, CytoplexError> {
        let joined = Self::of_matches(join, ids, path)?;
        if !joined.rows.is_empty() && joined.rows.iter().all(Option::is_none) {
            return Err(join.no_match(ids.iter().flatten().next()));
        }
        Ok(joined)
    }

    /// [`JoinedColumns::new`] for a table that may hold none of the frame's IDs.
    pub(crate) fn of_matches(
        join: &JoinTable,
        ids: &StringChunked,
        path: &str,
    ) -> Result<Self, CytoplexError> {
        let row_of: HashMap<&str, usize> = join
            .ids()
            .iter()
            .enumerate()
            .map(|(row, id)| (id.as_str(), row))
            .collect();
        let rows: Vec<Option<IdxSize>> = ids
            .iter()
            .map(|id| {
                id.and_then(|id| row_of.get(id))
                    .map(|row| IdxSize::try_from(*row))
                    .transpose()
            })
            .collect::<Result<_, _>>()
            .map_err(|_| corrupt(path, "the joined frame has too many rows".to_owned()))?;
        let columns = join
            .columns()
            .iter()
            .map(|column| series(column, path))
            .collect::<Result<_, _>>()?;
        Ok(Self {
            columns: Arc::new(columns),
            rows: Arc::new(rows),
            path: path.into(),
        })
    }

    /// Each column's values for the cells or features at `positions` of the table.
    pub(crate) fn at(&self, positions: &[u64]) -> Result<Vec<Series>, CytoplexError> {
        let rows: Vec<Option<IdxSize>> = positions
            .iter()
            .map(|position| {
                let position = usize::try_from(*position).ok()?;
                self.rows.get(position).copied().flatten()
            })
            .collect();
        let rows = IdxCa::from_slice_options("rows".into(), &rows);
        self.columns
            .iter()
            .map(|column| {
                column
                    .take(&rows)
                    .map_err(|error| corrupt(&self.path, error.to_string()))
            })
            .collect()
    }
}

/// `column` as a Polars series of its dtype.
fn series(column: &JoinedColumn, path: &str) -> Result<Series, CytoplexError> {
    let name = || column.name.as_str().into();
    let values = match &column.values {
        JoinedValues::Boolean(values) => Series::new(name(), values),
        JoinedValues::Integer(values) => Series::new(name(), values),
        JoinedValues::Unsigned(values) => Series::new(name(), values),
        JoinedValues::Float(values) => Series::new(name(), values),
        JoinedValues::Enum { categories, codes } => {
            return labels(name(), categories, codes)
                .map_err(|error| corrupt(path, error.to_string()));
        }
    };
    let dtype: &ColumnDtype = &column.dtype;
    cast(values, &column.name, dtype, path)
}

fn labels(
    name: polars::prelude::PlSmallStr,
    categories: &[String],
    codes: &[Option<u32>],
) -> Result<Series, PolarsError> {
    let frozen = FrozenCategories::new(categories.iter().map(String::as_str))?;
    let values: Vec<Option<&str>> = codes
        .iter()
        .map(|code| code.and_then(|code| categories.get(code as usize).map(String::as_str)))
        .collect();
    Series::new(name, values).strict_cast(&DataType::from_frozen_categories(frozen))
}

fn corrupt(path: &str, problem: String) -> CytoplexError {
    CytoplexError::CorruptTable {
        path: path.to_owned(),
        problem,
    }
}
