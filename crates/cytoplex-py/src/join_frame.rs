//! Read the Polars frame of `join_cells` and `join_features` into the plan (issue #21).
//!
//! Does: copy the ID column and every other column of a `polars.DataFrame` once, through
//! Python values; hold text (`String`, `Categorical`) as an `Enum` of its distinct values
//! in byte order, as a store does, and an `Enum` with its own category list.
//! Does not: check names, repeated IDs or matches (the plan's builder does).

use cytoplex_core::{Axis, ColumnDtype};
use cytoplex_error::CytoplexError;
use cytoplex_plan::{JoinTable, JoinedColumn, JoinedValues, Plan};
use pyo3::prelude::*;

use crate::atlas::wrong_type;
use crate::errors::to_py_err;
use crate::terminal::invalid;

/// The frame's columns shown in an error that asks for one of them.
const SHOWN_COLUMNS: usize = 10;

/// `frame` joined to the table of `axis` by its column `on`.
///
/// # Errors
/// `CP-E205` for anything but a `polars.DataFrame`; `CP-E215` for a missing `on` column,
/// one that is not text or holds a null, and a column of a dtype no store holds.
pub(crate) fn joined_frame(
    py: Python<'_>,
    axis: Axis,
    frame: &Bound<'_, PyAny>,
    on: &str,
) -> PyResult<JoinTable> {
    let method = match axis {
        Axis::Cells => "join_cells",
        Axis::Features => "join_features",
    };
    let refuse = |error: CytoplexError| to_py_err(py, &error);
    if !frame.is_instance(&py.import("polars")?.getattr("DataFrame")?)? {
        let error = wrong_type(method, "a polars.DataFrame", frame);
        return Err(refuse(error));
    }
    let names: Vec<String> = frame.getattr("columns")?.extract()?;
    if !names.iter().any(|name| name == on) {
        let mut shown = names
            .iter()
            .take(SHOWN_COLUMNS)
            .map(|name| format!("'{name}'"))
            .collect::<Vec<_>>()
            .join(", ");
        if names.len() > SHOWN_COLUMNS {
            shown.push_str(", ...");
        }
        return Err(refuse(invalid(
            method,
            "on",
            format!("'{on}'"),
            "the frame has no column of that name",
            &format!("the frame's column of IDs (it has {shown})"),
        )));
    }
    let id_column = frame.call_method1("get_column", (on,))?;
    let dtype = dtype_name(&id_column)?;
    if !matches!(dtype.as_str(), "String" | "Categorical" | "Enum") {
        return Err(refuse(invalid(
            method,
            "on",
            format!("'{on}'"),
            &format!("it has dtype {dtype}, and IDs are text"),
            "a column of dtype String (cast it first, such as with pl.col(...).cast(pl.String))",
        )));
    }
    let mut ids = Vec::new();
    for (row, id) in text(py, &id_column)?.into_iter().enumerate() {
        let Some(id) = id else {
            return Err(refuse(invalid(
                method,
                "on",
                format!("'{on}'"),
                &format!("its value in row {row} is null"),
                "a column without nulls (such as that of frame.drop_nulls(subset=...))",
            )));
        };
        ids.push(id);
    }
    let columns = names
        .into_iter()
        .filter(|name| name != on)
        .map(|name| {
            let series = frame.call_method1("get_column", (&name,))?;
            joined_column(py, method, name, &series)
        })
        .collect::<PyResult<_>>()?;
    Ok(JoinTable::new(axis, ids, columns))
}

/// The name of the dtype class of `series`, without its parameters.
pub(crate) fn dtype_name(series: &Bound<'_, PyAny>) -> PyResult<String> {
    series
        .getattr("dtype")?
        .call_method0("base_type")?
        .getattr("__name__")?
        .extract()
}

pub(crate) fn text(py: Python<'_>, series: &Bound<'_, PyAny>) -> PyResult<Vec<Option<String>>> {
    let string = py.import("polars")?.getattr("String")?;
    series
        .call_method1("cast", (string,))?
        .call_method0("to_list")?
        .extract()
}

fn joined_column(
    py: Python<'_>,
    method: &str,
    name: String,
    series: &Bound<'_, PyAny>,
) -> PyResult<JoinedColumn> {
    use ColumnDtype as D;
    let found = dtype_name(series)?;
    let labels = |values: &JoinedValues| D::Enum {
        n_categories: match values {
            JoinedValues::Enum { categories, .. } => Some(categories.len() as u64),
            _ => None,
        },
        ordered: false,
    };
    let dtype = match found.as_str() {
        "String" | "Categorical" => {
            let values = JoinedValues::from_text(&text(py, series)?);
            return Ok(JoinedColumn {
                name,
                dtype: labels(&values),
                values,
            });
        }
        "Enum" => {
            let values = JoinedValues::Enum {
                categories: series
                    .getattr("dtype")?
                    .getattr("categories")?
                    .call_method0("to_list")?
                    .extract()?,
                codes: series
                    .call_method0("to_physical")?
                    .call_method0("to_list")?
                    .extract()?,
            };
            return Ok(JoinedColumn {
                name,
                dtype: labels(&values),
                values,
            });
        }
        "Boolean" => D::Boolean,
        "Int8" => D::Int8,
        "Int16" => D::Int16,
        "Int32" => D::Int32,
        "Int64" => D::Int64,
        "UInt8" => D::UInt8,
        "UInt16" => D::UInt16,
        "UInt32" => D::UInt32,
        "UInt64" => D::UInt64,
        "Float32" => D::Float32,
        "Float64" => D::Float64,
        other => {
            let error = Plan::joined_dtype_error(method, &name, other);
            return Err(to_py_err(py, &error));
        }
    };
    let list = series.call_method0("to_list")?;
    let values = match dtype {
        D::Boolean => JoinedValues::Boolean(list.extract()?),
        D::Int8 | D::Int16 | D::Int32 | D::Int64 => JoinedValues::Integer(list.extract()?),
        D::Float32 | D::Float64 => JoinedValues::Float(list.extract()?),
        _ => JoinedValues::Unsigned(list.extract()?),
    };
    Ok(JoinedColumn {
        name,
        dtype,
        values,
    })
}
