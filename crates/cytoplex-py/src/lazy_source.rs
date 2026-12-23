//! Lazy Polars frames whose rows cytoplex makes when they are collected (`Table.lazy`,
//! `rank_genes_groups`, `differential_expression`).
//!
//! Does: register a Rust function as a Polars IO source, on every Polars the wheel
//! accepts (issue 71): `is_pure` is passed only to a Polars that takes it, `Enum` columns
//! stay `Enum`, and an error is raised as it is (through `pl.defer`, Polars 1
//! raises its own instead). Applies what Polars pushes down: the columns, the
//! number of rows, the filter.
//! Does not: read or compute anything itself.

use crate::handoff::version_at_least;
use pyo3::prelude::*;
use pyo3::types::{PyCFunction, PyDict, PyIterator, PyList, PyTuple};

/// The arguments Polars calls an IO source with: the columns to read (`None` for all),
/// the filter and the number of first rows to read, before it applies (`None` for neither),
/// and a batch size (a hint, not used).
type SourceArguments<'py> = (
    Option<Vec<String>>,
    Option<Bound<'py, PyAny>>,
    Option<usize>,
    Option<usize>,
);

/// A `pl.LazyFrame` of `schema` that calls `read` each time it is collected, with the
/// columns the query uses (`None` for all; `read` may return more). `read` returns a
/// `pl.DataFrame`. `is_pure` says that two reads give the same rows, so a query that uses
/// the frame twice may read it once (a Polars without the argument reads it twice).
///
/// # Errors
/// Those of Polars registering the source.
pub fn lazy_frame<'py, F>(
    py: Python<'py>,
    schema: &Bound<'py, PyAny>,
    is_pure: bool,
    read: F,
) -> PyResult<Bound<'py, PyAny>>
where
    F: for<'a> Fn(Python<'a>, Option<&[String]>) -> PyResult<Bound<'a, PyAny>>
        + Send
        + Sync
        + 'static,
{
    let source = PyCFunction::new_closure(
        py,
        None,
        None,
        move |arguments: &Bound<'_, PyTuple>,
              _: Option<&Bound<'_, PyDict>>|
              -> PyResult<Py<PyIterator>> {
            let py = arguments.py();
            let (names, predicate, n_rows, _): SourceArguments<'_> = arguments.extract()?;
            // Read here, not in the iterator: Polars 1 replaces an error the
            // iterator raises by its own, but not one this call raises.
            let mut frame = read(py, names.as_deref())?;
            if let Some(names) = names {
                frame = frame.call_method1("select", (names,))?;
            }
            // `n_rows` counts the rows read, before the filter: `.head(n).filter(...)`.
            if let Some(n_rows) = n_rows {
                frame = frame.call_method1("head", (n_rows,))?;
            }
            if let Some(predicate) = predicate {
                frame = frame.call_method1("filter", (predicate,))?;
            }
            Ok(PyList::new(py, [frame])?.try_iter()?.unbind())
        },
    )?;
    let register = py
        .import("polars.io.plugins")?
        .getattr("register_io_source")?;
    let keywords = PyDict::new(py);
    keywords.set_item("schema", schema)?;
    if is_pure {
        let parameters = py
            .import("inspect")?
            .call_method1("signature", (&register,))?
            .getattr("parameters")?;
        if parameters.contains("is_pure")? {
            keywords.set_item("is_pure", true)?;
        }
    }
    let lazy = register.call((source,), Some(&keywords))?;
    if version_at_least(py, "polars", (1, 32))? {
        return Ok(lazy);
    }
    // Polars 1.25 to 1.31 collects an `Enum` from any IO source as a `Categorical`,
    // though its schema says `Enum`; a cast gives the dtype back.
    let enum_type = py.import("polars")?.getattr("Enum")?;
    let casts = PyDict::new(py);
    for item in schema.call_method0("items")?.try_iter()? {
        let (name, dtype): (String, Bound<'py, PyAny>) = item?.extract()?;
        if dtype.is_instance(&enum_type)? {
            casts.set_item(name, dtype)?;
        }
    }
    if casts.is_empty() {
        return Ok(lazy);
    }
    lazy.call_method1("cast", (casts,))
}
