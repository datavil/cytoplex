//! The lazy frame over a stored table (issue 18): `Table.lazy` of a bare scan.
//!
//! Does: give a `polars.LazyFrame` whose schema comes from the table file's footer and
//! which reads, each time it is collected, the columns the query uses (Polars pushes its
//! projection down to the source). A store that is not the one scanned any more is
//! `CP-E127`.
//! Does not: run a plan (`materialize.rs`), or read an `.h5ad` file's table.

use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::Plan;
use cytoplex_store::{AtlasSource, TableAxis, read_table_layout};
use polars::prelude::DataFrame;
use pyo3::prelude::*;
use pyo3::types::{PyCFunction, PyDict, PyIterator, PyList, PyTuple};

use crate::errors::to_py_err;
use crate::handoff;
use crate::materialize::Materialized;

/// The arguments Polars calls an IO source with: the columns to read (`None` for all),
/// the filter and the number of first rows to read, before it applies (`None` for neither),
/// and a batch size (a hint, not used).
type SourceArguments<'py> = (
    Option<Vec<String>>,
    Option<Bound<'py, PyAny>>,
    Option<usize>,
    Option<usize>,
);

/// The lazy frame over the `axis` table of `store`, the store the bare scan `plan` reads.
///
/// # Errors
/// Those of [`read_table_layout`].
pub fn lazy_frame(
    py: Python<'_>,
    store: Materialized,
    plan: Arc<Plan>,
    axis: TableAxis,
) -> PyResult<Bound<'_, PyAny>> {
    let layout = py
        .detach(|| read_table_layout(store.source.path(), axis))
        .map_err(|error| to_py_err(py, &error))?;
    let schema = handoff::to_polars(py, layout.clone())?.getattr("schema")?;
    let source = PyCFunction::new_closure(
        py,
        None,
        None,
        move |arguments: &Bound<'_, PyTuple>,
              _: Option<&Bound<'_, PyDict>>|
              -> PyResult<Py<PyIterator>> {
            let py = arguments.py();
            // The whole value, not only its path: it keeps a collected Atlas's temporary
            // store alive as long as the lazy frame can be collected.
            let store = &store;
            let (names, predicate, n_rows, _): SourceArguments<'_> = arguments.extract()?;
            let frame = py
                .detach(|| read(&store.source, &plan, axis, &layout, names.as_deref()))
                .map_err(|error| to_py_err(py, &error))?;
            let mut frame = handoff::to_polars(py, frame)?;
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
    let keywords = PyDict::new(py);
    keywords.set_item("schema", schema)?;
    // A stored table does not change: a query that uses it twice may read it once.
    keywords.set_item("is_pure", true)?;
    py.import("polars.io.plugins")?
        .call_method("register_io_source", (source,), Some(&keywords))
}

/// The columns `names` (`None` for all) of the `axis` table, if `source` is still the
/// store `plan` scanned and its table the one `layout` was read from.
fn read(
    source: &AtlasSource,
    plan: &Plan,
    axis: TableAxis,
    layout: &DataFrame,
    names: Option<&[String]>,
) -> Result<DataFrame, CytoplexError> {
    let schema = plan.schema();
    source.check_schema(schema)?;
    let frame = match names {
        None => source.table(axis)?,
        Some(names) => {
            let names: Vec<&str> = names.iter().map(String::as_str).collect();
            let n_rows = match axis {
                TableAxis::Cells => schema.n_cells,
                TableAxis::Features => schema.n_features,
            };
            source.table_columns(axis, &names, n_rows)?
        }
    };
    // Polars trusts the schema it was given, an Enum's categories included, which
    // schema.json does not list.
    let same = frame.columns().iter().all(|column| {
        layout
            .column(column.name())
            .is_ok_and(|known| known.dtype() == column.dtype())
    });
    if same {
        Ok(frame)
    } else {
        Err(CytoplexError::StoreChanged {
            store: source.path().display().to_string(),
            problem: format!(
                "the columns of {} are not the ones the lazy frame was made from",
                axis.file_name()
            ),
        })
    }
}
