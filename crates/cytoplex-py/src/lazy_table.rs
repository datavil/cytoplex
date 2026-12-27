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
use cytoplex_store::{AtlasSource, TableAxis};
use polars::prelude::DataFrame;
use pyo3::prelude::*;

use crate::errors::to_py_err;
use crate::handoff;
use crate::lazy_source;
use crate::materialize::Materialized;

/// The lazy frame over the `axis` table of `store`, the store the bare scan `plan` reads.
///
/// # Errors
/// Those of [`AtlasSource::table_layout`].
pub fn lazy_frame(
    py: Python<'_>,
    store: Materialized,
    plan: Arc<Plan>,
    axis: TableAxis,
) -> PyResult<Bound<'_, PyAny>> {
    let layout = py
        .detach(|| store.source.table_layout(axis))
        .map_err(|error| to_py_err(py, &error))?;
    let schema = handoff::to_polars(py, layout.clone())?.getattr("schema")?;
    // A stored table does not change: a query that uses it twice may read it once.
    lazy_source::lazy_frame(py, &schema, true, move |py, names| {
        // The whole value, not only its path: it keeps a collected Atlas's temporary
        // store alive as long as the lazy frame can be collected.
        let store = &store;
        let frame = py
            .detach(|| read(&store.source, &plan, axis, &layout, names))
            .map_err(|error| to_py_err(py, &error))?;
        handoff::to_polars(py, frame)
    })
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
    let schema = plan.root().schema();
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
