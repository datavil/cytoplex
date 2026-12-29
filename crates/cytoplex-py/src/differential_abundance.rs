//! `Atlas.differential_abundance` (issue #93): the shares of the groups of cells between
//! conditions as a lazy Polars frame.
//!
//! Does: check the arguments and that the columns are in the plan's output when the method is
//! called (R5, R6), then return a `pl.LazyFrame` (`lazy_source.rs`): the plan runs for these
//! cell columns alone, and the cells are counted and tested (`cytoplex_algo::Propeller`, GIL
//! released), only when the frame is collected (R1).
//! Does not: store the table: a store has no axis for groups (docs/format.md).

use std::sync::Arc;

use cytoplex_algo::Propeller;
use cytoplex_core::Axis;
use cytoplex_error::CytoplexError;
use cytoplex_plan::{Plan, Returned};
use cytoplex_store::TableAxis;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors::to_py_err;
use crate::materialize::materialize;

/// The lazy frame of the test `parameters` describes.
///
/// # Errors
/// As [`Propeller::check`].
pub fn lazy_frame<'py>(
    py: Python<'py>,
    plan: Arc<Plan>,
    collected: Option<Arc<tempfile::TempDir>>,
    parameters: Propeller,
    memory_limit: Option<Py<PyAny>>,
    threads: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let reads = parameters
        .check(&plan)
        .map_err(|error| to_py_err(py, &error))?;
    let polars = py.import("polars")?;
    let schema = PyDict::new(py);
    for (index, name) in parameters.frame_columns().iter().enumerate() {
        let dtype = if index == 0 { "String" } else { "Float64" };
        schema.set_item(*name, polars.getattr(dtype)?)?;
    }
    // The same rows each time (R11): a query that uses the frame twice may run it once.
    crate::lazy_source::lazy_frame(py, schema.as_any(), true, move |py, _| {
        let returned = Returned::Columns(Axis::Cells, reads.len()).memory(&plan);
        let store = materialize(
            py,
            "differential_abundance",
            &plan,
            reads.clone(),
            collected.as_ref(),
            memory_limit.as_ref().map(|limit| limit.bind(py)),
            threads.as_ref().map(|threads| threads.bind(py)),
            None,
            returned,
        )?;
        let frame = py
            .detach(|| {
                let n_cells = store.source.schema()?.n_cells;
                let columns = parameters
                    .cell_columns()
                    .into_iter()
                    .map(|name| store.source.table_column(TableAxis::Cells, name, n_cells))
                    .collect::<Result<Vec<_>, _>>()?;
                parameters.run(&columns)
            })
            .map_err(|error: CytoplexError| to_py_err(py, &error))?;
        crate::handoff::to_polars(py, frame)
    })
}
