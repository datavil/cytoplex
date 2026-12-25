//! `Atlas.paga` (issue #44): the connections between groups of cells as a lazy Polars
//! frame.
//!
//! Does: check the arguments and that the graph and the label column are in the plan's
//! output when the method is called (R5, R6), then return a `pl.LazyFrame`
//! (`lazy_source.rs`): the plan runs for these two members alone, and the groups are
//! counted (`cytoplex_algo::paga`, GIL released), only when the frame is collected (R1).
//! Does not: store the table: a store has no axis for groups (docs/format.md).

use std::sync::Arc;

use cytoplex_algo::{PAGA_COLUMNS, paga};
use cytoplex_core::Axis;
use cytoplex_error::CytoplexError;
use cytoplex_plan::{Member, Output, Plan, Returned};
use cytoplex_store::TableAxis;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors::to_py_err;
use crate::materialize::materialize;

/// The dtypes of [`PAGA_COLUMNS`].
const DTYPES: [&str; 6] = [
    "String", "String", "Float64", "UInt64", "Float64", "Boolean",
];

/// The lazy frame of the connections of `graph` between the groups of the cell column
/// `by`.
///
/// # Errors
/// `CP-E109` if the plan has no such graph or column.
pub fn lazy_frame<'py>(
    py: Python<'py>,
    plan: Arc<Plan>,
    collected: Option<Arc<tempfile::TempDir>>,
    by: String,
    graph: String,
    memory_limit: Option<Py<PyAny>>,
    threads: Option<Py<PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let reads = [Member::Graph(graph.clone()), Member::CellColumn(by.clone())];
    Output::members(&plan, reads.clone()).map_err(|error| to_py_err(py, &error))?;
    let polars = py.import("polars")?;
    let schema = PyDict::new(py);
    for (name, dtype) in PAGA_COLUMNS.iter().zip(DTYPES) {
        schema.set_item(*name, polars.getattr(dtype)?)?;
    }
    // The same rows each time (R11): a query that uses the frame twice may run it once.
    crate::lazy_source::lazy_frame(py, schema.as_any(), true, move |py, _| {
        let returned = Returned::Member(Member::Graph(graph.clone()))
            .memory(&plan)
            .saturating_add(Returned::Columns(Axis::Cells, 1).memory(&plan));
        let store = materialize(
            py,
            "paga",
            &plan,
            reads.to_vec(),
            collected.as_ref(),
            memory_limit.as_ref().map(|limit| limit.bind(py)),
            threads.as_ref().map(|threads| threads.bind(py)),
            None,
            returned,
        )?;
        let frame = py
            .detach(|| {
                let graph = store.source.graph(&graph)?;
                let labels = store
                    .source
                    .table_column(TableAxis::Cells, &by, graph.n_cells())?;
                paga(&graph.indptr, &graph.indices, &labels)
            })
            .map_err(|error: CytoplexError| to_py_err(py, &error))?;
        crate::handoff::to_polars(py, frame)
    })
}
