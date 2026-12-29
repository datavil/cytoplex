//! `Atlas.differential_expression_along` (issue #91): the features that change along a numeric
//! cell column, as a lazy Polars frame.
//!
//! Does: check the arguments and the plan's members when the method is called (R5, R6), then
//! return a `pl.LazyFrame` (`lazy_source.rs`). When it is collected (R1), the plan runs for the
//! cell columns alone, which place the knots of the curve, then for the layer alone, streamed
//! into the sums of the test (`cytoplex_algo::ExpressionTrend`, GIL released, Ctrl-C cancels
//! it). The memory limit holds for both runs together.
//! Does not: report progress.

use std::num::NonZeroUsize;
use std::sync::Arc;

use cytoplex_algo::{ExpressionTrend, TREND_COLUMNS, TrendDesign};
use cytoplex_core::Axis;
use cytoplex_error::CytoplexError;
use cytoplex_plan::{CostEstimate, Member, MemoryLimit, Output, Plan, Returned};
use cytoplex_store::TableAxis;
use pyo3::prelude::*;
use pyo3::types::PyDict;

use crate::errors::to_py_err;
use crate::materialize::materialize;
use crate::stage::least_limit;
use crate::terminal::{Limit, output_run_arguments};

const FUNCTION: &str = "differential_expression_along";

/// The lazy frame of the test `parameters` describes.
///
/// # Errors
/// As [`ExpressionTrend::check`].
pub fn lazy_frame<'py>(
    py: Python<'py>,
    plan: Arc<Plan>,
    collected: Option<Arc<tempfile::TempDir>>,
    parameters: ExpressionTrend,
    limit: Option<MemoryLimit>,
    threads: NonZeroUsize,
) -> PyResult<Bound<'py, PyAny>> {
    let (columns, layer) = parameters
        .check(&plan)
        .map_err(|error| to_py_err(py, &error))?;
    let polars = py.import("polars")?;
    let schema = PyDict::new(py);
    for (index, name) in TREND_COLUMNS.iter().enumerate() {
        let dtype = if index == 0 { "String" } else { "Float64" };
        schema.set_item(*name, polars.getattr(dtype)?)?;
    }
    // The same rows each time (R11): a query that uses the frame twice may run it once.
    crate::lazy_source::lazy_frame(py, schema.as_any(), true, move |py, _| {
        let threads_argument = threads.get().into_pyobject(py)?.into_any();
        let output = Output::members(&plan, [layer.clone()]).map_err(|e| to_py_err(py, &e))?;
        // What the second run needs at least is kept from the first (issue #69).
        let first_limit = match limit {
            None => None,
            Some(limit) => {
                let schema = plan.schema();
                let held = parameters.least_memory(schema.n_cells, schema.n_features);
                let least = py
                    .detach(|| least_limit(&output, held, threads))
                    .map_err(|error| to_py_err(py, &error))?;
                Some(limit.beside(CostEstimate::stage_memory(least)))
            }
        };
        let (design, memory) = design(
            py,
            &plan,
            &columns,
            collected.as_ref(),
            &parameters,
            first_limit,
            &threads_argument,
        )?;
        let run = output_run_arguments(
            py,
            FUNCTION,
            output,
            Limit::Checked(limit.map(|limit| limit.beside(memory))),
            Some(&threads_argument),
            None,
            design.memory(plan.schema().n_features),
        )?;
        let Member::Layer(name) = layer.clone() else {
            unreachable!("ExpressionTrend::check returns the layer")
        };
        let features = run.staged.plan.features().to_vec();
        let parameters = parameters.clone();
        let frame = crate::run::run_with(
            py,
            &run.physical,
            run.threads,
            None,
            move |pipeline, options| parameters.run(&design, pipeline, &name, &features, options),
        )?;
        crate::handoff::to_polars(py, frame)
    })
}

/// Run the plan for the cell columns `reads` and make the design; and what that run takes
/// beside the next.
fn design(
    py: Python<'_>,
    plan: &Arc<Plan>,
    reads: &[Member],
    collected: Option<&Arc<tempfile::TempDir>>,
    parameters: &ExpressionTrend,
    limit: Option<MemoryLimit>,
    threads: &Bound<'_, PyAny>,
) -> PyResult<(TrendDesign, u64)> {
    let store = materialize(
        py,
        FUNCTION,
        plan,
        reads.to_vec(),
        collected,
        Limit::Checked(limit),
        Some(threads),
        None,
        Returned::Columns(Axis::Cells, reads.len()).memory(plan),
    )?;
    let design = py
        .detach(|| {
            let n_cells = store.source.schema()?.n_cells;
            let columns = parameters
                .cell_columns()
                .into_iter()
                .map(|name| store.source.table_column(TableAxis::Cells, name, n_cells))
                .collect::<Result<Vec<_>, _>>()?;
            parameters.design(&columns)
        })
        .map_err(|error: CytoplexError| to_py_err(py, &error))?;
    Ok((design, store.memory))
}
