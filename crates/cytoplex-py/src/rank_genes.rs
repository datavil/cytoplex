//! `Atlas.rank_genes_groups` (task 7.2 over 6.10): differential expression as a lazy
//! Polars frame.
//!
//! Does: check the arguments and the plan's members when the method is called (R5, R6:
//! the layer and the `groupby` column must be in the plan's output), then return a
//! `pl.LazyFrame` built with `pl.defer`: the plan runs (`cytoplex_algo::rank_genes_groups`,
//! GIL released) only when the frame is collected (R1), and the result is handed to a
//! new `pl.DataFrame` of the six documented columns without a copy (7.5).
//! Does not: report progress or react to Ctrl-C while it runs (`run_plan` drains a
//! pipeline; DE consumes its own).

use std::num::NonZeroUsize;
use std::sync::Arc;

use cytoplex_algo::{RANK_GENES_COLUMNS, RankGenesGroups, rank_genes_groups};
use cytoplex_error::CytoplexError;
use cytoplex_exec::ExecuteOptions;
use cytoplex_plan::{Member, Output, PhysicalOptions, Plan};
use polars::prelude::DataFrame;
use pyo3::prelude::*;
use pyo3::types::{PyCFunction, PyDict};

use crate::errors::to_py_err;

/// Check `parameters` against `plan` without reading data: the layer (or the default
/// layer, `CP-E211`) and the `groupby` column must be in the plan's output (`CP-E109`).
pub fn check(plan: &Arc<Plan>, parameters: &RankGenesGroups) -> Result<(), CytoplexError> {
    let layer = plan.input_layer("rank_genes_groups", parameters.layer.as_deref())?;
    Output::members(
        plan,
        [
            Member::Layer(layer),
            Member::CellColumn(parameters.groupby.clone()),
        ],
    )
    .map(|_| ())
}

/// The lazy frame: `pl.defer` over a function that runs the test when collected.
pub fn lazy_frame<'py>(
    py: Python<'py>,
    plan: Arc<Plan>,
    collected: Option<Arc<tempfile::TempDir>>,
    parameters: RankGenesGroups,
    threads: NonZeroUsize,
) -> PyResult<Bound<'py, PyAny>> {
    let polars = py.import("polars")?;
    let schema = PyDict::new(py);
    for (index, name) in RANK_GENES_COLUMNS.iter().enumerate() {
        let dtype = if index < 2 { "String" } else { "Float64" };
        schema.set_item(*name, polars.getattr(dtype)?)?;
    }
    let run = PyCFunction::new_closure(
        py,
        None,
        None,
        move |arguments: &Bound<'_, pyo3::types::PyTuple>,
              _: Option<&Bound<'_, PyDict>>|
              -> PyResult<Py<PyAny>> {
            let py = arguments.py();
            // The frame keeps the plan's store alive (a collected Atlas's temporary
            // store) as long as it can be collected.
            let _store = &collected;
            // An aggregated atlas runs on the store its aggregation writes (task 6.19).
            let threads_argument = threads.get().into_pyobject(py)?.into_any();
            let staged = crate::stage::stage(
                py,
                "rank_genes_groups",
                &plan,
                None,
                None,
                Some(&threads_argument),
                None,
            )?;
            let plan = &staged.plan;
            let frame = py
                .detach(|| {
                    rank_genes_groups(
                        plan,
                        &parameters,
                        PhysicalOptions {
                            devices: crate::terminal::devices_for(plan),
                            ..PhysicalOptions::for_threads(threads)
                        },
                        &ExecuteOptions::new(threads),
                    )
                })
                .map_err(|error| to_py_err(py, &error))?;
            to_polars(py, &frame).map(Bound::unbind)
        },
    )?;
    let keywords = PyDict::new(py);
    keywords.set_item("schema", schema)?;
    polars.call_method("defer", (run,), Some(&keywords))
}

/// The frame's six columns, in order, as a new `pl.DataFrame` (handed over without a
/// copy, `handoff::to_polars`).
fn to_polars<'py>(py: Python<'py>, frame: &DataFrame) -> PyResult<Bound<'py, PyAny>> {
    // The frame's columns and dtypes are cytoplex-algo's contract (`RANK_GENES_COLUMNS`,
    // tested there): a mismatch is a bug, not a user error.
    let Ok(frame) = frame.select(RANK_GENES_COLUMNS.iter().copied()) else {
        unreachable!("rank_genes_groups returns every column of RANK_GENES_COLUMNS")
    };
    crate::handoff::to_polars(py, frame)
}
