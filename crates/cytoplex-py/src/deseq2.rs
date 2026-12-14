//! `Atlas.deseq2` (task 6.20): pseudobulk differential expression as a lazy Polars
//! frame.
//!
//! Does: check the arguments and the plan's members when the method is called (R5,
//! R6), then return a `pl.LazyFrame` built with `pl.defer`: the plan runs (staged first
//! when it is an aggregate, then `cytoplex_algo::deseq2`, GIL released) only when the frame
//! is collected (R1), and the result is handed to a new `pl.DataFrame` of the seven
//! documented columns without a copy.
//! Does not: report progress or react to Ctrl-C while it runs (as
//! `rank_genes_groups`).

use std::num::NonZeroUsize;
use std::sync::Arc;

use cytoplex_algo::{DESEQ2_COLUMNS, Deseq2, deseq2};
use cytoplex_exec::ExecuteOptions;
use cytoplex_plan::{PhysicalOptions, Plan};
use pyo3::prelude::*;
use pyo3::types::{PyCFunction, PyDict};

use crate::errors::to_py_err;

/// The lazy frame: `pl.defer` over a function that fits and tests when collected.
pub fn lazy_frame<'py>(
    py: Python<'py>,
    plan: Arc<Plan>,
    collected: Option<Arc<tempfile::TempDir>>,
    parameters: Deseq2,
    threads: NonZeroUsize,
) -> PyResult<Bound<'py, PyAny>> {
    let polars = py.import("polars")?;
    let schema = PyDict::new(py);
    for (index, name) in DESEQ2_COLUMNS.iter().enumerate() {
        let dtype = if index == 0 { "String" } else { "Float64" };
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
            let threads_argument = threads.get().into_pyobject(py)?.into_any();
            let staged = crate::stage::stage(
                py,
                "differential_expression",
                &plan,
                None,
                None,
                Some(&threads_argument),
                None,
            )?;
            let plan = &staged.plan;
            let frame = py
                .detach(|| {
                    deseq2(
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
            crate::handoff::to_polars(py, frame).map(Bound::unbind)
        },
    )?;
    let keywords = PyDict::new(py);
    keywords.set_item("schema", schema)?;
    polars.call_method("defer", (run,), Some(&keywords))
}
