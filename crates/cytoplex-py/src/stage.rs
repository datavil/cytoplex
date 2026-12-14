//! Staging an aggregated atlas before a run (task 6.19).
//!
//! Does: for a plan rooted on an aggregate ([`cytoplex_plan::Aggregate`]), run the
//! aggregate's input into a temporary store holding only what the aggregation reads
//! (its layer, the column `by`, the centroids, the gene table; the input staged the
//! same way first if it is aggregated too), aggregate that store into a second one
//! (cytoplex-exec's `aggregate_store`, GIL released, Ctrl-C cancelling it as a run), delete
//! the first, and replay the plan's steps above the aggregate onto the second
//! ([`cytoplex_plan::Plan::rebase`]). The temporary stores (`cytoplex-aggregate-*` in the system
//! temporary directory, as `collect()`'s) live as long as the [`Staged`] value. A plan
//! over a store is returned as it is. `memory_limit`, `threads` and `progress` apply to
//! each run (progress restarts for each).
//! Does not: keep anything between calls (R7: each terminal stages again), or run the
//! plan above the aggregate (the caller does, on [`Staged::plan`]).

use std::path::PathBuf;
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::Plan;
use pyo3::prelude::*;

use crate::errors::to_py_err;
use crate::{materialize, run, terminal};

/// A plan ready to run on stores, and the temporary stores it reads.
pub struct Staged {
    /// The plan to run: the one given, or it rebased onto the aggregated store.
    pub plan: Arc<Plan>,
    /// The aggregated store, deleted on drop (`None` for a plan over a store).
    _store: Option<tempfile::TempDir>,
}

impl Staged {
    /// Whether the plan was rebased (it had an aggregate at its root).
    pub fn rebased(&self) -> bool {
        self._store.is_some()
    }
}

/// `plan` ready to run for the terminal `function`: as it is, or with its aggregate
/// written to a temporary store and the steps above replayed onto it.
///
/// # Errors
/// Those of the input's run (`CP-E215`, `CP-E401`, `CP-E502`, `CP-E601`, a
/// `KeyboardInterrupt`), of the aggregation (`CP-E128`, `CP-E503`), `CP-E110` if the
/// temporary folder cannot be created, and any error a step above raises on the
/// aggregated store.
pub fn stage(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    memory_limit: Option<&Bound<'_, PyAny>>,
    threads: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
) -> PyResult<Staged> {
    let (Some(origin), Some(first)) = (plan.root().aggregated(), plan.staging_input()) else {
        return Ok(Staged {
            plan: Arc::clone(plan),
            _store: None,
        });
    };
    let thread_count = terminal::threads(py, function, threads)?;
    let folder = tempfile::Builder::new()
        .prefix("cytoplex-aggregate-")
        .tempdir()
        .map_err(|error| {
            let error = CytoplexError::StoreIo {
                operation: format!("create a temporary folder for aggregate in {function}()"),
                path: std::env::temp_dir().display().to_string(),
                detail: error.to_string(),
            };
            to_py_err(py, &error)
        })?;
    let input: PathBuf = folder.path().join("input.cpx");
    let output: PathBuf = folder.path().join("atlas.cpx");
    materialize::sink_members(
        py,
        function,
        &first,
        materialize::zarr(&input),
        origin.reads(),
        memory_limit,
        threads,
        progress,
    )?;
    let aggregate = origin.clone();
    let (from, to) = (input.clone(), output.clone());
    run::run_job(py, thread_count, progress, move |options| {
        cytoplex_exec::aggregate_store(&from, &to, &aggregate, &options)
    })?;
    // The input store is read; only the aggregated one is kept.
    py.detach(|| std::fs::remove_dir_all(&input))
        .map_err(|error| {
            let error = CytoplexError::StoreIo {
                operation: "delete the aggregate's input store".to_owned(),
                path: input.display().to_string(),
                detail: error.to_string(),
            };
            to_py_err(py, &error)
        })?;
    let store = crate::atlas::open_plan(py, output)?;
    let plan = plan.rebase(&store).map_err(|error| to_py_err(py, &error))?;
    Ok(Staged {
        plan,
        _store: Some(folder),
    })
}
