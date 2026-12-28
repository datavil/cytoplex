//! Staging a replayed `collect()` before a run (issue #26).
//!
//! Does: for a plan rooted on a `COLLECT` (rebuilt from the plan JSON a sink recorded after
//! a `collect()`), run the plan below it into a temporary store, as `collect()` did, and
//! replay the steps above onto that store ([`cytoplex_plan::Plan::rebase`]). The store
//! (`cytoplex-collect-*` in the system temporary directory) is deleted with the returned
//! folder, and at once on an error or a cancel. `memory_limit`, `threads` and `progress`
//! apply to the run (progress restarts for each), and its input is staged the same way when
//! it has an aggregate or another `COLLECT` of its own. A missing device or a limit that
//! what the terminal runs `later` cannot meet is refused before anything runs: the sizes of
//! the store are in the plan.
//! Does not: touch a live collected atlas, which reads the store its `collect()` wrote.

use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_exec::SinkMode;
use cytoplex_plan::{CostEstimate, MemoryLimit, Output, Plan};
use pyo3::prelude::*;

use crate::errors::to_py_err;
use crate::terminal::{self, Limit};
use crate::{materialize, stage};

/// `plan` rebased onto the store its `COLLECT` root stands for, written now, and the folder
/// that holds it; `None` for a plan with another root. `later` as for `stage`.
///
/// # Errors
/// As `stage`: `CP-E215`, `CP-E401`, `CP-E501`, `CP-E502`, `CP-E504`, `CP-E110`, a
/// `KeyboardInterrupt`, and any error a step above raises on the collected store.
pub fn stage_collected(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    later: Option<(&Output, u64)>,
    limit: Option<MemoryLimit>,
    threads: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<(Arc<Plan>, tempfile::TempDir, u64)>> {
    let Some(input) = plan.root().collected() else {
        return Ok(None);
    };
    let thread_count = terminal::threads(py, function, threads)?;
    let mut above = 0;
    if let Some((output, result)) = later {
        if let Some(error) = terminal::device_error(output, thread_count) {
            return Err(to_py_err(py, &error));
        }
        if let Some(limit) = limit {
            // The store does not exist yet: its blocks are taken as even.
            let needed = py
                .detach(|| {
                    limit.check(stage::least_limit(output, result, thread_count)?)?;
                    terminal::least_limit(output, thread_count, result, 100)
                })
                .map_err(|error| to_py_err(py, &error))?;
            above = CostEstimate::stage_memory(needed);
        }
    }
    // The run and the one after it add up, as an aggregate's stages do (`stage.rs`).
    let limit = limit.map(|limit| limit.beside(above));
    let (store, folder, memory) = collect_within(py, function, input, limit, threads, progress)?;
    let plan = plan.rebase(&store).map_err(|error| to_py_err(py, &error))?;
    Ok(Some((plan, folder, memory)))
}

/// [`collect_within`] for `Atlas.collect`, whose later runs are other calls.
///
/// # Errors
/// As [`collect_within`].
pub fn collect(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    memory_limit: Option<&Bound<'_, PyAny>>,
    threads: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Arc<Plan>, tempfile::TempDir)> {
    let (store, folder, _) = collect_within(py, function, plan, memory_limit, threads, progress)?;
    Ok((store, folder))
}

/// Run `plan` into a new temporary store for `function` (`collect` itself, or the terminal
/// that replays one): the scan of that store, the folder that holds it, and what the
/// run takes beside a later one.
///
/// # Errors
/// Those of [`materialize::sink`], and `CP-E110` if the folder cannot be created.
fn collect_within<'a, 'py: 'a>(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    memory_limit: impl Into<Limit<'a, 'py>>,
    threads: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Arc<Plan>, tempfile::TempDir, u64)> {
    let folder = tempfile::Builder::new()
        .prefix("cytoplex-collect-")
        .tempdir()
        .map_err(|error| {
            let error = CytoplexError::StoreIo {
                operation: format!("create a temporary folder for {function}()"),
                path: std::env::temp_dir().display().to_string(),
                detail: error.to_string(),
            };
            to_py_err(py, &error)
        })?;
    let target = folder.path().join("atlas.cpx");
    let memory = materialize::sink_returning(
        py,
        function,
        plan,
        materialize::zarr(&target),
        SinkMode::joint_only(),
        memory_limit,
        threads,
        progress,
        0,
    )?;
    let store = crate::atlas::open_plan(py, target)?;
    Ok((store, folder, memory))
}
