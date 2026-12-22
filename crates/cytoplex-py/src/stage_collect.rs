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
use cytoplex_plan::{Output, Plan};
use pyo3::prelude::*;

use crate::errors::to_py_err;
use crate::{materialize, terminal};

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
    memory_limit: Option<&Bound<'_, PyAny>>,
    threads: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<(Arc<Plan>, tempfile::TempDir)>> {
    let Some(input) = plan.root().collected() else {
        return Ok(None);
    };
    let thread_count = terminal::threads(py, function, threads)?;
    let limit = terminal::memory_limit(py, function, memory_limit)?;
    if let Some((output, result)) = later {
        if let Some(error) = terminal::device_error(output, thread_count) {
            return Err(to_py_err(py, &error));
        }
        if let Some(limit) = limit {
            // The store does not exist yet: its blocks are taken as even.
            py.detach(|| terminal::check_run(output, thread_count, limit, result, 100))
                .map_err(|error| to_py_err(py, &error))?;
        }
    }
    let (store, folder) = collect(py, function, input, memory_limit, threads, progress)?;
    let plan = plan.rebase(&store).map_err(|error| to_py_err(py, &error))?;
    Ok(Some((plan, folder)))
}

/// Run `plan` into a new temporary store for `function` (`collect` itself, or the terminal
/// that replays one): the scan of that store, and the folder that holds it.
///
/// # Errors
/// Those of [`materialize::sink`], and `CP-E110` if the folder cannot be created.
pub fn collect(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    memory_limit: Option<&Bound<'_, PyAny>>,
    threads: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
) -> PyResult<(Arc<Plan>, tempfile::TempDir)> {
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
    materialize::sink(
        py,
        function,
        plan,
        materialize::zarr(&target),
        false.into(),
        memory_limit,
        threads,
        progress,
    )?;
    let store = crate::atlas::open_plan(py, target)?;
    Ok((store, folder))
}
