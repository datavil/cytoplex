//! The store a handle terminal reads (task 7.3): the plan's output, written to disk
//! when the plan has steps.
//!
//! Does: give the path of a cytoplex store holding the plan's output: the members the
//! terminal reads (task 5.19: an embedding, a graph, a layer or a table's columns, the
//! ID columns always; the optimizer leaves out the steps that feed nothing else). A
//! bare scan (a `SCAN`, possibly under `WITH_DEFAULT_LAYER` steps, which change no
//! data) is its own store and is read in place; any other plan is run into a temporary
//! store
//! (`cytoplex-terminal-*` in the system temporary directory, as 7.2's `collect()`; GIL,
//! progress and Ctrl-C through 5.7's `run_plan`), deleted when the [`Materialized`]
//! is dropped. A bare scan whose store changed since the scan is `CP-E127`. Also the sink that `Atlas.collect` and `sink_zarr` share ([`sink`]).
//! Does not: stream a member straight to Python without the temporary store (an Open
//! of 7.3), or convert anything to
//! Python objects (`handoff.rs`).

use std::path::Path;
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_exec::{SinkMode, check_sink_target, scan_source};
use cytoplex_plan::{Member, Output, Plan, Sink};
use cytoplex_store::AtlasSource;
use pyo3::prelude::*;

use crate::errors::to_py_err;
use crate::run::run_plan;
use crate::terminal::{self, Limit};

/// The store holding a plan's output, kept alive as long as this value.
pub struct Materialized {
    /// The store, or the `.h5ad` file a bare scan reads (task 2.10).
    pub source: AtlasSource,
    /// The temporary store this terminal wrote, deleted on drop (`None` for a bare
    /// scan).
    scratch: Option<tempfile::TempDir>,
    /// The `collect()` store a bare scan reads, kept alive while it is read.
    _collected: Option<Arc<tempfile::TempDir>>,
    /// What the run that wrote it takes beside the later stages of a call (0 for a bare scan).
    pub memory: u64,
}

impl Materialized {
    /// Whether this is a store a bare scan reads in place: not a temporary store this
    /// terminal wrote, nor an `.h5ad` file.
    pub fn is_scanned_store(&self) -> bool {
        self.scratch.is_none() && self.source.h5ad().is_none()
    }
}

/// The store `plan` scans, if the plan is a bare scan: a `SCAN` under nothing but
/// `WITH_DEFAULT_LAYER` steps (they change no data).
fn bare_scan(plan: &Plan) -> Option<AtlasSource> {
    match plan {
        // The store of an aggregated atlas or a replayed collect is written by the run
        // (task 6.19, issue #26).
        Plan::Scan(node) if node.params().is_stored() => Some(scan_source(node.params())),
        Plan::WithDefaultLayer(node) => node.input().and_then(|input| bare_scan(input)),
        _ => None,
    }
}

/// Run `plan` into `target` (a cytoplex store or an `.h5ad` file; the sink of `collect`,
/// `sink_zarr`, `sink_h5ad` and the handle terminals), replacing an existing target
/// only with `mode.overwrite`: `memory_limit`, `threads` and `progress` as those terminals
/// take them.
#[allow(clippy::too_many_arguments)]
pub fn sink<'a, 'py: 'a>(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    target: Sink,
    mode: SinkMode,
    memory_limit: impl Into<Limit<'a, 'py>>,
    threads: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    sink_returning(
        py,
        function,
        plan,
        target,
        mode,
        memory_limit,
        threads,
        progress,
        0,
    )
    .map(|_| ())
}

/// [`sink`] for a terminal that then reads `result` bytes back to return them: the memory
/// limit holds both (issue #2). Returns what the run takes beside the later stages of a
/// call ([`terminal::RunArguments::stage_memory`]).
#[allow(clippy::too_many_arguments)]
pub fn sink_returning<'a, 'py: 'a>(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    target: Sink,
    mode: SinkMode,
    memory_limit: impl Into<Limit<'a, 'py>>,
    threads: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
    result: u64,
) -> PyResult<u64> {
    let plan = plan.sink(target).map_err(|error| to_py_err(py, &error))?;
    // An aggregate or a replayed collect runs before the sink's own check (issue #31).
    if !plan.root().is_stored() {
        py.detach(|| check_sink_target(&plan, mode.overwrite))
            .map_err(|error| to_py_err(py, &error))?;
    }
    let run =
        terminal::run_arguments(py, function, &plan, memory_limit, threads, progress, result)?;
    run_plan(py, &run.physical, run.threads, progress, mode)?;
    Ok(run.stage_memory())
}

/// [`sink`] writing only `reads` of the plan's output (a new target, never replacing
/// one); returns as [`sink_returning`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn sink_members(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    target: Sink,
    reads: Vec<Member>,
    memory_limit: Limit<'_, '_>,
    threads: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
) -> PyResult<u64> {
    sink_members_returning(
        py,
        function,
        plan,
        target,
        reads,
        memory_limit,
        threads,
        progress,
        0,
    )
}

/// [`sink_members`] for a terminal that then reads `result` bytes back to return them.
#[allow(clippy::too_many_arguments)]
fn sink_members_returning(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    target: Sink,
    reads: Vec<Member>,
    memory_limit: Limit<'_, '_>,
    threads: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
    result: u64,
) -> PyResult<u64> {
    let plan = plan.sink(target).map_err(|error| to_py_err(py, &error))?;
    let output = Output::members(&plan, reads).map_err(|error| to_py_err(py, &error))?;
    let run = terminal::output_run_arguments(
        py,
        function,
        output,
        memory_limit,
        threads,
        progress,
        result,
    )?;
    run_plan(
        py,
        &run.physical,
        run.threads,
        progress,
        SinkMode {
            without_images: true,
            ..SinkMode::joint_only()
        },
    )?;
    Ok(run.stage_memory())
}

/// A cytoplex store target at `path`.
pub fn zarr(path: &Path) -> Sink {
    Sink::Zarr {
        path: path.display().to_string(),
    }
}

/// The store holding the members `reads` of `plan`'s output, for the terminal
/// `function` (`Class.method`).
///
/// `result` is what the terminal takes to read the members back and return them
/// ([`cytoplex_plan::Returned::memory`]); the memory limit holds it beside the run.
///
/// A bare scan is read in place (the run arguments are still checked: `CP-E215`,
/// `CP-E401`);
/// any other plan is run into a temporary store first, holding only `reads` (and the
/// ID columns) of its output (task 5.19).
///
/// # Errors
/// Those of [`sink`] (`CP-E215`, `CP-E401`, `CP-E502`, `CP-E601` for a step the
/// executor does not run yet, a `KeyboardInterrupt`), `CP-E109` for a member of `reads`
/// the plan does not output, and `CP-E110` if the temporary folder cannot be created.
#[allow(clippy::too_many_arguments)]
pub fn materialize<'a, 'py: 'a>(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    reads: Vec<Member>,
    collected: Option<&Arc<tempfile::TempDir>>,
    memory_limit: impl Into<Limit<'a, 'py>>,
    threads: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
    result: u64,
) -> PyResult<Materialized> {
    if let Some(source) = bare_scan(plan) {
        // Nothing runs, but the arguments mean the same on every plan.
        terminal::check_unrun(py, function, memory_limit, threads, progress, result)?;
        // The plan answers from the scan's snapshot (handles, estimates): a store
        // replaced since then is refused, never read as it is now (bug-hunter).
        // The scan's own schema: a collected atlas's lists modalities its store has not.
        py.detach(|| source.check_schema(plan.root().schema()))
            .map_err(|error| to_py_err(py, &error))?;
        return Ok(Materialized {
            source,
            scratch: None,
            _collected: collected.cloned(),
            memory: 0,
        });
    }
    let folder = tempfile::Builder::new()
        .prefix("cytoplex-terminal-")
        .tempdir()
        .map_err(|error| {
            let error = CytoplexError::StoreIo {
                operation: format!("create a temporary folder for {function}()"),
                path: std::env::temp_dir().display().to_string(),
                detail: error.to_string(),
            };
            to_py_err(py, &error)
        })?;
    let store = folder.path().join("atlas.cpx");
    let memory = sink_members_returning(
        py,
        function,
        plan,
        zarr(&store),
        reads,
        memory_limit.into(),
        threads,
        progress,
        result,
    )?;
    Ok(Materialized {
        source: AtlasSource::scan_store(store).map_err(|error| to_py_err(py, &error))?,
        scratch: Some(folder),
        _collected: None,
        memory,
    })
}
