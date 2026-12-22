//! Staging an aggregated atlas before a run (task 6.19).
//!
//! Does: for a plan rooted on an aggregate ([`cytoplex_plan::Aggregate`]), run the
//! aggregate's input into a temporary store holding only what the aggregation reads
//! (its layer, the column `by`, the centroids, the feature table; the input staged the
//! same way first if it is aggregated too), aggregate that store into a second one
//! (cytoplex-exec's `aggregate_store`, GIL released, Ctrl-C cancelling it as a run), delete
//! the first, and replay the plan's steps above the aggregate onto the second
//! ([`cytoplex_plan::Plan::rebase`]). The temporary stores (`cytoplex-aggregate-*` in the system
//! temporary directory, as `collect()`'s) live as long as the [`Staged`] value. A plan
//! over a store is returned as it is, and a replayed `collect()` is staged by
//! `stage_collect.rs` (issue #26). `memory_limit`, `threads` and `progress` apply to
//! each run (progress restarts for each).
//!
//! **The limit** (issue #2) holds for every stage, and what does not fit is refused before
//! the first one runs as far as sizes are known by then ([`check_stages`]): the input's run, what
//! any aggregation of the input holds, and, when the plan bounds the number of groups, the
//! sums of that many and the run of the steps above. Otherwise (an integer column, labels
//! the input computes) `CP-E401` comes once the input has run and the groups are counted.
//! Does not: keep anything between calls (R7: each terminal stages again), or run the
//! plan above the aggregate (the caller does, on [`Staged::plan`]).

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::{Aggregate, MemoryLimit, OptimizeOptions, Output, Plan, optimize};
use pyo3::prelude::*;

use crate::errors::to_py_err;
use crate::{materialize, run, terminal};

/// A plan ready to run on stores, and the temporary stores it reads.
pub struct Staged {
    /// The plan to run: the one given, or it rebased onto the aggregated or collected store.
    pub plan: Arc<Plan>,
    /// The aggregated or collected store, deleted on drop (`None` for a plan over a store).
    _store: Option<tempfile::TempDir>,
}

impl Staged {
    /// Whether the plan was rebased (it had an aggregate or a replayed `collect()` at its root).
    pub fn rebased(&self) -> bool {
        self._store.is_some()
    }
}

/// `plan` ready to run for the terminal `function`: as it is, or with its aggregate
/// written to a temporary store and the steps above replayed onto it. `later` is what the
/// terminal then runs of it and the bytes its result takes, to refuse a limit it cannot
/// meet, or a device that is missing, early (`None` for a terminal without a limit).
///
/// # Errors
/// `CP-E504` or `CP-E501` before anything runs if a later step cannot run on its device.
/// Those of the input's run (`CP-E215`, `CP-E401`, `CP-E502`, `CP-E601`, a
/// `KeyboardInterrupt`), of the aggregation (`CP-E128`, `CP-E503`), `CP-E110` if the
/// temporary folder cannot be created, and any error a step above raises on the
/// aggregated store.
pub fn stage(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    later: Option<(&Output, u64)>,
    memory_limit: Option<&Bound<'_, PyAny>>,
    threads: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
) -> PyResult<Staged> {
    if let Some((plan, store)) = crate::stage_collect::stage_collected(
        py,
        function,
        plan,
        later,
        memory_limit,
        threads,
        progress,
    )? {
        return Ok(Staged {
            plan,
            _store: Some(store),
        });
    }
    let (Some(origin), Some(first)) = (plan.root().aggregated(), plan.staging_input()) else {
        return Ok(Staged {
            plan: Arc::clone(plan),
            _store: None,
        });
    };
    let thread_count = terminal::threads(py, function, threads)?;
    let limit = terminal::memory_limit(py, function, memory_limit)?;
    // A device the later steps ask for and cannot have is refused now (issue #30).
    if let Some(error) = later.and_then(|(output, _)| terminal::device_error(output, thread_count))
    {
        return Err(to_py_err(py, &error));
    }
    if let Some(limit) = limit {
        py.detach(|| check_stages(plan, origin, &first, later, thread_count, limit))
            .map_err(|error| to_py_err(py, &error))?;
    }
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
        cytoplex_exec::aggregate_store(&from, &to, &aggregate, &options, limit)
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

/// Check `limit` against every stage whose size is known before any runs: the run of the
/// aggregate's input `first`, the aggregation, and what the terminal runs `later`.
///
/// # Errors
/// `CP-E401` with the limit the most demanding stage needs, and the errors of reading the
/// layers' tile positions.
fn check_stages(
    plan: &Plan,
    origin: &Aggregate,
    first: &Arc<Plan>,
    later: Option<(&Output, u64)>,
    threads: NonZeroUsize,
    limit: MemoryLimit,
) -> Result<(), CytoplexError> {
    let mut checks = Vec::new();
    let mut densest = 100;
    // An input whose own root is staged (an aggregate, a replayed collect) is checked then.
    if first.root().is_stored() {
        let sink = first.sink(materialize::zarr(Path::new("input.cpx")))?;
        let input = Output::members(&sink, origin.reads())?;
        densest = terminal::densest_block_percent(&optimize(
            std::slice::from_ref(&input),
            OptimizeOptions::ALL,
        ))?;
        checks.push(terminal::check_run(&input, threads, limit, 0, densest));
    }
    // Without a bound, what no number of groups can do without.
    let groups = plan.known_groups();
    checks.push(
        origin
            .blocks_within(first.schema(), groups.unwrap_or(0), densest, limit)
            .map(|_| ()),
    );
    if let (Some(_), Some((output, result))) = (groups, later) {
        // The aggregated store does not exist yet: its blocks are taken as even.
        checks.push(terminal::check_run(output, threads, limit, result, 100));
    }
    let mut refused = None;
    let mut most = 0;
    for error in checks.into_iter().filter_map(Result::err) {
        match error {
            CytoplexError::MemoryLimit { required_bytes, .. } if required_bytes > most => {
                most = required_bytes;
                refused = Some(error);
            }
            CytoplexError::MemoryLimit { .. } => {}
            other => return Err(other),
        }
    }
    refused.map_or(Ok(()), Err)
}
