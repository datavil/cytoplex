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
//! the first one runs as far as sizes are known by then ([`stage_needs`]): the input's run, what
//! any aggregation of the input holds, and, when the plan bounds the number of groups, the
//! sums of that many and the run of the steps above. Their needs add up: macOS keeps what a
//! stage frees and the next cannot use it (issue #69), so each stage gets the limit less what
//! the stages before were priced at and the least the known later ones need. Otherwise (an integer column, labels
//! the input computes) `CP-E401` comes once the input has run and the groups are counted.
//! Does not: keep anything between calls (R7: each terminal stages again), or run the
//! plan above the aggregate (the caller does, on [`Staged::plan`]).

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::{
    Aggregate, CostEstimate, MemoryLimit, OptimizeOptions, Output, Plan, optimize,
};
use pyo3::prelude::*;

use crate::errors::to_py_err;
use crate::terminal::{self, Limit};
use crate::{materialize, run};

/// A plan ready to run on stores, and the temporary stores it reads.
pub struct Staged {
    /// The plan to run: the one given, or it rebased onto the aggregated or collected store.
    pub plan: Arc<Plan>,
    /// What the stages leave of the memory limit for that run.
    pub limit: Option<MemoryLimit>,
    /// What the stages take of it.
    pub memory: u64,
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
pub fn stage<'a, 'py: 'a>(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    later: Option<(&Output, u64)>,
    memory_limit: impl Into<Limit<'a, 'py>>,
    threads: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
) -> PyResult<Staged> {
    let limit = terminal::memory_limit(py, function, memory_limit)?;
    if let Some((plan, store, memory)) =
        crate::stage_collect::stage_collected(py, function, plan, later, limit, threads, progress)?
    {
        return Ok(Staged {
            plan,
            limit: limit.map(|limit| limit.beside(memory)),
            memory,
            _store: Some(store),
        });
    }
    let (Some(origin), Some(first)) = (plan.root().aggregated(), plan.staging_input()) else {
        return Ok(Staged {
            plan: Arc::clone(plan),
            limit,
            memory: 0,
            _store: None,
        });
    };
    let thread_count = terminal::threads(py, function, threads)?;
    // A device the later steps ask for and cannot have is refused now (issue #30).
    if let Some(error) = later.and_then(|(output, _)| terminal::device_error(output, thread_count))
    {
        return Err(to_py_err(py, &error));
    }
    let least = match limit {
        None => StageNeeds::default(),
        Some(limit) => py
            .detach(|| {
                let needs = stage_needs(plan, origin, &first, later, thread_count)?;
                limit.check(needs.total()).map(|()| needs)
            })
            .map_err(|error| to_py_err(py, &error))?,
    };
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
    let input_memory = materialize::sink_members(
        py,
        function,
        &first,
        materialize::zarr(&input),
        origin.reads(),
        limit
            .map(|limit| limit.beside(least.aggregation + least.above))
            .into(),
        threads,
        progress,
    )?;
    let aggregate = origin.clone();
    let (from, to) = (input.clone(), output.clone());
    let aggregation_limit = limit.map(|limit| limit.beside(input_memory + least.above));
    let aggregation = run::run_job(py, thread_count, progress, move |options| {
        cytoplex_exec::aggregate_store(&from, &to, &aggregate, &options, aggregation_limit)
    })?;
    let memory = input_memory + CostEstimate::stage_memory(aggregation.process_memory());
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
        limit: limit.map(|limit| limit.beside(memory)),
        memory,
        _store: Some(folder),
    })
}

/// The least that an aggregate's stages take, as far as sizes are known before any runs.
#[derive(Default)]
struct StageNeeds {
    /// The limit the run of the input needs alone, its own stages included.
    input: u64,
    /// What the aggregation takes beside it.
    aggregation: u64,
    /// What the run above the aggregate takes beside both.
    above: u64,
}

impl StageNeeds {
    /// The limit they need together.
    fn total(&self) -> u64 {
        self.input
            .saturating_add(self.aggregation)
            .saturating_add(self.above)
    }
}

/// The least that aggregating `first` as `origin` says takes, and the run of `later` above
/// `plan`, whose root is the aggregate.
///
/// # Errors
/// Those of reading the layers' tile positions.
fn stage_needs(
    plan: &Plan,
    origin: &Aggregate,
    first: &Arc<Plan>,
    later: Option<(&Output, u64)>,
    threads: NonZeroUsize,
) -> Result<StageNeeds, CytoplexError> {
    let groups = plan.known_groups();
    let above = match (groups, later) {
        // The aggregated store does not exist yet: its blocks are taken as even.
        (Some(_), Some((output, result))) => {
            CostEstimate::stage_memory(terminal::least_limit(output, threads, result, 100)?)
        }
        _ => 0,
    };
    let sink = first.sink(materialize::zarr(Path::new("input.cpx")))?;
    let output = Output::members(&sink, origin.reads())?;
    let densest = scanned_density(&output)?;
    // Without a bound, what no number of groups can do without.
    let aggregation = origin
        .estimate(first.schema(), groups.unwrap_or(0), densest, 1)
        .process_memory();
    Ok(StageNeeds {
        input: least_limit(&output, 0, threads)?,
        aggregation: CostEstimate::stage_memory(aggregation),
        above,
    })
}

/// The smallest limit of a run of `output` beside `result` bytes, with every stage before it
/// at any depth, as far as sizes are known.
///
/// # Errors
/// Those of reading the layers' tile positions.
pub fn least_limit(
    output: &Output,
    result: u64,
    threads: NonZeroUsize,
) -> Result<u64, CytoplexError> {
    let plan = output.plan();
    if let (Some(origin), Some(first)) = (plan.root().aggregated(), plan.staging_input()) {
        let later = Some((output, result));
        return Ok(stage_needs(plan, origin, &first, later, threads)?.total());
    }
    let run = terminal::least_limit(output, threads, result, scanned_density(output)?)?;
    let Some(input) = plan.root().collected() else {
        return Ok(run);
    };
    let sink = input.sink(materialize::zarr(Path::new("atlas.cpx")))?;
    let before = least_limit(&Output::all(&sink), 0, threads)?;
    Ok(before.saturating_add(CostEstimate::stage_memory(run)))
}

/// The densest cell block a run of `output` reads, in percent of the mean; 100 for one over
/// a store that an earlier stage has yet to write.
fn scanned_density(output: &Output) -> Result<u64, CytoplexError> {
    if !output.plan().root().is_stored() {
        return Ok(100);
    }
    terminal::densest_block_percent(&optimize(
        std::slice::from_ref(output),
        OptimizeOptions::ALL,
    ))
}
