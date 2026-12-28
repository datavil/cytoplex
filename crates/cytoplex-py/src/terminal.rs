//! The arguments every terminal of `Atlas` shares (task 7.2): `memory_limit`, `threads`
//! and `progress`, checked and turned into a physical plan and a thread count.
//!
//! Does: check `threads` (at least 1, `None` for one per core) and `progress` (callable
//! or `None`) with `CP-E215`; parse `memory_limit` (`"4GB"` or a byte count, task 5.5)
//! and fit the physical plan to it beside what the terminal returns (`CP-E401` before
//! anything runs, issue #2).
//! An aggregated atlas is staged first (task 6.19, `stage.rs`): its input runs and is
//! aggregated before the physical plan of the steps above is built.
//! Does not: run the plan (`run::run_plan` does) or hold any state (R7).

use std::num::{NonZeroU64, NonZeroUsize};

use cytoplex_error::CytoplexError;
use cytoplex_exec::scan_source;
use cytoplex_plan::{
    CostEstimate, DeviceRequest, Devices, Member, MemoryLimit, Operation, OptimizeOptions,
    OptimizedPlan, Output, PhysicalOptions, PhysicalPlan, Plan, optimize,
};
use cytoplex_store::TileGrid;
use pyo3::prelude::*;
use pyo3::types::PyString;
use std::sync::Arc;

use crate::errors::to_py_err;
use crate::stage::{Staged, stage};

/// How a terminal runs: the physical plan (fitted to the memory limit) and its threads.
pub struct RunArguments {
    /// The physical plan, fitted to the memory limit.
    pub physical: PhysicalPlan,
    /// The threads of the run.
    pub threads: NonZeroUsize,
    /// The aggregated store an aggregated atlas runs on (task 6.19), kept while the
    /// run arguments live.
    pub staged: Staged,
}

impl RunArguments {
    /// What the run and the stages before it take beside the later stages of a call.
    pub fn stage_memory(&self) -> u64 {
        CostEstimate::stage_memory(self.physical.estimate().process_memory())
            .saturating_add(self.staged.memory)
    }
}

/// The `memory_limit` a run is given: the argument as the user wrote it, or what the other
/// stages of a call leave of it ([`MemoryLimit::beside`]).
#[derive(Clone, Copy)]
pub enum Limit<'a, 'py> {
    /// The argument, not yet checked.
    Argument(Option<&'a Bound<'py, PyAny>>),
    /// A limit already read from it (`None`: no limit).
    Checked(Option<MemoryLimit>),
}

impl<'a, 'py> From<Option<&'a Bound<'py, PyAny>>> for Limit<'a, 'py> {
    fn from(argument: Option<&'a Bound<'py, PyAny>>) -> Self {
        Self::Argument(argument)
    }
}

impl From<Option<MemoryLimit>> for Limit<'_, '_> {
    fn from(limit: Option<MemoryLimit>) -> Self {
        Self::Checked(limit)
    }
}

/// `CP-E215` for argument `parameter` of `function`.
pub fn invalid(
    function: &str,
    parameter: &str,
    value: String,
    problem: &str,
    accepted: &str,
) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: function.to_owned(),
        parameter: parameter.to_owned(),
        value,
        problem: problem.to_owned(),
        accepted: accepted.to_owned(),
    }
}

/// The threads of a run: `None` is one per CPU core; `CP-E215` for anything but an int
/// of 1 or more.
pub fn threads(
    py: Python<'_>,
    function: &str,
    threads: Option<&Bound<'_, PyAny>>,
) -> PyResult<NonZeroUsize> {
    match crate::chain::optional_integer(py, function, "threads", threads, 1)? {
        None => Ok(std::thread::available_parallelism().unwrap_or(NonZeroUsize::MIN)),
        Some(threads) => Ok(usize::try_from(threads)
            .ok()
            .and_then(NonZeroUsize::new)
            .unwrap_or(NonZeroUsize::MAX)),
    }
}

/// `CP-E215` unless `progress` is `None` or callable.
pub fn check_progress(
    py: Python<'_>,
    function: &str,
    progress: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    match progress {
        Some(progress) if !progress.is_callable() => {
            let error = invalid(
                function,
                "progress",
                progress.repr()?.to_string(),
                "it is not callable",
                "a callable taking (done, total), or None",
            );
            Err(to_py_err(py, &error))
        }
        _ => Ok(()),
    }
}

/// How much denser than the mean the densest cell block of the layers `plan` scans is, in
/// percent ([`PhysicalOptions::densest_block_percent`]): a memory limit has to hold for
/// that block. Reads the layers' tile positions, never their entries.
pub fn densest_block_percent(plan: &OptimizedPlan) -> Result<u64, CytoplexError> {
    let mut densest = 100;
    for node in plan.nodes() {
        let Operation::Scan { plan, reads } = node.operation() else {
            continue;
        };
        let scan = plan.root();
        let schema = scan.schema();
        let source = scan_source(scan);
        let grid = TileGrid::new(schema.n_cells, schema.n_features, schema.tiling)?;
        for layer in &schema.layers {
            if layer.nnz > 0 && reads.contains(&Member::Layer(layer.name.clone())) {
                densest = densest.max(source.densest_block_percent(&layer.name, grid)?);
            }
        }
    }
    Ok(densest)
}

/// [`densest_block_percent`] of a run of `plan` that gives only `reads`, for a terminal that
/// must know it before that run is planned. 100 (even blocks) for an aggregated atlas or a
/// replayed collect, whose store the run has yet to write.
///
/// # Errors
/// `CP-E127` if the scanned store changed since; those of [`densest_block_percent`].
pub fn densest_scanned_percent(plan: &Arc<Plan>, reads: Vec<Member>) -> Result<u64, CytoplexError> {
    let scan = plan.root();
    if !scan.is_stored() {
        return Ok(100);
    }
    // Before the tile positions, which are read by the scan's grid.
    scan_source(scan).check_schema(scan.schema())?;
    let output = Output::members(plan, reads)?;
    densest_block_percent(&optimize(
        std::slice::from_ref(&output),
        OptimizeOptions::ALL,
    ))
}

/// Check the shared arguments of a call that runs nothing: it only reads `result` bytes
/// the store already holds and returns them. The arguments mean the same on every plan:
/// `CP-E215` for one that is not accepted, `CP-E401` for a limit below `result`.
pub fn check_unrun<'a, 'py: 'a>(
    py: Python<'_>,
    function: &str,
    limit: impl Into<Limit<'a, 'py>>,
    threads_argument: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
    result: u64,
) -> PyResult<()> {
    let limit = memory_limit(py, function, limit)?;
    threads(py, function, threads_argument)?;
    check_progress(py, function, progress)?;
    limit
        .map_or(Ok(()), |limit| limit.check(result))
        .map_err(|error| to_py_err(py, &error))
}

/// The memory limit: `None`, a size such as `"4GB"` (task 5.5's units) or a byte count
/// of at least 1. `CP-E215` for anything else.
pub fn memory_limit<'a, 'py: 'a>(
    py: Python<'_>,
    function: &str,
    limit: impl Into<Limit<'a, 'py>>,
) -> PyResult<Option<MemoryLimit>> {
    let value = match limit.into() {
        Limit::Checked(limit) => return Ok(limit),
        Limit::Argument(None) => return Ok(None),
        Limit::Argument(Some(value)) => value,
    };
    if let Ok(text) = value.cast::<PyString>() {
        return MemoryLimit::parse(&text.to_cow()?, function)
            .map(Some)
            .map_err(|error| to_py_err(py, &error));
    }
    let bytes = if value.is_instance_of::<pyo3::types::PyBool>() {
        None
    } else {
        value.extract::<u64>().ok().and_then(NonZeroU64::new)
    };
    match bytes {
        Some(bytes) => Ok(Some(MemoryLimit::new(bytes))),
        None => {
            let error = invalid(
                function,
                "memory_limit",
                value.repr()?.to_string(),
                "it is not a size",
                "a size such as '4GB' or '512MiB', a number of bytes of 1 or more, or None",
            );
            Err(to_py_err(py, &error))
        }
    }
}

/// Check a terminal's shared arguments and build the physical plan of `plan` (every
/// optimizer rule, the CPU), fitted to the memory limit beside `result` bytes: what the
/// terminal takes after the run to return its data (0 if it returns none). Nothing is
/// read.
pub fn run_arguments<'a, 'py: 'a>(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    limit: impl Into<Limit<'a, 'py>>,
    threads_argument: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
    result: u64,
) -> PyResult<RunArguments> {
    output_run_arguments(
        py,
        function,
        Output::all(plan),
        limit,
        threads_argument,
        progress,
        result,
    )
}

/// The devices `plan` is placed among (task 9.1): this machine's (`cytoplex_gpu::probe`,
/// asked once per process) when the plan asks for a device other than the CPU, else the
/// CPU alone, so a CPU plan never waits for a GPU driver.
pub fn devices_for(plan: &Plan) -> Devices {
    match plan.device_request() {
        DeviceRequest::Cpu => Devices::CPU_ONLY,
        _ => cytoplex_gpu::probe(),
    }
}

/// The error a run of `output` would raise because a step cannot run on the device the plan
/// asks for (`CP-E504`, `CP-E501`), before that run starts.
pub fn device_error(output: &Output, threads: NonZeroUsize) -> Option<CytoplexError> {
    let options = PhysicalOptions {
        devices: devices_for(output.plan()),
        ..PhysicalOptions::for_threads(threads)
    };
    let optimized = optimize(std::slice::from_ref(output), OptimizeOptions::ALL);
    PhysicalPlan::new(optimized, options).device_error()
}

/// The smallest limit of a run of `output` that does not start now, such as a later stage's,
/// beside `result` bytes, with its densest cell block at `densest_block_percent` of the
/// mean. Reads nothing.
pub fn least_limit(
    output: &Output,
    threads: NonZeroUsize,
    result: u64,
    densest_block_percent: u64,
) -> Result<u64, CytoplexError> {
    let options = PhysicalOptions {
        devices: devices_for(output.plan()),
        densest_block_percent,
        ..PhysicalOptions::for_threads(threads)
    };
    let optimized = optimize(std::slice::from_ref(output), OptimizeOptions::ALL);
    let nothing = MemoryLimit::new(NonZeroU64::MIN);
    match PhysicalPlan::within_memory_limit(optimized, options, nothing, result) {
        Ok(_) => Ok(nothing.bytes()),
        Err(CytoplexError::MemoryLimit { required_bytes, .. }) => Ok(required_bytes),
        Err(other) => Err(other),
    }
}

/// [`run_arguments`] for a terminal that reads only `output`'s members (task 7.4), so
/// the optimizer leaves out what nothing reads.
pub fn output_run_arguments<'a, 'py: 'a>(
    py: Python<'_>,
    function: &str,
    output: Output,
    limit: impl Into<Limit<'a, 'py>>,
    threads_argument: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
    result: u64,
) -> PyResult<RunArguments> {
    let limit = memory_limit(py, function, limit)?;
    let threads = threads(py, function, threads_argument)?;
    check_progress(py, function, progress)?;
    // An aggregated atlas runs on the store its aggregation writes (task 6.19).
    let staged = stage(
        py,
        function,
        output.plan(),
        Some((&output, result)),
        limit,
        threads_argument,
        progress,
    )?;
    // What the stages before this run leave of the limit.
    let limit = staged.limit;
    let output = if staged.rebased() {
        output
            .with_plan(&staged.plan)
            .map_err(|error| to_py_err(py, &error))?
    } else {
        output
    };
    // One block in flight per thread (task 5.13); a memory limit fits fewer.
    let options = PhysicalOptions {
        devices: devices_for(output.plan()),
        ..PhysicalOptions::for_threads(threads)
    };
    let optimized = optimize(&[output], OptimizeOptions::ALL);
    let physical = match limit {
        None => PhysicalPlan::new(optimized, options),
        Some(limit) => py
            .detach(|| {
                let options = PhysicalOptions {
                    densest_block_percent: densest_block_percent(&optimized)?,
                    ..options
                };
                PhysicalPlan::within_memory_limit(optimized, options, limit, result)
            })
            .map_err(|error| to_py_err(py, &error))?,
    };
    Ok(RunArguments {
        physical,
        threads,
        staged,
    })
}
