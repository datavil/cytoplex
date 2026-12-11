//! The arguments every terminal of `Atlas` shares (task 7.2): `memory_limit`, `threads`
//! and `progress`, checked and turned into a physical plan and a thread count.
//!
//! Does: check `threads` (at least 1, `None` for one per core) and `progress` (callable
//! or `None`) with `CP-E215`; parse `memory_limit` (`"4GB"` or a byte count, task 5.5)
//! and fit the physical plan to it (`CP-E401` before anything runs).
//! An aggregated atlas is staged first (task 6.19, `stage.rs`): its input runs and is
//! aggregated before the physical plan of the steps above is built.
//! Does not: run the plan (`run::run_plan` does) or hold any state (R7).

use std::num::{NonZeroU64, NonZeroUsize};

use cytoplex_error::CytoplexError;
use cytoplex_plan::{
    DeviceRequest, Devices, MemoryLimit, OptimizeOptions, Output, PhysicalOptions, PhysicalPlan,
    Plan, optimize,
};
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

/// The memory limit: `None`, a size such as `"4GB"` (task 5.5's units) or a byte count
/// of at least 1. `CP-E215` for anything else.
pub fn memory_limit(
    py: Python<'_>,
    function: &str,
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<MemoryLimit>> {
    let Some(value) = value else {
        return Ok(None);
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
/// optimizer rule, the CPU), fitted to the memory limit. Nothing is read.
pub fn run_arguments(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    limit: Option<&Bound<'_, PyAny>>,
    threads_argument: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
) -> PyResult<RunArguments> {
    output_run_arguments(
        py,
        function,
        Output::all(plan),
        limit,
        threads_argument,
        progress,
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

/// [`run_arguments`] for a terminal that reads only `output`'s members (task 7.4), so
/// the optimizer leaves out what nothing reads.
pub fn output_run_arguments(
    py: Python<'_>,
    function: &str,
    output: Output,
    limit: Option<&Bound<'_, PyAny>>,
    threads_argument: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
) -> PyResult<RunArguments> {
    let limit_argument = limit;
    let limit = memory_limit(py, function, limit)?;
    let threads = threads(py, function, threads_argument)?;
    check_progress(py, function, progress)?;
    // An aggregated atlas runs on the store its aggregation writes (task 6.19).
    let staged = stage(
        py,
        function,
        output.plan(),
        limit_argument,
        threads_argument,
        progress,
    )?;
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
        Some(limit) => PhysicalPlan::within_memory_limit(optimized, options, limit)
            .map_err(|error| to_py_err(py, &error))?,
    };
    Ok(RunArguments {
        physical,
        threads,
        staged,
    })
}
