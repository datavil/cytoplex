//! Running a plan from Python (task 5.7): the GIL released while it computes, an
//! optional progress callback, and Ctrl-C cancelling the run cleanly.
//!
//! Does: run one output of a physical plan through the executor (cytoplex-exec) on a worker
//! thread and drain its stream, while the calling Python thread waits with the GIL
//! released, waking every [`TICK`] to take the GIL back briefly: it runs Python's signal
//! handlers (`check_signals`; Ctrl-C raises `KeyboardInterrupt` there) and calls the
//! progress callback, on the calling thread, when the progress changed. A raised
//! exception (from a signal handler or the callback) cancels the run through its
//! `RunControl`, waits for the worker (the run has stopped and its buffers are freed
//! before this returns; the rayon pool's threads exit just after) and is re-raised as it is. Other Python threads run while
//! the plan computes.
//! A plan ending in a sink writes it (task 5.9; over an existing target only with
//! `overwrite`, as the public `sink_zarr`/`sink_h5ad` pass it, task 7.3). A cancel reaches the
//! sink until it renames its target into place, so an exception raised here leaves no
//! target, unless it arrived after that rename: the sink had then finished, as if the
//! signal came right after this returned.
//! What the run warned about (`RunControl::take_warnings`: a `pca` that did not converge,
//! issue #1) is raised as Python `UserWarning`s on the calling thread once it has
//! finished; with warnings turned into errors, the first one is what this raises (a
//! sink's target is written by then).
//! [`run_with`] hands the stream to a caller's function instead of draining it (the
//! feature-access terminals of task 7.4 keep the rows they read).
//! Does not: convert the data (the terminals are 7.2/7.3/7.4: each drains its stream
//! through [`run_plan`] or [`run_with`]), or apply a memory limit (5.5's `fit_memory_limit`
//! is for 7.2's `collect(memory_limit=...)`).

use std::ffi::CString;
use std::num::NonZeroUsize;
use std::sync::mpsc::{self, RecvTimeoutError};
use std::time::Duration;

use cytoplex_error::CytoplexError;
use cytoplex_exec::{ExecuteOptions, Pipeline, Progress, RunControl};
use cytoplex_plan::PhysicalPlan;
use pyo3::exceptions::PyUserWarning;
use pyo3::prelude::*;

use crate::errors::to_py_err;

/// How long the calling thread waits, without the GIL, between two looks at signals and
/// progress: Ctrl-C cancels within about this long plus one block.
pub const TICK: Duration = Duration::from_millis(20);

/// Run output 0 of `physical` on `threads` threads and drain its stream; the number of
/// cell rows the output streamed. A sink replaces an existing target only with
/// `overwrite`.
///
/// `progress`, when given, is called on this thread as `progress(done, total)` (cell
/// rows computed and in the whole run, summed over its passes) whenever they changed
/// since the last call, so last with `done == total` after a run that finished (never
/// for a store without cells).
///
/// # Errors
/// - The executor's errors (`CP-E601` for a node it does not run yet, reading errors).
/// - `CP-E502` if the worker thread cannot be started.
/// - Whatever a signal handler (Ctrl-C: `KeyboardInterrupt`) or `progress` raises: the
///   run is cancelled and has ended before it is re-raised.
pub fn run_plan(
    py: Python<'_>,
    physical: &PhysicalPlan,
    threads: NonZeroUsize,
    progress: Option<&Bound<'_, PyAny>>,
    overwrite: bool,
) -> PyResult<u64> {
    run_with(py, physical, threads, progress, move |pipeline, options| {
        drain(pipeline, options, overwrite)
    })
}

/// Run output 0 of `physical` as [`run_plan`] does (GIL released, `progress`, Ctrl-C),
/// handing its pipeline to `consume` on the worker thread; what `consume` returns.
/// The feature-access terminals (task 7.4) keep the rows they read this way.
///
/// # Errors
/// As [`run_plan`], with `consume`'s errors for the executor's.
pub fn run_with<T, F>(
    py: Python<'_>,
    physical: &PhysicalPlan,
    threads: NonZeroUsize,
    progress: Option<&Bound<'_, PyAny>>,
    consume: F,
) -> PyResult<T>
where
    T: Send + 'static,
    F: FnOnce(&Pipeline, ExecuteOptions) -> Result<T, CytoplexError> + Send + 'static,
{
    let pipeline = Pipeline::new(physical, 0).map_err(|error| to_py_err(py, &error))?;
    run_job(py, threads, progress, move |options| {
        consume(&pipeline, options)
    })
}

/// Run `job` on a worker thread with options of `threads` threads and a control of its
/// own, as [`run_plan`] runs a pipeline: the GIL released, `progress` called on this
/// thread, a signal or a raise from `progress` cancelling it through the control (the
/// job stops at its next check) before it is re-raised. The aggregation of task 6.19
/// runs this way.
///
/// # Errors
/// `job`'s errors; `CP-E502` if the worker thread cannot be started; whatever a signal
/// handler or `progress` raises.
pub fn run_job<T, F>(
    py: Python<'_>,
    threads: NonZeroUsize,
    progress: Option<&Bound<'_, PyAny>>,
    job: F,
) -> PyResult<T>
where
    T: Send + 'static,
    F: FnOnce(ExecuteOptions) -> Result<T, CytoplexError> + Send + 'static,
{
    let control = RunControl::new();
    let options = ExecuteOptions::new(threads).with_control(control.clone());
    let (sender, receiver) = mpsc::channel();
    let worker = std::thread::Builder::new()
        .name("cytoplex-run".to_owned())
        .spawn(move || {
            // The receiver may be gone only if this thread outlived the call: never.
            let _ = sender.send(job(options));
        })
        .map_err(|error| {
            let error = CytoplexError::ThreadStart {
                threads: 1,
                problem: error.to_string(),
            };
            to_py_err(py, &error)
        })?;
    let mut reported = Progress::default();
    let mut receiver = receiver;
    loop {
        // A `Receiver` is `Send` but not `Sync`: move it into the detached wait and back.
        let (back, received) = py.detach(move || {
            let received = receiver.recv_timeout(TICK);
            (receiver, received)
        });
        receiver = back;
        // Signals first: Ctrl-C wins over a run that has just finished (a sink that
        // has renamed its target into place has finished: the target stays).
        let looked = py
            .check_signals()
            .and_then(|()| report(progress, &control, &mut reported));
        if let Err(raised) = looked {
            control.cancel();
            // The run stops at its next block; wait for it without the GIL. A panic
            // in it was a bug, already reported by the panic hook.
            let _ = py.detach(|| worker.join());
            return Err(raised);
        }
        match received {
            Err(RecvTimeoutError::Timeout) => {}
            Ok(result) => {
                join(py, worker);
                let value = result.map_err(|error| to_py_err(py, &error))?;
                report(progress, &control, &mut reported)?;
                warn(py, &control)?;
                return Ok(value);
            }
            Err(RecvTimeoutError::Disconnected) => {
                // The worker ended without a result: it panicked; re-raise the panic.
                join(py, worker);
                unreachable!("a worker that sends nothing has panicked");
            }
        }
    }
}

/// Run `pipeline` and drain its stream, recycling every block; the cell rows streamed.
/// A sink writes its target instead (task 5.9), replacing an existing one only with
/// `overwrite`; the cells written.
fn drain(
    pipeline: &Pipeline,
    options: ExecuteOptions,
    overwrite: bool,
) -> Result<u64, CytoplexError> {
    if pipeline.is_sink() {
        return pipeline.sink(options, overwrite);
    }
    let mut stream = pipeline.run(options)?;
    let mut cells = 0_u64;
    while let Some(block) = stream.next() {
        let block = block?;
        cells += block.cells.len() as u64;
        stream.recycle(block);
    }
    Ok(cells)
}

/// Wait for the worker without the GIL; re-raise its panic (a cytoplex bug) on this thread,
/// where PyO3 turns it into a `PanicException`.
fn join(py: Python<'_>, worker: std::thread::JoinHandle<()>) {
    if let Err(payload) = py.detach(|| worker.join()) {
        std::panic::resume_unwind(payload);
    }
}

/// Raise the run's warnings as Python `UserWarning`s, at the line that called cytoplex.
fn warn(py: Python<'_>, control: &RunControl) -> PyResult<()> {
    let category = py.get_type::<PyUserWarning>();
    for warning in control.take_warnings() {
        let message = CString::new(warning.replace('\0', " ")).unwrap_or_default();
        PyErr::warn(py, &category, &message, 1)?;
    }
    Ok(())
}

/// Call `progress(done, total)` if the run's progress moved since `reported`.
fn report(
    progress: Option<&Bound<'_, PyAny>>,
    control: &RunControl,
    reported: &mut Progress,
) -> PyResult<()> {
    let Some(progress) = progress else {
        return Ok(());
    };
    let now = control.progress();
    if now.total == 0 || now == *reported {
        return Ok(());
    }
    *reported = now;
    progress.call1((now.done, now.total))?;
    Ok(())
}
