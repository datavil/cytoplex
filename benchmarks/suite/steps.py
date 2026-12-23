"""Runs the step benchmarks (issue #78): rounds, checks, memory limits.

What it does: runs every arm of a step (``step_tasks.py``) on a data shape (``shapes.py``) in
fresh processes, the arms in turn, round by round, each round starting with another arm, so
background load falls on all alike. Each run's result is compared with the reference's
before its time counts, and with the same arm's at other thread counts for cytoplex: an arm
that computed something else gets no time and makes the suite fail. For the steps that take
a ``memory_limit`` it finds the least one cytoplex accepts and measures what a run under it,
and one without, really adds to the process.

What it does not: decide what is compared (``step_tasks.py``), or draw tables
(``benchmark_report.py``).
"""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from collections.abc import Generator, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from shapes import SHAPES, WARM_UP, ShapeData, check_space, smoke_shape
from step_tasks import Output, Step, differences, steps

SUITE = Path(__file__).resolve().parent
GUARD = SUITE.parent / "scanpy_workflow" / "guard.py"
THREAD_VARIABLES = (
    "RAYON_NUM_THREADS",
    "POLARS_MAX_THREADS",
    "NUMBA_NUM_THREADS",
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
)
# A run during which the machine's load moved by more is not counted (AGENTS.md).
MOST_LOAD_CHANGE = 3.0
# What the allocator and the interpreter add on top of a memory limit in small runs
# (`ROOM` of tests/test_memory_limit.py).
LIMIT_ROOM_MB = 60.0
# The steps of the smoke run beside every step on the first shape: one per other shape.
SMOKE_STEPS = {
    "skewed": "aggregate",
    "sparse": "convert_h5ad",
    "dense": "to_anndata",
    "panel": "read_features",
    "peaks": "read_cells",
    "sorted": "read_cluster",
    "shuffled": "read_cluster",
}
SMOKE_FIRST = "cells-10k"
SMOKE_WORKERS = 4


@dataclass(frozen=True)
class Settings:
    """How the steps are run.

    Parameters
    ----------
    threads : Sequence[int]
        Thread counts; the shapes that are not sizes take the largest only.
    rounds : int
        Timed runs per arm.
    data_dir : Path
        Where the inputs are cached and the arms write.
    keep_free : int
        Bytes that must stay free on that disk.
    timeout : float
        Seconds after which a run is stopped.
    limits : bool
        Whether to look for the least memory limits.
    keep_opt_in : bool
        Keep the inputs of the opt-in shapes.
    smoke : bool
        Small data, one round, several runs at once: the times mean nothing.
    """

    threads: Sequence[int]
    rounds: int
    data_dir: Path
    keep_free: int
    timeout: float
    limits: bool = True
    keep_opt_in: bool = False
    smoke: bool = False


@dataclass
class _Arm:
    """The runs of one arm at one thread count."""

    runs: list[dict[str, Any]] = field(default_factory=list[dict[str, Any]])
    problem: str | None = None
    differences: list[str] = field(default_factory=list[str])


@contextlib.contextmanager
def one_at_a_time() -> Generator[None]:
    """Hold the machine-wide lock of the timed runs, so two sessions never time at once."""
    if sys.platform == "win32":
        yield
        return
    import fcntl

    path = Path(tempfile.gettempdir()) / "cytoplex-benchmarks.lock"
    with path.open("a") as lock:
        print(f"waiting for {path} ...", file=sys.stderr)
        fcntl.flock(lock, fcntl.LOCK_EX)
        yield


def _target(step: str, arm: str) -> str:
    """The name of what an arm writes: its suffix says the format to some writers."""
    if step == "sink_h5ad" or arm == "on_disk":
        return f"{arm}.h5ad"
    return f"{arm}.cpx" if arm.startswith("cytoplex") else f"{arm}.zarr"


class _Runner:
    """Runs one step on one shape."""

    def __init__(
        self,
        name: str,
        step: Step,
        data: ShapeData,
        warm: ShapeData,
        settings: Settings,
    ) -> None:
        self.name = name
        self.step = step
        self.data = data
        self.settings = settings
        self.paths = {form: str(data.path(form)) for form in step.forms}
        self.warm_paths = {form: str(warm.path(form)) for form in step.forms}
        # The first result of the reference, and of each cytoplex arm.
        self.reference: Output | None = None
        self.first: dict[str, Output] = {}

    def run(
        self, arm: str, threads: int, memory_limit: int | None = None
    ) -> tuple[dict[str, Any], Output]:
        """One run in a fresh process: what it printed, and its result.

        A run that failed or was stopped has only a ``problem``.
        """
        work_dir = self.settings.data_dir / "work"
        work_dir.mkdir(parents=True, exist_ok=True)
        # A written result is about as large as the input, on both sides of the rename.
        check_space(
            work_dir,
            2 * Path(self.paths["h5ad"]).stat().st_size,
            self.settings.keep_free,
        )
        folder = Path(tempfile.mkdtemp(prefix=f"{self.name}-", dir=work_dir))
        try:
            request = folder / "request.json"
            arrays = folder / "arrays.npz"
            request.write_text(
                json.dumps(
                    {
                        "step": self.name,
                        "arm": arm,
                        "paths": self.paths,
                        "warm_paths": self.warm_paths,
                        "target": str(folder / _target(self.name, arm)),
                        "threads": threads,
                        "memory_limit": memory_limit,
                        "arrays": str(arrays),
                    }
                )
            )
            command = [sys.executable, str(SUITE / "step_tasks.py"), str(request)]
            environment = {
                **os.environ,
                **dict.fromkeys(THREAD_VARIABLES, str(threads)),
            }
            before = os.getloadavg()[0]
            found = self._finished(command, environment)
            found["load_change"] = round(abs(os.getloadavg()[0] - before), 1)
            output = Output()
            if "exact" in found:
                with np.load(arrays) as stored:
                    output = Output(
                        found.pop("exact"), {name: stored[name] for name in stored}
                    )
            return found, output
        finally:
            shutil.rmtree(folder, ignore_errors=True)

    def _finished(
        self, command: list[str], environment: dict[str, str]
    ) -> dict[str, Any]:
        """What the process printed last, or the ``problem`` that ended it."""
        timeout = self.settings.timeout
        if self.data.shape.opt_in:
            # May not fit in memory: stopped before the machine swaps itself to a halt.
            memory = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            guard = [sys.executable, str(GUARD), "--timeout", str(timeout)]
            guard += ["--rss-mb", str(int(memory * 0.85 / 1e6)), "--"]
            completed = subprocess.run(
                guard + command,
                check=False,
                env=environment,
                capture_output=True,
                text=True,
            )
            if completed.returncode != 0:
                return {"problem": completed.stderr.strip()[-600:]}
            report = json.loads(completed.stdout.strip().splitlines()[-1])
            if report["status"] == "ok":
                return report["stdout"]
            lines = report["reason"] or "\n".join(report["stderr_tail"])
            return {"problem": f"{report['status']}: {lines}"}
        try:
            completed = subprocess.run(
                command,
                check=False,
                env=environment,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return {"problem": f"no result after {timeout:.0f} s"}
        if completed.returncode != 0:
            return {
                "problem": f"exit {completed.returncode}: "
                + "\n".join(completed.stderr.strip().splitlines()[-6:])
            }
        return json.loads(completed.stdout.strip().splitlines()[-1])

    def differences(self, arm: str, output: Output) -> list[str]:
        """What a run's result differs in from the reference's, and a cytoplex arm's from
        its own first: that one does not depend on the threads (R11) or the limit."""
        found: list[str] = []
        if self.reference is not None:
            found += differences(self.step, output, self.reference)
        if arm.startswith("cytoplex"):
            first = self.first.setdefault(arm, output)
            same = first.exact == output.exact and all(
                np.array_equal(values, output.close[name], equal_nan=True)
                for name, values in first.close.items()
            )
            if not same:
                found.append("not the bits of its first run")
        return found

    def measure(self, threads: int) -> dict[str, Any]:
        """Time every arm at ``threads``: what the table shows of each."""
        names = list(self.step.arms)
        reference = names[1]
        arms = {name: _Arm() for name in names}
        for number in range(self.settings.rounds):
            shift = number % len(names)
            waiting: list[tuple[str, Output]] = []
            for name in names[shift:] + names[:shift]:
                arm = arms[name]
                if arm.problem is not None or arm.differences:
                    continue
                run, output = self.run(name, threads)
                if "problem" in run:
                    arm.problem = run["problem"]
                    continue
                arm.runs.append(run)
                if name == reference and self.reference is None:
                    self.reference = output
                waiting.append((name, output))
            # Once the round is over: only then is there a reference in the first.
            for name, output in waiting:
                arms[name].differences = self.differences(name, output)
            print(
                f"{self.data.name} {self.name} {threads}t round {number + 1}:",
                {
                    name: round(arm.runs[-1]["seconds"], 3) if arm.runs else "-"
                    for name, arm in arms.items()
                },
                file=sys.stderr,
                flush=True,
            )
        return {name: self._summary(arm) for name, arm in arms.items()}

    def _summary(self, arm: _Arm) -> dict[str, Any]:
        """The medians of an arm's runs; no numbers if it failed or computed something else."""
        if arm.problem is not None:
            return {"result": "failed", "problem": arm.problem}
        if arm.differences:
            return {"result": "different", "problem": "; ".join(arm.differences)}
        steady = [run for run in arm.runs if run["load_change"] <= MOST_LOAD_CHANGE]
        counted = steady or arm.runs
        return {
            "result": "equal" if self.reference is not None else "unchecked",
            "seconds": round(statistics.median(run["seconds"] for run in counted), 4),
            "cpu_seconds": round(
                statistics.median(run["cpu_seconds"] for run in counted), 4
            ),
            "peak_mb": round(max(run["peak_mb"] for run in arm.runs), 1),
            "added_mb": round(max(run["added_mb"] for run in arm.runs), 1),
            "runs": [round(run["seconds"], 4) for run in arm.runs],
            "counted": len(steady),
        }

    def limits(self, threads: int, unlimited: Mapping[str, Any]) -> dict[str, Any]:
        """The least memory limit cytoplex's arm accepts, and what a run under it adds.

        Parameters
        ----------
        threads : int
            Threads of the runs.
        unlimited : Mapping[str, Any]
            The arm's summary without a limit.

        Returns
        -------
        dict[str, Any]
            ``least_mb``, ``added_mb`` under it, ``unlimited_mb`` (added without one)
            and the ``problem`` if there is one.
        """
        refused, _ = self.run("cytoplex", threads, 1)
        if "needs_bytes" not in refused:
            return {"problem": refused.get("problem", "a limit of 1 byte was accepted")}
        least = int(refused["needs_bytes"])
        under, output = self.run("cytoplex", threads, least)
        found: dict[str, Any] = {
            "least_mb": round(least / 1e6, 1),
            "unlimited_mb": unlimited.get("added_mb"),
        }
        if "seconds" not in under:
            problem = under.get("problem", "the limit it asked for was refused too")
            return {**found, "problem": problem}
        found["added_mb"] = round(under["added_mb"], 1)
        problems = self.differences("cytoplex", output)
        if under["added_mb"] > least / 1e6 + LIMIT_ROOM_MB:
            problems.append("it added more memory than its limit")
        if not self.settings.smoke:
            below, _ = self.run("cytoplex", threads, least - 1)
            if "needs_bytes" not in below:
                problems.append("a smaller limit was accepted too")
        if problems:
            found["problem"] = "; ".join(problems)
        return found


def run_step(
    name: str, step: Step, data: ShapeData, warm: ShapeData, settings: Settings
) -> dict[str, Any]:
    """Run one step on one shape at its thread counts.

    Parameters
    ----------
    name : str
        A key of ``step_tasks.steps()``.
    step : Step
        That step.
    data, warm : ShapeData
        The shape, and the warm-up data.
    settings : Settings
        Thread counts, rounds and limits.

    Returns
    -------
    dict[str, Any]
        ``{"threads": {THREADS: {ARM: summary}}, "limits": ... or None}``, or
        ``{"skipped": reason}``.
    """
    if step.most_entries is not None and data.facts["nnz"] > step.most_entries:
        return {"skipped": f"more than {step.most_entries:,} entries"}
    runner = _Runner(name, step, data, warm, settings)
    counts = settings.threads if data.shape.scale else [max(settings.threads)]
    measured = {str(count): runner.measure(count) for count in counts}
    limits = None
    most = measured[str(max(counts))]["cytoplex"]
    if step.memory_limit and settings.limits and "seconds" in most:
        limits = runner.limits(max(counts), most)
    return {"threads": measured, "limits": limits}


def run_steps(
    step_names: Sequence[str], shape_names: Sequence[str], settings: Settings
) -> dict[str, Any]:
    """Run ``step_names`` on each of ``shape_names``.

    Parameters
    ----------
    step_names, shape_names : Sequence[str]
        Keys of ``step_tasks.steps()`` and ``shapes.SHAPES``.
    settings : Settings
        How.

    Returns
    -------
    dict[str, Any]
        Shape to ``{"what", "facts", "scale", "steps": {STEP: run_step(...)}}``.
    """
    known = steps()
    shapes = {
        name: smoke_shape(SHAPES[name]) if settings.smoke else SHAPES[name]
        for name in shape_names
    }
    warm = ShapeData("warm-up", WARM_UP, settings.data_dir, settings.keep_free)
    result: dict[str, Any] = {}
    for shape_name, shape in shapes.items():
        data = ShapeData(shape_name, shape, settings.data_dir, settings.keep_free)
        wanted = list(step_names)
        if settings.smoke and shape_name != SMOKE_FIRST:
            wanted = [SMOKE_STEPS[shape_name]]
        try:
            for name in wanted:
                # Made here, one after the other: the smoke run's steps share them.
                for form in known[name].forms:
                    warm.path(form)
                    most = known[name].most_entries
                    if most is None or data.facts["nnz"] <= most:
                        data.path(form)
            # The timed runs are one at a time; the smoke run's times are not used.
            with ThreadPoolExecutor(SMOKE_WORKERS if settings.smoke else 1) as pool:
                waiting = {
                    name: pool.submit(run_step, name, known[name], data, warm, settings)
                    for name in wanted
                }
                measured = {name: run.result() for name, run in waiting.items()}
            result[shape_name] = {
                "what": shape.what,
                "scale": shape.scale,
                "facts": data.facts,
                "steps": measured,
            }
        finally:
            if shape.opt_in and not settings.keep_opt_in:
                data.remove()
    shutil.rmtree(settings.data_dir / "work", ignore_errors=True)
    return result


def problems(measured: Mapping[str, Any]) -> list[str]:
    """What went wrong in the result of :func:`run_steps`.

    Parameters
    ----------
    measured : Mapping[str, Any]
        Its return value.

    Returns
    -------
    list[str]
        One line for each arm that failed or computed something else and each memory limit
        that did not hold. A new list.
    """
    found: list[str] = []
    for shape, on_shape in measured.items():
        for step, of_step in on_shape["steps"].items():
            for threads, arms in of_step.get("threads", {}).items():
                for arm, summary in arms.items():
                    if "problem" in summary:
                        found.append(
                            f"{shape}, {step}, {threads} threads, {arm}: "
                            f"{summary['result']}: {summary['problem']}"
                        )
            limits = of_step.get("limits")
            if limits is not None and "problem" in limits:
                found.append(f"{shape}, {step}, memory limit: {limits['problem']}")
    return found
