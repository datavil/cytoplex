"""cytoplex's benchmark suite against scanpy and rapids-singlecell (10.3, issue #78).

Usage (from the repo root, see README.md)::

    uv run python benchmarks/suite/suite.py                  # pbmc3k and 10k, compare
    uv run python benchmarks/suite/suite.py --sizes 50k,100k --threads 1,4,10
    uv run python benchmarks/suite/suite.py --steps all --shapes cells-10k,skewed
    uv run python benchmarks/suite/suite.py --all            # everything but 1M cells
    uv run python benchmarks/suite/suite.py --all --million  # and 1M cells
    uv run python benchmarks/suite/suite.py --smoke          # run by the full check (a minute)
    uv run python benchmarks/suite/suite.py --clean          # delete the generated inputs
    uv run python benchmarks/suite/suite.py --update-baseline

What it does, in two parts. The **steps** (``--steps``, ``--shapes``; issue #78): imports,
exports, small reads, group tests and more on data of several shapes and sizes, each result
checked against the other tool's before its time counts (``steps.py``). The **workflow**
(``--sizes``): for each dataset size, prepares the data once (``.h5ad`` and a converted
cytoplex store, cached under ``--data-dir``), then measures the basic workflow per step,
time and peak RSS, with task 10.8's scripts (``benchmarks/scanpy_workflow``), each run
in fresh processes, the tools in turn, repeat by repeat:

- cytoplex: ``cytoplex_steps.py`` (each plan prefix streamed to nowhere, median of the repeats,
  steps as differences; ``write`` is the full ``sink_zarr`` minus the UMAP prefix).
- scanpy: ``run_scanpy.py`` warm (warmed up in-process on the whole dataset, median of
  the repeats) for time,
  plus one cold run (empty ``NUMBA_CACHE_DIR``) for peak RSS, as 10.8 reports it.
- rapids-singlecell: ``run_rapids.py``, only where it imports and finds a CUDA device;
  otherwise skipped with a notice in the table.
- the cells both kept must be the same and their Leiden clusters agree
  (``compare_labels.py``), or no time is reported.

It also runs the criterion kernel benches (``cargo bench -p cytoplex-exec --bench kernels``), unless
``--no-kernels``.

It writes ``results.json`` and ``results.md`` to ``--output``, prints the table, and
compares cytoplex's numbers with the baseline (``baseline-<platform>.json`` here) when the
baseline comes from the same platform, CPU and core count. Exit status 1 when a cytoplex
number regressed past the thresholds of ``benchmark_report.THRESHOLDS``, 2 on a usage
error, 3 when a benchmark command of the workflow or the kernels fails, 4 when a result
differed from the other tool's or a step failed, 0 otherwise (also when no comparable
baseline exists: the table says so).

What it does not: optimise anything, judge scanpy's numbers, or run in the full check
beyond ``--smoke`` (500 cells of the workflow, cytoplex only, and every step on about a
thousand cells against the other tools: it checks results, its times mean nothing).
"""

from __future__ import annotations

import argparse
import contextlib
import datetime
import json
import os
import platform
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import shapes
from benchmark_report import comparable, compare, cytoplex_numbers, markdown, missing
from step_tasks import steps as known_steps
from steps import Settings, one_at_a_time, problems, run_steps

ROOT = Path(__file__).resolve().parents[2]
SUITE = Path(__file__).resolve().parent
WORKFLOW = ROOT / "benchmarks" / "scanpy_workflow"

# Name -> synthetic cell count (make_data.py, 20,000 features), or None for pbmc3k.
SIZES: dict[str, int | None] = {
    "smoke": 500,
    "pbmc3k": None,
    "10k": 10_000,
    "50k": 50_000,
    "100k": 100_000,
}
DEFAULT_SIZES = "pbmc3k,10k"
TOOLS = ("cytoplex", "scanpy", "rapids")
DEFAULT_SHAPES = "cells-10k"
# Both tools' Leiden labels of the same cells must agree at least this much (adjusted Rand
# index): their neighbours differ where scanpy's search is approximate.
LEAST_AGREEMENT = 0.9


def machine() -> dict[str, Any]:
    """Describe this machine and checkout, for the table and the baseline check.

    Returns
    -------
    dict[str, Any]
        ``platform``, ``cpu``, ``cpu_count``, ``commit``, ``load_average``, ``python``.
    """
    cpu = platform.processor() or platform.machine()
    if sys.platform == "darwin":
        cpu = _output(["sysctl", "-n", "machdep.cpu.brand_string"]) or cpu
    elif Path("/proc/cpuinfo").exists():
        for line in Path("/proc/cpuinfo").read_text().splitlines():
            if line.startswith("model name"):
                cpu = line.split(":", 1)[1].strip()
                break
    commit = _output(["git", "rev-parse", "--short", "HEAD"]) or "unknown"
    if _output(["git", "status", "--porcelain", "--untracked-files=no"]):
        commit += "+dirty"
    return {
        "platform": f"{sys.platform}-{platform.machine()}",
        "cpu": cpu,
        "cpu_count": os.cpu_count(),
        "commit": commit,
        "load_average": [round(value, 1) for value in os.getloadavg()],
        "python": platform.python_version(),
    }


def _output(command: list[str]) -> str:
    """Return a command's stripped stdout, or ``""`` if it fails."""
    try:
        completed = subprocess.run(
            command, capture_output=True, text=True, check=True, cwd=ROOT
        )
    except (OSError, subprocess.CalledProcessError):
        return ""
    return completed.stdout.strip()


def _json_lines(stdout: str) -> list[dict[str, Any]]:
    """Return the JSON objects a script printed, one per line starting with ``{``."""
    return [json.loads(line) for line in stdout.splitlines() if line.startswith("{")]


def _run(command: list[str], environment: dict[str, str] | None = None) -> str:
    """Run a command (stderr shown live) and return its stdout; fail loudly."""
    print("$", " ".join(command), file=sys.stderr, flush=True)
    completed = subprocess.run(
        command,
        check=False,
        stdout=subprocess.PIPE,
        text=True,
        env=environment,
        cwd=ROOT,
    )
    if completed.returncode != 0:
        print(
            f"benchmark command failed (exit {completed.returncode}): "
            f"{' '.join(command)}\n{completed.stdout[-2000:]}",
            file=sys.stderr,
        )
        raise SystemExit(3)
    return completed.stdout


def prepare(size: str, data_dir: Path, keep_free: int) -> dict[str, Any]:
    """Write the size's ``.h5ad`` and cytoplex store once; return their paths and shape.

    Parameters
    ----------
    size : str
        A key of ``SIZES``.
    data_dir : Path
        Cache folder; the files go to ``data_dir / size``. Delete it to rebuild.
    keep_free : int
        Bytes that must stay free on its disk.

    Returns
    -------
    dict[str, Any]
        ``h5ad``, ``store`` (paths), ``shape`` (``n_cells``, ``n_features``, ``nnz``)
        and ``convert_seconds`` (``None`` when the store was cached).
    """
    folder = data_dir / size
    folder.mkdir(parents=True, exist_ok=True)
    h5ad = folder / "counts.h5ad"
    store = folder / "store.cpx"
    shape_file = folder / "shape.json"
    # About 1,450 entries of 8 bytes per cell, written three times: file, store, output.
    shapes.check_space(folder, (SIZES[size] or 2_700) * 1_450 * 8 * 3, keep_free)
    # Data made before genes became features (#74) are made again.
    if not shape_file.exists() or "n_features" not in shape_file.read_text():
        h5ad.unlink(missing_ok=True)
        shutil.rmtree(store, ignore_errors=True)
        store.unlink(missing_ok=True)
        n_cells = SIZES[size]
        if n_cells is None:
            _write_pbmc3k(h5ad)
        else:
            script = str(WORKFLOW / "make_data.py")
            _run([sys.executable, script, str(n_cells), str(h5ad)])
        shape_file.write_text(json.dumps(_shape(h5ad)))
    convert_seconds: float | None = None
    if not store.exists():
        import cytoplex as cp

        # Convert next to the store and rename, so an interrupted convert never
        # leaves a half-written store that later runs would take as cached.
        partial = folder / "store.cpx.partial"
        shutil.rmtree(partial, ignore_errors=True)
        partial.unlink(missing_ok=True)
        start = time.perf_counter()
        cp.convert(str(h5ad), str(partial), layer="counts")
        convert_seconds = round(time.perf_counter() - start, 3)
        partial.rename(store)
    return {
        "h5ad": h5ad,
        "store": store,
        "shape": json.loads(shape_file.read_text()),
        "convert_seconds": convert_seconds,
    }


def _write_pbmc3k(path: Path) -> None:
    """Write the pbmc3k fixture's counts (tests/fixtures) as ``.h5ad``."""
    sys.path.insert(0, str(ROOT / "tests"))
    from fixtures.interop import to_anndata
    from fixtures.pbmc import load_pbmc3k

    to_anndata(load_pbmc3k()).write_h5ad(path)


def _shape(h5ad: Path) -> dict[str, int]:
    """Cells, features and nonzeros of an ``.h5ad`` (read backed, the matrix not loaded)."""
    command = [
        sys.executable,
        "-c",
        (
            "import json, sys, anndata; a = anndata.read_h5ad(sys.argv[1], backed='r'); "
            "print(json.dumps({'n_cells': a.n_obs, 'n_features': a.n_vars, "
            "'nnz': int(a.file['X']['data'].shape[0])}))"
        ),
        str(h5ad),
    ]
    return _json_lines(_run(command))[-1]


def cytoplex_once(data: dict[str, Any], work: Path, threads: int) -> dict[str, Any]:
    """Run each plan prefix once with ``cytoplex_steps.py``.

    Parameters
    ----------
    data : dict[str, Any]
        From :func:`prepare`.
    work : Path
        Folder for the written store.
    threads : int
        Threads of the run.

    Returns
    -------
    dict[str, Any]
        ``cumulative`` (seconds through each prefix) and ``peak_mb``.
    """
    command = [
        sys.executable,
        str(WORKFLOW / "cytoplex_steps.py"),
        str(data["store"]),
        str(work / "cytoplex_out.cpx"),
        "--threads",
        str(threads),
        "--repeats",
        "1",
        "--with-write",
    ]
    return _json_lines(_run(command))[-1]


def cytoplex_summary(runs: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """The medians of several :func:`cytoplex_once`.

    Parameters
    ----------
    runs : Sequence[Mapping[str, Any]]
        One per repeat.

    Returns
    -------
    dict[str, Any]
        ``seconds`` per step, the difference of the medians of two prefixes (``write``: of
        the full plan and the ``umap`` prefix), with ``total`` the full plan's to
        ``sink_zarr``; ``peak_mb``, the largest.
    """
    names = list(runs[0]["cumulative"])
    through = {
        name: statistics.median(run["cumulative"][name] for run in runs)
        for name in names
    }
    # `write` is last and `umap` before it, so each step's prefix is the one before.
    before = [0.0, *(through[name] for name in names[:-1])]
    seconds = {
        name: round(through[name] - start, 3)
        for name, start in zip(names, before, strict=True)
    }
    peak_mb = {name: max(run["peak_mb"][name] for run in runs) for name in names}
    return {
        "seconds": {**seconds, "total": round(through["write"], 3)},
        "peak_mb": {**peak_mb, "total": max(peak_mb.values())},
    }


def _scanpy_command(data: dict[str, Any], work: Path, threads: int) -> list[str]:
    output = str(work / "scanpy_out.h5ad")
    command = [sys.executable, str(WORKFLOW / "run_scanpy.py"), str(data["h5ad"])]
    return [*command, output, "--threads", str(threads)]


def scanpy_once(data: dict[str, Any], work: Path, threads: int) -> dict[str, Any]:
    """Run ``run_scanpy.py`` once, warmed up; what it printed.

    Parameters
    ----------
    data : dict[str, Any]
        From :func:`prepare`.
    work : Path
        Folder for the written ``.h5ad``.
    threads : int
        Thread cap (``--threads``).

    Returns
    -------
    dict[str, Any]
        ``seconds`` and ``peak_mb`` per step, ``n_cells_kept``, ``n_clusters``.
    """
    # Warm up on the whole dataset: a 6,000-cell warm-up (10.8's) left numba code of
    # pynndescent uncompiled, and 10k cells' neighbours then took 46.8 s against 0.28 s
    # (task 10.3, memory/workflow_benchmark.md).
    warmup = ["--warmup", str(data["shape"]["n_cells"])]
    return _json_lines(_run(_scanpy_command(data, work, threads) + warmup))[-1]


def scanpy_summary(
    warm: Sequence[Mapping[str, Any]],
    data: dict[str, Any],
    work: Path,
    threads: int,
    data_dir: Path,
) -> dict[str, Any]:
    """The medians of several :func:`scanpy_once`, and the peak RSS of one cold run.

    Parameters
    ----------
    warm : Sequence[Mapping[str, Any]]
        One per repeat.
    data : dict[str, Any]
        From :func:`prepare`.
    work : Path
        Folder for the written ``.h5ad``.
    threads : int
        Thread cap (``--threads``).
    data_dir : Path
        Where the cold run's empty numba cache goes (removed afterwards).

    Returns
    -------
    dict[str, Any]
        ``seconds`` (warm medians), ``peak_mb`` (the cold run's), ``cold_seconds``,
        ``n_cells_kept``, ``n_clusters``.
    """
    cache = Path(tempfile.mkdtemp(prefix="numba-cold-", dir=data_dir))
    try:
        environment = {**os.environ, "NUMBA_CACHE_DIR": str(cache)}
        cold = _json_lines(_run(_scanpy_command(data, work, threads), environment))[-1]
    finally:
        shutil.rmtree(cache, ignore_errors=True)
    seconds = {
        step: round(statistics.median(run["seconds"][step] for run in warm), 3)
        for step in warm[0]["seconds"]
    }
    peak_mb = dict(cold["peak_mb"])
    peak_mb["total"] = max(peak_mb.values())
    return {
        "seconds": seconds,
        "peak_mb": peak_mb,
        "cold_seconds": cold["seconds"],
        "n_cells_kept": warm[0]["n_cells_kept"],
        "n_clusters": warm[0]["n_clusters"],
    }


def disagreement(found: Mapping[str, Any]) -> str | None:
    """What two workflow outputs differ in, or ``None`` if they agree.

    Parameters
    ----------
    found : Mapping[str, Any]
        What ``compare_labels.py`` printed.

    Returns
    -------
    str or None
        A one-line problem.
    """
    cells = found["cells"]
    if not cells["scanpy"] == cells["cytoplex"] == cells["shared"]:
        return f"the tools kept other cells: {cells}"
    if not found["ari"] >= LEAST_AGREEMENT:
        return f"the Leiden clusters differ: ARI {found['ari']}"
    return None


def run_workflow(
    data: dict[str, Any],
    work: Path,
    threads: int,
    repeats: int,
    tools: Sequence[str],
    data_dir: Path,
) -> dict[str, Any]:
    """Measure the workflow at one thread count, cytoplex and scanpy in turn.

    Parameters
    ----------
    data : dict[str, Any]
        From :func:`prepare`.
    work : Path
        Folder for the outputs.
    threads : int
        Threads of the runs.
    repeats : int
        Runs per tool (median).
    tools : Sequence[str]
        Those to run; ``rapids`` is left to :func:`run_rapids`.
    data_dir : Path
        For :func:`scanpy_summary`.

    Returns
    -------
    dict[str, Any]
        Tool to its ``seconds`` and ``peak_mb``, and with both tools ``agreement`` (the ARI).
        With a ``problem`` instead of any numbers if their results differ.
    """
    once = {"cytoplex": cytoplex_once, "scanpy": scanpy_once}
    names = [name for name in once if name in tools]
    runs: dict[str, list[dict[str, Any]]] = {name: [] for name in names}
    result: dict[str, Any] = {}
    for number in range(repeats):
        for name in names if number % 2 == 0 else reversed(names):
            runs[name].append(once[name](data, work, threads))
        if number == 0 and len(names) == 2:
            script = str(WORKFLOW / "compare_labels.py")
            outputs = [str(work / "scanpy_out.h5ad"), str(work / "cytoplex_out.cpx")]
            found = _json_lines(_run([sys.executable, script, *outputs]))[-1]
            problem = disagreement(found)
            if problem is not None:
                return {"problem": problem}
            result["agreement"] = found["ari"]
    if "cytoplex" in runs:
        result["cytoplex"] = cytoplex_summary(runs["cytoplex"])
    if "scanpy" in runs:
        result["scanpy"] = scanpy_summary(runs["scanpy"], data, work, threads, data_dir)
    return result


def rapids_unavailable() -> str | None:
    """Return why rapids-singlecell cannot run here, or ``None`` if it can."""
    probe = "import rapids_singlecell, cupy; print(cupy.cuda.runtime.getDeviceCount())"
    completed = subprocess.run(
        [sys.executable, "-c", probe], check=False, capture_output=True, text=True
    )
    if completed.returncode != 0:
        last = (completed.stderr.strip().splitlines() or ["no output"])[-1]
        return f"needs rapids-singlecell with CUDA ({last})"
    if completed.stdout.strip() in ("", "0"):
        return "rapids-singlecell imports but finds no CUDA device"
    return None


def run_rapids(
    data: dict[str, Any], work: Path, threads: int, repeats: int
) -> dict[str, Any]:
    """Measure rapids-singlecell per step with ``run_rapids.py`` (median of warm runs).

    Parameters
    ----------
    data : dict[str, Any]
        From :func:`prepare`.
    work : Path
        Scratch folder for the written ``.h5ad``.
    threads : int
        Host thread cap.
    repeats : int
        Runs (median per step; peak RSS is the largest).

    Returns
    -------
    dict[str, Any]
        ``seconds``, ``peak_mb`` (host RSS) and ``peak_gpu_mb``.
    """
    command = [
        sys.executable,
        str(WORKFLOW / "run_rapids.py"),
        str(data["h5ad"]),
        str(work / "rapids_out.h5ad"),
        "--threads",
        str(threads),
        "--warmup",
        str(data["shape"]["n_cells"]),
    ]
    runs = [_json_lines(_run(command))[-1] for _ in range(repeats)]
    seconds = {
        step: round(statistics.median(run["seconds"][step] for run in runs), 3)
        for step in runs[0]["seconds"]
    }
    peak_mb = {
        step: max(run["peak_mb"][step] for run in runs) for step in runs[0]["peak_mb"]
    }
    peak_mb["total"] = max(peak_mb.values())
    return {
        "seconds": seconds,
        "peak_mb": peak_mb,
        "peak_gpu_mb": max(run["peak_gpu_mb"] for run in runs),
    }


def run_kernels() -> dict[str, float]:
    """Run the criterion kernel benches; return each bench's median, in nanoseconds.

    Returns
    -------
    dict[str, float]
        Criterion's ``full_id`` to the median time per iteration, for the benches this
        run wrote (older results under ``target/criterion`` are ignored).
    """
    started = time.time()
    _run(["cargo", "bench", "-p", "cytoplex-exec", "--bench", "kernels", "--locked"])
    metadata = _output(["cargo", "metadata", "--format-version", "1", "--no-deps"])
    target = Path(json.loads(metadata)["target_directory"])
    kernels: dict[str, float] = {}
    for description in sorted((target / "criterion").rglob("new/benchmark.json")):
        estimates = description.parent / "estimates.json"
        # Two seconds of slack for file systems with coarse modification times; the
        # bench itself runs for minutes, so no earlier run's result is that recent.
        if estimates.stat().st_mtime < started - 2:
            continue
        full_id = json.loads(description.read_text())["full_id"]
        median = json.loads(estimates.read_text())["median"]["point_estimate"]
        kernels[full_id] = round(float(median), 1)
    if not kernels:
        print("cargo bench ran, but wrote no criterion estimates", file=sys.stderr)
        raise SystemExit(3)
    return kernels


def _stay_awake() -> None:
    """Keep a Mac from sleeping for lack of input until this process ends: a run of hours
    would stop halfway, and the wall time of the call it stopped in would be wrong."""
    if sys.platform == "darwin":
        with contextlib.suppress(OSError):
            subprocess.Popen(["caffeinate", "-i", "-w", str(os.getpid())])


def _uncovered(
    baseline: Mapping[str, Any], steps: Sequence[str], shape_names: Sequence[str]
) -> list[str]:
    """The baseline's ``SHAPE/STEP`` that a run of ``steps`` on ``shape_names`` lacks."""
    return [
        f"{shape}/{step}"
        for shape, on_shape in baseline.get("steps", {}).items()
        for step in on_shape["steps"]
        if shape not in shape_names or step not in steps
    ]


def main() -> int:
    """Run the suite; write and print the table; return the exit status."""
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--sizes", default=None, help=f"the workflow's data (default {DEFAULT_SIZES})"
    )
    parser.add_argument(
        "--steps",
        default=None,
        help="comma list of steps, 'all' or 'none' (default); without --sizes, only them",
    )
    parser.add_argument(
        "--shapes", default=None, help=f"the steps' data (default {DEFAULT_SHAPES})"
    )
    parser.add_argument(
        "--all",
        action="store_true",
        help="every size, step and shape but 1M cells, on 1, 4 and all threads",
    )
    parser.add_argument(
        "--million", action="store_true", help="with --all: the 1M-cell shape too"
    )
    parser.add_argument(
        "--threads", default=None, help="comma list; 'all' is every core (default 1,4)"
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument(
        "--rounds", type=int, default=5, help="timed runs per tool of a step"
    )
    parser.add_argument(
        "--no-limits", action="store_true", help="do not look for the memory limits"
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=1800.0,
        help="seconds one run of a step may take",
    )
    parser.add_argument(
        "--keep-free-gb",
        type=float,
        default=60.0,
        help="refuse to write inputs or outputs that would leave less disk space",
    )
    parser.add_argument(
        "--keep-million", action="store_true", help="do not delete the 1M-cell inputs"
    )
    parser.add_argument(
        "--clean",
        action="store_true",
        help="delete the generated inputs of the steps and exit",
    )
    parser.add_argument("--tools", default=",".join(TOOLS))
    parser.add_argument("--no-kernels", action="store_true")
    parser.add_argument("--data-dir", type=Path, default=ROOT / ".cache" / "benchmarks")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--baseline", type=Path, default=None)
    parser.add_argument("--update-baseline", action="store_true")
    parser.add_argument(
        "--provisional",
        default=None,
        metavar="NOTE",
        help="with --update-baseline: mark the baseline provisional, saying why",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="every step on small data, the workflow on 500 cells with cytoplex only, one "
        "round, no kernels, no baseline",
    )
    arguments = parser.parse_args()
    data_dir: Path = arguments.data_dir.resolve()
    if arguments.clean:
        freed = shapes.clean(data_dir)
        print(f"Deleted {freed / 1e9:.1f} GB of generated inputs.")
        return 0
    every_shape = [name for name, shape in shapes.SHAPES.items() if not shape.opt_in]
    if arguments.million and not arguments.all:
        parser.error(
            "--million goes with --all; else name the shape: --shapes cells-1m"
        )
    if arguments.smoke:
        arguments.sizes, arguments.threads, arguments.repeats = "smoke", "2", 1
        arguments.tools, arguments.no_kernels = "cytoplex", True
        arguments.steps, arguments.shapes = "all", ",".join(every_shape)
        arguments.rounds = 1
        # Its shapes are those of the run, with fewer cells: 100k would be 10k again.
        arguments.shapes = arguments.shapes.replace("cells-100k,", "")
    elif arguments.all:
        arguments.sizes = arguments.sizes or "pbmc3k,10k,50k,100k"
        arguments.threads = arguments.threads or "1,4,all"
        arguments.steps = arguments.steps or "all"
        million = ["cells-1m"] if arguments.million else []
        arguments.shapes = arguments.shapes or ",".join([*every_shape, *million])
    if arguments.steps is None and arguments.shapes is not None:
        arguments.steps = "all"
    if arguments.steps in (None, "none"):
        steps: list[str] = []
    elif arguments.steps == "all":
        steps = list(known_steps())
    else:
        steps = arguments.steps.split(",")
    only_steps = bool(steps) and arguments.sizes is None
    if only_steps:
        arguments.no_kernels = True
    sizes = [] if only_steps else (arguments.sizes or DEFAULT_SIZES).split(",")
    shape_names = (arguments.shapes or DEFAULT_SHAPES).split(",") if steps else []
    tools = arguments.tools.split(",")
    for name, accepted in (
        (sizes, SIZES),
        (tools, TOOLS),
        (steps, known_steps()),
        (shape_names, shapes.SHAPES),
    ):
        unknown = [value for value in name if value not in accepted]
        if unknown:
            parser.error(f"unknown {unknown}; accepted: {', '.join(accepted)}")
    try:
        threads = [
            (os.cpu_count() or 1) if count == "all" else int(count)
            for count in (arguments.threads or "1,4").split(",")
        ]
    except ValueError:
        parser.error(
            f"--threads must be a comma list of integers or 'all': {arguments.threads}"
        )
    # Each once: 'all' may be a count that is named too.
    threads = list(dict.fromkeys(threads))
    if arguments.update_baseline and (
        arguments.smoke
        or "cytoplex" not in tools
        or arguments.no_kernels
        or not set(DEFAULT_SIZES.split(",")) <= set(sizes)
    ):
        parser.error(
            "--update-baseline needs a full run: cytoplex, the kernels and at least the "
            f"sizes {DEFAULT_SIZES} (a partial baseline would stop checking the rest)"
        )
    baseline_path: Path = arguments.baseline or SUITE / (
        f"baseline-{sys.platform}-{platform.machine()}.json"
    )
    baseline: dict[str, Any] | None = None
    if not arguments.smoke and not arguments.update_baseline:
        if baseline_path.exists():
            try:
                baseline = json.loads(baseline_path.read_text())
            except json.JSONDecodeError as error:
                parser.error(f"baseline {baseline_path} is not valid JSON: {error}")
        elif arguments.baseline is not None:
            parser.error(f"no baseline at {baseline_path}")
    if min(arguments.repeats, arguments.rounds, *threads) < 1:
        parser.error("--repeats, --rounds and every --threads count must be at least 1")
    if arguments.update_baseline and baseline_path.exists():
        lost = _uncovered(json.loads(baseline_path.read_text()), steps, shape_names)
        if lost:
            parser.error(
                f"--update-baseline: the baseline has steps this run does not: {lost}"
            )
    stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    output: Path = arguments.output or ROOT / "target" / "benchmarks" / (
        "smoke" if arguments.smoke else f"run-{stamp}"
    )
    output.mkdir(parents=True, exist_ok=True)

    result: dict[str, Any] = {
        "created": stamp,
        "machine": machine(),
        "settings": {
            "sizes": sizes,
            "threads": threads,
            "repeats": arguments.repeats,
            "tools": tools,
            "steps": steps,
            "shapes": shape_names,
            "rounds": arguments.rounds,
        },
        "workflow": {},
        "steps": {},
        "kernels": {},
        "notices": [],
    }
    if arguments.provisional is not None:
        result["provisional"] = arguments.provisional
    notices: list[str] = result["notices"]
    rapids_reason = rapids_unavailable() if "rapids" in tools else None
    if rapids_reason is not None:
        notices.append(f"rapids-singlecell: skipped, {rapids_reason}.")
    failures: list[str] = []
    settings = Settings(
        threads=threads,
        rounds=arguments.rounds,
        data_dir=data_dir,
        # The smoke run writes a few MB, and must pass on a small disk such as CI's.
        keep_free=0
        if arguments.smoke
        else int(arguments.keep_free_gb * shapes.GIGABYTE),
        timeout=arguments.timeout,
        limits=not arguments.no_limits,
        keep_opt_in=arguments.keep_million,
        smoke=arguments.smoke,
    )
    # The smoke run times nothing, so it need not wait for one that does.
    alone = contextlib.nullcontext() if arguments.smoke else one_at_a_time()
    _stay_awake()
    with alone:
        for size in sizes:
            data = prepare(size, data_dir, settings.keep_free)
            work = data_dir / size / "work"
            work.mkdir(exist_ok=True)
            size_result: dict[str, Any] = {
                "shape": data["shape"],
                "convert_seconds": data["convert_seconds"],
                "threads": {},
            }
            for count in threads:
                run = run_workflow(
                    data, work, count, arguments.repeats, tools, data_dir
                )
                if "problem" in run:
                    failures.append(
                        f"workflow, {size}, {count} threads: {run['problem']}"
                    )
                elif "rapids" in tools and rapids_reason is None:
                    run["rapids"] = run_rapids(data, work, count, arguments.repeats)
                size_result["threads"][str(count)] = run
            shutil.rmtree(work, ignore_errors=True)
            result["workflow"][size] = size_result
        if steps:
            result["steps"] = run_steps(steps, shape_names, settings)
            failures += problems(result["steps"])
    result["problems"] = failures
    if not arguments.no_kernels:
        result["kernels"] = run_kernels()

    changes = None
    absent: list[str] = []
    if arguments.smoke:
        notices.append("Smoke run: the harness works; no baseline comparison.")
    elif arguments.update_baseline and failures:
        notices.append("Not written as the baseline: see the problems below.")
    elif arguments.update_baseline:
        notices.append(f"Wrote this run as the baseline {baseline_path.name}.")
    elif baseline is None:
        notices.append(
            f"No baseline {baseline_path.name}: nothing compared "
            "(record one with --update-baseline)."
        )
    else:
        reason = comparable(result, baseline)
        if reason is not None:
            notices.append(f"Baseline not compared: {reason}.")
        else:
            changes = compare(result, baseline)
            absent = missing(result, baseline)
            unpaired = len(cytoplex_numbers(result)) - len(changes)
            if unpaired:
                notices.append(
                    f"{unpaired} cytoplex numbers have no baseline counterpart (a size, "
                    "thread count or bench the baseline did not run): not compared."
                )
            if baseline.get("provisional"):
                notices.append(
                    f"The baseline is provisional: {baseline['provisional']}"
                )
    # The numbers first: a table that fails must not lose hours of runs.
    (output / "results.json").write_text(json.dumps(result, indent=1) + "\n")
    table = markdown(result, changes, absent, known_steps())
    (output / "results.md").write_text(table + "\n")
    if arguments.update_baseline and not failures:
        baseline_path.write_text(json.dumps(result, indent=1) + "\n")
    print(table)
    print(f"Wrote {output / 'results.md'} and results.json.", file=sys.stderr)
    if failures:
        return 4
    regressed = changes is not None and any(change.regressed for change in changes)
    return 1 if regressed or absent else 0


if __name__ == "__main__":
    sys.exit(main())
