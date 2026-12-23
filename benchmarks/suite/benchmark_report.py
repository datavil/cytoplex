"""The benchmark suite's tables and regression check (task 10.3, issue #78).

What it does: turns a suite result (the JSON ``suite.py`` writes) into a Markdown
table, and compares cytoplex's numbers in it with a stored baseline result: a time or a
peak RSS that grew past both thresholds below is a regression.

What it does not: run anything, or judge scanpy's or rapids-singlecell's numbers (they
are the reference, not the code under test). Pure Python, no third-party imports, so
its unit tests (``tests/test_benchmark_suite.py``) run everywhere.

A result is a JSON object::

    {"machine": {"platform": ..., "cpu": ..., "cpu_count": ...},
     "workflow": {SIZE: {"threads": {"1": {"cytoplex": RUN, "scanpy": RUN | null,
                                            "rapids": RUN | null}}}},
     "steps": {SHAPE: {"what": ..., "scale": bool, "facts": {"nnz": ..., ...},
                       "steps": {STEP: {"threads": {"4": {ARM: SUMMARY}},
                                        "limits": LIMITS | null}}}},
     "problems": [...],
     "kernels": {BENCH_ID: nanoseconds},
     "notices": [...]}

where a RUN is ``{"seconds": {STEP: s}, "peak_mb": {STEP: MB}}``, and SUMMARY and LIMITS
are what ``steps.py`` returns.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

# The workflow's steps, in table order (10.8; `read` is scanpy's alone, `total` both).
STEPS = (
    "read",
    "qc_filter",
    "normalize_log1p",
    "hvg",
    "pca",
    "neighbors",
    "leiden",
    "umap",
    "write",
    "total",
)
STEP_LABELS = {
    "read": "read (scanpy)",
    "qc_filter": "QC + filters",
    "normalize_log1p": "normalize + log1p",
    "hvg": "HVG + keep HVGs",
    "pca": "PCA",
    "neighbors": "neighbours",
    "leiden": "Leiden",
    "umap": "UMAP",
    "write": "write",
    "total": "**total**",
}


@dataclass(frozen=True)
class Threshold:
    """When a cytoplex number counts as a regression: past both limits at once.

    Parameters
    ----------
    ratio : float
        New value over baseline value above which it may be a regression.
    absolute : float
        Least growth (new minus baseline, in the metric's unit) that counts, so a
        0.02 s step that doubles is noise, not a regression.
    """

    ratio: float
    absolute: float


# Stated in README.md and the plan entry; change them there too.
THRESHOLDS = {
    "seconds": Threshold(ratio=1.25, absolute=0.10),
    "peak_mb": Threshold(ratio=1.15, absolute=25.0),
    "kernel_ns": Threshold(ratio=1.25, absolute=0.0),
}


@dataclass(frozen=True)
class Change:
    """One cytoplex number next to its baseline.

    Parameters
    ----------
    key : str
        ``SIZE/THREADSt/METRIC/STEP`` for the workflow,
        ``steps/SHAPE/THREADSt/METRIC/STEP`` for a step (``STEP:ARM`` for cytoplex's
        second arm), ``kernels/BENCH_ID`` for a criterion bench.
    metric : str
        ``"seconds"``, ``"peak_mb"`` or ``"kernel_ns"``.
    baseline : float
        The baseline's value.
    value : float
        This run's value.
    """

    key: str
    metric: str
    baseline: float
    value: float

    @property
    def regressed(self) -> bool:
        """Whether the value grew past both limits of its metric's threshold."""
        threshold = THRESHOLDS[self.metric]
        growth = self.value - self.baseline
        if growth <= threshold.absolute:
            return False
        if self.baseline <= 0:
            # Not reached by cytoplex's times (cumulative, positive) or peaks; kept so a
            # zero baseline never divides.
            return True
        return self.value / self.baseline > threshold.ratio


def cytoplex_numbers(result: Mapping[str, Any]) -> dict[str, tuple[str, float]]:
    """Return cytoplex's numbers of a result, flattened.

    Parameters
    ----------
    result : Mapping[str, Any]
        A suite result.

    Returns
    -------
    dict[str, tuple[str, float]]
        Key (see :class:`Change`) to ``(metric, value)``. ``seconds`` are the time
        **through** each step (the sum of the steps up to it: the median of that plan
        prefix, as ``cytoplex_steps.py`` measured it), not the step alone: a step is a
        difference of two medians and can be noise around zero, or negative. The
        ``total`` is the same as ``write``'s, so it is left out. A new dict.
    """
    numbers: dict[str, tuple[str, float]] = {}
    for size, size_result in result.get("workflow", {}).items():
        for threads, tools in size_result["threads"].items():
            run = tools.get("cytoplex")
            if run is None:
                continue
            through = 0.0
            for step in STEPS:
                if step != "total" and step in run["seconds"]:
                    through += float(run["seconds"][step])
                    key = f"{size}/{threads}t/seconds/{step}"
                    numbers[key] = ("seconds", round(through, 3))
            for step, value in run["peak_mb"].items():
                key = f"{size}/{threads}t/peak_mb/{step}"
                numbers[key] = ("peak_mb", float(value))
    for shape, on_shape in result.get("steps", {}).items():
        for step, of_step in on_shape["steps"].items():
            for threads, arms in of_step.get("threads", {}).items():
                for arm, summary in arms.items():
                    if not arm.startswith("cytoplex") or "seconds" not in summary:
                        continue
                    name = step if arm == "cytoplex" else f"{step}:{arm}"
                    for metric in ("seconds", "peak_mb"):
                        key = f"steps/{shape}/{threads}t/{metric}/{name}"
                        numbers[key] = (metric, float(summary[metric]))
    for bench, nanoseconds in result.get("kernels", {}).items():
        numbers[f"kernels/{bench}"] = ("kernel_ns", float(nanoseconds))
    return numbers


def comparable(result: Mapping[str, Any], baseline: Mapping[str, Any]) -> str | None:
    """Return why the two results cannot be compared, or ``None`` if they can.

    Timings from another platform, CPU or core count say nothing about a regression.

    Parameters
    ----------
    result, baseline : Mapping[str, Any]
        Suite results.

    Returns
    -------
    str or None
        A one-line reason, or ``None``.
    """
    for field in ("platform", "cpu", "cpu_count"):
        mine = result["machine"].get(field)
        theirs = baseline["machine"].get(field)
        if mine != theirs:
            return f"the baseline's {field} is {theirs!r}, this machine's is {mine!r}"
    return None


def compare(result: Mapping[str, Any], baseline: Mapping[str, Any]) -> list[Change]:
    """Pair every cytoplex number of ``result`` with the baseline's, where it has one.

    Parameters
    ----------
    result, baseline : Mapping[str, Any]
        Suite results from the same machine (see :func:`comparable`).

    Returns
    -------
    list[Change]
        One per key in both, in ``result``'s order. Numbers the baseline lacks (a
        size it did not run) are left out. A new list.
    """
    old = cytoplex_numbers(baseline)
    changes: list[Change] = []
    for key, (metric, value) in cytoplex_numbers(result).items():
        if key in old:
            changes.append(Change(key, metric, old[key][1], value))
    return changes


def missing(result: Mapping[str, Any], baseline: Mapping[str, Any]) -> list[str]:
    """Return the baseline's cytoplex numbers this run should have measured but lacks.

    Only sizes and thread counts this run measured with cytoplex count (and the kernels
    when it ran them): a run of other sizes is not missing anything, but a step or
    bench that vanished from a size it ran is (a broken harness must not pass).

    Parameters
    ----------
    result, baseline : Mapping[str, Any]
        Suite results from the same machine.

    Returns
    -------
    list[str]
        Keys, in the baseline's order. A new list.
    """
    mine = cytoplex_numbers(result)
    covered = {
        key.rsplit("/", 2)[0]
        for key in mine
        if not key.startswith(("kernels/", "steps/"))
    }
    ran_kernels = bool(result.get("kernels"))
    absent: list[str] = []
    for key in cytoplex_numbers(baseline):
        if key in mine:
            continue
        if key.startswith("steps/"):
            _, shape, threads, _, name = key.split("/")
            ran = result.get("steps", {}).get(shape, {}).get("steps", {})
            of_step = ran.get(name.split(":")[0], {})
            # A step that failed has no numbers, and is a problem of its own.
            if threads.removesuffix("t") in of_step.get("threads", {}):
                absent.append(key)
            continue
        if (
            key.startswith("kernels/")
            and ran_kernels
            or key.rsplit("/", 2)[0] in covered
        ):
            absent.append(key)
    return absent


def _seconds(value: float | None) -> str:
    return "" if value is None else f"{value:.2f}"


def _megabytes(value: float | None) -> str:
    return "" if value is None else f"{value:,.0f}"


def _ratio(numerator: float | None, denominator: float | None) -> str:
    if numerator is None or denominator is None or denominator <= 0:
        return ""
    return f"{numerator / denominator:.2f}"


def _delta(change: Change | None) -> str:
    if change is None:
        return ""
    if change.baseline <= 0:
        text = f"{change.value - change.baseline:+.2f}"
    else:
        text = f"{(change.value / change.baseline - 1) * 100:+.0f}%"
    return f"**{text}**" if change.regressed else text


def _value(run: Mapping[str, Any] | None, metric: str, step: str) -> float | None:
    if run is None:
        return None
    value = run[metric].get(step)
    return None if value is None else float(value)


class Described(Protocol):
    """What the table needs of a step: ``step_tasks.Step`` is one."""

    @property
    def label(self) -> str: ...

    @property
    def note(self) -> str: ...


def _exact(value: float | None) -> str:
    """Seconds with digits enough for a call of some milliseconds."""
    if value is None:
        return ""
    return f"{value:.2f}" if value >= 1 else f"{value:.3f}"


def _step_tables(
    result: Mapping[str, Any],
    by_key: Mapping[str, Change],
    known: Mapping[str, Described],
) -> list[str]:
    """One table per shape and thread count, one row per arm."""
    lines: list[str] = []
    for shape, on_shape in result.get("steps", {}).items():
        facts = on_shape["facts"]
        full = facts["nnz"] / max(1, facts["n_cells"] * facts["n_features"])
        title = (
            f"## Steps on `{shape}`, {on_shape['what']}: {facts['n_cells']:,} cells x "
            f"{facts['n_features']:,} features, {facts['nnz']:,} entries ({full:.2%})"
        )
        lines += [title, ""]
        counts = {
            threads: None
            for of_step in on_shape["steps"].values()
            for threads in of_step.get("threads", {})
        }
        for threads in counts:
            lines += [
                f"{threads} thread(s):",
                "",
                (
                    "| Step | Tool | Result | s | cytoplex/tool | CPU s | peak MB "
                    "| added MB | s vs baseline | MB vs baseline |"
                ),
                "|---|---|---|---|---|---|---|---|---|---|",
            ]
            for step, of_step in on_shape["steps"].items():
                arms = of_step.get("threads", {}).get(threads, {})
                ours = arms.get("cytoplex", {}).get("seconds")
                for arm, summary in arms.items():
                    name = step if arm == "cytoplex" else f"{step}:{arm}"
                    key = f"steps/{shape}/{threads}t"
                    seconds = summary.get("seconds")
                    cells = [
                        known[step].label if arm == "cytoplex" else "",
                        arm,
                        summary["result"],
                        _exact(seconds),
                        "" if arm == "cytoplex" else _ratio(ours, seconds),
                        _exact(summary.get("cpu_seconds")),
                        _megabytes(summary.get("peak_mb")),
                        _megabytes(summary.get("added_mb")),
                        _delta(by_key.get(f"{key}/seconds/{name}")),
                        _delta(by_key.get(f"{key}/peak_mb/{name}")),
                    ]
                    lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
        lines += [
            f"{known[step].label}: skipped, {of_step['skipped']}."
            for step, of_step in on_shape["steps"].items()
            if "skipped" in of_step
        ]
        lines += _limit_table(on_shape, known)
    lines += _growth_table(result, known)
    return lines


def _limit_table(
    on_shape: Mapping[str, Any], known: Mapping[str, Described]
) -> list[str]:
    """The least memory limit of each step, beside what the runs really added."""
    rows: list[str] = []
    for step, of_step in on_shape["steps"].items():
        limits = of_step.get("limits")
        if not limits:
            continue
        least, unlimited = limits.get("least_mb"), limits.get("unlimited_mb")
        cells = [
            known[step].label,
            _megabytes(least),
            _megabytes(limits.get("added_mb")),
            _ratio(least, limits.get("added_mb")),
            _megabytes(unlimited),
            _ratio(least, unlimited),
        ]
        rows.append("| " + " | ".join(cells) + " |")
    if not rows:
        return []
    return [
        "The least `memory_limit` cytoplex accepts, against what the run adds to the process:",
        "",
        (
            "| Step | least limit MB | added under it MB | limit/added "
            "| added without a limit MB | limit/added |"
        ),
        "|---|---|---|---|---|---|",
        *rows,
        "",
    ]


def _growth_table(
    result: Mapping[str, Any], known: Mapping[str, Described]
) -> list[str]:
    """Time and memory per million entries over the shapes that are sizes: a step whose
    numbers rise from one size to the next stops growing in line with the data."""
    sizes = {
        shape: on_shape
        for shape, on_shape in result.get("steps", {}).items()
        if on_shape["scale"]
    }
    if len(sizes) < 2:
        return []
    most = max(
        (
            int(threads)
            for on_shape in sizes.values()
            for of_step in on_shape["steps"].values()
            for threads in of_step.get("threads", {})
        ),
        default=0,
    )
    lines = [
        f"## Growth with the data, {most} thread(s)",
        "",
        "Seconds and MB added, each per million entries of the matrix: "
        + ", ".join(f"`{shape}`" for shape in sizes)
        + ".",
        "",
        "| Step | Tool | "
        + " | ".join(f"{shape} s | {shape} MB" for shape in sizes)
        + " |",
        "|---|---|" + "---|---|" * len(sizes),
    ]
    first = next(iter(sizes.values()))
    for step, of_step in first["steps"].items():
        for arm in of_step.get("threads", {}).get(str(most), {}):
            cells = [known[step].label if arm == "cytoplex" else "", arm]
            for on_shape in sizes.values():
                threads = on_shape["steps"].get(step, {}).get("threads", {})
                summary = threads.get(str(most), {}).get(arm, {})
                millions = on_shape["facts"]["nnz"] / 1e6
                for metric in ("seconds", "added_mb"):
                    value = summary.get(metric)
                    cells.append("" if value is None else f"{value / millions:.3g}")
            lines.append("| " + " | ".join(cells) + " |")
    return [*lines, ""]


def markdown(
    result: Mapping[str, Any],
    changes: list[Change] | None,
    absent: list[str] | None = None,
    known: Mapping[str, Described] | None = None,
) -> str:
    """Render a result (and its changes against the baseline) as Markdown.

    Parameters
    ----------
    result : Mapping[str, Any]
        A suite result.
    changes : list[Change] or None
        From :func:`compare`, or ``None`` when no baseline was compared.
    absent : list[str] or None, default=None
        From :func:`missing`.
    known : Mapping[str, Described] or None, default=None
        The steps by name (``step_tasks.steps()``); needed for a result that has any.

    Returns
    -------
    str
        The tables, notices first, regressions last. A new string.
    """
    by_key = {change.key: change for change in changes or []}
    machine = result["machine"]
    lines = [
        "# cytoplex benchmark suite",
        "",
        (
            f"Machine: {machine.get('cpu')}, {machine.get('cpu_count')} cores, "
            f"{machine.get('platform')}; cytoplex `{machine.get('commit')}`; "
            f"load average at start {machine.get('load_average')}. "
            f"Repeats: {result.get('settings', {}).get('repeats')} (median), of a step "
            f"{result.get('settings', {}).get('rounds')}."
        ),
        "",
    ]
    lines += [f"> {notice}" for notice in result.get("notices", [])]
    if result.get("notices"):
        lines.append("")
    if result.get("problems"):
        lines += ["**Problems** (nothing is timed that computed something else):", ""]
        lines += ["- " + " ".join(problem.split()) for problem in result["problems"]]
        lines.append("")
    for size, size_result in result.get("workflow", {}).items():
        shape = size_result.get("shape", {})
        for threads, tools in size_result["threads"].items():
            cytoplex = tools.get("cytoplex")
            scanpy = tools.get("scanpy")
            rapids = tools.get("rapids")
            lines += [
                (
                    f"## {size}: {shape.get('n_cells', '?'):,} cells x "
                    f"{shape.get('n_features', '?'):,} features, {threads} thread(s)"
                ),
                "",
            ]
            if "agreement" in tools:
                lines += [
                    (
                        "Same cells kept; adjusted Rand index of the Leiden clusters "
                        f"{tools['agreement']}."
                    ),
                    "",
                ]
            if "problem" in tools:
                lines += [f"No times: {tools['problem']}.", ""]
                continue
            header = (
                "| Step | scanpy s | cytoplex s | cytoplex/scanpy | cytoplex through step vs baseline "
                "| scanpy MB | cytoplex MB | cytoplex MB vs baseline |"
            )
            rule = "|---|---|---|---|---|---|---|---|"
            if rapids is not None:
                header += " rapids s | rapids MB |"
                rule += "---|---|"
            lines += [header, rule]
            for step in STEPS:
                values = {
                    (tool, metric): _value(run, metric, step)
                    for tool, run in (
                        ("cytoplex", cytoplex),
                        ("scanpy", scanpy),
                        ("rapids", rapids),
                    )
                    for metric in ("seconds", "peak_mb")
                }
                if all(value is None for value in values.values()):
                    continue
                cytoplex_seconds = values["cytoplex", "seconds"]
                scanpy_seconds = values["scanpy", "seconds"]
                cells = [
                    STEP_LABELS[step],
                    _seconds(scanpy_seconds),
                    _seconds(cytoplex_seconds),
                    _ratio(cytoplex_seconds, scanpy_seconds),
                    _delta(by_key.get(f"{size}/{threads}t/seconds/{step}")),
                    _megabytes(values["scanpy", "peak_mb"]),
                    _megabytes(values["cytoplex", "peak_mb"]),
                    _delta(by_key.get(f"{size}/{threads}t/peak_mb/{step}")),
                ]
                if rapids is not None:
                    cells += [
                        _seconds(values["rapids", "seconds"]),
                        _megabytes(values["rapids", "peak_mb"]),
                    ]
                lines.append("| " + " | ".join(cells) + " |")
            lines.append("")
    if result.get("steps"):
        lines += _step_tables(result, by_key, known or {})
        notes = {
            known[step].label: known[step].note
            for on_shape in result["steps"].values()
            for step in on_shape["steps"]
            if known is not None and known[step].note
        }
        lines += [f"- {label}: {note}." for label, note in notes.items()]
        lines.append("")
    kernels: Mapping[str, float] = result.get("kernels", {})
    if kernels:
        lines += [
            "## Rust kernels (criterion, median per call)",
            "",
            "| Bench | µs | vs baseline |",
            "|---|---|---|",
        ]
        for bench, nanoseconds in kernels.items():
            change = by_key.get(f"kernels/{bench}")
            lines.append(f"| {bench} | {nanoseconds / 1e3:,.1f} | {_delta(change)} |")
        lines.append("")
    if changes is not None:
        regressions = [change for change in changes if change.regressed]
        lines.append(
            f"Compared {len(changes)} cytoplex numbers with the baseline; "
            f"{len(regressions)} regressed (time through a step: > "
            f"{THRESHOLDS['seconds'].ratio:.2f}x and > "
            f"{THRESHOLDS['seconds'].absolute} s; peak RSS: > "
            f"{THRESHOLDS['peak_mb'].ratio:.2f}x and > "
            f"{THRESHOLDS['peak_mb'].absolute:.0f} MB; kernels: > "
            f"{THRESHOLDS['kernel_ns'].ratio:.2f}x)."
        )
        lines += [
            f"- REGRESSION {change.key}: {change.baseline:.3f} -> {change.value:.3f}"
            for change in regressions
        ]
        lines += [
            f"- MISSING {key}: in the baseline, not in this run" for key in absent or []
        ]
        lines.append("")
    return "\n".join(lines)
