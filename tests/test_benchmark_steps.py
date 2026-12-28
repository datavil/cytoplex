"""The step benchmarks (issue #78, benchmarks/suite): their data, their checks, their tables.

Nothing is timed here. The tests pin that the generated data is reproducible, bounded and
removed, that a wrong result is found and gets no time, and what the tables and the
baseline check say of a step. ``benchmarks/suite/suite.py --smoke`` runs every step.
"""

# anndata and SciPy ship without complete type information; strict pyright cannot see their
# types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import copy
import dataclasses
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import shapes
from benchmark_report import compare, cytoplex_numbers, markdown, missing
from shapes import SHAPES, ShapeData, smoke_shape
from step_tasks import Output, Step, differences, matrix_digest, steps
from steps import SMOKE_FIRST, SMOKE_STEPS, problems

sparse = pytest.importorskip("scipy.sparse")

SMALL = dataclasses.replace(SHAPES["sorted"], n_cells=300, n_features=80, draws=40)


def test_no_input_is_larger_than_a_few_gigabytes() -> None:
    for name, shape in SHAPES.items():
        assert shape.h5ad_bytes <= shapes.MAX_INPUT_BYTES, name
    # Only the one that takes gigabytes has to be asked for.
    assert [name for name, shape in SHAPES.items() if shape.opt_in] == ["cells-1m"]


def test_the_smoke_run_covers_every_step_and_shape() -> None:
    others = {name for name, shape in SHAPES.items() if not shape.scale}
    assert set(SMOKE_STEPS) == others
    assert set(SMOKE_STEPS.values()) <= set(steps())
    assert SMOKE_FIRST in SHAPES
    for step in steps().values():
        # cytoplex, then the reference its result is compared with.
        assert list(step.arms)[:2] == ["cytoplex", "scanpy"]


@pytest.mark.skipif(sys.platform == "win32", reason="the suite does not run on Windows")
def test_a_step_is_not_given_the_peak_of_the_process_that_started_it() -> None:
    """On Linux ``ru_maxrss`` starts at the parent's peak: steps that added 20 MB were
    reported with 450, and the smoke run failed."""
    step_tasks = Path(shapes.__file__).with_name("step_tasks.py")
    child = (
        f"import sys; sys.path.insert(0, {str(step_tasks.parent)!r}); "
        "import step_tasks; print(step_tasks.peak_bytes())"
    )
    parent = (
        "import subprocess, sys; held = bytearray(b'1') * 1_000_000_000; "
        "subprocess.run([sys.executable, '-c', sys.argv[1]], check=True)"
    )
    shown = subprocess.run(
        [sys.executable, "-c", parent, child],
        capture_output=True,
        text=True,
        check=True,
    )
    assert 1_000_000 < int(shown.stdout) < 700_000_000


def test_the_shapes_are_what_they_are_called() -> None:
    def matrix(name: str) -> Any:
        return sparse.vstack(list(shapes.blocks(smoke_shape(SHAPES[name]))), "csr")

    def full(name: str) -> float:
        counts = matrix(name)
        return counts.nnz / (counts.shape[0] * counts.shape[1])

    def share_of_top_tenth(name: str, axis: int) -> float:
        totals = np.sort(np.asarray(matrix(name).sum(axis=axis)).ravel())[::-1]
        return float(totals[: len(totals) // 10].sum() / totals.sum())

    assert full("sparse") < 0.02
    assert full("dense") > 0.8
    for axis in (0, 1):
        even, skewed = (
            share_of_top_tenth(name, axis) for name in ("cells-10k", "skewed")
        )
        assert skewed > 1.5 * even


def test_sorted_and_shuffled_hold_the_same_cells() -> None:
    shuffled = dataclasses.replace(SMALL, order="shuffled")
    ours, theirs = (
        sparse.vstack(list(shapes.blocks(shape)), "csr").toarray()
        for shape in (SMALL, shuffled)
    )
    assert not np.array_equal(ours, theirs)
    np.testing.assert_array_equal(np.unique(ours, axis=0), np.unique(theirs, axis=0))


def test_data_is_reproducible_cached_and_removed(tmp_path: Path) -> None:
    anndata = pytest.importorskip("anndata")
    facts: list[dict[str, Any]] = []
    for folder in (tmp_path / "one", tmp_path / "other"):
        data = ShapeData("small", SMALL, folder, 0)
        facts.append(data.facts)
        adata = anndata.read_h5ad(data.path("h5ad"))
        assert adata.shape == (300, 80)
        assert adata.obs["cluster"].is_monotonic_increasing
        assert adata.X.nnz == facts[-1]["nnz"]
    assert facts[0] == facts[1]
    data = ShapeData("small", SMALL, tmp_path / "one", 0)
    written = data.h5ad.stat().st_mtime_ns
    halves = [
        anndata.read_h5ad(data.path(half)) for half in ("first_half", "second_half")
    ]
    joined = sparse.vstack([half.X for half in halves], "csr")
    whole = anndata.read_h5ad(data.h5ad)
    assert matrix_digest(joined) == matrix_digest(whole.X)
    assert data.h5ad.stat().st_mtime_ns == written
    # Another definition is other data, not the cached file.
    other = ShapeData("small", dataclasses.replace(SMALL, seed=1), tmp_path / "one", 0)
    assert other.facts["sha256"] != facts[0]["sha256"]
    other.remove()
    assert not other.folder.exists() and data.folder.exists()
    assert shapes.clean(tmp_path / "one") > 0
    assert not (tmp_path / "one" / "shapes").exists()


def test_nothing_is_written_to_a_disk_without_room(tmp_path: Path) -> None:
    data = ShapeData("small", SMALL, tmp_path, 10**18)
    with pytest.raises(SystemExit, match="not enough disk space"):
        _ = data.h5ad
    assert not list(tmp_path.rglob("*.h5ad"))


def _step(kind: str, limit: float) -> Step:
    return Step("a step", (), {}, {"values": (kind, limit)})


def _output(*values: float, matrix: str = "same") -> Output:
    return Output({"matrix": matrix}, {"values": np.array(values, dtype=np.float64)})


@pytest.mark.parametrize(
    ("kind", "limit", "ours", "agree"),
    [
        ("relative", 1e-3, (100.05, 0.0), True),
        ("relative", 1e-3, (100.2, 0.0), False),
        ("relative", 1e-3, (100.0, 1e-9), False),  # nothing is relative to zero
        ("statistic", 1e-3, (100.05, 5e-4), True),
        ("statistic", 1e-3, (100.0, 2e-3), False),
        ("absolute", 1e-3, (100.0005, 0.0), True),
        ("absolute", 1e-3, (100.05, 0.0), False),
        ("absolute", 1e-3, (np.nan, 0.0), False),
        ("absolute", 1e-3, (np.inf, 0.0), False),
    ],
)
def test_values_are_compared_within_the_tolerance(
    kind: str, limit: float, ours: tuple[float, ...], agree: bool
) -> None:
    found = differences(_step(kind, limit), _output(*ours), _output(100.0, 0.0))
    assert (not found) is agree, found


def test_equal_nans_and_infinities_agree() -> None:
    values = _output(np.nan, np.inf, -np.inf, 1.0)
    assert differences(_step("relative", 0.0), values, values) == []


def test_a_better_metacell_result_is_no_difference() -> None:
    step = _step("not_above", 0.02)
    assert differences(step, _output(0.5), _output(1.0)) == []
    assert differences(step, _output(1.03), _output(1.0)) != []


def test_an_angle_ignores_signs_and_order() -> None:
    points = np.random.default_rng(0).normal(size=(50, 3))
    step = _step("angle", 1e-6)
    turned = Output({}, {"values": -points[:, ::-1]})
    assert differences(step, turned, Output({}, {"values": points})) == []
    points = points.copy()
    points[:, 0] = np.arange(50) % 7
    assert differences(step, turned, Output({}, {"values": points})) != []


def test_what_is_missing_or_unequal_is_a_difference() -> None:
    step = _step("absolute", 0.0)
    assert differences(step, _output(1.0, matrix="other"), _output(1.0))
    assert differences(step, _output(1.0, 2.0), _output(1.0))
    assert differences(step, Output({"matrix": "same"}), _output(1.0))
    assert differences(Step("empty", (), {}), Output(), Output())


def test_a_matrix_is_the_same_however_it_is_stored() -> None:
    dense = np.array([[0, 2, 0], [1, 0, 3]], dtype=np.float32)
    digest = matrix_digest(dense)
    assert matrix_digest(sparse.csc_matrix(dense)) == digest
    backwards = sparse.csr_matrix(
        (np.array([2, 0, 3, 1], np.float64), np.array([1, 0, 2, 0]), [0, 2, 4]), (2, 3)
    )
    assert matrix_digest(backwards) == digest
    assert backwards.nnz == 4, "the matrix given is left as it is"
    assert matrix_digest(dense[:, ::-1]) != digest
    assert matrix_digest(dense[:, :2]) != digest


def _summary(seconds: float, added: float) -> dict[str, Any]:
    return {
        "result": "equal",
        "seconds": seconds,
        "cpu_seconds": seconds,
        "peak_mb": added + 100,
        "added_mb": added,
    }


def _shape(nnz: int, seconds: float) -> dict[str, Any]:
    arms = {
        "cytoplex": _summary(seconds, 50.0),
        "scanpy": _summary(2 * seconds, 200.0),
        "cytoplex_store": _summary(seconds, 40.0),
    }
    limits = {"least_mb": 120.0, "added_mb": 40.0, "unlimited_mb": 50.0}
    return {
        "what": "cells",
        "scale": True,
        "facts": {"n_cells": 1000, "n_features": 100, "nnz": nnz},
        "steps": {"scan_h5ad": {"threads": {"4": arms}, "limits": limits}},
    }


def _result() -> dict[str, Any]:
    return {
        "machine": {"platform": "darwin-arm64", "cpu": "Apple M4", "cpu_count": 10},
        "steps": {"small": _shape(10**6, 1.0), "large": _shape(10**7, 20.0)},
    }


def test_the_tables_show_every_tool_the_limits_and_the_growth() -> None:
    table = markdown(_result(), None, None, steps())
    assert "| | scanpy | equal | 2.00 | 0.50 |".replace("| |", "|  |") in table
    assert "1,000,000 entries" in table
    assert "| 120 | 40 | 3.00 | 50 | 2.40 |" in table
    # Seconds per million entries: twice as many on the larger data.
    assert "| cytoplex | 1 | 50 | 2 | 5 |" in table


def test_an_arm_with_another_result_has_no_numbers() -> None:
    result = _result()
    arms = result["steps"]["small"]["steps"]["scan_h5ad"]["threads"]["4"]
    arms["cytoplex"] = {"result": "different", "problem": "matrix: not equal"}
    result["problems"] = problems(result["steps"])
    assert len(result["problems"]) == 1
    table = markdown(result, None, None, steps())
    assert "matrix: not equal" in table
    assert "| cytoplex | different |  |  |" in table
    assert "steps/small/4t/seconds/scan_h5ad" not in cytoplex_numbers(result)


def test_steps_are_compared_with_the_baseline() -> None:
    baseline = _result()
    numbers = cytoplex_numbers(baseline)
    assert numbers["steps/small/4t/seconds/scan_h5ad"] == ("seconds", 1.0)
    assert numbers["steps/small/4t/peak_mb/scan_h5ad:cytoplex_store"][1] == 140.0
    assert not any("scanpy" in key for key in numbers)
    slower = copy.deepcopy(baseline)
    arms = slower["steps"]["small"]["steps"]["scan_h5ad"]["threads"]["4"]
    arms["cytoplex"]["seconds"] = 1.5
    regressed = [change.key for change in compare(slower, baseline) if change.regressed]
    assert regressed == ["steps/small/4t/seconds/scan_h5ad"]
    # An arm that vanished is missing; a shape or step that did not run is not.
    del arms["cytoplex_store"]
    assert missing(slower, baseline) == [
        "steps/small/4t/seconds/scan_h5ad:cytoplex_store",
        "steps/small/4t/peak_mb/scan_h5ad:cytoplex_store",
    ]
    del slower["steps"]["small"]["steps"]["scan_h5ad"], slower["steps"]["large"]
    assert missing(slower, baseline) == []


def test_two_workflows_must_agree() -> None:
    from suite import disagreement

    cells = {"scanpy": 10, "cytoplex": 10, "shared": 10}
    assert disagreement({"cells": cells, "ari": 0.98}) is None
    assert disagreement({"cells": cells, "ari": 0.5}) is not None
    assert disagreement({"cells": cells, "ari": float("nan")}) is not None
    assert disagreement({"cells": {**cells, "shared": 9}, "ari": 1.0}) is not None
