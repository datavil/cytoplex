"""Provenance (task 8.5): every store a cytoplex sink writes holds the plan, versions,
seeds, device and timings that made it, and ``Atlas.provenance()`` rebuilds a plan
that writes the same store again (format.md sections 9 and 10.3, R11).

The Done-when: on the synthetic fixture, a seeded analysis (``normalize_total ->
log1p -> pca -> neighbors -> umap -> leiden``, behind a cell filter) is sunk; the plan
``provenance()`` rebuilds from that store is sunk again, on another thread count, and
every file of the two stores has the same bytes, ``provenance.json`` too once its
``run`` object (timestamps and timings) is left out.
"""

import json
from pathlib import Path
from typing import Any

import cytoplex
import pytest
from cytoplex import _cytoplex, cell_column, feature_column
from fixtures.registry import load_fixture

pytest.importorskip("anndata")

from fixtures.interop import to_anndata


def _store(tmp_path: Path) -> Path:
    source = tmp_path / "source.h5ad"
    to_anndata(load_fixture("synthetic")).write_h5ad(source)
    store = tmp_path / "store.cpx"
    cytoplex.convert(source, store, layout="folder")
    return store


def _analysis(store: Path) -> _cytoplex.Atlas:
    return (
        _cytoplex.scan(store)
        .with_default_layer("counts")
        .with_cells(total=cytoplex.qc.total_counts())
        .filter(cell_column("total") > 0)
        .normalize_total(1e4, into="norm")
        .log1p(layer="norm", into="log1p")
        .pca(layer="log1p", into="X_pca", n_components=10, seed=3)
        .neighbors("X_pca", n_neighbors=8, seed=5)
        .umap(into="X_umap", n_epochs=30, seed=7)
        .leiden(seed=11, into="leiden")
    )


def _files(root: Path) -> dict[str, bytes]:
    """Every file below ``root`` by relative path; ``provenance.json`` without ``run``."""
    found: dict[str, bytes] = {}
    for path in sorted(root.rglob("*")):
        if path.is_file():
            data = path.read_bytes()
            if path.name == "provenance.json":
                provenance = json.loads(data)
                del provenance["run"]
                data = json.dumps(provenance).encode()
            found[path.relative_to(root).as_posix()] = data
    return found


def _provenance(store: Path) -> dict[str, Any]:
    return json.loads((store / "provenance.json").read_text())


def test_provenance_rebuilds_a_plan_that_reproduces_the_store(tmp_path: Path) -> None:
    store = _store(tmp_path)
    analysis = _analysis(store)
    first = tmp_path / "first.cpx"
    analysis.sink_zarr(first, threads=2, layout="folder")

    rebuilt = _cytoplex.scan(first).provenance()
    # The same plan: every step, name and seed as built (R6, R7).
    assert rebuilt.to_json() == analysis.to_json()
    second = tmp_path / "second.cpx"
    rebuilt.sink_zarr(second, threads=1, layout="folder")

    files = _files(first)
    assert files.keys() == _files(second).keys()
    differing = [name for name, data in _files(second).items() if files[name] != data]
    assert differing == []
    # Only `run` differs; the target path is not recorded.
    written = (first / "provenance.json").read_text()
    assert json.dumps(str(first))[1:-1] not in written


def test_provenance_records_seeds_device_and_timings(tmp_path: Path) -> None:
    store = _store(tmp_path)
    target = tmp_path / "out.cpx"
    _analysis(store).sink_zarr(target, layout="folder")
    provenance = _provenance(target)
    assert list(provenance) == [
        "cytoplex_version",
        "dependencies",
        "plan",
        "source",
        "seeds",
        "device",
        "devices",
        "run",
    ]
    # Node IDs from the scan (0): pca 6, neighbors 7, umap 8, leiden 9; the sink is 10.
    assert provenance["seeds"] == {"n6": 3, "n7": 5, "n8": 7, "n9": 11}
    assert provenance["device"] == "cpu"
    # No `on` step: asked for the CPU, and every plan node ran there (task 9.9).
    devices = provenance["devices"]
    assert devices["requested"] == "cpu"
    assert devices["found"].split(", ")[0] == "cpu"
    assert set(devices["nodes"]) == {f"n{node}" for node in range(11)}
    assert all(
        placement == {"device": "cpu", "device_note": None}
        for placement in devices["nodes"].values()
    )
    assert provenance["source"] is None
    assert [node["step"]["method"] for node in provenance["plan"]["nodes"]][
        -1
    ] == "leiden"
    run = provenance["run"]
    assert run["started_at"] <= run["finished_at"]
    # Each node with its own passes or in-memory step, and the sink's stream and writes
    # (normalize_total to a fixed target is a per-cell map in the sink's stream).
    assert set(run["timings"]) == {"n6", "n7", "n8", "n9", "n10"}
    assert all(seconds >= 0 for seconds in run["timings"].values())
    assert _cytoplex.scan(target).metadata() == provenance


def test_provenance_of_a_plan_without_seeds(tmp_path: Path) -> None:
    store = _store(tmp_path)
    target = tmp_path / "logged.cpx"
    _cytoplex.scan(store).log1p(layer="counts", into="log1p").sink_zarr(
        target, layout="folder"
    )
    provenance = _provenance(target)
    assert provenance["seeds"] == {}
    assert provenance["run"]["timings"].keys() == {"n2"}
    assert _cytoplex.scan(target).provenance().to_json() == (
        _cytoplex.scan(store).log1p(layer="counts", into="log1p").to_json()
    )


def _methods(provenance: dict[str, Any]) -> list[str]:
    return [node["step"]["method"] for node in provenance["plan"]["nodes"]]


def _assert_records(plan: _cytoplex.Atlas, folder: Path) -> Path:
    """Sink ``plan`` twice: both stores record it whole, with the same bytes, and the
    plan ``provenance()`` rebuilds writes the same store again. Returns the first."""
    first, second, third = (folder / f"{name}.cpx" for name in ("one", "two", "three"))
    plan.sink_zarr(first, threads=2, layout="folder")
    plan.sink_zarr(second, threads=1, layout="folder")
    assert _provenance(first)["plan"] == json.loads(plan.to_json())
    assert _files(first) == _files(second)

    rebuilt = _cytoplex.scan(first).provenance()
    assert rebuilt.to_json() == plan.to_json()
    rebuilt.sink_zarr(third, layout="folder")
    assert _files(first) == _files(third)
    return first


@pytest.mark.parametrize("source", ["store.cpx", "source.h5ad"])
def test_a_plan_with_an_aggregate_is_recorded_whole(
    tmp_path: Path, source: str
) -> None:
    # Issue 3: the record scanned the aggregate's deleted temporary store.
    _store(tmp_path)
    plan = (
        _cytoplex.scan(tmp_path / source)
        .filter(cytoplex.qc.total_counts(layer="counts") > 5)
        .aggregate("batch", layer="counts")
        .normalize_total(layer="counts", into="norm")
    )
    provenance = _provenance(_assert_records(plan, tmp_path))
    assert _methods(provenance) == [
        "scan",
        "filter_cells",
        "aggregate",
        "normalize_total",
    ]
    # The run's own record starts at the aggregate, whose store the run reads.
    assert list(provenance["devices"]["nodes"]) == ["n2", "n3", "n4"]
    assert set(provenance["run"]["timings"]) <= {"n3", "n4"}


def test_aggregates_of_aggregates_are_recorded_whole(tmp_path: Path) -> None:
    plan = (
        _analysis(_store(tmp_path))
        .aggregate("leiden", layer="counts")
        .with_cells(group=cell_column("leiden"))
        .aggregate("group", how="mean")
        .log1p(layer="counts", into="log1p")
    )
    provenance = _provenance(_assert_records(plan, tmp_path))
    assert provenance["seeds"] == {"n6": 3, "n7": 5, "n8": 7, "n9": 11}


def test_a_column_computed_after_an_aggregate_is_recomputed(tmp_path: Path) -> None:
    # Its lineage names a node of the recorded plan, in that plan's numbering.
    plan = (
        _cytoplex.scan(_store(tmp_path))
        .filter(cytoplex.qc.total_counts(layer="counts") > 5)
        .aggregate("batch", layer="counts")
        .with_cells(depth=cytoplex.qc.total_counts(layer="counts"))
        .with_features(seen=cytoplex.qc.cells_detected(layer="counts"))
    )
    target = _assert_records(plan, tmp_path)
    schema = json.loads((target / "schema.json").read_text())
    lineage = {
        column["name"]: column["lineage"]
        for axis in ("cells", "features")
        for column in schema[axis]["columns"]
        if "lineage" in column
    }
    assert lineage == {
        "depth": {"layer": "counts", "node": "3"},
        "seen": {"layer": "counts", "node": "4"},
    }
    written = _cytoplex.scan(target)
    cells = written.with_cells(again=cell_column("depth").recompute()).cells.to_polars()
    assert cells["again"].to_list() == cells["depth"].to_list()
    features = written.with_features(
        again=feature_column("seen").recompute()
    ).features.to_polars()
    assert features["again"].to_list() == features["seen"].to_list()


def test_a_recorded_sink_step_is_dropped(tmp_path: Path) -> None:
    # Stores written before task 8.5 recorded the plan with its sink step.
    store = _store(tmp_path)
    target = tmp_path / "logged.cpx"
    plan = _cytoplex.scan(store).log1p(layer="counts", into="log1p")
    plan.sink_zarr(target, layout="folder")
    provenance = _provenance(target)
    provenance["plan"]["nodes"].append(
        {"id": 2, "input": 1, "step": {"method": "sink_zarr", "path": "old.cpx"}}
    )
    (target / "provenance.json").write_text(json.dumps(provenance))
    assert _cytoplex.scan(target).provenance().to_json() == plan.to_json()


def test_an_import_has_no_plan(tmp_path: Path) -> None:
    store = _store(tmp_path)
    with pytest.raises(cytoplex.LineageError) as raised:
        _cytoplex.scan(store).provenance()
    assert raised.value.code == "CP-E304"
    assert "records no plan" in str(raised.value)
    assert str(store) in str(raised.value)


def test_an_unreadable_provenance_is_coded(tmp_path: Path) -> None:
    store = _store(tmp_path)
    (store / "provenance.json").write_text("{not json")
    with pytest.raises(cytoplex.LineageError, match="CP-E304.*is not JSON"):
        _cytoplex.scan(store).provenance()


@pytest.mark.parametrize(
    "text",
    ['{"format', "", "{not json", "[" * 200_000],
    ids=["truncated", "empty", "garbage", "too deep"],
)
def test_metadata_of_an_unreadable_provenance_is_coded(
    tmp_path: Path, text: str
) -> None:
    # Issue #9: it raised json.JSONDecodeError.
    store = _store(tmp_path)
    (store / "provenance.json").write_text(text)
    with pytest.raises(cytoplex.LineageError, match=r"CP-E304.*is not JSON") as raised:
        _cytoplex.scan(store).metadata()
    assert raised.value.code == "CP-E304"
    assert str(store / "provenance.json") in str(raised.value)
