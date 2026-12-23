"""A store written after ``collect()`` records every step that made it (issue #26).

``collect()`` starts a new plan on a temporary store. The plan a sink records after it has
the steps before it, a ``collect`` step and the steps after it, so ``provenance()`` rebuilds
a plan that writes the same store again once the temporary one is gone, byte for byte apart
from ``run`` (format.md sections 9 and 10.3). The ``collect`` step stays in the plan because
it changes numbers: ``pca`` adds cells up per cell block of the store it reads.
"""

import gc
import json
import os
import signal
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cytoplex
import polars as pl
import pytest
from cytoplex import Atlas, cell_column, feature_column, from_json, qc, scan
from fixtures.registry import load_fixture

pytest.importorskip("anndata")

from fixtures.interop import to_anndata


@pytest.fixture
def temporary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The folder temporary stores go to in this test, empty at the start."""
    folder = tmp_path / "temporary"
    folder.mkdir()
    # Windows reads TMP, then TEMP; the other platforms TMPDIR.
    for variable in ("TMPDIR", "TMP", "TEMP"):
        monkeypatch.setenv(variable, str(folder))
    return folder


@pytest.fixture
def store(tmp_path: Path) -> Path:
    """The synthetic fixture as a store with small blocks, so a filter moves cells
    between blocks; ``source.h5ad`` beside it holds the same data."""
    source = tmp_path / "source.h5ad"
    to_anndata(load_fixture("synthetic")).write_h5ad(source)
    target = tmp_path / "store.cpx"
    cytoplex.convert(source, target, layout="folder")
    return target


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


def _methods(store: Path) -> list[str]:
    return [node["step"]["method"] for node in _provenance(store)["plan"]["nodes"]]


def _assert_replays(build: Callable[[], Atlas], folder: Path, temporary: Path) -> Path:
    """Sink the plan ``build`` gives, let its temporary stores go, and write the same store
    again from its record alone. Returns the first store."""
    first, second = folder / "first.cpx", folder / "second.cpx"
    atlas = build()
    atlas.sink_zarr(first, threads=2, layout="folder")
    del atlas
    gc.collect()
    assert list(temporary.iterdir()) == []

    written = (first / "provenance.json").read_text()
    assert json.dumps(str(temporary))[1:-1] not in written
    rebuilt = scan(first).provenance()
    assert json.loads(rebuilt.to_json()) == _provenance(first)["plan"]
    assert from_json(rebuilt.to_json()).to_json() == rebuilt.to_json()
    rebuilt.sink_zarr(second, threads=1, layout="folder")
    assert _files(first) == _files(second)
    assert _provenance(first)["run"]["timings"].keys() == (
        _provenance(second)["run"]["timings"].keys()
    )
    assert list(temporary.iterdir()) == []
    return first


@pytest.mark.parametrize("source", ["store.cpx", "source.h5ad"])
def test_steps_on_both_sides_of_a_collect_are_recorded(
    store: Path, tmp_path: Path, temporary: Path, source: str
) -> None:
    def analysis() -> Atlas:
        return (
            scan(store.parent / source)
            .with_default_layer("counts")
            .filter(qc.total_counts() > 20)
            .collect()
            .normalize_total(1e4, into="norm")
            .log1p(layer="norm", into="log1p")
            .pca(layer="log1p", into="X_pca", n_components=10, seed=3)
            .neighbors("X_pca", n_neighbors=8, seed=5)
            .leiden(seed=11, into="leiden")
        )

    first = _assert_replays(analysis, tmp_path, temporary)
    before = ["scan", "with_default_layer", "filter_cells"]
    after = ["normalize_total", "log1p", "pca", "neighbors", "leiden"]
    assert _methods(first) == [*before, "collect", "with_default_layer", *after]
    provenance = _provenance(first)
    # Everything keyed by node ID counts from the first scan.
    assert provenance["seeds"] == {"n7": 3, "n8": 5, "n9": 11}
    assert list(provenance["devices"]["nodes"]) == [f"n{node}" for node in range(3, 11)]
    assert set(provenance["run"]["timings"]) == {"n7", "n8", "n9", "n10"}


def test_the_collect_step_keeps_the_numbers_of_the_run(
    store: Path, tmp_path: Path, temporary: Path
) -> None:
    # 5,000 cells are two cell blocks; the filter leaves them one after collect().
    matrix = scan(store).to_anndata()
    import anndata
    import numpy as np

    copies = anndata.concat(  # pyright: ignore[reportUnknownMemberType]
        [matrix] * (5_000 // matrix.n_obs + 1), index_unique="-"
    )
    copies.obs["position"] = np.arange(copies.n_obs)
    copies.write_h5ad(tmp_path / "large.h5ad")
    cytoplex.convert(tmp_path / "large.h5ad", tmp_path / "large.cpx", layout="folder")

    position = cell_column("position")
    kept = scan(tmp_path / "large.cpx").filter((position > 999) & (position < 4_500))

    def analysis(atlas: Atlas) -> Atlas:
        logged = atlas.log1p(layer="counts", into="log1p")
        return logged.pca(layer="log1p", into="X_pca", n_components=10, seed=3)

    first = _assert_replays(lambda: analysis(kept.collect()), tmp_path, temporary)
    # The case tells: the same steps without the collect give other numbers.
    analysis(kept).sink_zarr(tmp_path / "other.cpx", layout="folder")
    other = _files(tmp_path / "other.cpx")
    embedding = {
        name: data for name, data in _files(first).items() if "X_pca/c/" in name
    }
    assert embedding
    assert any(other[name] != data for name, data in embedding.items())


def _only_collect(atlas: Atlas) -> Atlas:
    return atlas.collect()


def _collect_twice(atlas: Atlas) -> Atlas:
    once = atlas.filter(qc.total_counts(layer="counts") > 20).collect()
    return once.log1p(layer="counts", into="log1p").collect().pca(layer="log1p", seed=3)


def _collect_then_aggregate(atlas: Atlas) -> Atlas:
    kept = atlas.filter(qc.total_counts(layer="counts") > 20).collect()
    return kept.aggregate("batch", layer="counts").log1p(into="log1p")


def _aggregate_then_collect(atlas: Atlas) -> Atlas:
    return atlas.aggregate("batch", layer="counts").collect().log1p(into="log1p")


def _nested(atlas: Atlas) -> Atlas:
    return (
        atlas.with_cells(group=cell_column("batch"))
        .collect()
        .aggregate(["batch", "group"], layer="counts")
        .collect()
        .aggregate("batch", layer="counts", how="mean")
        .collect()
        .collect()
        .log1p(layer="counts", into="log1p")
    )


@pytest.mark.parametrize(
    "steps",
    [
        _collect_twice,
        _collect_then_aggregate,
        _aggregate_then_collect,
        _nested,
        _only_collect,
    ],
    ids=["twice", "before", "after", "nested", "nothing"],
)
def test_collect_and_aggregate_combine(
    store: Path, tmp_path: Path, temporary: Path, steps: Callable[[Atlas], Atlas]
) -> None:
    first = _assert_replays(lambda: steps(scan(store)), tmp_path, temporary)
    nodes = _provenance(first)["plan"]["nodes"]
    assert [node["id"] for node in nodes] == list(range(len(nodes)))
    assert nodes[0]["step"]["source"] == str(store)


def test_a_rebuilt_plan_can_be_extended_and_collected(
    store: Path, tmp_path: Path, temporary: Path
) -> None:
    _collect_twice(scan(store)).sink_zarr(tmp_path / "start.cpx", layout="folder")
    start = tmp_path / "start.cpx"

    first = _assert_replays(
        lambda: (
            scan(start)
            .provenance()
            .with_cells(n=qc.features_detected(layer="counts"))
            .collect()
        ),
        tmp_path,
        temporary,
    )
    assert _methods(first)[-2:] == ["with_cells", "collect"]


def test_columns_from_both_sides_are_recomputed(
    store: Path, tmp_path: Path, temporary: Path
) -> None:
    def columns() -> Atlas:
        return (
            scan(store)
            .filter(qc.total_counts(layer="counts") > 20)
            .with_cells(before=qc.total_counts(layer="counts"))
            .collect()
            .with_cells(after=qc.features_detected(layer="counts"))
            .with_features(seen=qc.cells_detected(layer="counts"))
            .with_cells(same=cell_column("before").recompute())
        )

    first = _assert_replays(columns, tmp_path, temporary)
    schema = json.loads((first / "schema.json").read_text())
    lineage = {
        column["name"]: column["lineage"]["node"]
        for axis in ("cells", "features")
        for column in schema[axis]["columns"]
        if "lineage" in column
    }
    assert lineage == {"before": "2", "after": "4", "seen": "5"}
    written = scan(first)
    cells = written.with_cells(
        before_again=cell_column("before").recompute(),
        after_again=cell_column("after").recompute(),
    ).cells.to_polars()
    assert cells["before_again"].to_list() == cells["before"].to_list()
    assert cells["same"].to_list() == cells["before"].to_list()
    assert cells["after_again"].to_list() == cells["after"].to_list()
    features = written.with_features(
        again=feature_column("seen").recompute()
    ).features.to_polars()
    assert features["again"].to_list() == features["seen"].to_list()


def test_a_live_collected_atlas_is_not_written_again(
    store: Path, tmp_path: Path, temporary: Path
) -> None:
    collected = scan(store).filter(qc.total_counts(layer="counts") > 20).collect()
    [held] = temporary.iterdir()
    # The atlas is the scan of its store, as before.
    assert collected.explain().count("SCAN") == 2
    assert "COLLECT" not in collected.explain()
    assert json.dumps(str(held))[1:-1] in collected.to_json()
    stores: set[Path] = set()

    def watch(_done: int, _total: int) -> None:
        stores.update(temporary.iterdir())

    plan = collected.log1p(layer="counts", into="log1p")
    plan.sink_zarr(tmp_path / "out.cpx", progress=watch, layout="folder")
    plan.cells.to_polars()
    plan.pull(cell_column("batch"))
    stores.update(temporary.iterdir())
    assert {path for path in stores if path.name.startswith("cytoplex-collect-")} == {
        held
    }
    # The plan keeps the store alive; nothing a plan remembers does after it.
    del collected
    gc.collect()
    assert held.exists()
    del plan
    gc.collect()
    assert not held.exists()


def _replayed(store: Path, tmp_path: Path) -> Atlas:
    _collect_twice(scan(store)).sink_zarr(tmp_path / "start.cpx", layout="folder")
    gc.collect()
    return scan(tmp_path / "start.cpx").provenance()


def test_a_replay_explains_and_reads(
    store: Path, tmp_path: Path, temporary: Path
) -> None:
    rebuilt = _replayed(store, tmp_path)
    written = scan(tmp_path / "start.cpx")
    assert [line.split()[0] for line in str(rebuilt).splitlines()] == [
        "PCA",
        "COLLECT",
        "LOG1P",
        "COLLECT",
        "FILTER_CELLS",
        "SCAN",
    ]
    assert "COLLECT" in rebuilt.explain()
    assert rebuilt.estimate()["passes"] > written.estimate()["passes"]
    with pytest.raises(cytoplex.PlanError, match=r"CP-E219.*collect"):
        rebuilt.peek()
    assert rebuilt.cells.to_polars().equals(written.cells.to_polars())
    assert rebuilt.cell_ids().to_list() == written.cell_ids().to_list()
    assert rebuilt.feature_ids().to_list() == written.feature_ids().to_list()
    assert rebuilt.count_cells() == written.count_cells()
    assert rebuilt.count_features() == written.count_features()
    assert rebuilt.pull(cell_column("batch")).equals(written.pull(cell_column("batch")))
    # No cell left: the categories are the collected store's, through an aggregate too.
    none = cell_column("batch").is_null()
    for grouped in (False, True):
        plans = [rebuilt, scan(store)]
        if grouped:
            plans = [plan.aggregate("batch", layer="counts") for plan in plans]
        replayed, plain = (plan.filter(none).pull("batch") for plan in plans)
        assert len(replayed) == 0
        assert isinstance(replayed.dtype, pl.Enum)
        assert replayed.dtype == plain.dtype
    assert list(temporary.iterdir()) == []


def test_the_run_arguments_reach_a_replay(
    store: Path, tmp_path: Path, temporary: Path
) -> None:
    rebuilt = _replayed(store, tmp_path)
    target = tmp_path / "out.cpx"
    calls: list[tuple[int, int]] = []

    def record(done: int, total: int) -> None:
        calls.append((done, total))

    with pytest.raises(cytoplex.PlanError, match="CP-E215"):
        rebuilt.sink_zarr(target, threads=0, layout="folder")
    with pytest.raises(cytoplex.PlanError, match="CP-E215"):
        rebuilt.sink_zarr(target, memory_limit="much", layout="folder")
    with pytest.raises(cytoplex.MemoryLimitError, match="CP-E401"):
        rebuilt.sink_zarr(target, memory_limit=1_000, progress=record, layout="folder")
    assert calls == []
    rebuilt.sink_zarr(
        target, memory_limit="2GB", threads=1, progress=record, layout="folder"
    )
    # Three runs, each to its end: the two collects and the sink.
    assert sum(done == total for done, total in calls) >= 3
    assert list(temporary.iterdir()) == []


@pytest.mark.parametrize("runs_before", [0, 1])
def test_a_cancelled_or_failed_replay_leaves_nothing(
    store: Path, tmp_path: Path, temporary: Path, runs_before: int
) -> None:
    rebuilt = _replayed(store, tmp_path)
    target = tmp_path / "out.cpx"

    class Stop(Exception):
        pass

    def stop(error: BaseException | None) -> Callable[[int, int], None]:
        last = 0
        runs = 0

        def progress(done: int, _total: int) -> None:
            nonlocal last, runs
            runs += done < last
            last = done
            if runs == runs_before:
                assert list(temporary.iterdir()) != []
                if error is None:
                    signal.raise_signal(signal.SIGINT)
                else:
                    raise error

        return progress

    with pytest.raises(Stop):
        rebuilt.sink_zarr(target, progress=stop(Stop()), layout="folder")
    assert not target.exists()
    assert list(temporary.iterdir()) == []
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    try:
        with pytest.raises(KeyboardInterrupt):
            rebuilt.sink_zarr(target, progress=stop(None), layout="folder")
    finally:
        signal.signal(signal.SIGINT, previous)
    assert not target.exists()
    assert list(temporary.iterdir()) == []


def test_a_source_that_is_gone_is_coded(
    store: Path, tmp_path: Path, temporary: Path
) -> None:
    rebuilt = _replayed(store, tmp_path)
    os.rename(store, tmp_path / "moved.cpx")
    with pytest.raises(cytoplex.CytoplexError, match="CP-E116"):
        rebuilt.sink_zarr(tmp_path / "out.cpx", layout="folder")
    assert list(temporary.iterdir()) == []


def test_the_steps_before_a_collect_keep_their_device(
    store: Path, tmp_path: Path, temporary: Path
) -> None:
    # A replay runs them where they ran: `on` after collect() came too late for them.
    def devices() -> Atlas:
        before = scan(store).on(device="auto").log1p(layer="counts", into="log1p")
        return before.collect().with_cells(n=qc.features_detected(layer="counts"))

    first = _assert_replays(devices, tmp_path, temporary)
    assert _provenance(first)["devices"]["requested"] == "cpu"
    assert _methods(first)[1] == "on"

    # No build finds an NVIDIA GPU where these tests run on a Mac or in CI.
    calls: list[int] = []
    later = scan(first).provenance().on(device="cuda").log1p(layer="counts", into="l2")
    with pytest.raises(cytoplex.DeviceError, match="CP-E504"):
        later.sink_zarr(
            tmp_path / "gpu.cpx",
            progress=lambda done, _: calls.append(done),
            layout="folder",
        )
    assert calls == []


# The chain's own input as a target (issue #31).

_CHAINS: dict[str, Callable[[Atlas], Atlas]] = {
    "collect": lambda atlas: atlas.collect(),
    "aggregate": lambda atlas: atlas.aggregate("batch", layer="counts"),
    "collect, collect": lambda atlas: (
        atlas.collect().log1p(layer="counts", into="log1p").collect()
    ),
    "collect, aggregate": lambda atlas: atlas.collect().aggregate(
        "batch", layer="counts"
    ),
    "aggregate, collect": lambda atlas: atlas.aggregate(
        "batch", layer="counts"
    ).collect(),
    "aggregate, aggregate": lambda atlas: atlas.aggregate(
        ["batch", "cell_type"], layer="counts"
    ).aggregate("batch", layer="counts"),
}


@pytest.mark.parametrize("source", ["store.cpx", "source.h5ad"])
@pytest.mark.parametrize("chain", _CHAINS)
def test_a_sink_never_replaces_the_input_of_the_chain(
    store: Path, tmp_path: Path, temporary: Path, source: str, chain: str
) -> None:
    origin = store.parent / source
    before = _files(store), (store.parent / "source.h5ad").read_bytes()
    live = _CHAINS[chain](scan(origin))
    first = tmp_path / "first.cpx"
    live.sink_zarr(first, layout="folder")
    calls: list[int] = []

    def progress(done: int, _total: int) -> None:
        calls.append(done)

    # The live atlas, and the plan its record gives.
    for atlas in (live, scan(first).provenance()):
        for target in (origin, origin / "inner"):
            with pytest.raises(cytoplex.StoreInputError, match="plan reads") as raised:
                atlas.sink_zarr(
                    target, overwrite=True, progress=progress, layout="folder"
                )
            assert raised.value.code == "CP-E118"
            assert "not an input" in str(raised.value)
            with pytest.raises(cytoplex.StoreInputError, match="plan reads") as raised:
                atlas.sink_h5ad(target, overwrite=True, progress=progress)
            assert raised.value.code == "CP-E123"
    assert calls == []
    assert before == (_files(store), (store.parent / "source.h5ad").read_bytes())

    # Any other store or file is still replaced, and only with overwrite.
    with pytest.raises(cytoplex.StoreInputError, match="CP-E118"):
        live.sink_zarr(first, progress=progress, layout="folder")
    assert calls == []
    cytoplex.convert(tmp_path / "source.h5ad", first, overwrite=True, layout="folder")
    live.sink_zarr(first, overwrite=True, layout="folder")
    assert scan(first).cells.to_polars().equals(live.cells.to_polars())
    exported = tmp_path / "exported.h5ad"
    exported.write_bytes(b"old")
    live.sink_h5ad(exported, overwrite=True)
    # `X` is the layer in use (issue 80); an .h5ad does not hold its name.
    named = scan(exported, layer=live.default_layer or "counts")
    assert named.cells.to_polars().height == live.cells.to_polars().height
