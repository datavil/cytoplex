"""Issue 56: ``sink_modalities`` saves several atlases as one store, and ``sink_zarr`` of the
joint level of a store with modalities keeps them.

Each modality of the new store must hold, byte for byte, what ``sink_zarr`` writes for the same
plan on its own. The joint level is that of the store the atlases come from. Nothing is left
out silently: a plan that would lose modalities is refused, and joint data that has no place
in the new store is named in a warning. The Rust tests
``crates/cytoplex-store/tests/it/{copy_modality,reorder_cells}.rs`` vary the block sizes.
"""

import doctest
import json
import re
import shutil
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import cell_column, col, qc
from fixtures.multimodal import two_modalities
from polars.testing import assert_frame_equal

N_CELLS = 50
CELLS = [f"cell{number:02}" for number in range(N_CELLS)]
Layout = Literal["file", "folder"]
LAYOUTS = pytest.mark.parametrize("layout", ["file", "folder"])


def _convert(folder: Path, name: str, cells: list[str], n_features: int) -> Path:
    """The store ``name``: random counts that depend on the cell's name, not its place."""
    source = folder / f"{name}_mtx"
    source.mkdir()
    entries = [
        (feature + 1, place + 1, count)
        for place, cell in enumerate(cells)
        for feature, count in enumerate(
            np.random.default_rng([n_features, CELLS.index(cell)]).poisson(
                2.0, n_features
            )
        )
        if count
    ]
    lines = [f"{row} {column} {count}" for row, column, count in entries]
    (source / "matrix.mtx").write_text(
        "%%MatrixMarket matrix coordinate integer general\n"
        f"{n_features} {len(cells)} {len(lines)}\n" + "\n".join(lines) + "\n"
    )
    (source / "barcodes.tsv").write_text("".join(f"{cell}\n" for cell in cells))
    (source / "features.tsv").write_text(
        "".join(
            f"{name}{number}\t{name}{number}_symbol\tkind\n"
            for number in range(n_features)
        )
    )
    target = folder / f"{name}.cpx"
    cytoplex.convert(source, target)
    return target


@pytest.fixture(scope="module")
def plain(tmp_path_factory: pytest.TempPathFactory) -> dict[str, Path]:
    """Two ordinary stores; ``protein`` lacks three cells."""
    folder = tmp_path_factory.mktemp("plain")
    return {
        "rna": _convert(folder, "rna", CELLS, 14),
        "protein": _convert(folder, "protein", CELLS[3:], 5),
    }


@pytest.fixture(scope="module")
def cite(plain: dict[str, Path], tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Their store, with a column, an embedding and a graph at the joint level."""
    folder = tmp_path_factory.mktemp("cite")
    atlases = {name: cytoplex.scan(path) for name, path in plain.items()}
    cytoplex.sink_modalities(atlases, folder / "bare.cpx", cells="all")
    noise = np.random.default_rng(1).normal(size=(N_CELLS, 3)).astype(np.float32)
    donors = pl.DataFrame({"cell_id": CELLS, "donor": ["a", "b"] * (N_CELLS // 2)})
    (
        cytoplex.scan(folder / "bare.cpx")
        .join_cells(donors, on="cell_id")
        .with_embedding("X_totalVI", noise)
        .neighbors("X_totalVI", n_neighbors=5)
        .sink_zarr(folder / "cite.cpx")
    )
    return folder / "cite.cpx"


def _refused(call: Callable[[], object], code: str) -> str:
    with pytest.raises(cytoplex.CytoplexError) as raised:
        call()
    assert raised.value.code == code, raised.value
    return str(raised.value)


def _files(store: Path, scratch: Path) -> dict[str, Any]:
    """Every file of a store in either layout, `provenance.json` without what varies."""
    if store.is_file():
        folder = scratch / f"{store.stem}.unpacked"
        cytoplex.unpack(store, folder, overwrite=True)
        store = folder
    files: dict[str, Any] = {
        path.relative_to(store).as_posix(): path.read_bytes()
        for path in store.rglob("*")
        if path.is_file()
    }
    for name, content in files.items():
        if name.endswith("provenance.json"):
            files[name] = json.loads(content)
            del files[name]["run"]
    return files


def _modality(files: dict[str, Any], name: str) -> dict[str, Any]:
    start = f"modalities/{name}/"
    return {
        path.removeprefix(start): content
        for path, content in files.items()
        if path.startswith(start)
    }


def _rna(atlas: cytoplex.Atlas) -> cytoplex.Atlas:
    return (
        atlas.with_cells(total=qc.total_counts(layer="counts"))
        .filter(cell_column("total") > 24)
        .normalize_total(1e4, layer="counts")
        .log1p()
        .pca(n_components=3, seed=0)
        .neighbors(n_neighbors=5)
        .leiden(seed=0)
    )


def _protein(atlas: cytoplex.Atlas) -> cytoplex.Atlas:
    return atlas.filter(qc.features_detected(layer="counts") >= 5)


def _same_cells(store: cytoplex.Atlas) -> list[bool]:
    return [entry["same_cells"] for entry in store.schema()["modalities"]]


@LAYOUTS
@pytest.mark.parametrize("cells", ["shared", "all"])
def test_each_modality_is_what_sink_zarr_writes(
    cite: Path, tmp_path: Path, layout: Layout, cells: Literal["shared", "all"]
) -> None:
    """Quality control of each modality of a store, then both saved as one."""
    store = cytoplex.scan(cite)
    plans = {
        "rna": _rna(store.modality("rna")),
        "protein": _protein(store.modality("protein")),
    }
    target = tmp_path / "clean.cpx"
    cytoplex.sink_modalities(plans, target, cells=cells, layout=layout)
    assert target.is_file() == (layout == "file")

    kept = {name: set(plan.cell_ids()) for name, plan in plans.items()}
    shared = [cell for cell in CELLS if cell in kept["rna"] & kept["protein"]]
    either = [cell for cell in CELLS if cell in kept["rna"] | kept["protein"]]
    assert 0 < len(shared) < min(map(len, kept.values())) < len(either) < N_CELLS

    files = _files(target, tmp_path)
    for name, plan in plans.items():
        alone = plan.take_cells(shared) if cells == "shared" else plan
        alone.sink_zarr(tmp_path / f"{name}.cpx", layout="folder")
        assert _modality(files, name) == _files(tmp_path / f"{name}.cpx", tmp_path)

    clean = cytoplex.scan(target)
    assert clean.modalities == ["rna", "protein"]
    expected = shared if cells == "shared" else either
    assert clean.cell_ids().to_list() == expected
    assert _same_cells(clean) == [cells == "shared"] * 2
    # The joint level is that of the store both come from, cut as a filter cuts it.
    cut = store.take_cells(expected)
    assert_frame_equal(clean.cells.to_polars(), cut.cells.to_polars())
    np.testing.assert_array_equal(
        clean.embedding("X_totalVI").to_numpy(), cut.embedding("X_totalVI").to_numpy()
    )
    graph, whole = (
        each.graph("connectivities").to_scipy().toarray() for each in (clean, cut)
    )
    np.testing.assert_array_equal(graph, whole)
    # No plan gives the whole store, so none is recorded; each modality has its own.
    _refused(clean.provenance, "CP-E304")
    again = tmp_path / "again.cpx"
    clean.modality("rna").provenance().sink_zarr(again)
    assert _files(again, tmp_path) == _modality(_files(target, tmp_path), "rna")
    # The modality keeps the columns, embeddings and graphs its own steps made.
    assert "leiden" in clean.modality("rna").cells.to_polars().columns
    assert "X_pca" in clean.modality("rna").embeddings


@LAYOUTS
def test_the_joint_level_is_saved_with_its_modalities(
    cite: Path, tmp_path: Path, layout: Layout
) -> None:
    store = cytoplex.scan(cite)
    plan = store.neighbors("X_totalVI", n_neighbors=7).leiden(seed=0).umap(seed=0)
    before = _files(cite, tmp_path)
    for number, atlas in enumerate(
        (plan, plan.collect(), cytoplex.from_json(plan.collect().to_json()))
    ):
        target = tmp_path / f"joint{number}.cpx"
        atlas.sink_zarr(target, layout=layout)
        files = _files(target, tmp_path)
        for name in ("rna", "protein"):
            assert _modality(files, name) == _modality(before, name)
        saved = cytoplex.scan(target)
        assert saved.modalities == ["rna", "protein"]
        assert _same_cells(saved) == [True, False]
        assert_frame_equal(saved.cells.to_polars(), plan.cells.to_polars())
        np.testing.assert_array_equal(
            saved.embedding("X_umap").to_numpy(), plan.embedding("X_umap").to_numpy()
        )
        # What the store records gives the same store again.
        again = tmp_path / f"again{number}.cpx"
        saved.provenance().sink_zarr(again, layout=layout)
        assert _files(again, tmp_path) == files
    # Over a store that is there, once asked.
    _refused(lambda: plan.sink_zarr(tmp_path / "joint0.cpx"), "CP-E118")
    plan.sink_zarr(tmp_path / "joint0.cpx", overwrite=True, layout=layout)
    assert _files(cite, tmp_path) == before


def test_a_joint_save_notices_a_replaced_store(cite: Path, tmp_path: Path) -> None:
    path = tmp_path / "cite.cpx"
    shutil.copy(cite, path)
    collected = cytoplex.scan(path).neighbors("X_totalVI").collect()
    path.unlink()
    shutil.copy(cite, path)
    target = tmp_path / "out.cpx"
    _refused(lambda: collected.sink_zarr(target), "CP-E127")
    _refused(lambda: collected.modality("rna"), "CP-E127")
    assert not target.exists()
    assert not list(tmp_path.glob(".*"))


def test_ordinary_atlases_give_a_joint_level_of_cell_ids(
    plain: dict[str, Path], tmp_path: Path
) -> None:
    atlases = {name: cytoplex.scan(path) for name, path in plain.items()}
    target = tmp_path / "both.cpx"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cytoplex.sink_modalities(atlases, target, cells="shared")
    both = cytoplex.scan(target)
    assert_frame_equal(both.cells.to_polars(), pl.DataFrame({"cell_id": CELLS[3:]}))
    assert _same_cells(both) == [True, True]
    _refused(cytoplex.scan(target).provenance, "CP-E304")
    provenance = _files(target, tmp_path)["provenance.json"]
    assert provenance["plan"] is None
    assert provenance["source"] is None


@LAYOUTS
def test_shared_cells_get_one_order(
    plain: dict[str, Path], tmp_path: Path, layout: Layout
) -> None:
    """A modality with its cells in another order than the first is written in that order."""
    places: list[int] = np.random.default_rng(5).permutation(N_CELLS).tolist()
    shuffled = [CELLS[at] for at in places]
    del shuffled[4]
    other = _convert(tmp_path, "protein", shuffled, 5)
    target = tmp_path / "both.cpx"
    rna = cytoplex.scan(plain["rna"])

    def analyzed(path: Path) -> cytoplex.Atlas:
        return (
            cytoplex.scan(path)
            .log1p(layer="counts", into="logged")
            .pca(n_components=2, seed=0)
            .neighbors(n_neighbors=4)
        )

    cytoplex.sink_modalities(
        {"rna": rna, "protein": analyzed(other)}, target, cells="shared", layout=layout
    )
    both = cytoplex.scan(target)
    assert _same_cells(both) == [True, True]
    order = [cell for cell in CELLS if cell in shuffled]
    assert both.cell_ids().to_list() == order
    found, expected = both.modality("protein"), analyzed(other)
    assert found.cell_ids().to_list() == order
    rows = [expected.cell_ids().to_list().index(cell) for cell in order]
    for layer in ("counts", "logged"):
        matrix, whole = (
            each.layer(layer).to_scipy().toarray() for each in (found, expected)
        )
        np.testing.assert_array_equal(matrix, whole[rows])
    np.testing.assert_array_equal(
        found.embedding("X_pca").to_numpy(),
        expected.embedding("X_pca").to_numpy()[rows],
    )
    graph, whole = (
        each.graph("connectivities").to_scipy().toarray() for each in (found, expected)
    )
    np.testing.assert_array_equal(graph, whole[rows][:, rows])
    assert found.default_layer == "logged"
    # Its plan gives the cells in the order of its own store, so it is not recorded.
    _refused(found.provenance, "CP-E304")
    # With "all" each keeps its own order, and the first modality's comes first.
    cytoplex.sink_modalities(
        {"protein": cytoplex.scan(other), "rna": rna}, tmp_path / "all.cpx", cells="all"
    )
    every = cytoplex.scan(tmp_path / "all.cpx")
    assert every.cell_ids().to_list() == [*shuffled, *set(CELLS) - set(shuffled)]
    assert every.modality("protein").cell_ids().to_list() == shuffled
    assert _same_cells(every) == [False, False]


def test_all_takes_cells_that_do_not_overlap(tmp_path: Path) -> None:
    one = cytoplex.scan(_convert(tmp_path, "one", CELLS[:9], 4))
    two = cytoplex.scan(_convert(tmp_path, "two", CELLS[9:20], 4))
    target = tmp_path / "both.cpx"
    text = _refused(
        lambda: cytoplex.sink_modalities(
            {"one": one, "two": two}, target, cells="shared"
        ),
        "CP-E215",
    )
    assert "'one' has 9 such as 'cell00', 'two' has 11 such as 'cell09'" in text
    assert not target.exists()
    cytoplex.sink_modalities({"one": one, "two": two}, target, cells="all")
    assert cytoplex.scan(target).cell_ids().to_list() == CELLS[:20]


def test_a_collected_and_an_aggregated_atlas_can_be_saved(
    cite: Path, tmp_path: Path
) -> None:
    store = cytoplex.scan(cite)
    rna = store.modality("rna").log1p(layer="counts").collect()
    target = tmp_path / "out.cpx"
    cytoplex.sink_modalities(
        {"rna": rna, "protein": store.modality("protein")}, target, cells="shared"
    )
    saved = cytoplex.scan(target)
    # Across a `collect()` both are still modalities of one store.
    assert "donor" in saved.cells.to_polars().columns
    assert saved.modality("rna").layers == ["counts", "log1p"]

    sums = {
        name: store.modality(name)
        .join_cells(store.cells.to_polars().select("cell_id", "donor"), on="cell_id")
        .aggregate("donor", layer="counts")
        for name in ("rna", "protein")
    }
    cytoplex.sink_modalities(sums, target, cells="shared", overwrite=True)
    saved = cytoplex.scan(target)
    assert saved.cell_ids().to_list() == ["a", "b"]
    assert saved.cells.to_polars().columns == ["cell_id"]
    for name, plan in sums.items():
        found, expected = (
            each.layer(each.layers[0]).to_scipy().toarray()
            for each in (saved.modality(name), plan)
        )
        np.testing.assert_array_equal(found, expected)


def test_joint_data_without_a_place_is_named(
    cite: Path, plain: dict[str, Path], tmp_path: Path
) -> None:
    copy = tmp_path / "cite.cpx"
    shutil.copy(cite, copy)
    protein = cytoplex.scan(plain["protein"])
    mixed = {"rna": cytoplex.scan(copy).modality("rna"), "protein": protein}
    target = tmp_path / "out.cpx"
    with pytest.warns(UserWarning, match="has no joint data") as caught:
        cytoplex.sink_modalities(mixed, target, cells="all")
    text = str(caught[0].message)
    assert caught[0].filename == __file__
    for name in ("cell column 'donor'", "embedding 'X_totalVI'", "graph 'conn"):
        assert name in text
    assert str(copy) in text
    assert cytoplex.scan(target).cells.to_polars().columns == ["cell_id"]

    # The store was replaced since: its modality lives on in the collected atlas only.
    store = cytoplex.scan(copy)
    both = {name: store.modality(name).collect() for name in ("rna", "protein")}
    copy.unlink()
    shutil.copy(cite, copy)
    with pytest.warns(UserWarning, match="was replaced or deleted"):
        cytoplex.sink_modalities(both, target, cells="all", overwrite=True)


def test_what_cannot_be_saved_is_refused_before_anything_runs(
    cite: Path, plain: dict[str, Path], tmp_path: Path
) -> None:
    store = cytoplex.scan(cite)
    rna, protein = store.modality("rna"), store.modality("protein")
    target = tmp_path / "out.cpx"

    def sink(modalities: Any, code: str, **options: Any) -> str:
        options = {"cells": "shared", **options}
        text = _refused(
            lambda: cytoplex.sink_modalities(modalities, target, **options), code
        )
        assert not list(tmp_path.iterdir())
        return text

    assert "sink_zarr" in sink({"rna": rna}, "CP-E215")
    sink({}, "CP-E215")
    text = sink({"one": rna, "two": protein, "three": store.modality("rna")}, "CP-E215")
    assert "'one' and 'three'" in text
    sink({"rna": rna, "a/b": protein}, "CP-E102")
    sink({"rna": rna, "RNA": protein}, "CP-E103")
    assert "'rna', 'protein'" in sink({"rna": rna, "joint": store}, "CP-E131")
    assert "Atlas" in sink({"rna": rna, "protein": str(cite)}, "CP-E205")
    both = {"rna": rna, "protein": protein}
    assert "'shared'" in sink(both, "CP-E104", cells="intersection")
    sink(both, "CP-E104", layout="zip")
    sink(both, "CP-E215", threads=0)
    sink(both, "CP-E215", progress=1)
    sink(both, "CP-E215", memory_limit="much")
    assert "memory_limit" in sink(both, "CP-E401", memory_limit="1KB")
    with pytest.raises(TypeError, match="cells"):
        cytoplex.sink_modalities(both, target)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]
    none = rna.filter(qc.total_counts(layer="counts") > 10**6)
    assert "'rna' has none" in sink({**both, "rna": none}, "CP-E215")


@LAYOUTS
def test_no_input_nor_its_store_is_written_over(
    cite: Path, plain: dict[str, Path], tmp_path: Path, layout: Layout
) -> None:
    path = tmp_path / "cite.cpx"
    other = tmp_path / "other.cpx"
    if layout == "file":
        shutil.copy(cite, path)
    else:
        cytoplex.unpack(cite, path)
    shutil.copy(plain["protein"], other)
    before = _files(path, tmp_path)
    store = cytoplex.scan(path)
    rna, protein = store.modality("rna"), cytoplex.scan(other)
    for first, second, target in [
        (rna, protein, path),
        (protein, rna, path),
        (rna, protein, other),
        (rna.collect(), protein.collect(), path),
        (rna.collect(), protein.collect(), other),
        (rna, protein, path / "modalities" / "rna"),
        (rna, protein, path / "modalities" / "atac"),
    ]:
        for as_layout in ("file", "folder"):

            def sink(
                first: cytoplex.Atlas = first,
                second: cytoplex.Atlas = second,
                target: Path = target,
                as_layout: Layout = as_layout,
            ) -> None:
                cytoplex.sink_modalities(
                    {"one": first, "two": second},
                    target,
                    cells="all",
                    overwrite=True,
                    layout=as_layout,
                )

            _refused(sink, "CP-E118")
    assert _files(path, tmp_path) == before
    assert cytoplex.scan(other).shape[0] == N_CELLS - 3


@LAYOUTS
def test_a_run_that_stops_leaves_what_was_there(
    cite: Path, tmp_path: Path, layout: Layout
) -> None:
    store = cytoplex.scan(cite)
    plans = {
        "rna": _rna(store.modality("rna")),
        "protein": _protein(store.modality("protein")),
    }
    target = tmp_path / "clean.cpx"
    cytoplex.sink_modalities(plans, target, cells="all", layout=layout)
    before = _files(target, tmp_path)
    present = sorted(tmp_path.iterdir())
    runs = [0]

    def count(done: int, total: int) -> None:
        runs[0] += done == total

    again = {"cells": "all", "layout": layout, "overwrite": True}
    cytoplex.sink_modalities(plans, target, progress=count, **again)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    assert runs[0] >= 2
    for stop_at in range(1, runs[0] + 1):
        seen = [0]

        def stop(
            done: int, total: int, seen: list[int] = seen, stop_at: int = stop_at
        ) -> None:
            seen[0] += done == total
            if seen[0] == stop_at:
                raise ValueError("stopped")

        with pytest.raises(ValueError, match="stopped"):
            cytoplex.sink_modalities(plans, target, progress=stop, **again)  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
        assert cytoplex.scan(target).modalities == ["rna", "protein"]
        assert sorted(tmp_path.iterdir()) == present
    assert _files(target, tmp_path) == before


def test_the_result_does_not_depend_on_threads_or_the_limit(
    cite: Path, tmp_path: Path
) -> None:
    store = cytoplex.scan(cite)
    plans = {
        "rna": _rna(store.modality("rna")),
        "protein": _protein(store.modality("protein")),
    }
    results: list[dict[str, Any]] = []
    for number, (threads, limit) in enumerate([(1, None), (4, None), (2, "2GB")]):
        target = tmp_path / f"{number}.cpx"
        cytoplex.sink_modalities(
            plans, target, cells="shared", threads=threads, memory_limit=limit
        )
        results.append(_files(target, tmp_path))
    assert results[0] == results[1] == results[2]


@pytest.mark.parametrize("cells", ["shared", "all"])
def test_a_limit_is_shared_between_the_runs(
    cite: Path, tmp_path: Path, cells: Literal["shared", "all"]
) -> None:
    """The first run leaves the later ones what they need, so the limit asked for is enough."""
    store = cytoplex.scan(cite)
    plans = {
        "rna": _rna(store.modality("rna")),
        "protein": _protein(store.modality("protein")),
    }
    target = tmp_path / "out.cpx"
    with pytest.raises(cytoplex.MemoryLimitError) as raised:
        cytoplex.sink_modalities(plans, target, cells=cells, memory_limit=1000)
    found = re.search(r"at least (\d+) bytes", str(raised.value))
    assert found is not None
    # Fewer cells than the bound are priced a little higher once they are known.
    needed = int(int(found[1]) * (1.3 if cells == "shared" else 1))
    cytoplex.sink_modalities(plans, target, cells=cells, memory_limit=needed)
    assert cytoplex.scan(target).modalities == ["rna", "protein"]


def test_joint_steps_after_saving_give_the_joint_results(
    cite: Path, tmp_path: Path
) -> None:
    """The whole way: quality control, one store, joint clustering, saved and used."""
    store = cytoplex.scan(cite)
    clean, done = tmp_path / "clean.cpx", tmp_path / "done.cpx"
    cytoplex.sink_modalities(
        {
            "rna": _rna(store.modality("rna")),
            "protein": _protein(store.modality("protein")),
        },
        clean,
        cells="shared",
    )
    joint = cytoplex.scan(clean).neighbors("X_totalVI", n_neighbors=5).leiden(seed=0)
    joint.sink_zarr(done)
    saved = cytoplex.scan(done)
    labels = saved.cells.to_polars().select("cell_id", joint="leiden")
    protein = saved.modality("protein").join_cells(labels, on="cell_id")
    assert protein.cells.to_polars()["joint"].null_count() == 0
    kept = saved.filter(col("donor") == "a")
    text = _refused(lambda: kept.sink_zarr(tmp_path / "a.cpx"), "CP-E134")
    assert "filter_cells" in text


def test_the_docstring_example_runs(tmp_path: Path) -> None:
    parser = doctest.DocTestParser()
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    globs = {"multimodal_store": two_modalities(tmp_path / "cite.cpx")}
    docstring = cytoplex.sink_modalities.__doc__
    assert docstring is not None
    runner.run(parser.get_doctest(docstring, globs, "sink_modalities", None, 0))
    assert runner.failures == 0
    assert runner.tries == 9
