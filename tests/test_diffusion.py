"""``diffmap`` and ``dpt`` (issue #41) against scanpy's ``tl.diffmap`` and ``tl.dpt``.

scanpy runs on the graph cytoplex built, so what is compared is the diffusion map and the
pseudotime, not the neighbour search: eigenvalues, each component up to sign, and the
pseudotime of every cell, on pbmc3k and on a graph of three separate parts. Then what
has no reference: a cell filter before, between and after the steps, a map read back from
a store or from scanpy's file, a map of another graph refused, the same bits at any
thread count (R11), and a run inside ``memory_limit``.
"""

# scipy, scanpy and anndata ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import pytest
from cytoplex import _cytoplex, cell_column
from fixtures.registry import load_fixture
from numpy.typing import NDArray
from parity import tolerance

sc: Any = pytest.importorskip("scanpy")
ad: Any = pytest.importorskip("anndata")

from fixtures.interop import to_anndata


@pytest.fixture(scope="module")
def pbmc(tmp_path_factory: pytest.TempPathFactory) -> _cytoplex.Atlas:
    """pbmc3k with its neighbour graph, computed once."""
    folder = tmp_path_factory.mktemp("diffusion")
    to_anndata(load_fixture("pbmc3k")).write_h5ad(folder / "source.h5ad")
    cytoplex.convert(folder / "source.h5ad", folder / "store.cpx")
    return (
        cytoplex.scan(folder / "store.cpx")
        .with_default_layer("counts")
        .normalize_total(1e4)
        .log1p()
        .pca(n_components=30, seed=0)
        .neighbors(n_neighbors=15)
        .collect()
    )


@pytest.fixture(scope="module")
def parts(tmp_path_factory: pytest.TempPathFactory) -> _cytoplex.Atlas:
    """Three separate curves of 150, 120 and 90 cells: a graph of three components."""
    draws = np.random.default_rng(5)
    rows: list[NDArray[Any]] = []
    for part, size in enumerate((150, 120, 90)):
        along = np.sort(draws.uniform(0, 6, size))
        curve = np.stack([along, np.sin(along), np.full(size, 100.0 * part)], axis=1)
        rows.append(curve + draws.normal(scale=0.03, size=curve.shape))
    points = np.concatenate(rows)[draws.permutation(360)].astype(np.float32)
    source = tmp_path_factory.mktemp("parts") / "parts.h5ad"
    adata = ad.AnnData(np.ones((360, 2), dtype=np.float32))
    adata.obs_names = [f"c{index}" for index in range(360)]
    adata.obsm["points"] = points
    adata.write_h5ad(source)
    return cytoplex.scan(source).neighbors("points", n_neighbors=10).collect()


def _scanpy(atlas: _cytoplex.Atlas) -> Any:
    """An AnnData with ``atlas``'s graph where scanpy looks for it."""
    graph = atlas.graph("connectivities").to_scipy().tocsr()
    adata = ad.AnnData(np.zeros((graph.shape[0], 1), dtype=np.float32))
    adata.obs_names = atlas.cells.to_polars()["cell_id"].to_list()
    adata.obsp["connectivities"] = adata.obsp["distances"] = graph
    adata.uns["neighbors"] = {
        "connectivities_key": "connectivities",
        "distances_key": "distances",
        "params": {"n_neighbors": 15, "method": "umap"},
    }
    return adata


def _pseudotime(atlas: _cytoplex.Atlas, name: str = "dpt_pseudotime") -> NDArray[Any]:
    return atlas.cells.to_polars()[name].to_numpy()


def _check_pseudotime(ours: NDArray[Any], theirs: NDArray[Any]) -> None:
    assert ours.dtype == np.float32
    np.testing.assert_array_equal(np.isinf(ours), np.isinf(theirs))
    finite = np.isfinite(ours)
    worst = float(np.abs(ours[finite] - theirs[finite]).max())
    print(f"pseudotime: largest difference {worst:.1e} over {finite.sum()} cells")
    assert worst <= tolerance("dpt.pseudotime")


def test_the_map_and_pseudotime_are_scanpys_on_pbmc3k(pbmc: _cytoplex.Atlas) -> None:
    adata = _scanpy(pbmc)
    sc.tl.diffmap(adata)
    theirs, values = adata.obsm["X_diffmap"], adata.uns["diffmap_evals"]
    root = adata.obs_names[7]
    found = pbmc.diffmap(seed=0).dpt(root).collect()
    ours = found.embedding("X_diffmap").to_numpy()
    assert ours.dtype == np.float32
    assert ours.shape == theirs.shape == (pbmc.shape[0], 15)

    # cytoplex keeps no eigenvalues: scanpy's belong to cytoplex's columns if each column
    # is an eigenvector of the same matrix with that value.
    helper = sc.Neighbors(adata)
    helper.compute_transitions()
    matrix = helper.transitions_sym.tocsr().astype(np.float64)
    wide = ours.astype(np.float64)
    rayleigh = (wide * (matrix @ wide)).sum(axis=0) / (wide**2).sum(axis=0)
    gap = float(np.abs(rayleigh - values).max())
    cosine = np.abs((wide * theirs).sum(axis=0))
    apart = np.full(15, True)
    close = np.abs(np.diff(values)) < 1e-4
    apart[1:] &= ~close
    apart[:-1] &= ~close
    worst = float((1 - cosine[apart]).max())
    print(f"eigenvalues: {gap:.1e}; 1 - |cosine|: {worst:.1e} ({apart.sum()} columns)")
    assert gap <= tolerance("diffmap.eigenvalues")
    assert apart.sum() >= 10
    assert worst <= tolerance("diffmap.vectors")
    # The largest absolute value of each column is positive.
    assert (ours[np.abs(ours).argmax(axis=0), np.arange(15)] > 0).all()

    adata.uns["iroot"] = 7
    sc.tl.dpt(adata)
    pseudotime = _pseudotime(found)
    _check_pseudotime(pseudotime, adata.obs["dpt_pseudotime"].to_numpy())
    assert pseudotime[7] == 0
    assert pseudotime.max() == 1


def test_separate_parts_are_at_infinity_as_in_scanpy(parts: _cytoplex.Atlas) -> None:
    adata = _scanpy(parts)
    sc.tl.diffmap(adata)
    assert (adata.uns["diffmap_evals"][:3] > 0.99999).all()
    for root in (0, 11, 200):
        found = parts.diffmap(seed=root).dpt(f"c{root}").collect()
        adata.uns["iroot"] = root
        sc.tl.dpt(adata)
        ours = _pseudotime(found)
        assert 0 < np.isinf(ours).sum() < 360
        _check_pseudotime(ours, adata.obs["dpt_pseudotime"].to_numpy())


def test_a_filter_between_the_steps_is_scanpys_subset(parts: _cytoplex.Atlas) -> None:
    """scanpy keeps the map and its eigenvalues; the parts are those of the kept cells."""
    kept = ~cell_column("cell_id").str.ends_with("3")
    found = parts.diffmap(seed=0).filter(kept).dpt("c10").collect()
    adata = _scanpy(parts)
    sc.tl.diffmap(adata)
    adata = adata[~adata.obs_names.str.endswith("3")].copy()
    adata.uns["iroot"] = adata.obs_names.get_loc("c10")
    sc.tl.dpt(adata)
    assert found.cells.to_polars()["cell_id"].to_list() == list(adata.obs_names)
    _check_pseudotime(_pseudotime(found), adata.obs["dpt_pseudotime"].to_numpy())


def test_a_filter_before_and_after(parts: _cytoplex.Atlas) -> None:
    kept = ~cell_column("cell_id").str.ends_with("3")
    # Before: the map of the graph between the kept cells, as a collected one.
    before = parts.filter(kept).diffmap(seed=0).dpt("c10")
    apart = parts.filter(kept).collect().diffmap(seed=0).dpt("c10")
    np.testing.assert_array_equal(_pseudotime(before), _pseudotime(apart))
    # After: the values computed on every cell.
    whole = parts.diffmap(seed=0).dpt("c10")
    after = whole.filter(kept)
    ids = whole.cells.to_polars()["cell_id"].str.ends_with("3").to_numpy()
    np.testing.assert_array_equal(_pseudotime(after), _pseudotime(whole)[~ids])
    # Every cell taken (the cells keep their order): nothing changes.
    order = [f"c{index}" for index in range(359, -1, -1)]
    taken = parts.diffmap(seed=0).take_cells(order).dpt("c10")
    np.testing.assert_array_equal(_pseudotime(taken), _pseudotime(whole))


def test_a_map_read_back_gives_the_same_pseudotime(
    parts: _cytoplex.Atlas, tmp_path: Path
) -> None:
    whole = parts.diffmap(seed=0)
    direct = _pseudotime(whole.dpt("c10"))
    np.testing.assert_array_equal(_pseudotime(whole.collect().dpt("c10")), direct)
    # scanpy's own map, from its file.
    adata = _scanpy(parts)
    sc.tl.diffmap(adata)
    adata.write_h5ad(tmp_path / "scanpy.h5ad")
    theirs = cytoplex.scan(tmp_path / "scanpy.h5ad").dpt("c10")
    _check_pseudotime(_pseudotime(theirs), direct)


def test_what_is_no_diffusion_map_of_the_graph_is_refused(
    parts: _cytoplex.Atlas,
) -> None:
    mapped = parts.diffmap(seed=0)
    calls = {
        "not an eigenvector": [
            parts.dpt("c10", embedding="points", n_components=3),
            mapped.neighbors("points", n_neighbors=25, into="wide").dpt(
                "c10", graph="wide_connectivities"
            ),
            # The map of all cells stored next to the graph between some of them.
            mapped.filter(~cell_column("cell_id").str.ends_with("3"))
            .collect()
            .dpt("c10"),
            # One cell less is enough.
            mapped.filter(cell_column("cell_id") != "c7").collect().dpt("c10"),
        ],
        "distances graph": [
            parts.neighbors("points", into="again").diffmap(
                graph="again_distances", seed=0, into="m"
            )
        ],
        "cells reach the step": [parts.take_cells(["c1", "c2", "c3"]).diffmap(seed=0)],
    }
    for problem, atlases in calls.items():
        for atlas in atlases:
            with pytest.raises(cytoplex.errors.PlanError, match=problem) as raised:
                atlas.collect()
            assert raised.value.code == "CP-E215"


def test_an_unknown_or_removed_root_is_refused(parts: _cytoplex.Atlas) -> None:
    mapped = parts.diffmap(seed=0)
    removed = mapped.filter(cell_column("cell_id") != "c10")
    for atlas, problem in (
        (mapped.dpt("nobody"), "no cell"),
        (removed.dpt("c10"), "removed"),
    ):
        with pytest.raises(cytoplex.ResolutionError, match=problem) as raised:
            atlas.collect()
        assert raised.value.code == "CP-E210"


def test_the_same_bits_at_any_thread_count(pbmc: _cytoplex.Atlas) -> None:
    root = pbmc.cells.to_polars()["cell_id"][7]
    plan = pbmc.diffmap(seed=3).dpt(root)
    maps = [plan.embedding("X_diffmap").to_numpy(threads=n) for n in (1, 4)]
    np.testing.assert_array_equal(maps[0], maps[1])
    times = [plan.cells.to_polars(threads=n)["dpt_pseudotime"] for n in (1, 4)]
    assert times[0].equals(times[1])


def test_the_estimate_counts_the_solver(pbmc: _cytoplex.Atlas) -> None:
    """The basis alone is n_cells x (2 n_components + 30) float64 values."""
    plan = pbmc.diffmap(seed=0, n_components=100)
    few = pbmc.diffmap(seed=0, n_components=3).estimate()["peak_memory"]
    more = pbmc.shape[0] * (230 - 36) * 8
    assert plan.estimate()["peak_memory"] >= few + more
    with pytest.raises(cytoplex.errors.MemoryLimitError) as raised:
        plan.collect(memory_limit=30_000_000)
    assert raised.value.code == "CP-E401"
