"""Issue #77, part 4: the same answer by another way.

- filtering and then computing equals computing on a store that never held the rest;
- reordering the cells reorders the result of every step that does not depend on order;
- ``collect()`` anywhere in a chain changes nothing;
- one file equals the same cells in several files and ``concat``.

Integers, flags, names and values made cell by cell are compared bit for bit. A statistic
over cells is a sum whose order follows the blocks of the store (R11 promises the same bits
on any number of threads, not in another store), so those are compared within the
``equivalence.*`` tolerances.
"""

# scanpy, pandas and scipy ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from collections.abc import Callable
from itertools import pairwise
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import Atlas, qc
from hypothesis import event, given
from hypothesis import strategies as st

pytest.importorskip("scanpy")

from anndata import AnnData
from parity import tolerance
from parity.generated import Recipe, recipes
from parity.matrices import paired
from property_settings import attempt, property_cases
from scipy.sparse.csgraph import connected_components
from test_properties import _same_bits  # pyright: ignore[reportPrivateUsage]


def _log(atlas: Atlas) -> Atlas:
    return atlas.normalize_total(1e4, into="normalized").log1p(
        layer="normalized", into="log"
    )


def _scaled(atlas: Atlas) -> Atlas:
    return _log(atlas).scale(layer="log", into="scaled", max_value=10)


#: What is compared: the steps up to a result that does not depend on the cells' order.
STEPS: dict[str, Callable[[Atlas], Atlas]] = {
    "metrics": lambda atlas: atlas.with_cells(
        total=qc.total_counts(), top=qc.percent_counts_in_top_features(3)
    ).with_features(mean=qc.feature_mean_counts(), n=qc.cells_detected()),
    "log": _log,
    "scaled": _scaled,
    "seurat": lambda atlas: _log(atlas).highly_variable_genes(layer="log"),
    "batches": lambda atlas: _log(atlas).highly_variable_genes(
        layer="log", batch_key="batch"
    ),
    "aggregate": lambda atlas: _log(atlas).aggregate("group", layer="log", how="mean"),
}


def _assert_frames(first: pl.DataFrame, second: pl.DataFrame) -> None:
    """The same columns; floats within ``equivalence.statistics``, the rest equal."""
    assert first.columns == second.columns
    limit = tolerance("equivalence.statistics")
    for name in first.columns:
        one, two = first[name], second[name]
        if one.dtype.is_float():
            assert one.is_null().to_list() == two.is_null().to_list(), name
            np.testing.assert_allclose(
                one.drop_nulls().to_numpy(),
                two.drop_nulls().to_numpy(),
                rtol=limit,
                atol=limit,
                err_msg=name,
            )
        elif isinstance(one.dtype, pl.Enum):
            assert one.to_list() == two.to_list(), name
        else:
            assert one.equals(two, check_dtypes=True), name


def _tables(atlas: Atlas) -> tuple[pl.DataFrame, pl.DataFrame]:
    """The cell table (without ``file``, the label :func:`_in_parts` adds) and the
    feature table."""
    cells = atlas.cells.to_polars()
    return cells.drop("file", strict=False), atlas.features.to_polars()


def _assert_same(first: Atlas, second: Atlas) -> None:
    """Both plans give the same tables and layers, the cells of ``second`` in the order of
    ``first``."""
    (cells, features), (others, other_features) = _tables(first), _tables(second)
    assert cells.height == others.height
    row_of = {name: row for row, name in enumerate(others["cell_id"].to_list())}
    order = [row_of[name] for name in cells["cell_id"].to_list()]
    _assert_frames(cells, others[order])
    _assert_frames(features, other_features)
    statistical = {"scaled"} | ({"log"} if "n_cells" in cells.columns else set())
    names = [layer["name"] for layer in first.schema()["layers"]]
    assert names == [layer["name"] for layer in second.schema()["layers"]]
    for name in names:
        one = first.layer(name).to_scipy()
        two = second.layer(name).to_scipy()[order]
        assert one.dtype == two.dtype
        # Of a value that uses a statistic over cells, one rounding of float32.
        limit = tolerance("equivalence.layer") if name in statistical else 0.0
        np.testing.assert_allclose(
            one.toarray(), two.toarray(), rtol=limit, atol=0, err_msg=name
        )


def _assert_same_analysis(first: Atlas, second: Atlas) -> None:
    """PCA, marker genes, and the neighbours in an embedding both hold already."""
    size = min(first.count_cells(), first.count_features())
    if size < 3:
        return
    row_of = {name: row for row, name in enumerate(second.cell_ids().to_list())}
    order = [row_of[name] for name in first.cell_ids().to_list()]
    # Every component, so the products of the embedding have one answer, whatever the
    # signs and the rotations of equal components.
    products: list[Any] = []
    for atlas, rows in ((first, slice(None)), (second, order)):
        plan = _log(atlas).pca(layer="log", n_components=size, seed=0, into="pca")
        embedding = plan.embedding("pca").to_numpy().astype(np.float64)[rows]
        products.append(embedding @ embedding.T)
    largest = np.abs(products[0]).max() or 1.0
    np.testing.assert_allclose(
        products[1] / largest, products[0] / largest, atol=tolerance("equivalence.pca")
    )
    for method in ("t-test", "wilcoxon"):
        frames = [
            attempt(
                lambda atlas=atlas, method=method: (
                    _log(atlas)
                    .rank_genes_groups("group", method=method, layer="log")
                    .collect()
                )
            )
            for atlas in (first, second)
        ]
        assert (frames[0] is None) == (frames[1] is None)
        if frames[0] is not None and frames[1] is not None:
            keys = ["group", "feature_id"]
            _assert_frames(frames[0].sort(keys), frames[1].sort(keys))
            event(f"ranked by {method}")
    if size < 5:
        return
    for metric in ("euclidean", "cosine"):
        graphs = [
            atlas.neighbors("points", n_neighbors=4, metric=metric)
            for atlas in (first, second)
        ]
        for name in ("distances", "connectivities"):
            one, two = (graph.graph(name).to_scipy() for graph in graphs)
            np.testing.assert_array_equal(
                one.toarray(), two[order][:, order].toarray(), err_msg=name
            )


def _start(adata: AnnData, folder: Path) -> Atlas:
    return _with_points(paired(adata, folder), adata)


def _with_points(atlas: Atlas, adata: AnnData) -> Atlas:
    """``atlas`` with the embedding ``points``, a place for each cell that depends on its
    name only."""
    points = [
        np.random.default_rng(int(name.removeprefix("cell"))).normal(size=3)
        for name in adata.obs_names
    ]
    values = np.array(points, np.float32).reshape(adata.n_obs, 3)
    return atlas.with_default_layer("counts").with_embedding("points", values)


def _assert_all_steps(first: Atlas, second: Atlas) -> None:
    for name, step in STEPS.items():
        # Collected, so that each plan runs once and not again for every table and layer.
        results = [
            attempt(lambda atlas=atlas, step=step: step(atlas).collect())
            for atlas in (first, second)
        ]
        assert (results[0] is None) == (results[1] is None), name
        if results[0] is not None and results[1] is not None:
            _assert_same(results[0], results[1])
            event(f"step {name}")
    _assert_same_analysis(first, second)


@property_cases(base_examples=3)
@given(recipe=recipes(), seed=st.integers(0, 2**32 - 1), share=st.floats(0.1, 1.0))
def test_filtered_first(
    tmp_path_factory: pytest.TempPathFactory, recipe: Recipe, seed: int, share: float
) -> None:
    folder, adata = tmp_path_factory.mktemp("filter"), recipe.build()
    rng = np.random.default_rng(seed)
    cells = rng.random(adata.n_obs) < share
    features = rng.random(adata.n_vars) < max(share, 0.5)
    adata.obs["kept"], adata.var["kept"] = cells, features
    atlas = _start(adata, folder / "all")
    late = atlas.filter(cytoplex.cell_column("kept")).filter(
        cytoplex.feature_column("kept")
    )
    _assert_all_steps(late, _start(adata[cells, features].copy(), folder / "part"))


@property_cases(base_examples=3)
@given(recipe=recipes(), seed=st.integers(0, 2**32 - 1))
def test_reordered_cells(
    tmp_path_factory: pytest.TempPathFactory, recipe: Recipe, seed: int
) -> None:
    folder, adata = tmp_path_factory.mktemp("order"), recipe.build()
    order = np.random.default_rng(seed).permutation(adata.n_obs)
    other = _start(adata[order].copy(), folder / "other")
    _assert_all_steps(_start(adata, folder / "one"), other)


@property_cases(base_examples=3)
@given(
    recipe=recipes(),
    cuts=st.lists(st.floats(0, 1), min_size=1, max_size=4),
)
def test_several_files(
    tmp_path_factory: pytest.TempPathFactory, recipe: Recipe, cuts: list[float]
) -> None:
    folder, adata = tmp_path_factory.mktemp("files"), recipe.build()
    whole = _start(adata, folder / "whole")
    _assert_all_steps(_in_parts(adata, cuts, folder), whole)


def _in_parts(adata: AnnData, cuts: list[float], folder: Path) -> Atlas:
    """``adata`` written as one file per part and joined again (a part may be empty)."""
    edges = [0, *sorted(int(cut * adata.n_obs) for cut in cuts), adata.n_obs]
    sources: list[Path] = []
    for number, (start, end) in enumerate(pairwise(edges)):
        sources.append(folder / f"part{number}.h5ad")
        adata[start:end].copy().write_h5ad(sources[-1])
    cytoplex.concat(sources, folder / "joined.cpx", label="file")
    return _with_points(cytoplex.scan(folder / "joined.cpx"), adata)


CHAIN: tuple[Callable[[Atlas], Atlas], ...] = (
    lambda atlas: atlas.filter(qc.features_detected() >= 1),
    lambda atlas: atlas.filter(qc.cells_detected() >= 2),
    lambda atlas: atlas.with_cells(total=qc.total_counts(layer="counts")),
    lambda atlas: atlas.normalize_total(layer="counts", into="normalized"),
    lambda atlas: atlas.log1p(layer="normalized", into="log"),
    lambda atlas: atlas.highly_variable_genes(layer="log", n_top_genes=5),
    lambda atlas: atlas.scale(layer="log", into="scaled"),
    lambda atlas: atlas.pca(layer="scaled", n_components=2, seed=1, into="pca"),
    lambda atlas: atlas.neighbors("pca", n_neighbors=4),
    lambda atlas: atlas.leiden(seed=2, into="leiden"),
    lambda atlas: atlas.umap(seed=3, n_epochs=5, into="umap"),
)
#: ``collect()`` before one of these steps comes between ``neighbors`` and ``umap``.
AFTER_NEIGHBORS = {9, 10}


def _umap_from_random(atlas: Atlas) -> Atlas:
    return atlas.umap(seed=3, n_epochs=5, into="umap", init="random")


def _in_many_pieces(atlas: Atlas) -> bool:
    """Whether ``umap`` needs the embedding behind the graph to place its pieces: more than
    two per dimension, of the edges it keeps (umap drops those below 1/500 of the largest)."""
    graph = atlas.graph("connectivities").to_scipy()
    if graph.nnz == 0:
        return graph.shape[0] > 4
    graph.data[graph.data < graph.data.max() / 500] = 0
    graph.eliminate_zeros()
    return connected_components(graph, directed=False, return_labels=False) > 4


@property_cases(base_examples=10)
@given(
    recipe=recipes(),
    steps=st.sets(st.integers(0, len(CHAIN)), min_size=1, max_size=4),
)
def test_collect_anywhere(
    tmp_path_factory: pytest.TempPathFactory, recipe: Recipe, steps: set[int]
) -> None:
    start = _start(recipe.build(), tmp_path_factory.mktemp("collect"))

    def run(collected: set[int], chain: tuple[Callable[[Atlas], Atlas], ...]) -> Atlas:
        atlas = start
        for number, step in enumerate(chain):
            if number in collected:
                atlas = atlas.collect().with_default_layer("counts")
            atlas = step(atlas)
        return atlas.collect()

    chain = CHAIN
    expected = attempt(lambda: run(set(), chain))
    if expected is not None and steps & AFTER_NEIGHBORS and _in_many_pieces(expected):
        # A stored graph does not know its embedding, so the spectral start differs
        # (deviations.md, "UMAP of a stored graph").
        chain = (*CHAIN[:-1], _umap_from_random)
        expected = attempt(lambda: run(set(), chain))
        event("many pieces")
    found = attempt(lambda: run(steps, chain))
    assert (expected is None) == (found is None)
    if expected is not None and found is not None:
        _same_bits(expected, found, same_plan=False)
        event("chain compared")


def test_across_cell_blocks(tmp_path: Path) -> None:
    """The four ways on 9000 cells, more than two blocks of 4096."""
    adata = Recipe(5, 9000, 40, 3.0, "fractional", ()).build()
    kept = np.random.default_rng(0).random(adata.n_obs) < 0.6
    adata.obs["kept"] = kept
    atlas = _start(adata, tmp_path / "whole")
    late = atlas.filter(cytoplex.cell_column("kept"))
    order = np.random.default_rng(1).permutation(adata.n_obs)
    pairs = (
        (late, _start(adata[kept].copy(), tmp_path / "kept")),
        (late, late.collect().with_default_layer("counts")),
        (atlas, _start(adata[order].copy(), tmp_path / "order")),
        (atlas, _in_parts(adata, [0.1, 0.5], tmp_path)),
    )
    for first, second in pairs:
        for name in ("scaled", "batches", "aggregate"):
            _assert_same(STEPS[name](first).collect(), STEPS[name](second).collect())
