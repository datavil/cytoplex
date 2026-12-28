"""Weighted nearest neighbours of two modalities against Seurat and muon (issue #62).

What it does: compare ``weighted_neighbors`` with ``FindMultiModalNeighbors`` of Seurat (run
once, its results stored by ``python -m fixtures.make_r_references``) on simulated embeddings
and on the RNA and protein PCA of a real CITE-seq sample, with the same formulas written out
in NumPy on more data, and with muon's ``pp.neighbors``. Then the rest of the step: UMAP and
Leiden on its graphs, a joint store saved with them, filters, threads, limits and errors.

What it does not: small awkward data (``test_edge_cases.py``).
"""

# scanpy, muon, pandas and scipy ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import warnings
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import pytest
from numpy.typing import NDArray
from polars.testing import assert_frame_equal

pytest.importorskip("muon")

from anndata import AnnData
from fixtures.make_r_references import Arrays, load_r_references
from fixtures.tutorial_samples import fetch_tutorial_samples
from parity import tolerance
from parity.matrices import paired
from scipy.sparse import csr_matrix

Values = NDArray[np.float64]
Embedding = NDArray[np.float32]


# --- Data --------------------------------------------------------------------------------


def simulated(n_cells: int = 400) -> tuple[Embedding, Embedding]:
    """Five groups of cells: the first two differ in the proteins alone, the next two in the
    RNA alone, the last in both. Every column has another spread, as in a PCA."""
    rng = np.random.default_rng(62)
    group = np.arange(n_cells) % 5
    pair = []
    for width, same in ((12, (0, 1)), (6, (2, 3))):
        centres = rng.normal(0, 3, (5, width))
        centres[same[1]] = centres[same[0]]
        spread = np.linspace(2, 0.5, width)
        values = (centres[group] + rng.normal(0, 1, (n_cells, width))) * spread
        pair.append(values.astype(np.float32))
    return pair[0], pair[1]


def _pca(values: Values, width: int) -> Embedding:
    left, singular, _ = np.linalg.svd(values - values.mean(axis=0), full_matrices=False)
    return np.asarray(left[:, :width] * singular[:width], dtype=np.float32)


def real(n_cells: int) -> tuple[Embedding, Embedding]:
    """The first cells of s1d1: 30 components of the RNA and 18 of the proteins, as many as
    Seurat's guide uses."""
    import scanpy as sc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adata: Any = sc.read_10x_h5(fetch_tutorial_samples()["s1d1"], gex_only=False)
    is_protein = (adata.var["feature_types"] == "Antibody Capture").to_numpy()
    genes = adata[:n_cells, ~is_protein].X.toarray().astype(np.float64)
    genes = np.log1p(genes / genes.sum(axis=1, keepdims=True) * 1e4)
    genes = genes[:, np.argsort(-genes.var(axis=0), kind="stable")[:2000]]
    proteins = adata[:n_cells, is_protein].X.toarray().astype(np.float64)
    mean = np.exp(np.log1p(proteins).mean(axis=1, keepdims=True))
    return _pca(genes, 30), _pca(np.log1p(proteins / mean), 18)


# --- Seurat's formulas -------------------------------------------------------------------


@dataclass
class Reference:
    """``FindMultiModalNeighbors`` with exact neighbours: a row per cell."""

    weights: Values
    neighbors: NDArray[np.intp]
    distances: Values
    shared: Values


def _seurat(
    pair: Sequence[Embedding], k: int = 20, n_candidates: int = 200
) -> Reference:
    """Its steps written out from the source of Seurat 6.0.1, on dense arrays."""
    n = len(pair[0])
    rows = np.arange(n)
    unit: list[Values] = []
    for given in pair:
        values = given.astype(np.float64)
        length = np.linalg.norm(values, axis=1, keepdims=True)
        # The search takes float32 values, as Seurat's does.
        scaled = np.divide(values, length, out=np.zeros_like(values), where=length > 0)
        unit.append(scaled.astype(np.float32).astype(np.float64))
    distance = [np.linalg.norm(x[:, None] - x[None], axis=2) for x in unit]
    ranked: list[NDArray[np.intp]] = []
    for matrix in distance:
        others = matrix.copy()
        others[rows, rows] = np.inf
        ranked.append(np.argsort(others, axis=1, kind="stable")[:, : n - 1])
    nearest = [d[rows, order[:, 0]] for d, order in zip(distance, ranked, strict=True)]
    imputed = [[x[order[:, : k - 1]].mean(axis=1) for order in ranked] for x in unit]
    scores, widths = [], []
    for own in range(2):
        shared = _jaccard(np.column_stack([rows, ranked[own][:, : k - 1]]))
        width = np.empty(n)
        for cell in rows:
            found = np.flatnonzero(shared[cell])
            value = shared[cell, found]
            few = min(k, len(found))
            taken = found[value <= np.sort(value)[few - 1]]
            away = np.maximum(distance[own][cell, taken] - nearest[own][cell], 0)
            width[cell] = np.sort(away)[::-1][:few].mean()
        widths.append(width)
        kernel = [
            _kernel(
                np.linalg.norm(unit[own] - imputed[own][by], axis=1) - nearest[own],
                width,
            )
            for by in (own, 1 - own)
        ]
        scores.append(np.clip(kernel[0] / (kernel[1] + 1e-4), 0, 200))
    difference = scores[1] - scores[0]
    weights = 1 / (1 + np.exp(np.column_stack([difference, -difference])))
    neighbors = np.empty((n, k), dtype=np.intp)
    distances = np.empty((n, k))
    for cell in rows:
        union = np.union1d(*(order[cell, : n_candidates - 1] for order in ranked))
        # 1 - similarity, which keeps differences that rounding beside a 1 would lose.
        unlike = np.zeros(len(union))
        for own in range(2):
            away = distance[own][cell, union] - nearest[own][cell]
            unlike += weights[cell, own] * _unlike(away, widths[own][cell])
        order = np.argsort(unlike, kind="stable")[:k]
        neighbors[cell] = union[order]
        distances[cell] = np.sqrt(np.clip(unlike[order] / 2, 0, 1))
    shared = _jaccard(neighbors)
    shared[shared < 1 / 15] = 0
    return Reference(weights, neighbors, distances, shared)


def _kernel(away: Values, width: Any) -> Values:
    return 1 - _unlike(away, width)


def _unlike(away: Values, width: Any) -> Values:
    """``1 - exp(-away / width)``, and its limit where a width is 0 (Seurat has ``NaN``)."""
    away, width = np.broadcast_arrays(np.maximum(away, 0), width)
    ratio = np.divide(away, width, out=np.full(away.shape, np.inf), where=width > 0)
    return np.where(away == 0, 0.0, -np.expm1(-ratio))


def _jaccard(neighbors: NDArray[np.intp]) -> Values:
    """The share of neighbours each two cells have in common (``ComputeSNN``)."""
    n, k = neighbors.shape
    member = np.zeros((n, n))
    member[np.arange(n)[:, None], neighbors] = 1
    common = member @ member.T
    return np.asarray(common / (2 * k - common))


# --- The step ----------------------------------------------------------------------------

BY_NAME = {"rna": "rna_pca", "protein": "protein_pca"}
Atlas = cytoplex.Atlas


def _atlas(pair: Sequence[Any], folder: Path) -> Atlas:
    """A store of as many cells, ``c0`` on, with the two embeddings added to its plan."""
    n = len(pair[0])
    adata = AnnData(csr_matrix(np.ones((n, 2), dtype=np.float32)))
    adata.obs_names = [f"c{row}" for row in range(n)]
    atlas = paired(adata, folder)
    for name, values in zip(BY_NAME.values(), pair, strict=True):
        atlas = atlas.with_embedding(name, values)
    return atlas


def _weights(atlas: Atlas, **options: Any) -> Values:
    names = ["rna_weight", "protein_weight"]
    return atlas.cells.to_polars(**options).select(names).to_numpy().astype(np.float64)


def _graph(atlas: Atlas, name: str, **options: Any) -> Any:
    return atlas.graph(name).to_scipy(**options).tocsr()


def _check(atlas: Atlas, expected: Reference) -> None:
    """The step's results are the reference's, neighbour by neighbour."""
    limit = tolerance("weighted_neighbors.values")
    n, k = expected.neighbors.shape
    np.testing.assert_allclose(_weights(atlas), expected.weights, rtol=0, atol=limit)
    distances = _graph(atlas, "distances")
    assert (np.diff(distances.indptr) == k).all()
    order = np.argsort(expected.neighbors, axis=1)
    np.testing.assert_array_equal(
        distances.indices.reshape(n, k),
        np.take_along_axis(expected.neighbors, order, 1),
    )
    # The square, (1 - similarity) / 2, is what both compute: the root of a value near 0
    # would show its rounding only.
    np.testing.assert_allclose(
        distances.data.reshape(n, k).astype(np.float64) ** 2,
        np.take_along_axis(expected.distances, order, 1) ** 2,
        rtol=0,
        atol=limit,
    )
    shared = expected.shared.copy()
    np.fill_diagonal(shared, 0)
    graph = _graph(atlas, "shared_neighbors")
    assert graph.nnz == np.count_nonzero(shared)
    np.testing.assert_allclose(graph.toarray(), shared, rtol=0, atol=limit)


def _stored(r: Arrays, data: str, search: str) -> tuple[list[Embedding], Any]:
    pair = [np.asarray(r[f"wnn/{data}/{name}"], np.float32) for name in BY_NAME]
    return pair, {
        part: r[f"r/wnn_{data}_{search}_{part}"]
        for part in ("weights", "neighbors", "distances", "shared")
        if f"r/wnn_{data}_{search}_{part}" in r
    }


# --- Against the references --------------------------------------------------------------


@pytest.fixture(scope="module")
def r() -> Arrays:
    return load_r_references()


@pytest.mark.parametrize("data", ["simulated", "real"])
def test_seurat(r: Arrays, tmp_path: Path, data: str) -> None:
    pair, stored = _stored(r, data, "exact")
    n = len(pair[0])
    shared = np.zeros((n, n))
    rows, columns, values = stored["shared"].T
    shared[rows.astype(int), columns.astype(int)] = values
    neighbors = stored["neighbors"].astype(np.intp)
    expected = Reference(stored["weights"], neighbors, stored["distances"], shared)
    _check(_atlas(pair, tmp_path).weighted_neighbors(BY_NAME), expected)


@pytest.mark.parametrize("data", ["simulated", "real"])
def test_seurat_with_its_approximate_search(
    r: Arrays, tmp_path: Path, data: str
) -> None:
    """Seurat as people run it misses some neighbours, so only most are the same."""
    pair, stored = _stored(r, data, "default")
    atlas = _atlas(pair, tmp_path).weighted_neighbors(BY_NAME)
    ours = _graph(atlas, "distances").indices.reshape(len(pair[0]), -1)
    both = [
        len(np.intersect1d(*rows))
        for rows in zip(ours, stored["neighbors"], strict=True)
    ]
    assert np.mean(both) / 20 >= tolerance("weighted_neighbors.default_overlap")
    apart = np.abs(_weights(atlas) - stored["weights"])
    assert np.median(apart) <= tolerance("weighted_neighbors.default_weights")


@pytest.mark.parametrize(
    ("n_cells", "k", "n_candidates"),
    [(300, 2, 3), (300, 5, 30), (300, 30, 60), (90, 20, 200), (21, 20, 200), (3, 2, 9)],
)
def test_the_formulas(tmp_path: Path, n_cells: int, k: int, n_candidates: int) -> None:
    pair = simulated(n_cells)
    # Cells without counts have a row of zeros in a PCA that is not centred.
    pair[0][1] = 0
    pair[1][2] = 0
    atlas = _atlas(pair, tmp_path).weighted_neighbors(
        BY_NAME, n_neighbors=k, n_candidates=n_candidates
    )
    _check(atlas, _seurat(pair, k, n_candidates))


def _muon_weights(pair: Sequence[Embedding]) -> Values:
    """The first modality's weights by muon's formula, with an exact search: the mean
    distance to the 20 cells with the fewest shared neighbours, ties to the farthest."""
    n = len(pair[0])
    rows = np.arange(n)
    unit = [values / np.linalg.norm(values, axis=1, keepdims=True) for values in pair]
    distance = [np.linalg.norm(x[:, None] - x[None], axis=2) for x in unit]
    ranked = [np.argsort(d + np.diag([np.inf] * n), axis=1)[:, :19] for d in distance]
    scores: list[Values] = []
    for own in range(2):
        shared = _jaccard(ranked[own])
        nearest = distance[own][rows, ranked[own][:, 0]]
        width = np.empty(n)
        for cell in rows:
            away = distance[own][cell]
            order = np.lexsort((-away, shared[cell]))
            width[cell] = away[order[shared[cell, order] > 0][:20]].mean()
        kernel = [
            _kernel(
                np.linalg.norm(unit[own] - unit[own][ranked[by]].mean(axis=1), axis=1)
                - nearest,
                width - nearest,
            )
            for by in (own, 1 - own)
        ]
        scores.append(kernel[0] / (kernel[1] + 1e-4))
    return np.asarray(1 / (1 + np.exp(np.clip(scores[1] - scores[0], -700, 700))))


def test_muon(tmp_path: Path) -> None:
    """muon's formula gives almost the same weights. What muon itself gives is further off:
    it searches for the cells that make its bandwidth approximately, and misses many."""
    import scanpy as sc
    from mudata import MuData

    muon: Any = pytest.importorskip("muon")
    pair = real(1500)
    parts: dict[str, Any] = {}
    for name, values in zip(BY_NAME, pair, strict=True):
        part = AnnData(csr_matrix((len(values), 1), dtype=np.float32))
        part.obs_names = [f"c{row}" for row in range(len(values))]
        length = np.linalg.norm(values, axis=1, keepdims=True)
        part.obsm["X_pca"] = values / length
        sc.pp.neighbors(part, n_neighbors=20, use_rep="X_pca")
        parts[name] = part
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        both: Any = MuData(parts)
        muon.pp.neighbors(both, n_neighbors=20, random_state=0)
    theirs: Any = csr_matrix(both.obsp["distances"])
    atlas = _atlas(pair, tmp_path).weighted_neighbors(BY_NAME)
    ours = _graph(atlas, "distances")
    n = len(pair[0])
    same = [
        len(np.intersect1d(ours[row].indices, theirs[row].indices))
        / len(theirs[row].indices)
        for row in range(n)
    ]
    assert np.mean(same) >= tolerance("weighted_neighbors.muon_overlap")
    correlation = float(np.corrcoef(_muon_weights(pair), _weights(atlas)[:, 0])[0, 1])
    assert correlation >= tolerance("weighted_neighbors.muon_weights")


# --- What the graph is for ---------------------------------------------------------------


def _agreement(labels: Any, truth: Any) -> float:
    from sklearn.metrics import adjusted_rand_score

    return float(adjusted_rand_score(truth, labels))


@pytest.mark.parametrize("graph", ["connectivities", "shared_neighbors"])
def test_leiden_finds_what_neither_modality_shows_alone(
    tmp_path: Path, graph: str
) -> None:
    pair = simulated(600)
    truth = np.arange(600) % 5
    atlas = _atlas(pair, tmp_path)
    joint = atlas.weighted_neighbors(BY_NAME).leiden(graph=graph, seed=0)
    assert _agreement(joint.cells.to_polars()["leiden"], truth) > 0.99
    for embedding in BY_NAME.values():
        alone = atlas.neighbors(embedding).leiden(seed=0)
        assert _agreement(alone.cells.to_polars()["leiden"], truth) < 0.9


def test_weights_follow_the_modality_that_tells_a_group_apart(tmp_path: Path) -> None:
    # Noise in the RNA for every cell: only the proteins say anything.
    rna = np.random.default_rng(1).normal(size=(500, 12)).astype(np.float32)
    atlas = _atlas((rna, simulated(500)[1]), tmp_path).weighted_neighbors(BY_NAME)
    weights = _weights(atlas)
    assert np.median(weights[:, 1]) > 0.6
    np.testing.assert_allclose(weights.sum(axis=1), 1, atol=1e-6)


def test_umap_keeps_the_groups_apart(tmp_path: Path) -> None:
    from sklearn.metrics import silhouette_score

    for graph in ("connectivities", "shared_neighbors"):
        atlas = _atlas(simulated(600), tmp_path / graph).weighted_neighbors(BY_NAME)
        layout = atlas.umap(graph=graph, seed=0).embedding("X_umap").to_numpy()
        assert np.isfinite(layout).all()
        assert silhouette_score(layout, np.arange(600) % 5) > 0.5
        diffusion = atlas.diffmap(graph=graph, n_components=5, seed=0)
        assert np.isfinite(diffusion.embedding("X_diffmap").to_numpy()).all()


def test_connectivities_are_those_of_umap(tmp_path: Path) -> None:
    """scanpy's weights on the same distances, which `neighbors` uses too."""
    from umap.umap_ import fuzzy_simplicial_set

    n = 300
    atlas = _atlas(simulated(n), tmp_path).weighted_neighbors(BY_NAME, n_neighbors=10)
    distances = _graph(atlas, "distances")
    order = np.argsort(distances.data.reshape(n, 10), axis=1, kind="stable")
    ranked = np.take_along_axis(distances.data.reshape(n, 10), order, 1)
    indices = np.take_along_axis(distances.indices.reshape(n, 10), order, 1)
    expected = fuzzy_simplicial_set(
        csr_matrix((n, 1)),
        11,
        None,
        None,
        knn_indices=np.column_stack([np.arange(n), indices]),
        knn_dists=np.column_stack([np.zeros(n, np.float32), ranked]),
    )[0]
    ours = _graph(atlas, "connectivities").toarray()
    np.testing.assert_allclose(ours, expected.toarray(), atol=1e-5)


# --- Saving, filters and runs ------------------------------------------------------------


def test_saved_at_the_joint_level(tmp_path: Path) -> None:
    pair = simulated(120)
    plans = {
        name: _atlas(pair, tmp_path / name).pca(
            layer="counts", n_components=1, seed=0, into="own"
        )
        for name in BY_NAME
    }
    cytoplex.sink_modalities(plans, tmp_path / "clean.cpx", cells="shared")
    clean = cytoplex.scan(tmp_path / "clean.cpx")
    joint = clean
    for name, embedding in BY_NAME.items():
        values = clean.modality(name).embedding(embedding).to_numpy()
        joint = joint.with_embedding(embedding, values)
    joint = joint.weighted_neighbors(BY_NAME, n_neighbors=8).leiden(seed=0).umap(seed=0)
    joint.sink_zarr(tmp_path / "joint.cpx")
    saved = cytoplex.scan(tmp_path / "joint.cpx")
    assert saved.modalities == ["rna", "protein"]
    assert saved.graphs == ["connectivities", "distances", "shared_neighbors"]
    assert_frame_equal(saved.cells.to_polars(), joint.cells.to_polars())
    assert {"rna_weight", "protein_weight", "leiden"} <= set(
        saved.cells.to_polars().columns
    )
    for name in saved.graphs:
        assert (_graph(saved, name) != _graph(joint, name)).nnz == 0
    expected = _seurat(pair, 8)
    _check(saved, expected)
    # A step on the saved graph.
    again = saved.leiden(graph="shared_neighbors", seed=0, into="again")
    assert "again" in again.cells.to_polars().columns
    joint.sink_h5mu(tmp_path / "joint.h5mu", layer="counts")
    import mudata

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        read: Any = mudata.read_h5mu(tmp_path / "joint.h5mu")
    assert set(read.obsp) >= {"connectivities", "distances", "shared_neighbors"}
    np.testing.assert_array_equal(read.obs["rna_weight"], _weights(saved)[:, 0])


def test_only_the_cells_that_reach_the_step_count(tmp_path: Path) -> None:
    pair = simulated(200)
    atlas = _atlas(pair, tmp_path)
    kept = np.flatnonzero(np.arange(200) % 3 != 0)
    names = [f"c{row}" for row in kept]
    expected = _seurat([values[kept] for values in pair], 10)
    before = atlas.filter(cytoplex.cell_column("cell_id").is_in(names))
    _check(before.weighted_neighbors(BY_NAME, n_neighbors=10), expected)
    # One embedding from before the change of cells and one from after it.
    taken = (
        atlas.take_cells(names)
        .with_embedding("protein_pca", pair[1][kept])
        .weighted_neighbors(BY_NAME, n_neighbors=10)
    )
    _check(taken, expected)
    # The weights are columns a later step reads.
    heavy = atlas.weighted_neighbors(BY_NAME, n_neighbors=10)
    heavy = heavy.filter(cytoplex.col("rna_weight") > 0.5).leiden(seed=0)
    assert (heavy.cells.to_polars()["rna_weight"] > 0.5).all()
    # A filter after it keeps the weights and the edges between the cells left.
    whole = atlas.weighted_neighbors(BY_NAME, n_neighbors=10)
    after = whole.filter(cytoplex.cell_column("cell_id").is_in(names))
    np.testing.assert_array_equal(_weights(after), _weights(whole)[kept])
    edges = _graph(whole, "shared_neighbors")[kept][:, kept]
    assert (_graph(after, "shared_neighbors") != edges).nnz == 0


def test_the_same_bits_on_any_number_of_threads(tmp_path: Path) -> None:
    # More cells than one window of candidates.
    atlas = _atlas(simulated(5000), tmp_path).weighted_neighbors(BY_NAME)
    one, eight = _weights(atlas, threads=1), _weights(atlas, threads=8)
    np.testing.assert_array_equal(one, eight)
    for name in atlas.graphs:
        left, right = (_graph(atlas, name, threads=n) for n in (1, 8))
        np.testing.assert_array_equal(left.indptr, right.indptr)
        np.testing.assert_array_equal(left.indices, right.indices)
        np.testing.assert_array_equal(left.data, right.data)


def test_float64_and_large_values(tmp_path: Path) -> None:
    pair = simulated(100)
    expected = _seurat(pair, 5)
    wide = [values.astype(np.float64) * 1e200 for values in pair]
    _check(
        _atlas(wide, tmp_path / "wide").weighted_neighbors(BY_NAME, n_neighbors=5),
        expected,
    )


def test_names_and_a_second_graph(tmp_path: Path) -> None:
    atlas = _atlas(simulated(60), tmp_path)
    both = atlas.neighbors("rna_pca", n_neighbors=5).weighted_neighbors(
        BY_NAME, n_neighbors=5, into="wnn"
    )
    names = ["distances", "connectivities", "shared_neighbors"]
    assert set(both.graphs) == {*names[:2], *(f"wnn_{name}" for name in names)}
    assert {"wnn_rna_weight", "wnn_protein_weight"} <= set(
        both.cells.to_polars().columns
    )
    alone = atlas.weighted_neighbors(BY_NAME, n_neighbors=5)
    assert (_graph(both, "wnn_distances") != _graph(alone, "distances")).nnz == 0
    # The order of the modalities changes the order of the columns, not the graph.
    turned = atlas.weighted_neighbors(
        {"protein": "protein_pca", "rna": "rna_pca"}, n_neighbors=5
    )
    np.testing.assert_array_equal(_weights(turned), _weights(alone))
    assert (_graph(turned, "distances") != _graph(alone, "distances")).nnz == 0


def test_a_plan_saved_as_json(tmp_path: Path) -> None:
    atlas = _atlas(simulated(60), tmp_path / "a")
    atlas.sink_zarr(tmp_path / "with.cpx")
    plan = cytoplex.scan(tmp_path / "with.cpx").weighted_neighbors(
        BY_NAME, n_neighbors=5, n_candidates=20, into="j"
    )
    again = cytoplex.from_json(plan.to_json())
    assert again.explain() == plan.explain()
    assert (_graph(again, "j_distances") != _graph(plan, "j_distances")).nnz == 0


def test_a_memory_limit(tmp_path: Path) -> None:
    atlas = _atlas(simulated(400), tmp_path).weighted_neighbors(BY_NAME)
    with pytest.raises(cytoplex.CytoplexError, match="CP-E401"):
        atlas.collect(memory_limit=1_000_000)
    atlas.collect(memory_limit=2_000_000_000)


# --- Errors ------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("embeddings", "options", "code", "problem"),
    [
        ({"rna": "rna_pca"}, {}, "CP-E215", "names 1 modalities"),
        ({**BY_NAME, "atac": "rna_pca"}, {}, "CP-E215", "names 3 modalities"),
        ({"rna": "rna_pca", "b": "rna_pca"}, {}, "CP-E215", "the same embedding"),
        ({"rna": "rna_pca", "b": "none"}, {}, "CP-E109", "none"),
        ({"rna": "rna_pca", "b": 1}, {}, "CP-E215", "not both str"),
        (["rna_pca", "protein_pca"], {}, "CP-E215", "not a mapping"),
        ({"": "rna_pca", "b": "protein_pca"}, {}, "CP-E215", "empty name"),
        (BY_NAME, {"n_neighbors": 1}, "CP-E215", "n_neighbors"),
        (BY_NAME, {"n_neighbors": 2.5}, "CP-E215", "n_neighbors"),
        (BY_NAME, {"n_neighbors": 200}, "CP-E215", "n_candidates"),
        (BY_NAME, {"n_candidates": 20}, "CP-E215", "n_candidates"),
        (BY_NAME, {"into": "a/b"}, "CP-E215", "a/b"),
    ],
)
def test_refused_when_planned(
    tmp_path: Path, embeddings: Any, options: dict[str, Any], code: str, problem: str
) -> None:
    atlas = _atlas(simulated(30), tmp_path)
    with pytest.raises(cytoplex.CytoplexError, match=problem) as raised:
        atlas.weighted_neighbors(embeddings, **options)
    assert raised.value.code == code


def test_refused_when_run(tmp_path: Path) -> None:
    def problem(pair: Sequence[Any], name: str, **options: Any) -> str:
        plan = _atlas(pair, tmp_path / name).weighted_neighbors(BY_NAME, **options)
        with pytest.raises(cytoplex.CytoplexError) as raised:
            plan.collect()
        assert raised.value.code == "CP-E215"
        return str(raised.value)

    assert "20 cells reach the step" in problem(simulated(20), "few")
    one = np.random.default_rng(0).normal(size=(60, 1))
    with pytest.raises(cytoplex.CytoplexError, match="one component"):
        _atlas((one, simulated(60)[1]), tmp_path / "narrow").weighted_neighbors(BY_NAME)


def test_umap_refuses_the_distances(tmp_path: Path) -> None:
    plan = _atlas(simulated(30), tmp_path).weighted_neighbors(BY_NAME, n_neighbors=5)
    with pytest.raises(cytoplex.CytoplexError, match="CP-E215") as raised:
        plan.umap(graph="distances", seed=0).collect()
    assert "distances graph" in str(raised.value)


def test_identical_cells(tmp_path: Path) -> None:
    """A few are neighbours at distance 0; too many would make a graph of all pairs."""
    pair = simulated(100)
    for values in pair:
        values[10:22] = values[10]
    atlas = _atlas(pair, tmp_path / "some").weighted_neighbors(BY_NAME, n_neighbors=6)
    distances = _graph(atlas, "distances").toarray()
    np.testing.assert_array_equal(distances[10:22, 10:22], 0)
    # Among equals the first cells, never the cell itself.
    assert _graph(atlas, "distances")[10].indices.tolist() == [*range(11, 17)]
    assert _graph(atlas, "distances")[21].indices.tolist() == [*range(10, 16)]
    crowded = [np.repeat(values[:1], 2500, axis=0) for values in pair]
    plan = _atlas(crowded, tmp_path / "all").weighted_neighbors(BY_NAME, n_neighbors=6)
    with pytest.raises(cytoplex.CytoplexError, match="the same few neighbours"):
        plan.collect()
