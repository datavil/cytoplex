"""``tsne`` (issue #43) against scanpy's ``tl.tsne``, which runs scikit-learn's.

Layouts are not comparable point for point, so what is compared on the same embedding is
their quality: the Kullback-Leibler divergence t-SNE minimises, computed here exactly from
scikit-learn's joint probabilities for both, and the trustworthiness of the
neighbourhoods. Then what has no reference: a cell filter before and after the step, a
layout read back, rows of the same values, three dimensions, the metric and the start, the
same bits at any thread count (R11), refused arguments, and the memory estimate.
"""

# scipy, scanpy, scikit-learn and anndata ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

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
manifold: Any = pytest.importorskip("sklearn.manifold")

from fixtures.interop import to_anndata


@pytest.fixture(scope="module")
def pbmc(tmp_path_factory: pytest.TempPathFactory) -> _cytoplex.Atlas:
    """pbmc3k with its PCA, computed once."""
    source = tmp_path_factory.mktemp("tsne") / "source.h5ad"
    to_anndata(load_fixture("pbmc3k")).write_h5ad(source)
    return (
        cytoplex.scan(source)
        .with_default_layer("counts")
        .normalize_total(1e4)
        .log1p()
        .pca(n_components=30, seed=0)
        .collect()
    )


@pytest.fixture(scope="module")
def clumps(tmp_path_factory: pytest.TempPathFactory) -> _cytoplex.Atlas:
    """300 cells in three far clumps in 5 dimensions; the first 20 cells are equal."""
    draws = np.random.default_rng(5)
    points = draws.normal(size=(300, 5)) + 30.0 * np.eye(5)[np.arange(300) % 3]
    points[:20] = points[0]
    adata = ad.AnnData(np.ones((300, 2), dtype=np.float32))
    adata.obs_names = [f"c{index}" for index in range(300)]
    adata.obsm["points"] = points.astype(np.float32)
    adata.obsm["holes"] = adata.obsm["points"].copy()
    adata.obsm["holes"][7, 1] = np.nan
    source = tmp_path_factory.mktemp("clumps") / "clumps.h5ad"
    adata.write_h5ad(source)
    return cytoplex.scan(source).collect()


def _layout(atlas: _cytoplex.Atlas, name: str = "X_tsne") -> NDArray[Any]:
    return atlas.embedding(name).to_numpy()


def _divergence(embedding: NDArray[Any], layout: NDArray[Any]) -> float:
    """The divergence of ``layout``, exact but for the neighbours ``p`` leaves out."""
    from sklearn.manifold._t_sne import _joint_probabilities_nn
    from sklearn.neighbors import NearestNeighbors

    search: Any = NearestNeighbors(n_neighbors=91).fit(embedding)
    squared: Any = search.kneighbors_graph(mode="distance")
    squared.data **= 2
    probabilities: Any = _joint_probabilities_nn(squared, 30.0, 0)
    joint = probabilities.tocoo()
    positions = layout.astype(np.float64)
    norms = (positions**2).sum(axis=1)
    q = 1 / (1 + norms[:, None] + norms[None, :] - 2 * positions @ positions.T)
    np.fill_diagonal(q, 0)
    found = q[joint.row, joint.col] / q.sum()
    kept = joint.data > 0
    return float((joint.data[kept] * np.log(joint.data[kept] / found[kept])).sum())


def test_the_layout_is_as_good_as_scanpys_on_pbmc3k(pbmc: _cytoplex.Atlas) -> None:
    embedding = pbmc.embedding("X_pca").to_numpy()
    adata = ad.AnnData(np.zeros((len(embedding), 1), dtype=np.float32))
    adata.obsm["X_pca"] = embedding
    sc.tl.tsne(adata, use_rep="X_pca", random_state=0)
    theirs = adata.obsm["X_tsne"]
    bound = _divergence(embedding, theirs) + tolerance("tsne.divergence_margin")
    trust = [
        manifold.trustworthiness(embedding, theirs, n_neighbors=k) for k in (5, 15)
    ]
    for seed in (0, 1):
        ours = _layout(pbmc.tsne(seed=seed))
        assert ours.dtype == np.float32
        assert ours.shape == theirs.shape == (2700, 2)
        divergence = _divergence(embedding, ours)
        found = [
            manifold.trustworthiness(embedding, ours, n_neighbors=k) for k in (5, 15)
        ]
        print(f"seed {seed}: {divergence:.4f} (at most {bound:.4f}); {found} {trust}")
        assert divergence <= bound
        for own, other in zip(found, trust, strict=True):
            assert own >= other - tolerance("tsne.trustworthiness_margin")


def _separate(layout: NDArray[Any], clump: NDArray[Any]) -> bool:
    """Whether every cell's nearest other cell is of its own clump."""
    apart = np.linalg.norm(layout[:, None] - layout[None], axis=2)
    np.fill_diagonal(apart, np.inf)
    return bool((clump[apart.argmin(axis=1)] == clump).all())


def test_every_variant_separates_the_clumps(clumps: _cytoplex.Atlas) -> None:
    clump = np.arange(300) % 3
    clump[:20] = 0
    variants: list[dict[str, Any]] = [
        {},
        {"n_components": 3},
        {"init": "random"},
        {"metric": "cosine"},
        {"search": "approximate"},
        {"learning_rate": 200, "early_exaggeration": 4, "n_epochs": 500},
        {"perplexity": 5},
    ]
    layouts: list[NDArray[Any]] = []
    for variant in variants:
        found = _layout(clumps.tsne("points", seed=0, **variant))
        assert found.shape == (300, variant.get("n_components", 2)), variant
        assert np.isfinite(found).all(), variant
        # The layout is centred.
        assert np.abs(found.mean(axis=0)).max() < 1e-3, variant
        assert _separate(found[20:], clump[20:]), variant
        layouts.append(found)
    # Each argument changes the layout, but for the search: with this few cells the
    # approximate one looks at all of them.
    for variant, found in zip(variants[1:], layouts[1:], strict=True):
        if "search" not in variant and found.shape == layouts[0].shape:
            assert not np.array_equal(found, layouts[0]), variant


def test_a_filter_before_and_after(clumps: _cytoplex.Atlas) -> None:
    kept = ~cell_column("cell_id").str.ends_with("3")
    # Before: the layout of the kept cells alone, as of a collected atlas.
    before = _layout(clumps.filter(kept).tsne("points", seed=0))
    apart = _layout(clumps.filter(kept).collect().tsne("points", seed=0))
    np.testing.assert_array_equal(before, apart)
    assert len(before) == 270
    # After: the layout of every cell.
    whole = _layout(clumps.tsne("points", seed=0))
    after = _layout(clumps.tsne("points", seed=0).filter(kept))
    np.testing.assert_array_equal(after, whole[np.arange(300) % 10 != 3])


def test_the_layout_is_read_back_and_used(
    clumps: _cytoplex.Atlas, tmp_path: Path
) -> None:
    plan = clumps.tsne("points", into="layout", seed=0)
    direct = _layout(plan, "layout")
    plan.sink_zarr(tmp_path / "out.cpx")
    stored = cytoplex.scan(tmp_path / "out.cpx")
    np.testing.assert_array_equal(_layout(stored, "layout"), direct)
    np.testing.assert_array_equal(plan.to_anndata().obsm["X_layout"], direct)
    # A later step reads it, from the plan and from the store.
    graphs: list[Any] = [
        atlas.neighbors("layout", n_neighbors=5).graph("distances").to_scipy()
        for atlas in (plan, stored)
    ]
    assert abs(graphs[0] - graphs[1]).nnz == 0


def test_the_default_embedding_is_the_latest_pca(pbmc: _cytoplex.Atlas) -> None:
    assert 'TSNE "X_pca" -> "X_tsne"' in str(pbmc.tsne(seed=0))
    # A step after it still takes the PCA, not the layout.
    assert 'NEIGHBORS "X_pca"' in str(pbmc.tsne(seed=0).neighbors())


def test_the_same_bits_at_any_thread_count(pbmc: _cytoplex.Atlas) -> None:
    for n_components in (2, 3):
        plan = pbmc.tsne(seed=3, n_components=n_components, n_epochs=300)
        layouts = [plan.embedding("X_tsne").to_numpy(threads=n) for n in (1, 5)]
        np.testing.assert_array_equal(layouts[0], layouts[1])
    other = pbmc.tsne(seed=4, n_components=3, n_epochs=300)
    assert not np.array_equal(_layout(other), layouts[0])


def test_wrong_arguments_are_refused(clumps: _cytoplex.Atlas) -> None:
    refused: list[dict[str, Any]] = [
        {"n_components": 1},
        {"n_components": 4},
        {"n_components": 2.0},
        {"perplexity": 0.5},
        {"perplexity": float("nan")},
        {"early_exaggeration": 0.5},
        {"learning_rate": 0},
        {"learning_rate": 1e200},
        {"learning_rate": "auto"},
        {"n_epochs": 249},
        {"metric": "manhattan"},
        {"search": "fast"},
        {"init": "spectral"},
        {"seed": -1},
    ]
    for arguments in refused:
        given: dict[str, Any] = {"seed": 0, **arguments}
        with pytest.raises(cytoplex.errors.PlanError, match="tsne") as raised:
            clumps.tsne("points", **given)
        assert raised.value.code == "CP-E215", arguments
    with pytest.raises(cytoplex.errors.PlanError) as raised:
        clumps.tsne(seed=0)  # No pca, and no X_pca.
    assert raised.value.code == "CP-E215"
    with pytest.raises(cytoplex.errors.MissingMemberError) as missing:
        clumps.tsne("nothing", seed=0)
    assert missing.value.code == "CP-E109"


def test_what_only_the_run_can_refuse(clumps: _cytoplex.Atlas) -> None:
    few = clumps.take_cells([f"c{index}" for index in range(30)])
    for atlas, problem in (
        (few.tsne("points", seed=0), "30 cells reach the step"),
        (clumps.tsne("holes", seed=0), "row 7, component 1 is NaN"),
    ):
        with pytest.raises(cytoplex.errors.PlanError, match=problem) as raised:
            atlas.collect()
        assert raised.value.code == "CP-E215"
    # One cell more than the perplexity is enough.
    enough = clumps.take_cells([f"c{index}" for index in range(31)])
    assert np.isfinite(_layout(enough.tsne("points", seed=0))).all()


def test_the_estimate_counts_the_neighbours(tmp_path: Path) -> None:
    """56 bytes for each of the 3 perplexity + 1 neighbours of a cell."""
    adata = ad.AnnData(np.ones((20_000, 1), dtype=np.float32))
    adata.obsm["X_pca"] = np.zeros((20_000, 2), dtype=np.float32)
    adata.write_h5ad(tmp_path / "many.h5ad")
    atlas = cytoplex.scan(tmp_path / "many.h5ad")
    few = atlas.tsne(seed=0, perplexity=100).estimate()["peak_memory"]
    plan = atlas.tsne(seed=0, perplexity=200)
    assert plan.estimate()["peak_memory"] - few >= 20_000 * 56 * 300
    with pytest.raises(cytoplex.errors.MemoryLimitError) as raised:
        plan.collect(memory_limit=500_000_000)
    assert raised.value.code == "CP-E401"
