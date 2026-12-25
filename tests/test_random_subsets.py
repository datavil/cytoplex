"""``sample`` and ``downsample_counts`` against scanpy (issue #86).

What it does: check how many cells and counts are kept (per cell, over the matrix, of each
group) on the matrices of :mod:`parity.matrices` and on pbmc3k as scanpy's ``pp.sample`` and
``pp.downsample_counts`` keep them; compare the counts drawn from one cell with scanpy's over
many seeds and with the exact multivariate hypergeometric moments; check that the same seed
gives the same bits on any number of threads, and what is refused.

What it does not: compare single draws with scanpy, whose random stream is another one
(deviations.md).
"""

# scanpy, pandas and scipy ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from collections import Counter
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import pytest
from cytoplex import cell_column, qc

pytest.importorskip("scanpy")

import scanpy as sc
from anndata import AnnData
from fixtures.interop import to_anndata
from fixtures.registry import load_fixture
from numpy.typing import NDArray
from parity.matrices import COUNT_MATRICES, MatrixName, make_matrix, paired
from parity.side_by_side import to_dense
from scipy.sparse import csr_matrix
from scipy.stats import multivariate_hypergeom


def _drawn(atlas: cytoplex.Atlas, **options: Any) -> NDArray[np.int64]:
    drawn = atlas.downsample_counts(layer="counts", seed=1, **options)
    return drawn.layer("downsampled").to_scipy().toarray().astype(np.int64)


def _cells(atlas: cytoplex.Atlas) -> list[str]:
    return atlas.pull("cell_id").to_list()


@pytest.fixture(scope="module")
def groups(tmp_path_factory: pytest.TempPathFactory) -> cytoplex.Atlas:
    """9,000 cells in three cell blocks: 8,000 of "a", 990 of "b" and 10 of "c"."""
    counts = np.random.default_rng(3).poisson(2.0, (9_000, 12)).astype(np.float32)
    adata = AnnData(csr_matrix(counts))
    label = np.repeat(["a", "b", "c"], [8_000, 990, 10])
    adata.obs["kind"] = np.random.default_rng(4).permutation(label)
    adata.obs["gap"] = [None, *["x"] * 8_999]
    return paired(adata, tmp_path_factory.mktemp("groups"))


@pytest.mark.parametrize("name", COUNT_MATRICES)
def test_as_many_counts_are_kept_as_scanpy_keeps(
    name: MatrixName, tmp_path: Path
) -> None:
    adata = make_matrix(name)
    atlas = paired(adata, tmp_path / "input")
    if name == "fractional":
        for target in ({"counts_per_cell": 5}, {"total_counts": 5}):
            with pytest.raises(cytoplex.PlanError, match="not a count"):
                _drawn(atlas, **target)
        return
    counts = to_dense(adata.X).astype(np.int64)
    totals = counts.sum(axis=1)
    middle = max(int(np.median(totals)), 1)
    for target in (1, middle, int(totals.max()) + 1):
        drawn = _drawn(atlas, counts_per_cell=target)
        assert (drawn <= counts).all()
        theirs = AnnData(csr_matrix(counts))
        sc.pp.downsample_counts(theirs, counts_per_cell=target)
        assert (drawn.sum(axis=1) == to_dense(theirs.X).sum(axis=1)).all()
    for target in (1, max(int(totals.sum()) // 3, 1), int(totals.sum()) + 1):
        drawn = _drawn(atlas, total_counts=target)
        assert (drawn <= counts).all()
        assert drawn.sum() == min(target, totals.sum())


def test_counts_are_drawn_as_scanpy_draws_them(tmp_path: Path) -> None:
    """The mean and the covariance of the counts one cell keeps, over 4,000 equal cells here
    and 4,000 seeds in scanpy, which draws equal cells alike."""
    cell = np.array([1, 2, 5, 40, 300, 0, 900])
    times, target = 4_000, 150
    adata = AnnData(csr_matrix(np.tile(cell, (times, 1)).astype(np.float32)))
    atlas = paired(adata, tmp_path / "input")
    exact = multivariate_hypergeom(cell, target)
    error = np.sqrt(np.diag(exact.cov()) / times)
    theirs = np.empty((times, len(cell)))
    for seed in range(times):
        one = AnnData(csr_matrix(cell[None].astype(np.float32)))
        sc.pp.downsample_counts(one, counts_per_cell=target, random_state=seed)
        theirs[seed] = to_dense(one.X)[0]
    ours = _drawn(atlas, counts_per_cell=target)
    shared = _drawn(atlas, total_counts=target * times)
    for drawn in (ours, theirs, shared):
        # Five standard errors.
        assert (np.abs(drawn.mean(axis=0) - exact.mean()) <= 5 * error + 1e-9).all()
    for drawn in (ours, theirs):
        spread = np.cov(drawn.T)
        assert np.abs(spread - exact.cov()).max() < 0.12 * exact.cov().max()
    # scanpy draws equal cells alike.
    assert len(np.unique(ours, axis=0)) > times / 5
    # Sharing out a total lets the depth of the cells vary.
    assert shared.sum() == target * times
    depth = shared.sum(axis=1)
    population = int(cell.sum()) * times
    share = target / cell.sum()
    variance = cell.sum() * share * (1 - share) * (population - cell.sum()) / population
    assert depth.var() == pytest.approx(variance, rel=0.12)


def test_sample_keeps_as_many_cells_as_scanpy(groups: cytoplex.Atlas) -> None:
    adata = groups.to_anndata()
    choices: list[dict[str, Any]] = [{"n": 700}, {"fraction": 0.123}, {"fraction": 1.0}]
    for options in choices:
        theirs = sc.pp.sample(adata, copy=True, rng=0, **options)
        kept = groups.sample(**options, seed=0)
        assert kept.count_cells() == theirs.n_obs
        ids = _cells(kept)
        # In the store's order, each once.
        assert ids == [cell for cell in _cells(groups) if cell in set(ids)]


def test_sample_draws_from_each_group(groups: cytoplex.Atlas) -> None:
    def sizes(atlas: cytoplex.Atlas) -> dict[str, int]:
        return dict(Counter(atlas.pull("meta:kind").to_list()))

    assert sizes(groups.sample(50, by="kind", seed=0)) == {"a": 50, "b": 50, "c": 10}
    shares = groups.sample(fraction=0.25, by="kind", seed=0)
    assert sizes(shares) == {"a": 2_000, "b": 247, "c": 2}
    # Of the cells that reach the step, and of a column the plan computes.
    few = groups.filter(cell_column("kind") != "a").sample(20, by="kind", seed=0)
    assert sizes(few) == {"b": 20, "c": 10}
    deep = groups.with_cells(deep=qc.total_counts(layer="counts") > 24)
    halves = deep.sample(30, by="deep", seed=0).pull("meta:deep").to_list()
    assert Counter(halves) == {True: 30, False: 30}


def test_every_cell_is_as_likely_to_be_drawn(groups: cytoplex.Atlas) -> None:
    few = groups.take_cells(_cells(groups)[4_090:4_102])
    counts = Counter(
        cell for seed in range(400) for cell in _cells(few.sample(3, seed=seed))
    )
    # 100 each, with a standard deviation of 8.7.
    assert len(counts) == 12
    assert all(60 < count < 140 for count in counts.values())


def test_threads_and_blocks_change_nothing(groups: cytoplex.Atlas) -> None:
    chain = (
        groups.sample(400, by="kind", seed=5)
        .downsample_counts(15, seed=5, layer="counts")
        .downsample_counts(total_counts=5_000, seed=5, into="fewer")
    )
    fewer = chain.layer("fewer")
    one = fewer.to_scipy(threads=1)
    eight = fewer.to_scipy(threads=8)
    limited = fewer.to_scipy(threads=2, memory_limit="300MB")
    assert one.sum() == 5_000
    for other in (eight, limited):
        assert (one.toarray() == other.toarray()).all()
    assert _cells(groups.sample(9, seed=1)) != _cells(groups.sample(9, seed=2))


def test_later_steps_take_the_subset(groups: cytoplex.Atlas) -> None:
    """A PCA after the draw covers the cells drawn and reads the counts drawn."""
    drawn = groups.sample(300, seed=0).downsample_counts(12, seed=0, layer="counts")
    totals = drawn.with_cells(total=qc.total_counts(layer="downsampled"))
    assert set(totals.pull("meta:total").to_list()) <= set(range(13))
    embedded = drawn.normalize_total(1e4).log1p().pca(n_components=3, seed=0)
    assert embedded.embedding("X_pca").to_numpy().shape == (300, 3)
    # An embedding made before the draw keeps the rows of the cells drawn.
    before = groups.pca(layer="counts", n_components=3, seed=0)
    kept = before.sample(300, seed=0).embedding("X_pca").to_numpy()
    whole = dict(zip(_cells(groups), before.embedding("X_pca").to_numpy(), strict=True))
    assert (kept == np.stack([whole[cell] for cell in _cells(drawn)])).all()


def test_the_plan_keeps_its_draws_as_json(groups: cytoplex.Atlas) -> None:
    plan = (
        groups.sample(fraction=0.1, by="kind", seed=2**63)
        .sample(100, seed=7)
        .downsample_counts(total_counts=900, seed=7, layer="counts")
    )
    again = cytoplex.from_json(plan.to_json())
    assert str(again) == str(plan)
    assert _cells(again) == _cells(plan)


def test_pbmc3k(tmp_path: Path) -> None:
    adata = to_anndata(load_fixture("pbmc3k"))
    atlas = paired(adata, tmp_path / "input")
    totals = to_dense(adata.X).sum(axis=1)
    drawn = atlas.downsample_counts(1_000, seed=0, layer="counts")
    kept = drawn.layer("downsampled").to_scipy()
    assert (np.asarray(kept.sum(axis=1)).ravel() == np.minimum(totals, 1_000)).all()
    # Each gene keeps its share of the counts, as in scanpy.
    sc.pp.downsample_counts(adata, counts_per_cell=1_000)
    ours = np.asarray(kept.sum(axis=0)).ravel()
    theirs = to_dense(adata.X).sum(axis=0)
    busy = theirs > 100
    assert np.corrcoef(ours[busy], theirs[busy])[0, 1] > 0.999
    total = atlas.downsample_counts(total_counts=10**6, seed=0, layer="counts")
    assert total.layer("downsampled").to_scipy().sum() == 10**6


def test_a_cell_without_a_group_is_named(groups: cytoplex.Atlas) -> None:
    with pytest.raises(cytoplex.PlanError, match=r"has no group \(null\)"):
        groups.sample(5, by="gap", seed=0).count_cells()


def test_the_groups_may_keep_a_cell_more_than_the_share_of_all(
    groups: cytoplex.Atlas,
) -> None:
    """0.7 of 10 and of 80 cells is 63, but of 90 it is 62.99999999999999."""
    ids = groups.cells.to_polars()
    few = [
        *ids.filter(ids["kind"] == "c")["cell_id"][:10],
        *ids.filter(ids["kind"] == "a")["cell_id"][:80],
    ]
    kept = groups.take_cells(few).sample(fraction=0.7, by="kind", seed=0)
    assert kept.count_cells() == 63
    assert kept.layer("counts").to_scipy().shape == (63, 12)


REFUSED: list[tuple[Callable[[cytoplex.Atlas], object], str]] = [
    (lambda atlas: atlas.sample(seed=0), "n"),
    (lambda atlas: atlas.sample(5, fraction=0.5, seed=0), "n"),
    (lambda atlas: atlas.sample(0, seed=0), "n"),
    (lambda atlas: atlas.sample(0.1, seed=0), "n"),  # pyright: ignore[reportArgumentType]
    (lambda atlas: atlas.sample(fraction=0.0, seed=0), "fraction"),
    (lambda atlas: atlas.sample(fraction=1.5, seed=0), "fraction"),
    (lambda atlas: atlas.sample(5, seed=-1), "seed"),
    (lambda atlas: atlas.sample(5, by="gap", seed=0).count_cells(), "by"),
    (lambda atlas: atlas.downsample_counts(seed=0), "counts_per_cell"),
    (
        lambda atlas: atlas.downsample_counts(5, total_counts=5, seed=0),
        "counts_per_cell",
    ),
    (lambda atlas: atlas.downsample_counts(0, seed=0), "counts_per_cell"),
    (lambda atlas: atlas.downsample_counts(total_counts=0, seed=0), "total_counts"),
    (
        lambda atlas: atlas.log1p().downsample_counts(5, seed=0).to_anndata(),
        "layer",
    ),
    (
        lambda atlas: (
            atlas.log1p().downsample_counts(total_counts=5, seed=0).to_anndata()
        ),
        "layer",
    ),
]


@pytest.mark.parametrize(("call", "parameter"), REFUSED)
def test_what_is_refused(
    groups: cytoplex.Atlas, call: Callable[[cytoplex.Atlas], object], parameter: str
) -> None:
    with pytest.raises(cytoplex.PlanError) as raised:
        call(groups)
    assert raised.value.code == "CP-E215"
    assert raised.value.fields["parameter"] == parameter


def test_a_seed_is_required(groups: cytoplex.Atlas) -> None:
    with pytest.raises(TypeError, match="seed"):
        groups.sample(5)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]
    with pytest.raises(TypeError, match="seed"):
        groups.downsample_counts(5)  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]
    with pytest.raises(cytoplex.ResolutionError):
        groups.sample(5, by="missing", seed=0)
