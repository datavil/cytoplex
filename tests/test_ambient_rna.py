"""Ambient RNA removal against SoupX (issue #39, plan task 6.25).

What it does: contaminate pbmc3k with a known soup and simulate its empty droplets, then
compare ``ambient_profile`` and ``remove_ambient`` with pysoupx, a Python port of the R
package SoupX 1.6.2, and with SoupX's published formulas computed here on dense arrays;
check that thread counts, a memory limit and where the clusters come from change nothing,
and the refusals.

What the R package itself computes is compared in ``test_r_references.py``. pysoupx was read
against its source.
"""

# pysoupx, pandas and scipy ship without complete type information; strict pyright cannot
# see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import _cytoplex

pytest.importorskip("anndata")

import pandas as pd
from anndata import AnnData
from fixtures.interop import to_anndata
from fixtures.registry import load_fixture
from numpy.typing import NDArray
from parity import tolerance
from parity.side_by_side import assert_close, to_dense
from scipy import sparse, stats

N_EMPTY = 20_000


@dataclass
class Sample:
    """Cells with ambient counts added, the droplets of the raw matrix, and the truth."""

    clean: Any
    counts: Any
    raw: Any
    clusters: list[str]
    genes: list[str]
    cells: Path
    droplets: Path


def _ambient(rng: np.random.Generator, totals: Any, soup: Any) -> Any:
    """``totals[i]`` counts drawn from ``soup`` for each droplet ``i``."""
    rows = np.repeat(np.arange(len(totals)), totals)
    columns = rng.choice(len(soup), len(rows), p=soup)
    shape = (len(totals), len(soup))
    return sparse.csr_matrix((np.ones(len(rows)), (rows, columns)), shape=shape)


def _write(path: Path, counts: Any, genes: list[str], **columns: list[str]) -> Path:
    counts = sparse.csr_matrix(counts, dtype=np.float32)
    obs = pd.DataFrame(columns, index=[f"c{row}" for row in range(counts.shape[0])])
    counts.sort_indices()
    AnnData(counts, obs=obs, var=pd.DataFrame(index=genes)).write_h5ad(
        path.with_suffix(".h5ad")
    )
    cytoplex.convert(path.with_suffix(".h5ad"), path, layer="counts")
    return path


def _sample(folder: Path, contamination: float) -> Sample:
    rng = np.random.default_rng(0)
    adata: Any = to_anndata(load_fixture("pbmc3k"))
    clean = sparse.csr_matrix(adata.X, dtype=np.float64)
    totals = np.asarray(clean.sum(axis=1)).ravel()
    soup = np.asarray(clean.sum(axis=0)).ravel()
    soup = soup * np.exp(rng.normal(0, 0.5, len(soup)))
    soup /= soup.sum()
    added = rng.poisson(totals * contamination / (1 - contamination))
    counts = sparse.csr_matrix(clean + _ambient(rng, added, soup))
    empty = _ambient(rng, rng.poisson(rng.lognormal(2.5, 1, N_EMPTY)), soup)
    raw = sparse.csr_matrix(sparse.vstack([counts, empty]))

    # Rough cell types, from the markers with their soup.
    symbols = pd.DataFrame(adata.var)["symbol"].astype(str).to_numpy()
    depth = totals + added

    def level(symbol: str) -> NDArray[np.float64]:
        found = counts[:, np.flatnonzero(symbols == symbol)]
        return np.asarray(found.sum(axis=1)).ravel() / depth * 1e4

    levels = [
        np.full(len(depth), 8.0),
        level("CD79A") * 1.5 + level("MS4A1"),
        level("LYZ") / 6,
        level("GNLY") / 1.5 + level("NKG7") / 2,
        level("PPBP"),
        level("FCER1A") * 3,
        level("CD8A") * 4,
    ]
    names = np.array(["T", "B", "mono", "NK", "platelet", "DC", "CD8"])
    clusters = [str(name) for name in names[np.argmax(np.stack(levels), axis=0)]]
    genes = [str(gene) for gene in adata.var_names]
    return Sample(
        clean=clean,
        counts=counts,
        raw=raw,
        clusters=clusters,
        genes=genes,
        cells=_write(folder / "cells.cpx", counts, genes, cluster=clusters),
        droplets=_write(folder / "raw.cpx", raw, genes),
    )


@pytest.fixture(scope="module", params=[0.02, 0.1, 0.25])
def sample(
    request: pytest.FixtureRequest, tmp_path_factory: pytest.TempPathFactory
) -> Sample:
    return _sample(tmp_path_factory.mktemp("ambient"), request.param)


@pytest.fixture(scope="module")
def tenth(tmp_path_factory: pytest.TempPathFactory) -> Sample:
    return _sample(tmp_path_factory.mktemp("tenth"), 0.1)


def _scan(store: Path) -> _cytoplex.Atlas:
    return cytoplex.scan(store).with_default_layer("counts")


def _profile(sample: Sample) -> pl.DataFrame:
    return _scan(sample.droplets).ambient_profile()


def _corrected(atlas: _cytoplex.Atlas, **run: Any) -> Any:
    return sparse.csr_matrix(atlas.layer("corrected").to_scipy(**run))


def _fraction(atlas: _cytoplex.Atlas) -> float:
    values = atlas.cells.to_polars()["contamination"].unique()
    assert values.dtype == pl.Float64
    return float(values.item())


# SoupX's method on dense arrays: the paper's formulas, and the marker test, limits and
# prior known from what the R source does (deviations.md).


def _adjusted(p: Any) -> NDArray[np.float64]:
    return stats.false_discovery_control(p, method="bh")


def _share(target: float, limits: Any, weights: Any) -> NDArray[np.float64]:
    """``min(limits, x * weights)`` with the ``x`` found by bisection."""
    low, high = 0.0, 1.0
    while np.minimum(limits, high * weights).sum() < target and high < 1e30:
        high *= 2
    for _ in range(200):
        middle = (low + high) / 2
        if np.minimum(limits, middle * weights).sum() < target:
            low = middle
        else:
            high = middle
    return np.minimum(limits, high * weights)


def _formula_contamination(counts: Any, clusters: list[str], soup: Any) -> float:
    dense = np.asarray(counts.todense())
    labels = np.array(clusters)
    names = sorted(set(clusters))
    totals = dense.sum(axis=1)
    found = (dense > 0).sum(axis=0)
    best = np.full(dense.shape[1], -np.inf)
    for name in names:
        inside = labels == name
        here = (dense[inside] > 0).sum(axis=0)
        p = stats.hypergeom.sf(here - 1, len(labels), found, inside.sum())
        with np.errstate(divide="ignore", invalid="ignore"):
            tfidf = here / inside.sum() * np.log(len(labels) / found)
        best = np.where(_adjusted(p) < 0.01, np.fmax(best, tfidf), best)
    markers = np.flatnonzero((best > 1) & (soup > np.quantile(soup, 0.9)))
    markers = markers[np.argsort(-best[markers], kind="stable")][:100]
    ratio = (0.1 / 0.05) ** 2
    shape = 1 + ratio**-2 / 2 * (1 + np.sqrt(1 + 4 * ratio))
    scale = 0.05 / (shape - 1)
    grid = np.arange(10, 801) * 0.001
    density = np.zeros(len(grid))
    for gene in markers:
        p = stats.poisson.sf(dense[:, gene] - 1, soup[gene] * totals * 0.8)
        q = _adjusted(p)
        for name in names:
            inside = labels == name
            if q[inside].min() < 0.2:
                continue
            expected = soup[gene] * totals[inside].sum()
            density += stats.gamma.pdf(
                grid,
                shape + dense[inside, gene].sum(),
                scale=scale / (1 + scale * expected),
            )
    return float(grid[np.argmax(density)])


def _formula_counts(
    counts: Any, clusters: list[str], soup: Any, contamination: float
) -> NDArray[np.float64]:
    dense = np.asarray(counts.todense())
    labels, totals = np.array(clusters), dense.sum(axis=1)
    corrected = dense.copy()
    for name in sorted(set(clusters)):
        inside = np.flatnonzero(labels == name)
        block = dense[inside]
        genes = _share(contamination * block.sum(), block.sum(axis=0), soup)
        for gene in np.flatnonzero(genes):
            if genes[gene] >= block[:, gene].sum() * (1 - 1e-12):
                corrected[inside, gene] = 0
            else:
                shared = _share(genes[gene], block[:, gene], totals[inside])
                corrected[inside, gene] -= shared
    return corrected


def _assert_counts(actual: Any, expected: Any) -> None:
    assert_close(
        to_dense(actual),
        to_dense(expected),
        relative=tolerance("remove_ambient.counts"),
        absolute=tolerance("remove_ambient.counts_near_zero"),
    )


def test_profile_is_the_sum_of_the_empty_droplets(tenth: Sample) -> None:
    totals = np.asarray(tenth.raw.sum(axis=1)).ravel()
    for limit in (100, 30.5):
        profile = _scan(tenth.droplets).ambient_profile(max_counts=limit)
        kept = tenth.raw[(totals > 0) & (totals < limit)]
        expected = np.asarray(kept.sum(axis=0)).ravel()
        assert profile["feature_id"].to_list() == tenth.genes
        assert np.array_equal(profile["counts"].to_numpy(), expected)
        fractions = expected / expected.sum()
        np.testing.assert_allclose(
            profile["fraction"].to_numpy(), fractions, rtol=1e-15
        )


def test_equals_pysoupx(sample: Sample) -> None:
    soupx = pytest.importorskip("pysoupx")
    cells = [f"c{row}" for row in range(len(sample.clusters))]
    channel = soupx.SoupChannel(sample.raw.T, sample.counts.T, sample.genes, cells)
    soupx.set_clusters(channel, sample.clusters)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        soupx.auto_est_cont(channel, verbose=False)
        reference = soupx.adjust_counts(channel, verbose=0).T
    atlas = _scan(sample.cells).remove_ambient(_profile(sample), clusters="cluster")
    assert _fraction(atlas) == pytest.approx(channel.fit["rhoEst"], abs=1e-12)
    corrected = _corrected(atlas)
    _assert_counts(corrected, reference)
    reference = sparse.csr_matrix(reference)
    reference.eliminate_zeros()
    assert corrected.nnz == reference.nnz
    assert corrected.data.min() > 0


def test_equals_the_formulas(sample: Sample) -> None:
    profile = _profile(sample)
    soup = profile["fraction"].to_numpy()
    atlas = _scan(sample.cells)
    estimated = atlas.remove_ambient(profile, clusters="cluster")
    expected = _formula_contamination(sample.counts, sample.clusters, soup)
    assert _fraction(estimated) == pytest.approx(expected, abs=1e-12)
    # Fewer genes, or the bisections take minutes: the profile is of those kept.
    kept = np.arange(0, len(sample.genes), 40)
    few = atlas.select_features([sample.genes[gene] for gene in kept])
    given = few.remove_ambient(profile, clusters="cluster", contamination=0.2)
    assert _fraction(given) == 0.2
    _assert_counts(
        _corrected(given),
        _formula_counts(
            sparse.csc_matrix(sample.counts)[:, kept],
            sample.clusters,
            soup[kept] / soup[kept].sum(),
            0.2,
        ),
    )


def test_corrected_counts_are_nearer_to_the_clean_ones(tenth: Sample) -> None:
    """Not at 2% of soup: SoupX's estimate for these rough clusters is 8%, too much."""
    sample = tenth
    atlas = _scan(sample.cells).remove_ambient(_profile(sample), clusters="cluster")
    corrected = _corrected(atlas)
    assert _fraction(atlas) == pytest.approx(
        1 - sample.clean.sum() / sample.counts.sum(), abs=0.07
    )
    removed = 1 - corrected.sum() / sample.counts.sum()
    assert removed == pytest.approx(_fraction(atlas), abs=1e-6)
    names = np.array(sample.clusters)

    def distance(counts: Any) -> float:
        """Between the clusters' mean fractions of each gene and the clean ones."""
        total = 0.0
        for name in set(sample.clusters):
            means = [
                np.asarray(matrix[names == name].sum(axis=0)).ravel()
                for matrix in (counts, sample.clean)
            ]
            means = [mean / mean.sum() for mean in means]
            total += float(np.abs(means[0] - means[1]).sum())
        return total

    assert distance(corrected) < distance(sample.counts)


def test_threads_and_memory_change_nothing(tenth: Sample) -> None:
    atlas = _scan(tenth.cells).remove_ambient(_profile(tenth), clusters="cluster")
    expected = _corrected(atlas, threads=1)
    replayed = cytoplex.from_json(atlas.to_json())
    for plan, run in (
        (atlas, {"threads": 2}),
        (atlas, {"threads": 8}),
        (atlas, {"threads": 2, "memory_limit": "450MB"}),
        (replayed, {}),
    ):
        actual = _corrected(plan, **run)
        assert np.array_equal(actual.indptr, expected.indptr)
        assert np.array_equal(actual.indices, expected.indices)
        assert np.array_equal(actual.data, expected.data)
    profiles = [
        _scan(tenth.droplets).ambient_profile(threads=threads) for threads in (1, 8)
    ]
    assert profiles[0].equals(profiles[1])


def test_in_a_chain(tenth: Sample, tmp_path: Path) -> None:
    """Clusters of the same plan, the counts replaced, the next steps read the result."""
    profile = _profile(tenth)
    atlas = _scan(tenth.cells)
    chain = atlas.normalize_total(target_sum=1e4).log1p().pca(seed=0, n_components=20)
    chain = chain.neighbors(seed=0).leiden(seed=0)
    corrected = chain.remove_ambient(profile, clusters="leiden", layer="counts")
    contamination = _fraction(corrected)
    totals = corrected.with_cells(
        total=cytoplex.qc.total_counts(layer="corrected")
    ).cells.to_polars()["total"]
    left = totals.to_numpy().sum() / tenth.counts.sum()
    assert left == pytest.approx(1 - contamination, abs=1e-6)

    # The step's layer is the one the chain goes on with, and a store keeps both.
    replaced = atlas.remove_ambient(
        profile,
        clusters="cluster",
        contamination=0.1,
        into="counts",
        contamination_into="rho",
    )
    replaced.sink_zarr(tmp_path / "replaced.cpx")
    again = cytoplex.scan(tmp_path / "replaced.cpx")
    expected = atlas.remove_ambient(profile, clusters="cluster", contamination=0.1)
    actual = sparse.csr_matrix(again.layer("counts").to_scipy())
    assert (actual != _corrected(expected)).nnz == 0
    assert again.cells.to_polars()["rho"].unique().to_list() == [0.1]
    # The column alone, without the layer.
    assert expected.select("contamination")["contamination"].unique().item() == 0.1
    logged = expected.log1p(into="logged").layer("logged").to_scipy()
    assert_close(
        logged.data, np.log1p(_corrected(expected).data), relative=1e-6, absolute=0.0
    )


@pytest.mark.parametrize("contamination", [0.0, 1.0])
def test_none_and_all(tenth: Sample, contamination: float) -> None:
    profile = _profile(tenth)
    atlas = _scan(tenth.cells).remove_ambient(
        profile, clusters="cluster", contamination=contamination
    )
    corrected = to_dense(_corrected(atlas))
    counts = to_dense(tenth.counts)
    if contamination == 0:
        assert np.array_equal(corrected, counts)
    else:
        # Only genes the soup does not have are left.
        absent = profile["counts"].to_numpy() == 0
        assert np.array_equal(corrected[:, absent], counts[:, absent])
        assert not corrected[:, ~absent].any()


def _small(folder: Path, counts: Any, clusters: list[str]) -> _cytoplex.Atlas:
    genes = [f"g{gene}" for gene in range(np.shape(counts)[1])]
    return _scan(_write(folder / "small.cpx", counts, genes, cluster=clusters))


def _flat(atlas: _cytoplex.Atlas) -> pl.DataFrame:
    ids = atlas.features.to_polars()["feature_id"]
    return pl.DataFrame({"feature_id": ids, "counts": [1] * len(ids)})


def test_empty_cells_and_no_cells(tmp_path: Path) -> None:
    counts = [[4, 0, 2], [0, 0, 0], [1, 3, 0], [0, 0, 0]]
    atlas = _small(tmp_path, counts, ["a", "a", "b", "none"])
    step = atlas.remove_ambient(_flat(atlas), clusters="cluster", contamination=0.5)
    # a: 3 of its 6 counts, g1 has none, so 1.5 each; b: 2 of 4, g0 only has 1.
    expected = [[2.5, 0, 0.5], [0, 0, 0], [0, 2, 0], [0, 0, 0]]
    assert to_dense(_corrected(step)).tolist() == expected
    none = atlas.filter(cytoplex.qc.total_counts() < 0)
    for contamination in (None, 0.1):
        step = none.remove_ambient(
            _flat(atlas), clusters="cluster", contamination=contamination
        )
        assert _corrected(step).shape == (0, 3)
        assert step.cells.to_polars().schema["contamination"] == pl.Float64


def _refused(code: str, call: Any, *, saying: str) -> None:
    with pytest.raises(cytoplex.errors.CytoplexError, match=code) as error:
        call()
    assert saying in str(error.value)


def test_refusals(tmp_path: Path) -> None:
    atlas = _small(tmp_path, [[4, 0, 2], [1, 3, 0], [2, 2, 9]], ["a", "a", "b"])
    profile = _flat(atlas)

    def refused(
        saying: str, frame: Any = profile, code: str = "CP-E215", **a: Any
    ) -> None:
        arguments: dict[str, Any] = {"clusters": "cluster", "contamination": 0.1, **a}
        _refused(
            code,
            lambda: atlas.remove_ambient(frame, **arguments).layer("corrected"),
            saying=saying,
        )

    refused("polars.DataFrame", profile.lazy(), "CP-E205")
    refused("no such column", profile.drop("counts"))
    refused("not text", profile.with_columns(feature_id=pl.lit(1)))
    refused("does not hold numbers", profile.with_columns(counts=pl.lit("1")))
    refused("null", profile.with_columns(counts=pl.lit(None, pl.Int64)))
    refused("such as 'g2'", profile.head(2))
    refused("twice", pl.concat([profile, profile]))
    refused("finite", profile.with_columns(counts=pl.lit(float("nan"))))
    refused("no feature of the plan", profile.with_columns(counts=pl.lit(0)))
    refused("more than a float holds", profile.with_columns(counts=pl.lit(1e308)))
    refused("fraction", contamination=1.01)
    refused("fraction", contamination=float("nan"))
    refused("not_there", clusters="not_there", code="CP-E210")
    refused("not_there", layer="not_there", code="CP-E109")

    def run_refused(saying: str, plan: _cytoplex.Atlas, **arguments: Any) -> None:
        given: dict[str, Any] = {"clusters": "cluster", **arguments}
        step = plan.remove_ambient(profile, **given)
        _refused("CP-E215", lambda: _corrected(step), saying=saying)

    # Three cells have no markers; what is refused names what to pass.
    run_refused("cannot be estimated", atlas)
    logged = atlas.log1p()
    run_refused("raw counts", logged, contamination=0.1)
    ids = pl.DataFrame({"cell_id": ["c0", "c1"], "some": ["a", "b"]})
    run_refused(
        "cell 'c2' has no cluster",
        atlas.join_cells(ids, on="cell_id"),
        clusters="some",
        contamination=0.1,
    )
    # The profile of a filtered matrix.
    _refused(
        "CP-E215",
        lambda: atlas.ambient_profile(max_counts=2),
        saying="no droplet",
    )
    _refused(
        "CP-E215",
        lambda: atlas.ambient_profile(max_counts=float("nan")),
        saying="max_counts",
    )
    # No feature that is left has soup; the plan cannot know before it runs.
    some = profile.with_columns(counts=pl.Series([0, 0, 1]))
    filtered = atlas.filter(cytoplex.qc.feature_total_counts() < 8)
    step = filtered.remove_ambient(some, clusters="cluster", contamination=0.1)
    _refused("CP-E215", lambda: _corrected(step), saying="no feature of the plan has")


def test_profile_of_the_features_that_are_left(tmp_path: Path) -> None:
    """A filter by a feature column, as for the genes of a CITE-seq file: the profile needs
    the features that reach the step, not those of the store."""
    counts = [[4, 0, 2], [1, 3, 0], [2, 2, 9]]
    atlas = _small(tmp_path, counts, ["a", "a", "b"])
    kept = atlas.filter(cytoplex.qc.feature_total_counts() < 11)
    given: dict[str, Any] = {"clusters": "cluster", "contamination": 0.1}
    corrected = _corrected(kept.remove_ambient(_flat(atlas).head(2), **given))
    by_id = atlas.select_features(["g0", "g1"])
    expected = _corrected(by_id.remove_ambient(_flat(atlas).head(2), **given))
    assert corrected.shape == (3, 2)
    np.testing.assert_array_equal(corrected.toarray(), expected.toarray())

    lacking = kept.remove_ambient(_flat(atlas).tail(2), **given)
    _refused("CP-E215", lambda: _corrected(lacking), saying="such as 'g0'")


def test_no_features(tmp_path: Path) -> None:
    atlas = _small(tmp_path, [[4, 0, 2], [1, 3, 0], [2, 2, 9]], ["a", "a", "b"])
    none = atlas.select_features([])
    step = none.remove_ambient(_flat(atlas), clusters="cluster", contamination=0.1)
    assert _corrected(step).shape == (3, 0)


def test_too_many_clusters(tenth: Sample) -> None:
    step = _scan(tenth.cells).remove_ambient(
        _profile(tenth), clusters="cell_id", contamination=0.1
    )
    _refused("CP-E215", lambda: _corrected(step), saying="more than 100")


def _soupy(
    folder: Path, contamination: float, n_markers: int
) -> tuple[_cytoplex.Atlas, pl.DataFrame]:
    """960 shallow cells without the markers of 40 deep ones, but for the soup."""
    rng = np.random.default_rng(0)
    native = np.zeros((2, 210))
    native[0, :n_markers] = 600 / n_markers
    native[:, 10:] = rng.uniform(0.5, 1.5, (2, 200))
    native /= native.sum(axis=1, keepdims=True)
    soup = np.concatenate(
        [np.where(np.arange(10) < n_markers, 0.01, 0.0), native[1, 10:]]
    )
    soup /= soup.sum()
    kinds = np.repeat([0, 1], [40, 960])
    mixed = (1 - contamination) * native[kinds] + contamination * soup
    depths = np.repeat([100, 20], [40, 960])
    counts = np.stack(
        [
            rng.multinomial(depth, cell)
            for depth, cell in zip(depths, mixed, strict=True)
        ]
    )
    atlas = _small(folder, counts, [f"kind {kind}" for kind in kinds])
    return atlas, _flat(atlas).with_columns(counts=soup * 1e4)


def test_too_much_soup_is_refused(tmp_path: Path) -> None:
    atlas, profile = _soupy(tmp_path, 0.7, 10)
    step = atlas.remove_ambient(profile, clusters="cluster")
    _refused("CP-E215", lambda: _corrected(step), saying="more than half")
    given = atlas.remove_ambient(profile, clusters="cluster", contamination=0.7)
    assert _corrected(given).sum() == pytest.approx(0.3 * 23_200, rel=1e-6)


def test_high_or_uncertain_estimates_warn(tmp_path: Path) -> None:
    atlas, profile = _soupy(tmp_path, 0.4, 5)
    step = atlas.remove_ambient(profile, clusters="cluster")
    with pytest.warns(UserWarning, match="very high"):
        _corrected(step)
    with pytest.warns(UserWarning, match=r"only 5 marker features and \d pairs"):
        assert _fraction(step) == pytest.approx(0.4, abs=0.1)
