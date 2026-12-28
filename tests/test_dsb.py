"""dsb normalization of protein counts against the R package and muon (issue #61).

What it does: compare ``dsb_background`` and ``normalize_dsb`` with ``DSBNormalizeProtein``
of the R package ``dsb`` 2.0.1, written out here from its source together with the parts of
``mclust`` 6 and ``limma`` it calls, on simulated proteins and on the 140 proteins of a real
CITE-seq sample; compare with muon's ``prot.pp.dsb`` where the two packages agree; check the
choice of the empty droplets, filters around the step, one modality of a store with several,
several thread counts and a memory limit, and what is refused.

What it does not: compare with what R computes (``test_r_references.py``), or use real empty
droplets: the sample is published filtered, so its empty droplets are simulated.
"""

# muon, anndata and scipy ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import warnings
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import cell_column, feature_column

pytest.importorskip("muon")

from anndata import AnnData
from fixtures.tutorial_samples import fetch_tutorial_samples
from muon import prot
from numpy.typing import NDArray
from parity import tolerance
from parity.matrices import paired
from parity.side_by_side import assert_close, to_dense
from scipy.sparse import csr_matrix
from sklearn.mixture import GaussianMixture

Values = NDArray[np.float64]
CLOSE: dict[str, Any] = {
    "relative": tolerance("dsb.values"),
    "absolute": tolerance("dsb.values"),
}
CONTROLS = ["protein0", "protein1", "protein2"]


# --- The R package, from its source -----------------------------------------------------


def _qclass(x: Values) -> NDArray[np.bool_]:
    """``mclust:::qclass(x, 2)``: which values start in the first group."""
    n, q = 2, np.zeros(1)
    while len(q) < 3:
        n += 1
        q = np.unique(np.quantile(x, np.linspace(0, 1, n)))
    if len(q) > 3:
        q = np.delete(q, np.argsort(np.diff(q), kind="stable")[: len(q) - 3])
    return x < q[1]


def _me(x: Values, first: NDArray[np.bool_], *, equal: bool) -> tuple[float, float]:
    """``mclust::me`` for model E or V: the log likelihood (NaN if it does not fit) and the
    first component's mean, as ``summary`` gives it."""
    eps = np.finfo(float).eps
    z = np.stack([first, ~first], axis=1).astype(float)
    before = np.finfo(float).max / 2
    while True:
        size = z.sum(axis=0)
        if size.min() <= np.sqrt(eps):
            return np.nan, np.nan
        mean = z.T @ x / size
        spread = (z * (x[:, None] - mean) ** 2).sum(axis=0)
        variance = np.full(2, spread.sum() / len(x)) if equal else spread / size
        if variance.min() <= eps:
            return np.nan, float(mean[0])
        share = size / len(x)
        density = np.log(share) - 0.5 * (
            np.log(2 * np.pi * variance) + (x[:, None] - mean) ** 2 / variance
        )
        total = np.logaddexp(density[:, 0], density[:, 1])
        z = np.exp(density - total[:, None])
        likelihood = float(total.sum())
        change = abs(before - likelihood) / (1 + abs(likelihood))
        before = likelihood
        if change <= 1e-5:
            break
    # summary.mclustBIC: one more M step if the shares still moved.
    if ((share - z.mean(axis=0)) ** 2).sum() > np.sqrt(eps):
        mean = z.T @ x / z.sum(axis=0)
    return likelihood, float(mean[0])


def _mclust_mean(x: Values) -> float:
    """``mclust::Mclust(x, G = 2)$parameters$mean[1]``."""
    first = _qclass(x)
    equal, own = _me(x, first, equal=True), _me(x, first, equal=False)
    # BIC: 2 log likelihood - parameters * log(n); the first of equal ones.
    bic = np.array([2 * equal[0] - 4 * np.log(len(x)), 2 * own[0] - 5 * np.log(len(x))])
    assert not np.isnan(bic).all(), "Mclust gives NULL here"
    return (equal, own)[int(np.nanargmax(bic))][1]


def _r_dsb(
    cells: Values,
    empty: Values,
    controls: list[int] | None = None,
    *,
    denoise: bool = True,
) -> Values:
    """``DSBNormalizeProtein``, cells as rows; ``controls`` ``None`` for
    ``use.isotype.control = FALSE``."""
    empty = np.log(empty + 10)
    values = (np.log(cells + 10) - empty.mean(axis=0)) / empty.std(axis=0, ddof=1)
    if not denoise:
        return values
    noise = np.array([_mclust_mean(row) for row in values])
    if controls is not None:
        # prcomp(scale = TRUE)$x[, 1]
        matrix = np.column_stack([values[:, controls], noise])
        matrix = (matrix - matrix.mean(axis=0)) / matrix.std(axis=0, ddof=1)
        noise = matrix @ np.linalg.svd(matrix, full_matrices=False)[2][0]
    # limma::removeBatchEffect(covariates = noise), which centres the covariate.
    noise = noise - noise.mean()
    design = np.column_stack([np.ones(len(noise)), noise])
    slopes = np.linalg.lstsq(design, values, rcond=None)[0][1]
    return np.asarray(values - np.outer(noise, slopes), dtype=np.float64)


# --- Data --------------------------------------------------------------------------------


@dataclass
class Sample:
    """A raw matrix: droplets that hold ambient protein alone, then the cells."""

    counts: Values
    n_empty: int

    def __post_init__(self) -> None:
        names = [f"protein{index}" for index in range(self.counts.shape[1])]
        self.raw = AnnData(csr_matrix(self.counts.astype(np.float32)))
        self.raw.var_names = names
        self.raw.obs_names = [f"droplet{i}" for i in range(len(self.counts))]
        self.raw.obs["kind"] = ["empty"] * self.n_empty + ["cell"] * len(self.cells)

    @property
    def empty(self) -> Values:
        return self.counts[: self.n_empty]

    @property
    def cells(self) -> Values:
        return self.counts[self.n_empty :]

    def atlases(self, folder: Path) -> tuple[cytoplex.Atlas, cytoplex.Atlas]:
        """The raw atlas and the cells', in stores of their own."""
        cells = self.raw[self.n_empty :].copy()
        return paired(self.raw, folder / "raw"), paired(cells, folder / "cells")


def _ambient(rng: np.random.Generator, level: Values, n: int) -> Values:
    depth = rng.lognormal(0.0, 0.35, n)[:, None]
    return rng.poisson(level * depth).astype(float)


def _sample(n_empty: int = 900, n_cells: int = 400, n_proteins: int = 40) -> Sample:
    """Ambient protein everywhere, more of it in some cells than others, and 6 to 12
    proteins that each of three groups of cells binds; the first three bind nothing."""
    rng = np.random.default_rng(61)
    level = rng.lognormal(1.0, 0.8, n_proteins)
    binds = rng.random((3, n_proteins)) < 0.25
    binds[:, :3] = False
    signal = binds * rng.lognormal(5.0, 0.7, (3, n_proteins))
    group = rng.integers(0, 3, n_cells)
    noise = rng.lognormal(0.5, 0.5, n_cells)[:, None]
    cells = rng.poisson((level * 3 + signal[group]) * noise).astype(float)
    return Sample(np.vstack([_ambient(rng, level, n_empty), cells]), n_empty)


@pytest.fixture(scope="module")
def sample() -> Sample:
    return _sample()


@pytest.fixture(scope="module")
def atlases(
    sample: Sample, tmp_path_factory: pytest.TempPathFactory
) -> tuple[cytoplex.Atlas, cytoplex.Atlas]:
    return sample.atlases(tmp_path_factory.mktemp("dsb"))


ALL: dict[str, Any] = {"min_counts": 0, "max_counts": 1e9}


def _layer(atlas: cytoplex.Atlas, name: str = "dsb", **run: Any) -> Values:
    return atlas.layer(name).to_scipy(**run).toarray().astype(np.float64)


# --- The values --------------------------------------------------------------------------


@pytest.mark.parametrize("step", ["background", "denoise", "controls"])
def test_it_is_the_r_package(
    sample: Sample, atlases: tuple[cytoplex.Atlas, cytoplex.Atlas], step: str
) -> None:
    raw, cells = atlases
    background = raw.dsb_background(cells, **ALL)
    log = np.log(sample.empty + 10)
    assert background["feature_id"].to_list() == list(sample.raw.var_names)
    assert background["n_droplets"].unique().to_list() == [sample.n_empty]
    exact = tolerance("dsb.background")
    assert_close(background["mean"].to_numpy(), log.mean(axis=0), relative=exact)
    assert_close(background["std"].to_numpy(), log.std(axis=0, ddof=1), relative=exact)

    atlas = cells.normalize_dsb(
        background,
        denoise=step != "background",
        isotype_controls=CONTROLS if step == "controls" else None,
    )
    expected = _r_dsb(
        sample.cells,
        sample.empty,
        [0, 1, 2] if step == "controls" else None,
        denoise=step != "background",
    )
    values = _layer(atlas)
    assert_close(values, expected, **CLOSE)
    assert (values < 0).any()
    assert atlas.layer("dsb").to_scipy().dtype == np.float32


def test_the_noise_is_gone(
    sample: Sample, atlases: tuple[cytoplex.Atlas, cytoplex.Atlas]
) -> None:
    """The controls follow how much ambient protein a cell has, and no longer do after."""
    raw, cells = atlases
    background = raw.dsb_background(cells, **ALL)
    before = _layer(cells.normalize_dsb(background, denoise=False))[:, :3]
    after = _layer(cells.normalize_dsb(background, isotype_controls=CONTROLS))[:, :3]
    assert (after.std(axis=0) < 0.8 * before.std(axis=0)).all()


def _muon(sample: Sample, *, denoise: bool) -> Values:
    raw = sample.raw.copy()
    raw.X = sample.counts
    cells = raw[sample.n_empty :].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        prot.pp.dsb(cells, raw, denoise_counts=denoise)
    return to_dense(cells.X)


def test_muon_agrees_where_it_follows_the_r_package(
    sample: Sample,
    atlases: tuple[cytoplex.Atlas, cytoplex.Atlas],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    raw, cells = atlases
    background = raw.dsb_background(cells, **ALL)
    ours = _layer(cells.normalize_dsb(background, denoise=False))
    theirs = _muon(sample, denoise=False)
    assert_close(ours, theirs, **CLOSE)
    # muon starts its mixtures at random, from where they often stop after a few steps, before
    # the two groups are found (deviations.md): the lower means are far above 0. The rest of its code with mixtures that
    # start from the two groups gives what the R package does, if the groups are far apart:
    # here half of the proteins bind to a cell.
    rng = np.random.default_rng(3)
    level = rng.lognormal(1.0, 0.3, 40)
    binds = np.stack([rng.permutation(40) < 20 for _ in range(300)])
    signal = binds * rng.lognormal(6.0, 0.3, 40)
    noise = rng.lognormal(0.0, 0.3, 300)[:, None]
    bound = rng.poisson((level + signal) * noise).astype(float)
    apart = Sample(np.vstack([_ambient(rng, level, 900), bound]), 900)
    raw, cells = apart.atlases(tmp_path)
    ours = _layer(cells.normalize_dsb(raw.dsb_background(cells, **ALL)))
    values = _r_dsb(apart.cells, apart.empty, denoise=False)
    random: Any = GaussianMixture(2, init_params="random", random_state=0)
    lower = [random.fit(x).means_.min() for x in values[:50, :, None]]
    assert np.median(lower) > 5
    assert max(abs(_mclust_mean(x)) for x in values) < 3
    mixture = partial(GaussianMixture, tol=1e-9)

    def from_groups(*, init_params: str, **arguments: Any) -> GaussianMixture:
        assert init_params == "random"
        return mixture(init_params="kmeans", **arguments)

    monkeypatch.setattr(prot.pp, "GaussianMixture", from_groups)
    theirs = _muon(apart, denoise=True)
    # muon does not centre the noise as limma does, which shifts each protein.
    difference = (ours - ours.mean(axis=0)) - (theirs - theirs.mean(axis=0))
    assert np.abs(difference).max() < tolerance("dsb.muon")


def _real_proteins(n_cells: int) -> tuple[Values, list[str]]:
    """The proteins of the first cells of s1d1, and their names."""
    import scanpy as sc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adata = sc.read_10x_h5(fetch_tutorial_samples()["s1d1"], gex_only=False)
    names = adata.var["feature_types"] == "Antibody Capture"
    proteins = adata[:n_cells, names.to_numpy()]
    return to_dense(proteins.X), [str(name) for name in proteins.var_names]


def test_the_proteins_of_a_real_sample(tmp_path: Path) -> None:
    """The first 1,500 cells of s1d1, 140 proteins; empty droplets simulated from them."""
    counts, names = _real_proteins(1500)
    assert counts.shape == (1500, 140)
    rng = np.random.default_rng(0)
    # The level of a protein in the cells that do not bind it, a tenth of it per droplet.
    level = np.quantile(counts, 0.2, axis=0) / 10 + 0.3
    sample = Sample(np.vstack([_ambient(rng, level, 3000), counts]), 3000)
    raw, cells = sample.atlases(tmp_path)
    background = raw.dsb_background(cells, **ALL)
    controls = [index for index, name in enumerate(names) if "IgG" in name]
    assert len(controls) == 6
    for given in (None, controls):
        ids = None if given is None else [f"protein{index}" for index in given]
        values = _layer(cells.normalize_dsb(background, isotype_controls=ids))
        expected = _r_dsb(sample.cells, sample.empty, given)
        assert_close(values, expected, **CLOSE)


# --- The empty droplets ------------------------------------------------------------------


def test_which_droplets_are_empty(
    sample: Sample, atlases: tuple[cytoplex.Atlas, cytoplex.Atlas]
) -> None:
    raw, cells = atlases

    def expect(frame: pl.DataFrame, droplets: Values) -> None:
        assert frame["n_droplets"][0] == len(droplets)
        mean = np.log(droplets + 10).mean(axis=0)
        assert_close(
            frame["mean"].to_numpy(), mean, relative=tolerance("dsb.background")
        )

    total = sample.empty.sum(axis=1)
    low, high = np.quantile(total, [0.2, 0.9]).round()
    chosen = (total >= low) & (total < high)
    assert (total == low).any()
    assert (total == high).any()
    ranged = raw.dsb_background(cells, min_counts=low, max_counts=high)
    expect(ranged, sample.empty[chosen])
    # The defaults.
    expect(raw.dsb_background(cells), sample.empty[(total >= 32) & (total < 1000)])
    # None leaves nothing out; a filter of the raw plan does.
    everything = raw.dsb_background(None, **ALL)
    expect(everything, sample.counts)
    filtered = raw.filter(cell_column("kind") == "empty")
    expect(filtered.dsb_background(None, **ALL), sample.empty)
    expect(filtered.dsb_background(cells, **ALL), sample.empty)
    # Cells that a filter took out of the atlas of the cells are droplets again.
    some = cells.filter(cell_column("cell_id").is_in(["droplet900", "droplet901"]))
    kept = np.delete(sample.counts, [900, 901], axis=0)
    expect(raw.dsb_background(some, **ALL), kept)


def test_only_the_proteins_of_the_cells_count(
    sample: Sample, atlases: tuple[cytoplex.Atlas, cytoplex.Atlas]
) -> None:
    raw, cells = atlases
    names = ["protein7", "protein3", "protein20", "protein1"]
    places = [7, 3, 20, 1]
    fewer = cells.select_features(names)
    frame = raw.dsb_background(fewer, min_counts=5, max_counts=60)
    droplets = sample.empty[:, places]
    total = droplets.sum(axis=1)
    droplets = droplets[(total >= 5) & (total < 60)]
    assert frame["feature_id"].to_list() == names
    assert frame["n_droplets"][0] == len(droplets)
    # Their order in the background is free, and it may hold others.
    whole = raw.dsb_background(cells, **ALL).reverse()
    expected = _r_dsb(sample.cells[:, places], sample.empty[:, places], [3])
    values = fewer.normalize_dsb(whole, isotype_controls=["protein1"])
    assert_close(_layer(values), expected, **CLOSE)


def test_a_filter_on_data_before_the_background(
    sample: Sample, atlases: tuple[cytoplex.Atlas, cytoplex.Atlas]
) -> None:
    raw, _ = atlases
    kept = sample.counts.sum(axis=0) >= 60_000
    assert 0 < kept.sum() < len(kept)
    filtered = raw.filter(cytoplex.qc.feature_total_counts(layer="counts") >= 60_000)
    frame = filtered.dsb_background(None, **ALL)
    assert frame["feature_id"].to_list() == list(sample.raw.var_names[kept])
    mean = np.log(sample.counts[:, kept] + 10).mean(axis=0)
    assert_close(frame["mean"].to_numpy(), mean, relative=tolerance("dsb.background"))


def test_a_filter_on_the_proteins_of_the_cells(tmp_path: Path) -> None:
    """A protein that a filter on data takes out of the cells counts no more in the
    droplets, and needs no background."""
    sample = _sample()
    sample.counts[: sample.n_empty, 9] = 400
    sample.counts[sample.n_empty :, 9] = 0
    sample = Sample(sample.counts, sample.n_empty)
    raw, cells = sample.atlases(tmp_path)
    left = cells.filter(cytoplex.qc.feature_total_counts(layer="counts") > 0)
    kept = np.arange(40) != 9
    droplets = sample.empty[:, kept]
    droplets = droplets[(droplets.sum(axis=1) >= 32) & (droplets.sum(axis=1) < 300)]
    background = raw.dsb_background(left, max_counts=300)
    assert background["feature_id"].to_list() == list(sample.raw.var_names[kept])
    assert background["n_droplets"][0] == len(droplets)
    values = _layer(left.normalize_dsb(background, isotype_controls=CONTROLS))
    expected = _r_dsb(sample.cells[:, kept], droplets, [0, 1, 2])
    assert_close(values, expected, **CLOSE)
    # What the background lacks for a protein that is left is refused by the run.
    for frame, match in (
        (background[:-1], "'protein39'"),
        (background.with_columns(std=pl.lit(0.0)), "no background variation"),
    ):
        _refused(left.normalize_dsb(frame).collect, "background", match)


def test_backgrounds_that_differ_by_rounding_are_the_same(tmp_path: Path) -> None:
    """Every cell has the same counts in another order: there is no noise to remove."""
    rng = np.random.default_rng(0)
    counts = np.stack(
        [rng.permutation([0, 1, 2, 3, 5, 7, 300, 400, 500, 650]) for _ in range(200)]
    )
    names = [f"protein{index}" for index in range(10)]
    adata = AnnData(csr_matrix(counts.astype(np.float32)))
    adata.var_names = names
    cells = paired(adata, tmp_path / "cells")
    background = pl.DataFrame({"feature_id": names}).with_columns(mean=2.5, std=0.3)
    first = _layer(cells.normalize_dsb(background, denoise=False))
    np.testing.assert_array_equal(_layer(cells.normalize_dsb(background)), first)


# --- Around the step ---------------------------------------------------------------------


def test_the_noise_is_of_what_reaches_the_step(
    sample: Sample, atlases: tuple[cytoplex.Atlas, cytoplex.Atlas]
) -> None:
    raw, cells = atlases
    background = raw.dsb_background(cells, **ALL)
    chosen = sample.cells.sum(axis=1) >= np.median(sample.cells.sum(axis=1))
    features = sample.cells.sum(axis=0) >= 5_000
    features[:3] = True
    assert 0 < features.sum() < len(features)
    ids = sample.raw.var_names[features].to_list()
    median = float(np.median(sample.cells.sum(axis=1)))
    atlas = (
        cells.filter(cytoplex.qc.total_counts(layer="counts") >= median)
        .filter(
            feature_column("feature_id").is_in(CONTROLS)
            | feature_column("feature_id").is_in(ids)
        )
        .normalize_dsb(background, isotype_controls=CONTROLS)
    )
    expected = _r_dsb(
        sample.cells[chosen][:, features], sample.empty[:, features], [0, 1, 2]
    )
    assert_close(_layer(atlas), expected, **CLOSE)
    # Filters after the step change nothing.
    after = atlas.select_features(ids[4:1:-1])
    assert_close(_layer(after), expected[:, 4:1:-1], **CLOSE)
    few = atlas.filter(cytoplex.qc.total_counts(layer="counts") >= 2 * median)
    many = sample.cells[chosen][:, features].sum(axis=1) >= 2 * median
    assert 0 < many.sum() < len(many)
    assert_close(_layer(few), expected[many], **CLOSE)


def test_one_modality_of_a_store(
    sample: Sample, atlases: tuple[cytoplex.Atlas, cytoplex.Atlas], tmp_path: Path
) -> None:
    raw, cells = atlases
    genes = sample.raw.copy()
    genes.X = csr_matrix(to_dense(genes.X)[:, ::-1] + 1)
    genes.var_names = [f"gene{index}" for index in range(genes.n_vars)]
    for name, atlas, rna in (
        ("raw", raw, genes),
        ("cells", cells, genes[sample.n_empty :].copy()),
    ):
        cytoplex.sink_modalities(
            {"rna": paired(rna, tmp_path / f"{name}-rna"), "protein": atlas},
            tmp_path / f"{name}.cpx",
            cells="shared",
        )
    droplets = cytoplex.scan(tmp_path / "raw.cpx").modality("protein")
    protein = cytoplex.scan(tmp_path / "cells.cpx").modality("protein")
    background = droplets.dsb_background(protein, layer="counts", **ALL)
    assert background.equals(raw.dsb_background(cells, **ALL))
    atlas = protein.normalize_dsb(background, layer="counts")
    expected = _layer(cells.normalize_dsb(background))
    np.testing.assert_array_equal(_layer(atlas), expected)
    atlas.sink_zarr(tmp_path / "saved.cpx")
    np.testing.assert_array_equal(
        _layer(cytoplex.scan(tmp_path / "saved.cpx")), expected
    )


def test_the_same_on_any_threads_and_memory(tmp_path: Path) -> None:
    # More droplets and cells than one block holds.
    raw, cells = _sample(9_000, 9_000, 20).atlases(tmp_path)
    expected = raw.dsb_background(cells, threads=1, **ALL)
    more: tuple[dict[str, Any], ...] = (
        {"threads": 3},
        {"threads": 8},
        {"memory_limit": "300MB"},
    )
    for run in more:
        assert raw.dsb_background(cells, **ALL, **run).equals(expected)
    with pytest.raises(cytoplex.MemoryLimitError) as raised:
        raw.dsb_background(cells, memory_limit="100KB")
    assert raised.value.code == "CP-E401"
    atlas = cells.normalize_dsb(expected, isotype_controls=CONTROLS)
    values = _layer(atlas, threads=1)
    limit = atlas.estimate(threads=2)["peak_memory"]
    runs: tuple[dict[str, Any], ...] = (
        {"threads": 3},
        {"threads": 8},
        {"memory_limit": limit, "threads": 2},
    )
    for run in runs:
        np.testing.assert_array_equal(_layer(atlas, **run), values)


def test_later_steps_read_it(
    sample: Sample, atlases: tuple[cytoplex.Atlas, cytoplex.Atlas]
) -> None:
    raw, cells = atlases
    atlas = cells.normalize_dsb(raw.dsb_background(cells, **ALL))
    pca = atlas.pca(n_components=5, seed=0)
    assert str(pca).startswith('PCA "dsb" -> "X_pca"')
    assert pca.embedding("X_pca").to_numpy().shape == (len(sample.cells), 5)


def test_the_plan_reads_back(atlases: tuple[cytoplex.Atlas, cytoplex.Atlas]) -> None:
    raw, cells = atlases
    background = raw.dsb_background(cells, **ALL)
    atlas = cells.normalize_dsb(
        background, isotype_controls=CONTROLS[:2]
    ).normalize_dsb(background, denoise=False, layer="counts", into="first_step")
    assert str(atlas).splitlines()[:2] == [
        'NORMALIZE_DSB "counts" -> "first_step" background=40 features denoise=false',
        'NORMALIZE_DSB "counts" -> "dsb" background=40 features denoise=true '
        + "isotype_controls=['protein0', 'protein1']",
    ]
    text = atlas.to_json()
    again = cytoplex.from_json(text)
    assert str(again) == str(atlas)
    assert again.to_json() == text
    np.testing.assert_array_equal(_layer(again), _layer(atlas))
    assert not cytoplex.validate_plan(text)


@pytest.mark.parametrize("n_cells", [0, 1, 2])
def test_few_cells(
    sample: Sample, atlases: tuple[cytoplex.Atlas, cytoplex.Atlas], n_cells: int
) -> None:
    raw, cells = atlases
    background = raw.dsb_background(cells, **ALL)
    ids = [f"droplet{sample.n_empty + index}" for index in range(n_cells)]
    few = cells.filter(cell_column("cell_id").is_in([*ids, "none"]))
    values = _layer(few.normalize_dsb(background))
    assert values.shape == (n_cells, 40)
    if n_cells == 1:  # Nothing to compare with: the first step alone.
        first = few.normalize_dsb(background, denoise=False, into="first")
        np.testing.assert_array_equal(values, _layer(first, "first"))


# --- What is refused ---------------------------------------------------------------------


def _refused(call: Callable[[], object], parameter: str, match: str) -> None:
    with pytest.raises(cytoplex.PlanError, match=match) as raised:
        call()
    assert raised.value.code == "CP-E215"
    assert raised.value.fields["parameter"] == parameter


def test_what_the_background_refuses(
    sample: Sample, atlases: tuple[cytoplex.Atlas, cytoplex.Atlas], tmp_path: Path
) -> None:
    raw, cells = atlases
    # The filtered matrix, in which every droplet is a cell.
    _refused(lambda: cells.dsb_background(cells, **ALL), "max_counts", "fewer than 2")
    _refused(
        lambda: raw.dsb_background(cells, min_counts=1e6, max_counts=1e7),
        "max_counts",
        "fewer than 2",
    )
    _refused(
        lambda: raw.select_features(CONTROLS).dsb_background(cells),
        "cells",
        "37 of its 40 features are not in the raw plan, such as 'protein3'",
    )
    other = sample.raw[sample.n_empty :].copy()
    other.obs_names = [f"{name}-1" for name in other.obs_names]
    renamed = paired(other, tmp_path / "renamed")
    _refused(lambda: raw.dsb_background(renamed), "cells", "no cell_id of it is in")
    other.obs_names = ["droplet900", *other.obs_names[1:]]
    some = paired(other, tmp_path / "some")
    with pytest.warns(UserWarning, match="399 of the 400 cells are not in the raw"):
        raw.dsb_background(some)
    for value in (-1.0, np.nan):
        _refused(
            lambda v=value: raw.dsb_background(cells, min_counts=v),
            "min_counts",
            "fewer",
        )
    for value in (np.nan, 32.0, 3.0):
        _refused(
            lambda v=value: raw.dsb_background(cells, max_counts=v),
            "max_counts",
            "at least",
        )
    negative = sample.raw.copy()
    negative.X = csr_matrix(-to_dense(negative.X))
    negative.X[0, 0] = 1e6
    bad = paired(negative, tmp_path / "negative")
    _refused(lambda: bad.dsb_background(None, **ALL), "layer", "the layer holds -")
    for value, shown in ((np.nan, "NaN"), (np.inf, "inf")):
        broken = sample.raw.copy()
        broken.X = csr_matrix(to_dense(broken.X))
        broken.X[0, 0] = value
        bad = paired(broken, tmp_path / shown)
        _refused(
            lambda b=bad: b.dsb_background(cells), "layer", f"the layer holds {shown}"
        )
    with pytest.raises(cytoplex.MissingMemberError) as raised:
        raw.dsb_background(cells, layer="missing")
    assert raised.value.code == "CP-E109"
    with pytest.raises(TypeError):
        raw.dsb_background()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]


def test_what_the_step_refuses(
    sample: Sample, atlases: tuple[cytoplex.Atlas, cytoplex.Atlas], tmp_path: Path
) -> None:
    raw, cells = atlases
    background = raw.dsb_background(cells, **ALL)

    def refused(match: str, frame: pl.DataFrame) -> None:
        _refused(lambda: cells.normalize_dsb(frame), "background", match)

    refused("1 features of the plan are not in it, such as 'protein0'", background[1:])
    refused("the feature is there twice", pl.concat([background, background[:1]]))
    refused("no such column", background.drop("std"))
    refused("it does not hold numbers", background.with_columns(std=pl.lit("a")))
    refused("it holds a null", background.with_columns(mean=pl.lit(None, pl.Float64)))
    refused("its mean is NaN", background.with_columns(mean=pl.lit(float("nan"))))
    constant = pl.when(pl.col("feature_id") == "protein5").then(0.0)
    refused(
        "no background variation",
        background.with_columns(std=constant.otherwise("std")),
    )
    with pytest.raises(cytoplex.ExpressionError) as raised:
        cells.normalize_dsb({"feature_id": []})  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    assert raised.value.code == "CP-E205"

    def controls(names: list[str], **more: Any) -> cytoplex.Atlas:
        return cells.normalize_dsb(background, isotype_controls=names, **more)

    with pytest.raises(cytoplex.ResolutionError, match="protein1") as raised:
        controls(["protein1x"])
    assert raised.value.code == "CP-E210"
    with pytest.raises(cytoplex.RemovedFeatureError) as raised:
        cells.select_features(["protein7", "protein8", "protein9"]).normalize_dsb(
            background, isotype_controls=["protein0"]
        )
    assert raised.value.code == "CP-E203"
    _refused(
        lambda: controls(["protein0", "protein0"]), "isotype_controls", "more than once"
    )
    _refused(
        lambda: controls(["protein0"], denoise=False),
        "isotype_controls",
        "denoise is False",
    )
    two = cells.select_features(["protein7", "protein8"])
    with pytest.raises(cytoplex.PlanError, match="features") as raised:
        two.normalize_dsb(background)
    assert raised.value.code == "CP-E215"
    assert _layer(two.normalize_dsb(background, denoise=False)).shape[1] == 2

    changed = sample.raw[sample.n_empty :].copy()
    counts = to_dense(changed.X)
    counts[:, 0] = 4
    changed.X = csr_matrix(counts.astype(np.float32))
    flat = paired(changed, tmp_path / "flat")
    _refused(
        lambda: flat.normalize_dsb(background, isotype_controls=CONTROLS).collect(),
        "isotype_controls",
        "the same count in every cell",
    )
    counts[3, 3] = -1
    changed.X = csr_matrix(counts.astype(np.float32))
    bad = paired(changed, tmp_path / "bad")
    for denoise in (True, False):
        step = bad.normalize_dsb(background, denoise=denoise)
        _refused(step.collect, "layer", "the layer holds -1")
    once = cells.normalize_dsb(background)
    with pytest.raises(cytoplex.PlanError) as raised:
        once.normalize_dsb(background)
    assert raised.value.code == "CP-E220"


def test_a_background_that_hardly_varies_warns(
    atlases: tuple[cytoplex.Atlas, cytoplex.Atlas],
) -> None:
    raw, cells = atlases
    background = raw.dsb_background(cells, **ALL)
    low = pl.when(pl.col("feature_id") == "protein5").then(0.01).otherwise("std")
    atlas = cells.normalize_dsb(background.with_columns(std=low))
    with pytest.warns(UserWarning, match="1 features hardly varies.*'protein5'"):
        atlas.collect()
