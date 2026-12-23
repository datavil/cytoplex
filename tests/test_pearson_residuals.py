"""Analytic Pearson residuals against scanpy's ``experimental.pp`` (issue #40).

What it does: compare ``highly_variable_genes(flavor="pearson_residuals")``,
``normalize_pearson_residuals`` and the PCA of the residuals of the selected genes with
scanpy on the matrices of :mod:`parity.matrices` (and pbmc3k for the whole recipe), with
other values of ``theta`` and ``clip``, with batches, at several thread counts; and check
what cytoplex does where scanpy divides 0 by 0 (a cell or a gene without counts).

What it does not: compare ranks between genes whose residual variances are equal but for
rounding (numpy orders them unstably, cytoplex in feature order, ``deviations.md``).
"""

# scanpy, pandas and scipy ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import pytest
from cytoplex import cell_column, feature_column

pytest.importorskip("scanpy")

import pandas as pd
import scanpy as sc
from anndata import AnnData
from fixtures.interop import to_anndata
from fixtures.registry import load_fixture
from numpy.typing import NDArray
from parity import tolerance
from parity.matrices import MatrixName, make_matrix, paired
from parity.side_by_side import assert_close, column, to_dense
from scipy.linalg import subspace_angles
from scipy.sparse import csr_matrix

FLAVOR = "pearson_residuals"
COUNTS: tuple[MatrixName, ...] = ("sparse", "dense", "batches", "wide", "integers")


def _counts(name: MatrixName) -> AnnData:
    """The matrix ``name`` without its empty cells, which make scanpy's answer NaN."""
    adata = make_matrix(name)
    return adata[to_dense(adata.X).any(axis=1)].copy()


def _scanpy_genes(adata: AnnData, **options: Any) -> pd.DataFrame:
    table = sc.experimental.pp.highly_variable_genes(
        adata, flavor=FLAVOR, inplace=False, **options
    )
    assert table is not None
    return table


def _in_float64(adata: AnnData) -> AnnData:
    """The same counts for scanpy to compute on in ``float64``, as cytoplex does."""
    adata = adata.copy()
    adata.X = csr_matrix(to_dense(adata.X))
    return adata


def _has_ties(variances: NDArray[np.float64], n_top_genes: int) -> bool:
    """Whether two of the first genes' variances are equal but for rounding (measured: 3e-14
    between scanpy and cytoplex)."""
    ranked = np.sort(variances)[::-1][: n_top_genes + 1]
    return bool((np.diff(ranked) >= -1e-12 * ranked[1:]).any())


def _residuals(
    counts: NDArray[np.float64], theta: float = 100, clip: float | None = None
) -> NDArray[np.float64]:
    """The definition: 0 where a cell or a gene has no counts."""
    mu = np.outer(counts.sum(axis=1), counts.sum(axis=0)) / counts.sum()
    bound = np.sqrt(len(counts)) if clip is None else clip
    with np.errstate(invalid="ignore"):
        residuals = (counts - mu) / np.sqrt(mu + mu * mu / theta)
    return np.where(mu > 0, np.clip(residuals, -bound, bound), 0)


@pytest.mark.parametrize("batch_key", [None, "batch"])
@pytest.mark.parametrize(
    ("theta", "clip"), [(None, None), (1.0, None), (100.0, 3.0), (np.inf, np.inf)]
)
@pytest.mark.parametrize("name", COUNTS)
def test_genes_are_scanpys(
    tmp_path: Path,
    name: MatrixName,
    theta: float | None,
    clip: float | None,
    batch_key: str | None,
) -> None:
    adata = _counts(name)
    n_top_genes = adata.n_vars // 5
    exact_input = _in_float64(adata)
    model: dict[str, float | None] = {"theta": 100 if theta is None else theta}
    reference = _scanpy_genes(
        exact_input, n_top_genes=n_top_genes, batch_key=batch_key, clip=clip, **model
    )
    atlas = paired(adata, tmp_path / "input").highly_variable_genes(
        layer="counts",
        flavor=FLAVOR,
        n_top_genes=n_top_genes,
        batch_key=batch_key,
        theta=theta,
        clip=clip,
    )
    table = atlas.features.to_polars()
    for statistic in ("means", "variances", "residual_variances"):
        assert_close(
            column(table, statistic),
            reference[statistic],
            relative=tolerance("pearson_residuals.statistics"),
        )
    if batch_key is None:
        # In cytoplex's order scanpy's variances never go up, but for rounding.
        rank = column(table, "highly_variable_rank")
        order = np.argsort(np.where(np.isnan(rank), np.inf, rank), kind="stable")
        ranked = reference["residual_variances"].to_numpy()[order[:n_top_genes]]
        assert (np.diff(ranked) <= 1e-12 * ranked[1:]).all()
        parts = [exact_input]
    else:
        labels = exact_input.obs[batch_key]
        parts = [exact_input[labels == label].copy() for label in np.unique(labels)]
        clip = np.sqrt(parts[0].n_obs) if clip is None else clip
    ties = [
        _has_ties(
            _scanpy_genes(part, n_top_genes=n_top_genes, clip=clip, **model)[
                "residual_variances"
            ].to_numpy(),
            n_top_genes,
        )
        for part in parts
    ]
    if any(ties):
        assert name in ("sparse", "wide")
        return
    exact = ["highly_variable", "highly_variable_rank"]
    if batch_key is not None:
        exact += ["highly_variable_nbatches", "highly_variable_intersection"]
    for flag in exact:
        assert_close(column(table, flag), reference[flag])


@pytest.mark.parametrize("labels", [["10", "9"], [10, 9]])
def test_the_clip_is_the_first_batchs(tmp_path: Path, labels: list[Any]) -> None:
    # scanpy keeps the first batch's square root for the others, in np.unique's order:
    # "10" before "9" as text, 9 before 10 as numbers.
    adata = _counts("batches")
    adata.obs["batch"] = np.where(np.arange(adata.n_obs) < 60, labels[0], labels[1])
    reference = _scanpy_genes(_in_float64(adata), n_top_genes=20, batch_key="batch")
    atlas = paired(adata, tmp_path / "input").highly_variable_genes(
        layer="counts", flavor=FLAVOR, n_top_genes=20, batch_key="batch"
    )
    assert_close(
        column(atlas.features.to_polars(), "residual_variances"),
        reference["residual_variances"],
        relative=tolerance("pearson_residuals.statistics"),
    )


@pytest.mark.parametrize(
    ("theta", "clip"), [(None, None), (1.0, None), (100.0, 3.0), (np.inf, np.inf)]
)
@pytest.mark.parametrize("name", COUNTS)
def test_residuals_are_scanpys(
    tmp_path: Path, name: MatrixName, theta: float | None, clip: float | None
) -> None:
    adata = _counts(name)
    adata = adata[:, to_dense(adata.X).any(axis=0)].copy()
    atlas = paired(adata, tmp_path / "input").normalize_pearson_residuals(
        layer="counts", theta=theta, clip=clip
    )
    result = atlas.collect().to_anndata()
    # scanpy works in the data's dtype; cytoplex in float64, rounded once.
    adata.X = to_dense(adata.X)
    sc.experimental.pp.normalize_pearson_residuals(
        adata, theta=100 if theta is None else theta, clip=clip
    )
    assert_close(
        to_dense(result.layers["pearson_residuals"]),
        to_dense(adata.X),
        relative=tolerance("pearson_residuals.values"),
    )


def test_without_counts_the_residual_is_zero(tmp_path: Path) -> None:
    adata = make_matrix("sparse")
    counts = to_dense(adata.X)
    assert not counts.any(axis=1).all()
    assert not counts.any(axis=0).all()
    atlas = paired(adata, tmp_path / "input")
    result = atlas.normalize_pearson_residuals(layer="counts").collect().to_anndata()
    expected = _residuals(counts)
    assert_close(
        to_dense(result.layers["pearson_residuals"]),
        expected,
        relative=tolerance("pearson_residuals.values"),
    )
    genes = atlas.highly_variable_genes(layer="counts", flavor=FLAVOR, n_top_genes=9)
    assert_close(
        column(genes.features.to_polars(), "residual_variances"),
        expected.var(axis=0),
        relative=tolerance("pearson_residuals.statistics"),
    )


@pytest.mark.parametrize("batch_key", [None, "batch"])
def test_the_same_on_any_number_of_threads(
    tmp_path: Path, batch_key: str | None
) -> None:
    atlas = (
        paired(make_matrix("batches"), tmp_path / "input")
        .highly_variable_genes(
            layer="counts", flavor=FLAVOR, n_top_genes=50, batch_key=batch_key
        )
        .filter(feature_column("highly_variable"))
        .normalize_pearson_residuals(layer="counts")
    )
    one, four = (atlas.collect(threads=threads) for threads in (1, 4))
    assert one.features.to_polars().equals(four.features.to_polars())
    first, second = (
        to_dense(result.to_anndata().layers["pearson_residuals"])
        for result in (one, four)
    )
    np.testing.assert_array_equal(first, second)


def test_pca_of_the_residuals_of_the_selected_genes(tmp_path: Path) -> None:
    """scanpy's ``recipe_pearson_residuals`` on pbmc3k, as a user types it."""
    adata = to_anndata(load_fixture("pbmc3k"))
    n_top_genes, n_components = 2000, 10
    atlas = (
        paired(adata, tmp_path / "input")
        .highly_variable_genes(layer="counts", flavor=FLAVOR, n_top_genes=n_top_genes)
        .filter(feature_column("highly_variable"))
        .normalize_pearson_residuals(layer="counts")
        .pca(n_components=n_components, seed=0)
    )
    result = atlas.collect().to_anndata()
    reference = _scanpy_genes(adata, n_top_genes=n_top_genes)
    chosen = reference["highly_variable"].to_numpy()
    assert set(result.var_names) == set(adata.var_names[chosen])
    adata = adata[:, chosen].copy()
    adata.X = to_dense(adata.X)
    sc.experimental.pp.normalize_pearson_residuals(adata)
    sc.pp.pca(adata, n_comps=n_components, svd_solver="full")
    ours, theirs = result.obsm["X_pca"], adata.obsm["X_pca"]
    assert_close(
        np.asarray(ours).var(axis=0, ddof=1),
        adata.uns["pca"]["variance"],
        relative=tolerance("pearson_residuals.pca_variance"),
    )
    angles = subspace_angles(
        np.asarray(ours, dtype=np.float64), np.asarray(theirs, dtype=np.float64)
    )
    print("largest angle", angles.max())
    assert angles.max() < tolerance("pearson_residuals.pca_angle")


def test_what_is_refused(tmp_path: Path) -> None:
    atlas = paired(make_matrix("fractional"), tmp_path / "input")
    for run in (
        lambda: atlas.highly_variable_genes(layer="counts", flavor=FLAVOR),
        lambda: atlas.highly_variable_genes(layer="counts", theta=10),
        lambda: atlas.highly_variable_genes(layer="counts", clip=10),
        lambda: atlas.normalize_pearson_residuals(layer="counts", theta=0),
        lambda: atlas.normalize_pearson_residuals(layer="counts", theta=float("nan")),
        lambda: atlas.normalize_pearson_residuals(layer="counts", clip=-1),
        # Not counts: known when the plan runs.
        lambda: atlas.normalize_pearson_residuals(layer="counts").collect(),
        lambda: (
            atlas.highly_variable_genes(layer="counts", flavor=FLAVOR, n_top_genes=5)
            .filter(cell_column("batch").is_not_null())
            .collect()
        ),
    ):
        with pytest.raises(cytoplex.PlanError) as raised:
            run()
        assert raised.value.code == "CP-E215"


def test_the_plan_reads_back(tmp_path: Path) -> None:
    atlas = (
        paired(make_matrix("dense"), tmp_path / "input")
        .highly_variable_genes(
            layer="counts", flavor=FLAVOR, n_top_genes=5, theta=float("inf"), clip=9
        )
        .normalize_pearson_residuals(layer="counts", theta=float("inf"))
    )
    assert "theta=inf" in str(atlas)
    assert str(cytoplex.from_json(atlas.to_json())) == str(atlas)
    assert "densifies" in atlas.explain()
