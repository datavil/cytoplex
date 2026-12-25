"""``regress_out`` against scanpy's ``pp.regress_out`` (issue #87).

What it does: compare the residuals on numeric columns and on a column of categories with
scanpy, and the PCA after ``regress_out`` and ``scale`` on pbmc3k, each within
``tolerances.toml``; check what cytoplex does that scanpy does not (columns that add nothing,
features the columns explain completely, cells without a value), that the threads do not
change a bit, and what is refused.
What it does not: time or measure memory (``performance.md``).
"""

# scanpy, pandas and scipy ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUnknownLambdaType=false

from pathlib import Path

import cytoplex
import numpy as np
import pytest
from cytoplex import _cytoplex, cell_column, feature_column
from cytoplex.qc import features_detected, total_counts

pytest.importorskip("scanpy")

import pandas as pd
import scanpy as sc
from anndata import AnnData
from fixtures.interop import to_anndata
from fixtures.registry import load_fixture
from numpy.typing import NDArray
from parity import tolerance
from parity.matrices import MATRIX_NAMES, MatrixName, make_matrix, paired
from parity.side_by_side import assert_close, to_dense
from scipy.linalg import subspace_angles


def _with_columns(name: MatrixName) -> AnnData:
    """The matrix ``name`` with cell columns to regress out."""
    adata = make_matrix(name)
    values = to_dense(adata.X)
    rng = np.random.default_rng(8)
    adata.obs["depth"] = values.sum(axis=1)
    adata.obs["detected"] = (values > 0).sum(axis=1).astype(np.int64)
    adata.obs["noise"] = rng.normal(50.0, 3.0, adata.n_obs)
    adata.obs["flag"] = rng.random(adata.n_obs) < 0.3
    return adata


def _scanpy(adata: AnnData, keys: str | list[str]) -> NDArray[np.float64]:
    """scanpy's residuals, computed in ``float64`` as cytoplex's are."""
    adata = adata.copy()
    adata.X = to_dense(adata.X)
    result = sc.pp.regress_out(adata, keys, copy=True)
    assert result is not None
    return to_dense(result.X)


def _residuals(atlas: _cytoplex.Atlas) -> NDArray[np.float64]:
    return to_dense(atlas.collect().to_anndata().layers["regressed"])


def _check(
    ours: NDArray[np.float64], theirs: NDArray[np.float64], values: object
) -> None:
    """Compare against the size of each feature's values, which rounding follows."""
    size = np.abs(to_dense(values)).max(axis=0)
    size[size == 0] = 1
    print("largest difference", np.abs((ours - theirs) / size).max())
    assert_close(ours / size, theirs / size, absolute=tolerance("regress_out.values"))


@pytest.mark.parametrize(
    "keys", [["depth"], ["depth", "detected"], ["noise", "depth"]], ids="+".join
)
@pytest.mark.parametrize("name", MATRIX_NAMES)
def test_numbers_are_scanpys(tmp_path: Path, name: MatrixName, keys: list[str]) -> None:
    adata = _with_columns(name)
    atlas = paired(adata, tmp_path / "input").regress_out(keys, layer="counts")
    _check(_residuals(atlas), _scanpy(adata, keys), adata.X)


@pytest.mark.parametrize("key", ["batch", "group"])
@pytest.mark.parametrize("name", MATRIX_NAMES)
def test_categories_are_scanpys(tmp_path: Path, name: MatrixName, key: str) -> None:
    adata = _with_columns(name)
    ours = _residuals(
        paired(adata, tmp_path / "input").regress_out(key, layer="counts")
    )
    theirs = adata.copy()
    theirs.obs[key] = theirs.obs[key].astype("category")
    # scanpy leaves a feature that holds one value as it is (deviations.md).
    varying = np.ptp(to_dense(adata.X), axis=0) > 0
    _check(
        ours[:, varying],
        _scanpy(theirs, key)[:, varying],
        to_dense(adata.X)[:, varying],
    )
    assert not ours[:, ~varying].any()


def test_a_boolean_column_is_a_category_of_two(tmp_path: Path) -> None:
    adata = _with_columns("batches")
    adata.obs["text"] = np.where(adata.obs["flag"], "yes", "no")
    atlas = paired(adata, tmp_path / "input")
    _check(
        _residuals(atlas.regress_out("flag", layer="counts")),
        _residuals(atlas.regress_out("text", layer="counts")),
        adata.X,
    )


def test_columns_that_add_nothing_change_nothing(tmp_path: Path) -> None:
    adata = _with_columns("batches")
    adata.obs["twice"] = 2 * adata.obs["depth"] + 7
    adata.obs["same"] = 3.5
    atlas = paired(adata, tmp_path / "input")
    alone = _residuals(atlas.regress_out("depth", layer="counts"))
    keys = ["depth", "twice", "same", "depth"]
    _check(_residuals(atlas.regress_out(keys, layer="counts")), alone, adata.X)
    # A column of one value is the intercept: each feature is centred.
    values = to_dense(adata.X)
    centred = _residuals(atlas.regress_out("same", layer="counts"))
    _check(centred, values - values.mean(axis=0), adata.X)


def test_a_column_far_from_zero_costs_no_digits(tmp_path: Path) -> None:
    """scanpy inverts the columns as they are; its residuals are off by up to 16 here."""
    adata = _with_columns("batches")
    adata.obs["time"] = 1.7e9 + adata.obs["noise"]
    ours = _residuals(
        paired(adata, tmp_path / "input").regress_out("time", layer="counts")
    )
    values = to_dense(adata.X)
    values -= values.mean(axis=0)
    time = adata.obs["time"].to_numpy() - 1.7e9
    time -= time.mean()
    _check(ours, values - np.outer(time, time @ values) / (time @ time), adata.X)


def test_a_feature_explained_completely_is_empty(tmp_path: Path) -> None:
    adata = _with_columns("batches")
    values = to_dense(adata.X)
    values[:, 0] = 0.1
    values[:, 1] = 3.0 + 0.5 * adata.obs["detected"].to_numpy()
    values[:, 2] = np.arange(adata.n_obs) % 9
    adata.obs["log"] = np.log1p(values[:, 2])
    adata.X = values.astype(np.float32)
    atlas = paired(adata, tmp_path / "input").regress_out(
        ["detected", "depth"], layer="counts"
    )
    ours = to_dense(atlas.scale().collect().to_anndata().layers["scaled"])
    assert not ours[:, :2].any()
    assert ours[:, 2:].any()
    # The layer's float32 rounding of the column is no residual.
    logged = paired(adata, tmp_path / "logged").log1p(layer="counts").regress_out("log")
    ours = to_dense(logged.scale().collect().to_anndata().layers["scaled"])
    assert not ours[:, 2].any()
    assert ours[:, 3:].any()


def test_the_fit_is_over_the_cells_that_reach_the_step(tmp_path: Path) -> None:
    adata = _with_columns("batches")
    atlas = paired(adata, tmp_path / "input")
    kept = cell_column("batch") != "b2"
    before = atlas.filter(kept).regress_out("depth", layer="counts")
    chosen = (adata.obs["batch"] != "b2").to_numpy()
    _check(_residuals(before), _scanpy(adata[chosen].copy(), "depth"), adata.X)
    after = atlas.regress_out("depth", layer="counts").filter(kept)
    _check(_residuals(after), _scanpy(adata, "depth")[chosen], adata.X)


def test_columns_the_plan_computes(tmp_path: Path) -> None:
    """QC metrics and clusters are known only when the plan runs."""
    adata = _with_columns("dense")
    atlas = paired(adata, tmp_path / "input")
    computed = atlas.with_cells(
        a=total_counts(layer="counts"), b=features_detected(layer="counts")
    )
    _check(
        _residuals(computed.regress_out(["a", "b"], layer="counts")),
        _residuals(atlas.regress_out(["depth", "detected"], layer="counts")),
        adata.X,
    )
    clustered = (
        atlas.pca(layer="counts", n_components=5, seed=0).neighbors().leiden(seed=0)
    )
    result = clustered.regress_out("leiden", layer="counts").collect().to_anndata()
    values = pd.DataFrame(to_dense(adata.X))
    means = values.groupby(result.obs["leiden"].astype(str).to_numpy()).transform(
        "mean"
    )
    _check(to_dense(result.layers["regressed"]), (values - means).to_numpy(), adata.X)


@pytest.mark.parametrize("keys", ["batch", ["depth", "detected"]], ids=str)
def test_the_same_on_any_number_of_threads(
    tmp_path: Path, keys: str | list[str]
) -> None:
    atlas = paired(_with_columns("narrow"), tmp_path / "input").regress_out(
        keys, layer="counts"
    )
    one, four = (
        to_dense(atlas.collect(threads=threads).to_anndata().layers["regressed"])
        for threads in (1, 4)
    )
    np.testing.assert_array_equal(one, four)


def test_the_workflow_on_pbmc3k(tmp_path: Path) -> None:
    """The steps scanpy's older tutorial runs, as a user types them."""
    adata = to_anndata(load_fixture("pbmc3k"))
    n_components = 10
    atlas = (
        paired(adata, tmp_path / "input")
        .with_cells(
            depth=total_counts(layer="counts"), genes=features_detected(layer="counts")
        )
        .normalize_total(layer="counts", target_sum=1e4)
        .log1p()
        .highly_variable_genes(n_top_genes=2000)
        .filter(feature_column("highly_variable"))
        .regress_out(["depth", "genes"])
        .scale(max_value=10)
        .pca(n_components=n_components, seed=0)
    )
    result = atlas.collect().to_anndata()
    counts = to_dense(adata.X)
    adata.obs["depth"] = counts.sum(axis=1)
    adata.obs["genes"] = (counts > 0).sum(axis=1).astype(np.float64)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    adata = adata[:, result.var_names].copy()
    adata.X = to_dense(adata.X)
    sc.pp.regress_out(adata, ["depth", "genes"])
    sc.pp.scale(adata, max_value=10)
    sc.pp.pca(adata, n_comps=n_components, svd_solver="full")
    ours, theirs = (
        np.asarray(embedding, dtype=np.float64)
        for embedding in (result.obsm["X_pca"], adata.obsm["X_pca"])
    )
    assert_close(
        ours.var(axis=0, ddof=1),
        adata.uns["pca"]["variance"],
        relative=tolerance("regress_out.pca_variance"),
    )
    angles = subspace_angles(ours, theirs)
    print("largest angle", angles.max())
    assert angles.max() < tolerance("regress_out.pca_angle")


def test_what_is_refused(tmp_path: Path) -> None:
    adata = _with_columns("batches")
    adata.obs["gap"] = adata.obs["depth"].where(adata.obs["depth"] > 5)
    adata.obs["label"] = pd.Categorical(
        adata.obs["batch"].where(adata.obs["batch"] != "b2")
    )
    adata.obs["infinite"] = np.where(adata.obs["flag"], np.inf, 1.0)
    atlas = paired(adata, tmp_path / "input").with_default_layer("counts")
    for run in (
        lambda: atlas.regress_out([]),
        lambda: atlas.regress_out(["depth", "batch"]),
        lambda: atlas.regress_out("cell_id"),
        lambda: atlas.regress_out(3),  # pyright: ignore[reportArgumentType]
        # Known when the plan runs.
        lambda: atlas.regress_out("label").collect(),
        lambda: atlas.regress_out("infinite").collect(),
    ):
        with pytest.raises(cytoplex.PlanError) as raised:
            run()
        assert raised.value.code == "CP-E215"
    with pytest.raises(cytoplex.PlanError, match="cell 'cell"):
        atlas.regress_out("label").collect()
    with pytest.raises(cytoplex.ResolutionError):
        atlas.regress_out("missing")
    # The refusal's own advice.
    atlas.filter(cell_column("label").is_not_null()).regress_out("label").collect()


def test_the_plan_reads_back(tmp_path: Path) -> None:
    atlas = paired(_with_columns("dense"), tmp_path / "input")
    for keys in ("batch", ["depth", "flag"]):
        plan = atlas.regress_out(keys, layer="counts")
        assert str(cytoplex.from_json(plan.to_json())) == str(plan)
        assert "densifies" in plan.explain()
        assert _residuals(cytoplex.from_json(plan.to_json())).any()
