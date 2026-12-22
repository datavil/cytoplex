"""Issue #66: ``pca()`` without ``n_components`` on small data.

scanpy's default is 50 components, or one less than the smaller of cells and features when
that is 50 or less. The number is known only when the plan runs, so the steps after
``pca`` are checked too: the store written, the graph, and a component that is not there.
"""

from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import pytest
from cytoplex import Atlas, cell_column, cell_embedding, feature_column

ad = pytest.importorskip("anndata")
sc = pytest.importorskip("scanpy")


def _adata(n_cells: int, n_features: int) -> Any:
    # Falling feature scales keep the variances apart: rounding mixes nearly equal ones.
    scales = 5 * 0.95 ** np.arange(n_features)
    values = np.random.default_rng(0).standard_normal((n_cells, n_features)) * scales
    adata = ad.AnnData(values.astype(np.float32))
    adata.obs_names = [f"c{cell}" for cell in range(n_cells)]
    adata.var_names = [f"G{feature}" for feature in range(n_features)]
    adata.obs["position"] = np.arange(n_cells)
    adata.obs["sample"] = [f"s{cell % 6}" for cell in range(n_cells)]
    adata.var["chosen"] = np.arange(n_features) < 12
    return adata


def _scan(adata: Any, tmp_path: Path) -> Atlas:
    adata.write_h5ad(tmp_path / "in.h5ad")
    cytoplex.convert(tmp_path / "in.h5ad", tmp_path / "in.cpx", layer="x")
    return cytoplex.scan(tmp_path / "in.cpx").with_default_layer("x")


@pytest.mark.parametrize(
    ("n_cells", "n_features"), [(20, 30), (30, 20), (50, 70), (51, 70), (80, 60)]
)
def test_the_default_is_scanpys(tmp_path: Path, n_cells: int, n_features: int) -> None:
    adata = _adata(n_cells, n_features)
    found = _scan(adata, tmp_path).pca(seed=0).embedding("X_pca").to_numpy()
    # In float64: scanpy's own rounding in float32 is larger than cytoplex's.
    adata.X = adata.X.astype(np.float64)
    sc.pp.pca(adata, svd_solver="full", dtype="float64")
    expected = adata.obsm["X_pca"]
    assert found.shape == expected.shape
    signs = np.sign((found * expected).sum(axis=0))
    np.testing.assert_allclose(found * signs, expected, atol=1e-4)


def test_the_default_counts_the_cells_and_features_that_are_left(
    tmp_path: Path,
) -> None:
    atlas = _scan(_adata(80, 60), tmp_path)
    filtered = atlas.filter(cell_column("position") < 10)
    assert filtered.pca(seed=0).embedding("X_pca").to_numpy().shape == (10, 9)
    chosen = atlas.pca(seed=0, features=feature_column("chosen"))
    assert chosen.embedding("X_pca").to_numpy().shape == (80, 11)
    samples = atlas.aggregate("sample", how="mean").pca(layer="x", seed=0)
    assert samples.embedding("X_pca").to_numpy().shape == (6, 5)


def test_steps_after_a_smaller_pca_than_planned(tmp_path: Path) -> None:
    plan = (
        _scan(_adata(80, 60), tmp_path)
        .filter(cell_column("position") < 10)
        .pca(seed=0)
        .neighbors(n_neighbors=4)
    )
    assert "n_components=auto" in plan.explain()
    plan.sink_zarr(tmp_path / "out.cpx")
    stored = cytoplex.scan(tmp_path / "out.cpx")
    assert stored.embedding("X_pca").to_numpy().shape == (10, 9)
    assert len(stored.embedding("X_pca").names()) == 9
    assert len(stored.embedding("X_pca").variance_ratio()) == 9
    assert stored.graph("distances").to_scipy().shape == (10, 10)
    again = cytoplex.from_json(plan.to_json())
    assert again.to_json() == plan.to_json()
    np.testing.assert_array_equal(
        again.embedding("X_pca").to_numpy(), stored.embedding("X_pca").to_numpy()
    )


def test_a_component_the_run_does_not_have_is_refused(tmp_path: Path) -> None:
    plan = _scan(_adata(80, 60), tmp_path).filter(cell_column("position") < 10)
    plan = plan.pca(seed=0)
    last = plan.with_cells(last=cell_embedding("X_pca", 8)).cells.to_polars()
    assert last["last"].null_count() == 0
    with pytest.raises(cytoplex.CytoplexError, match="CP-E215.*9 components"):
        plan.with_cells(none=cell_embedding("X_pca", 9)).cells.to_polars()


def test_a_number_that_is_too_large_is_still_refused(tmp_path: Path) -> None:
    atlas = _scan(_adata(20, 30), tmp_path)
    with pytest.raises(cytoplex.PlanError, match="CP-E215.*n_components=50"):
        atlas.pca(n_components=50, seed=0)
