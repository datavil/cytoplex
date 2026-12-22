"""Issue 47: the variances of a PCA reach Python, from a plan or a saved store."""

# scipy and anndata ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import json
from pathlib import Path

import cytoplex
import numpy as np
import pytest
from cytoplex import _cytoplex
from cytoplex.errors import CytoplexError
from polars.testing import assert_frame_equal
from scipy.sparse import csr_matrix

pytest.importorskip("anndata")

import anndata
import pandas as pd

N_CELLS, N_FEATURES, WIDTH = 120, 30, 8


@pytest.fixture
def values() -> np.ndarray:
    random = np.random.default_rng(47)
    strength = np.linspace(3, 0.2, N_FEATURES)
    counts = random.poisson(random.gamma(2, strength, (N_CELLS, N_FEATURES)))
    return counts.astype(np.float32)


@pytest.fixture
def plan(tmp_path: Path, values: np.ndarray) -> _cytoplex.Atlas:
    adata = anndata.AnnData(
        csr_matrix(values),
        obs=pd.DataFrame(index=[f"c{number}" for number in range(N_CELLS)]),
        var=pd.DataFrame(index=[f"g{number}" for number in range(N_FEATURES)]),
    )
    atlas = cytoplex.from_anndata(adata, tmp_path / "a.cpx", layout="folder")
    return atlas.pca(layer="counts", n_components=WIDTH, seed=0)


def test_the_ratios_are_those_of_an_exact_pca(
    plan: _cytoplex.Atlas, values: np.ndarray
) -> None:
    frame = plan.embedding("X_pca").variance_ratio()
    assert frame.columns == ["component", "variance", "variance_ratio"]
    assert frame["component"].to_list() == list(range(WIDTH))
    centred = values.astype(np.float64) - values.mean(axis=0, dtype=np.float64)
    exact = np.linalg.svd(centred, compute_uv=False) ** 2 / (N_CELLS - 1)
    np.testing.assert_allclose(frame["variance"], exact[:WIDTH], rtol=1e-5)
    np.testing.assert_allclose(
        frame["variance_ratio"], exact[:WIDTH] / exact.sum(), rtol=1e-5
    )


def test_saving_filtering_and_threads_keep_the_bits(
    plan: _cytoplex.Atlas, tmp_path: Path
) -> None:
    expected = plan.embedding("X_pca").variance_ratio(threads=1)
    plan.sink_zarr(tmp_path / "first.cpx", layout="folder")
    stored = cytoplex.scan(tmp_path / "first.cpx")
    some = stored.filter(cytoplex.cell_column("cell_id") != "c3")
    some.sink_zarr(tmp_path / "second.cpx", layout="folder")
    for atlas in (
        plan,
        plan.collect(),
        stored,
        some,
        cytoplex.scan(tmp_path / "second.cpx"),
    ):
        got = atlas.embedding("X_pca").variance_ratio(threads=4)
        assert_frame_equal(got, expected, check_exact=True)
    # The format version is not raised (decided by the user, Dec 19, 2026).
    root = json.loads((tmp_path / "first.cpx" / "zarr.json").read_text())
    assert root["attributes"]["cytoplex"]["format_version"] == "0.3"


def test_an_embedding_without_variances_is_refused(
    plan: _cytoplex.Atlas, tmp_path: Path
) -> None:
    given = plan.with_embedding("mine", np.ones((N_CELLS, 2), np.float32))
    for name in ("mine", "X_pca_loadings"):
        with pytest.raises(CytoplexError, match="holds no variances") as raised:
            given.embedding(name).variance_ratio()
        assert raised.value.code == "CP-E215"
    # Saved by cytoplex 0.2.0: no variances, and the values read as before.
    plan.sink_zarr(tmp_path / "old.cpx", layout="folder")
    path = tmp_path / "old.cpx" / "embeddings" / "X_pca" / "zarr.json"
    array = json.loads(path.read_text())
    variances = array["attributes"]["cytoplex"].pop("pca")
    path.write_text(json.dumps(array))
    old = cytoplex.scan(tmp_path / "old.cpx").embedding("X_pca")
    assert old.to_numpy().shape == (N_CELLS, WIDTH)
    with pytest.raises(CytoplexError, match=r"0\.2\.0 or older"):
        old.variance_ratio()
    # A list of another length is a damaged store.
    variances["variance"].pop()
    array["attributes"]["cytoplex"]["pca"] = variances
    path.write_text(json.dumps(array))
    with pytest.raises(CytoplexError, match="variance_ratio") as damaged:
        old.to_numpy()
    assert damaged.value.code == "CP-E126"


def test_constant_values_have_no_ratio(tmp_path: Path) -> None:
    adata = anndata.AnnData(csr_matrix(np.ones((20, 5), np.float32)))
    adata.obs_names = [f"c{number}" for number in range(20)]
    adata.var_names = [f"g{number}" for number in range(5)]
    atlas = cytoplex.from_anndata(adata, tmp_path / "a.cpx", layout="folder")
    plan = atlas.pca(layer="counts", n_components=2, seed=0)
    plan.sink_zarr(tmp_path / "b.cpx", layout="folder")
    for source in (plan, cytoplex.scan(tmp_path / "b.cpx")):
        frame = source.embedding("X_pca").variance_ratio()
        assert frame["variance"].to_list() == [0.0, 0.0]
        assert frame["variance_ratio"].is_nan().all()
