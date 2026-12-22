"""Issue 35: reading some features skips the other feature blocks and changes no value."""

# scipy and anndata ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from pathlib import Path

import anndata
import cytoplex
import numpy as np
import pandas as pd
import polars as pl
import pytest
from cytoplex import _cytoplex
from cytoplex import gene_expression as feature
from scipy.sparse import random as random_matrix

N_CELLS, N_FEATURES = 5000, 3000
"""More than one block of cells, and of features (1,024 features each)."""


@pytest.fixture(scope="module")
def opened(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, np.ndarray]:
    """A store with the layers ``counts`` and ``log``, and the values of ``counts``."""
    folder = tmp_path_factory.mktemp("features")
    matrix = random_matrix(
        N_CELLS, N_FEATURES, 0.05, "csr", np.float32, np.random.default_rng(35)
    )
    matrix.data = np.ceil(matrix.data * 9)
    adata = anndata.AnnData(
        matrix,
        obs=pd.DataFrame(index=[f"c{number}" for number in range(N_CELLS)]),
        var=pd.DataFrame(index=[f"g{number}" for number in range(N_FEATURES)]),
    )
    adata.layers["log"] = matrix.log1p()
    adata.write_h5ad(folder / "a.h5ad")
    cytoplex.convert(folder / "a.h5ad", folder / "a.cpx")
    return folder / "a.cpx", matrix.toarray()


PICKS = [[0], [2999], [1023, 1024], [2500, 3], [2047, 5, 1030]]


def _values(frame: pl.DataFrame) -> np.ndarray:
    return frame.drop("cell_id").to_numpy()


@pytest.mark.parametrize("threads", [1, 4])
@pytest.mark.parametrize("picks", PICKS)
def test_features_read_alone_have_their_values(
    opened: tuple[Path, np.ndarray], picks: list[int], threads: int
) -> None:
    store, counts = opened
    atlas = cytoplex.scan(store)
    names = [f"g{pick}" for pick in picks]
    pulled = atlas.pull_features(names, layer="counts", threads=threads)
    np.testing.assert_array_equal(_values(pulled), counts[:, picks])
    chosen = atlas.select_features(names)
    np.testing.assert_array_equal(
        chosen.layer("counts").to_scipy(threads=threads).toarray(), counts[:, picks]
    )
    again = chosen.pull_features(names[-1:], layer="counts", threads=threads)
    np.testing.assert_array_equal(_values(again), counts[:, picks[-1:]])


def _steps(atlas: _cytoplex.Atlas) -> dict[str, _cytoplex.Atlas]:
    """Plans whose later steps need other features than the one read at the end."""
    expressed = atlas.filter(feature("g2999", layer="counts") > 0)
    return {
        "a filter on another feature": expressed,
        "a filter, then a selection": expressed.select_features(["g1500", "g7"]),
        "a computed layer": atlas.normalize_total(layer="counts", into="norm").filter(
            feature("g2999", layer="counts") > 0
        ),
    }


@pytest.mark.parametrize(
    "name",
    ["a filter on another feature", "a filter, then a selection", "a computed layer"],
)
def test_other_steps_still_get_their_features(
    opened: tuple[Path, np.ndarray], name: str
) -> None:
    store, counts = opened
    plan = _steps(cytoplex.scan(store))[name]
    kept = counts[counts[:, 2999] > 0]
    assert 0 < len(kept) < N_CELLS
    pulled = plan.pull_features(["g7"], layer="counts")
    np.testing.assert_array_equal(_values(pulled), kept[:, [7]])


def test_whole_layers_and_totals_still_read_every_feature(
    opened: tuple[Path, np.ndarray],
) -> None:
    store, counts = opened
    atlas = cytoplex.scan(store)
    expressed = atlas.filter(feature("g2999", layer="counts") > 0)
    kept = counts[counts[:, 2999] > 0]
    np.testing.assert_array_equal(expressed.layer("counts").to_scipy().toarray(), kept)
    normalized = atlas.normalize_total(target_sum=100.0, layer="counts", into="norm")
    pulled = _values(normalized.pull_features(["g7"], layer="norm"))[:, 0]
    expected = counts[:, 7] * 100.0 / counts.sum(axis=1)
    np.testing.assert_allclose(pulled, expected, rtol=1e-5)
    # Two layers in one read, one feature each.
    both = atlas.select(
        a=feature("g7", layer="counts"), b=feature("g2999", layer="log")
    )
    np.testing.assert_array_equal(both["a"].to_numpy(), counts[:, 7])
    np.testing.assert_allclose(both["b"].to_numpy(), np.log1p(counts[:, 2999]))
