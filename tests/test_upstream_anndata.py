"""Tests ported from anndata's own test suite (anndata 0.13.4, BSD-3-Clause).

Each docstring names the test it ports; inputs and expected values are anndata's, the
calls cytoplex's. Licence, commit and stored files: ``tests/upstream/NOTICE.md``. Skips
where anndata has no wheels.

What it does not: compare on the fixtures of task 1.5
(``crates/cytoplex-store/tests/it/import_parity.rs`` does).
"""

# anndata, pandas, scipy and h5py ship without complete type information; strict
# pyright cannot see their types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex._cytoplex import Atlas
from numpy.typing import NDArray

pytest.importorskip("anndata")

STORED = Path(__file__).parent / "upstream" / "anndata"
MAX_BYTES = 1 << 30


def _converted(source: Path) -> Atlas:
    """``source`` converted next to it, its ``X`` in the layer ``X``."""
    store = source.with_suffix(".cpx")
    cytoplex.convert(source, store, layer="X")
    return cytoplex.scan(store)


def _dense(atlas: Atlas, layer: str = "X") -> NDArray[np.float32 | np.uint32]:
    return atlas.layer(layer).to_dense(max_bytes=MAX_BYTES)


@pytest.mark.parametrize("version", ["v0.11.4", "v0.13.3"])
def test_backwards_compat_files(tmp_path: Path, version: str) -> None:
    """anndata 0.13.4, ``tests/test_io_backwards_compat.py::test_backwards_compat_files``:
    files written by older versions, against what today's anndata reads from them (there:
    the ``.h5ad`` against a zarr copy, which ``convert`` does not read).

    Elements are read one by one: ``obsm`` of v0.13.3 needs the package ``awkward``.
    """
    import h5py
    from anndata.io import read_elem

    archive = STORED / version / "adata.h5ad"
    cytoplex.convert(archive, tmp_path / "a.cpx", layer="X")
    atlas = cytoplex.scan(tmp_path / "a.cpx")
    file: Any
    with h5py.File(archive) as file:
        obs: Any = read_elem(file["obs"])
        var: Any = read_elem(file["var"])
        stored_layers: Any = read_elem(file["layers"])
        layers: dict[str, Any] = {**stored_layers}
        if "X" in file:
            layers["X"] = read_elem(file["X"])
    assert (len(obs), len(var)) == (10, 20)
    assert (len(layers) == 0) == (version == "v0.11.4"), "that file holds no matrix"
    assert atlas.cell_ids().to_list() == obs.index.tolist()
    assert atlas.feature_ids().to_list() == var.index.tolist()
    for frame, expected in (
        (atlas.cells.to_polars(), obs),
        (atlas.features.to_polars(), var),
    ):
        assert frame.columns[1:] == expected.columns.tolist()
        for name in expected.columns:
            missing = expected[name].isna().tolist()
            assert frame[name].is_null().to_list() == missing, name
            values = expected[name][~expected[name].isna()].tolist()
            assert frame[name].drop_nulls().to_list() == values, name
    stored = {str(layer["name"]) for layer in atlas.schema()["layers"]}
    assert stored == set(layers)
    for name, matrix in layers.items():
        dense = matrix.toarray() if hasattr(matrix, "toarray") else np.asarray(matrix)
        np.testing.assert_array_equal(_dense(atlas, name), dense.astype(np.float32))


def test_backwards_compat_files_before_0_8(tmp_path: Path) -> None:
    """anndata 0.13.4, ``tests/test_io_backwards_compat.py::test_backwards_compat_files``
    on v0.7.8: cytoplex refuses files from before anndata 0.8 (deviations.md "Old and
    partial .h5ad files") and says what to do."""
    source = STORED / "v0.7.8" / "adata.h5ad"
    with pytest.raises(cytoplex.InputFileError) as raised:
        cytoplex.convert(source, tmp_path / "a.cpx")
    assert raised.value.code == "CP-E120"
    assert "encoding-type" in str(raised.value)
    assert "save it again with write_h5ad" in str(raised.value)
    assert not (tmp_path / "a.cpx").exists()


@pytest.mark.parametrize("container", ["dense", "csr", "csc"])
@pytest.mark.parametrize(
    "dtype", ["uint8", "int8", "int32", "int64", "float32", "float64"]
)
def test_io_dtype(tmp_path: Path, dtype: str, container: str) -> None:
    """anndata 0.13.4, ``tests/test_readwrite.py::test_io_dtype``: every matrix dtype is
    read, with its values. cytoplex stores integers as ``uint32`` and floats as
    ``float32`` (deviations.md "Layer value dtype")."""
    from anndata import AnnData
    from scipy.sparse import csc_matrix, csr_matrix

    values = np.array([[1, 0], [3, 0], [5, 6]], dtype)
    form = {"dense": np.asarray, "csr": csr_matrix, "csc": csc_matrix}[container]
    AnnData(form(values)).write_h5ad(tmp_path / "a.h5ad")
    stored = _dense(_converted(tmp_path / "a.h5ad"))
    assert stored.dtype == (np.float32 if dtype.startswith("float") else np.uint32)
    np.testing.assert_array_equal(stored, values)


@pytest.mark.parametrize(
    ("n_minor", "index_dtype"),
    [(2**8 - 1, "uint8"), (2**8, "uint16"), (2**16, "uint32")],
)
@pytest.mark.parametrize("form", ["csr", "csc"])
def test_write_indices_min(
    tmp_path: Path, n_minor: int, index_dtype: str, form: str
) -> None:
    """anndata 0.13.4, ``tests/test_io_elementwise.py::test_write_indices_min``: sparse
    indices stored in the smallest unsigned dtype that holds the axis length (anndata's
    larger cases have billions of features or cells, too many for a table)."""
    import anndata
    import h5py
    from scipy.sparse import csc_matrix, csr_matrix

    row, column = (10, n_minor - 1) if form == "csr" else (n_minor - 1, 10)
    shape = (20, n_minor) if form == "csr" else (n_minor, 20)
    make = csr_matrix if form == "csr" else csc_matrix
    matrix = make((np.array([10]), ([row], [column])), shape=shape)
    settings: Any = anndata.settings
    with settings.override(write_csr_csc_indices_with_min_possible_dtype=True):
        anndata.AnnData(matrix).write_h5ad(tmp_path / "a.h5ad")
    with h5py.File(tmp_path / "a.h5ad") as file:
        indices: Any = file["X/indices"]
        assert indices.dtype == index_dtype, "the file does not test the dtype"
    stored = _converted(tmp_path / "a.h5ad").layer("X").to_scipy().tocoo()
    assert stored.shape == shape
    assert stored.row.tolist() == [row]
    assert stored.col.tolist() == [column]
    assert stored.data.tolist() == [10]


@pytest.mark.parametrize("as_categories", [True, False], ids=["str2cat", "preserve"])
def test_write_categorical(tmp_path: Path, as_categories: bool) -> None:
    """anndata 0.13.4, ``tests/test_readwrite.py::test_write_categorical``: missing
    values of string and categorical columns. Both come back as categories
    (deviations.md ".h5ad export tables")."""
    import anndata
    import pandas as pd

    obs = pd.DataFrame(
        {
            "str": pd.array(["a", "a", "b", pd.NA, pd.NA], dtype="string"),
            "cat": pd.Categorical(["a", "a", "b", None, None]),
        },
        index=list("vwxyz"),
    )
    if as_categories:
        obs["obj"] = pd.Series(["a", "a", "b", None, None], obs.index, dtype=object)
    settings: Any = anndata.settings
    with settings.override(allow_write_nullable_strings=True):
        anndata.AnnData(np.ones((5, 2), np.float32), obs=obs).write_h5ad(
            tmp_path / "a.h5ad", convert_strings_to_categoricals=as_categories
        )
    atlas = _converted(tmp_path / "a.h5ad")
    cells = atlas.cells.to_polars()
    back: Any = atlas.to_anndata()
    for name in obs.columns:
        assert cells[name].dtype == pl.Enum(["a", "b"])
        assert cells[name].to_list() == ["a", "a", "b", None, None]
        assert back.obs[name].isna().tolist() == obs[name].isna().tolist()
        assert back.obs[name].dropna().tolist() == ["a", "a", "b"]


def test_write_x_none(tmp_path: Path) -> None:
    """anndata 0.13.4, ``tests/test_readwrite.py::test_write_x_none``: tables without a
    matrix, through a store and back."""
    import h5py
    from anndata import AnnData, read_h5ad

    ones = np.ones(10)
    AnnData(shape=(10, 10), obs={"a": ones}, var={"b": ones}).write_h5ad(
        tmp_path / "a.h5ad"
    )
    atlas = _converted(tmp_path / "a.h5ad")
    assert atlas.schema()["layers"] == []
    atlas.sink_h5ad(tmp_path / "back.h5ad")
    with h5py.File(tmp_path / "back.h5ad") as file:
        assert "X" not in file
    back: Any = read_h5ad(tmp_path / "back.h5ad")
    assert back.shape == (10, 10)
    assert back.obs["a"].tolist() == back.var["b"].tolist() == ones.tolist()


def test_concatenate_dense(tmp_path: Path) -> None:
    """anndata 0.13.4, ``tests/test_concatenate.py::test_concatenate_dense``: three
    samples, two with their features in another order, joined both ways.

    A feature a sample lacks is 0, not NaN (R9), repeated cell IDs need ``"suffix"``, and
    ``merge="first"`` and ``obsm`` have no counterpart (deviations.md).
    """
    import pandas as pd
    from anndata import AnnData

    matrix = np.array([[1, 2, 3], [4, 5, 6]])
    sources: list[Path] = []
    for name, cells, features in (
        ("one", ["s1", "s2"], ["a", "b", "c"]),
        ("two", ["s3", "s4"], ["d", "c", "b"]),
        ("three", ["s1", "s2"], ["d", "c", "b"]),
    ):
        sources.append(tmp_path / f"{name}.h5ad")
        AnnData(
            matrix,
            obs=pd.DataFrame(index=cells),
            var=pd.DataFrame(index=features),
            layers={"Xs": matrix},
        ).write_h5ad(sources[-1])
    inner = [[2, 3], [5, 6], [3, 2], [6, 5], [3, 2], [6, 5]]
    outer = [
        [1, 2, 3, 0],
        [4, 5, 6, 0],
        [0, 3, 2, 1],
        [0, 6, 5, 4],
        [0, 3, 2, 1],
        [0, 6, 5, 4],
    ]
    for join, features, expected in (
        ("inner", ["b", "c"], inner),
        ("outer", ["a", "b", "c", "d"], outer),
    ):
        store = tmp_path / f"{join}.cpx"
        cytoplex.concat(
            sources,
            store,
            join="inner" if join == "inner" else "outer",
            label="batch",
            keys=["a1", "a2", "a3"],
            layer="X",
            on_duplicate_ids="suffix",
        )
        atlas = cytoplex.scan(store)
        assert atlas.feature_ids().to_list() == features
        assert atlas.cell_ids().to_list() == ["s1", "s2", "s3", "s4", "s1-1", "s2-1"]
        batches = atlas.cells.to_polars()["batch"]
        assert batches.dtype == pl.Enum(["a1", "a2", "a3"])
        assert batches.to_list() == ["a1", "a1", "a2", "a2", "a3", "a3"]
        for layer in ("X", "Xs"):
            np.testing.assert_array_equal(_dense(atlas, layer), expected)
