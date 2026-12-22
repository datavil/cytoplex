"""``cytoplex.convert`` from Python: arguments, duplicate IDs, empty inputs, coded errors.

Values against anndata for every fixture and input format are checked by the Rust test
``crates/cytoplex-store/tests/it/import_parity.rs`` (it reads the store with the tile reader).
These tests cover the Python surface: the doctest, ``on_duplicate_ids``, 0-cell and
0-feature inputs, and the coded error of each failure. Tests that write ``.h5ad`` files
need anndata or h5py and skip without them.
"""

# h5py, pandas and anndata ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import doctest
import gzip
import json
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import _convert


def _mtx_dir(
    folder: Path,
    entries: list[tuple[int, int, str]],
    barcodes: list[str],
    feature_ids: list[str],
    field: str = "integer",
    gzipped: bool = False,
) -> Path:
    """Write a 10x matrix directory (features x cells, 1-based entries)."""
    folder.mkdir(parents=True, exist_ok=True)
    lines = [f"%%MatrixMarket matrix coordinate {field} general", "% a comment"]
    lines.append(f"{len(feature_ids)} {len(barcodes)} {len(entries)}")
    lines += [f"{feature} {cell} {value}" for feature, cell, value in entries]
    texts = {
        "matrix.mtx": "\n".join(lines) + "\n",
        "barcodes.tsv": "".join(f"{barcode}\n" for barcode in barcodes),
        "features.tsv": "".join(
            f"{feature_id}\tSYM{position}\tGene Expression\n"
            for position, feature_id in enumerate(feature_ids)
        ),
    }
    for name, text in texts.items():
        if gzipped:
            (folder / f"{name}.gz").write_bytes(gzip.compress(text.encode()))
        else:
            (folder / name).write_text(text)
    return folder


def _schema(store: Path) -> dict[str, Any]:
    return json.loads((store / "schema.json").read_text())


def _error(raised: pytest.ExceptionInfo[cytoplex.CytoplexError], code: str) -> str:
    assert raised.value.code == code
    return str(raised.value)


def test_docstring_example_runs() -> None:
    finder = doctest.DocTestFinder()
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    for test in finder.find(_convert.convert, "convert", globs={}):
        runner.run(test)
    assert runner.failures == 0
    assert runner.tries > 0


def test_mtx_values_tables_and_layer_name(tmp_path: Path) -> None:
    source = _mtx_dir(
        tmp_path / "in",
        [(3, 2, "4"), (1, 1, "2"), (1, 1, "3"), (2, 2, "0")],
        ["c1", "c2"],
        ["g1", "g2", "g3"],
        gzipped=True,
    )
    store = tmp_path / "out.cpx"
    cytoplex.convert(source / "matrix.mtx.gz", store, layer="raw", layout="folder")
    schema = _schema(store)
    # The repeated (1, 1) entry is summed and the explicit 0 dropped, as scipy does.
    assert schema["layers"] == [{"name": "raw", "dtype": "uint32", "nnz": 2}]
    features = pl.read_parquet(store / "features.parquet")
    assert features.columns == ["feature_id", "symbol", "feature_type"]
    assert features["feature_id"].to_list() == ["g1", "g2", "g3"]
    provenance = json.loads((store / "provenance.json").read_text())
    assert provenance["source"]["kind"] == "mtx"


def test_duplicate_ids_error_before_writing(tmp_path: Path) -> None:
    source = _mtx_dir(tmp_path / "in", [(1, 1, "1")], ["a", "a", "b"], ["g1"])
    store = tmp_path / "out.cpx"
    with pytest.raises(cytoplex.DuplicateIdError) as raised:
        cytoplex.convert(source, store, layout="folder")
    message = _error(raised, "CP-E101")
    assert "cells" in message and "'a'" in message
    assert not store.exists()


def test_duplicate_ids_suffix_matches_anndata(tmp_path: Path) -> None:
    barcodes = ["a", "a", "b", "a-1", "a"]
    source = _mtx_dir(tmp_path / "in", [(1, 1, "1")], barcodes, ["g", "g"])
    store = tmp_path / "out.cpx"
    cytoplex.convert(source, store, on_duplicate_ids="suffix", layout="folder")
    cell_ids = pl.read_parquet(store / "cells.parquet")["cell_id"].to_list()
    feature_ids = pl.read_parquet(store / "features.parquet")["feature_id"].to_list()
    # anndata.utils.make_index_unique gives exactly these (checked below if installed).
    assert cell_ids == ["a", "a-2", "b", "a-1", "a-3"]
    assert feature_ids == ["g", "g-1"]
    anndata_utils = pytest.importorskip("anndata.utils")
    import pandas as pd

    expected = anndata_utils.make_index_unique(pd.Index(barcodes, dtype=object))
    assert cell_ids == list(expected)


@pytest.mark.parametrize(("n_cells", "n_features"), [(0, 3), (2, 0), (0, 0)])
def test_empty_mtx_inputs(tmp_path: Path, n_cells: int, n_features: int) -> None:
    barcodes = [f"c{position}" for position in range(n_cells)]
    feature_ids = [f"g{position}" for position in range(n_features)]
    source = _mtx_dir(tmp_path / "in", [], barcodes, feature_ids)
    store = tmp_path / "out.cpx"
    cytoplex.convert(source, store, layout="folder")
    schema = _schema(store)
    assert (schema["n_cells"], schema["n_features"]) == (n_cells, n_features)
    assert schema["layers"] == [{"name": "counts", "dtype": "uint32", "nnz": 0}]


@pytest.mark.parametrize(("n_cells", "n_features"), [(0, 3), (2, 0)])
def test_empty_h5ad_inputs(tmp_path: Path, n_cells: int, n_features: int) -> None:
    anndata = pytest.importorskip("anndata")
    import pandas as pd
    from scipy.sparse import csr_matrix

    path = tmp_path / "empty.h5ad"
    adata = anndata.AnnData(
        csr_matrix((n_cells, n_features), dtype=np.float32),
        obs=pd.DataFrame(index=[f"c{position}" for position in range(n_cells)]),
        var=pd.DataFrame(index=[f"g{position}" for position in range(n_features)]),
    )
    adata.write_h5ad(path)
    store = tmp_path / "out.cpx"
    cytoplex.convert(path, store, layout="folder")
    schema = _schema(store)
    assert (schema["n_cells"], schema["n_features"]) == (n_cells, n_features)
    assert schema["layers"] == [{"name": "counts", "dtype": "float32", "nnz": 0}]


def test_overwrite_and_existing_target(tmp_path: Path) -> None:
    source = _mtx_dir(tmp_path / "in", [(1, 1, "1")], ["c"], ["g"])
    store = tmp_path / "out.cpx"
    cytoplex.convert(source, store, layout="folder")
    with pytest.raises(cytoplex.StoreInputError) as raised:
        cytoplex.convert(source, store, layout="folder")
    _error(raised, "CP-E118")
    cytoplex.convert(source, store, overwrite=True, layout="folder")
    assert _schema(store)["n_cells"] == 1


@pytest.mark.parametrize(
    ("entries", "field", "location"),
    [
        ([(1, 1, "-3")], "integer", "cell 0, feature 0"),
        ([(1, 1, "2.5")], "integer", "line 4"),
        ([(4, 1, "1")], "integer", "line 4"),
        ([(1, 1, "x")], "real", "line 4"),
    ],
)
def test_invalid_mtx_values(
    tmp_path: Path, entries: list[tuple[int, int, str]], field: str, location: str
) -> None:
    source = _mtx_dir(tmp_path / "in", entries, ["c"], ["g1", "g2", "g3"], field)
    store = tmp_path / "out.cpx"
    with pytest.raises(cytoplex.InputFileError) as raised:
        cytoplex.convert(source, store, layout="folder")
    assert isinstance(raised.value, ValueError)
    assert location in _error(raised, "CP-E121")
    assert not store.exists()


def test_unsupported_inputs(tmp_path: Path) -> None:
    other = tmp_path / "counts.csv"
    other.write_text("a,b\n")
    with pytest.raises(cytoplex.InputFileError) as raised:
        cytoplex.convert(other, tmp_path / "out.cpx", layout="folder")
    assert ".h5ad" in _error(raised, "CP-E120")
    symmetric = _mtx_dir(tmp_path / "symmetric", [], ["c"], ["g"])
    text = (symmetric / "matrix.mtx").read_text().replace("general", "symmetric")
    (symmetric / "matrix.mtx").write_text(text)
    with pytest.raises(cytoplex.InputFileError) as raised:
        cytoplex.convert(symmetric, tmp_path / "out.cpx", layout="folder")
    _error(raised, "CP-E120")
    not_hdf5 = tmp_path / "broken.h5ad"
    not_hdf5.write_text("not hdf5")
    with pytest.raises(cytoplex.InputFileError) as raised:
        cytoplex.convert(not_hdf5, tmp_path / "out.cpx", layout="folder")
    _error(raised, "CP-E120")


def test_missing_source_and_bad_arguments(tmp_path: Path) -> None:
    with pytest.raises(cytoplex.StoreIOError) as raised:
        cytoplex.convert(
            tmp_path / "missing.h5ad", tmp_path / "out.cpx", layout="folder"
        )
    _error(raised, "CP-E110")
    source = _mtx_dir(tmp_path / "in", [], ["c"], ["g"])
    with pytest.raises(cytoplex.StoreInputError) as raised:
        cytoplex.convert(
            source,
            tmp_path / "out.cpx",
            on_duplicate_ids="rename",  # pyright: ignore[reportArgumentType]
        )
    _error(raised, "CP-E104")
    with pytest.raises(cytoplex.StoreInputError) as raised:
        cytoplex.convert(source, tmp_path / "out.cpx", layer="a/b", layout="folder")
    _error(raised, "CP-E102")


def _h5ad_with_x(path: Path, write_x: Any) -> Path:
    """An .h5ad from anndata whose X h5py then replaces with ``write_x(file)``."""
    anndata = pytest.importorskip("anndata")
    h5py = pytest.importorskip("h5py")
    import pandas as pd

    adata = anndata.AnnData(
        np.ones((2, 3), dtype=np.float32),
        obs=pd.DataFrame(index=["c1", "c2"]),
        var=pd.DataFrame(index=["g1", "g2", "g3"]),
    )
    adata.write_h5ad(path)
    with h5py.File(path, "r+") as file:
        del file["X"]
        write_x(file)
    return path


def test_unsupported_h5ad_encodings(tmp_path: Path) -> None:
    def awkward(file: Any) -> None:
        group = file.create_group("X")
        group.attrs["encoding-type"] = "awkward-array"
        group.attrs["encoding-version"] = "0.1.0"

    def future_version(file: Any) -> None:
        dataset = file.create_dataset("X", data=np.ones((2, 3), np.float32))
        dataset.attrs["encoding-type"] = "array"
        dataset.attrs["encoding-version"] = "9.0.0"

    def no_encoding(file: Any) -> None:
        file.create_dataset("X", data=np.ones((2, 3), np.float32))

    def strings(file: Any) -> None:
        dataset = file.create_dataset("X", data=np.full((2, 3), b"x"))
        dataset.attrs["encoding-type"] = "array"
        dataset.attrs["encoding-version"] = "0.2.0"

    for position, write_x in enumerate([awkward, future_version, no_encoding, strings]):
        path = _h5ad_with_x(tmp_path / f"bad{position}.h5ad", write_x)
        with pytest.raises(cytoplex.InputFileError) as raised:
            cytoplex.convert(path, tmp_path / "out.cpx", layout="folder")
        assert f"{path}:/X" in _error(raised, "CP-E120")
    assert not (tmp_path / "out.cpx").exists()


def test_invalid_h5ad_values(tmp_path: Path) -> None:
    def negative_integers(file: Any) -> None:
        values = np.array([[1, 0, -2], [0, 0, 0]], dtype=np.int32)
        dataset = file.create_dataset("X", data=values)
        dataset.attrs["encoding-type"] = "array"
        dataset.attrs["encoding-version"] = "0.2.0"

    def index_out_of_range(file: Any) -> None:
        group = file.create_group("X")
        group.attrs["encoding-type"] = "csr_matrix"
        group.attrs["encoding-version"] = "0.1.0"
        group.attrs["shape"] = np.array([2, 3])
        group["indptr"] = np.array([0, 1, 1])
        group["indices"] = np.array([5], dtype=np.int32)
        group["data"] = np.array([1.0], dtype=np.float32)

    def wrong_shape(file: Any) -> None:
        dataset = file.create_dataset("X", data=np.ones((3, 2), np.float32))
        dataset.attrs["encoding-type"] = "array"
        dataset.attrs["encoding-version"] = "0.2.0"

    def beyond_float32(file: Any) -> None:
        values = np.array([[1.0, 0, 1e300], [0, 0, 0]], dtype=np.float64)
        dataset = file.create_dataset("X", data=values)
        dataset.attrs["encoding-type"] = "array"
        dataset.attrs["encoding-version"] = "0.2.0"

    cases = [
        (negative_integers, "cell 0, feature 2"),
        (beyond_float32, "cell 0, feature 2"),
        (index_out_of_range, "cell 0, entry 0"),
        (wrong_shape, "[3, 2]"),
    ]
    for position, (write_x, needle) in enumerate(cases):
        path = _h5ad_with_x(tmp_path / f"bad{position}.h5ad", write_x)
        with pytest.raises(cytoplex.InputFileError) as raised:
            cytoplex.convert(path, tmp_path / "out.cpx", layout="folder")
        assert needle in _error(raised, "CP-E121")
    assert not (tmp_path / "out.cpx").exists()


def test_h5ad_duplicate_feature_ids(tmp_path: Path) -> None:
    anndata = pytest.importorskip("anndata")
    import pandas as pd

    path = tmp_path / "dup.h5ad"
    adata = anndata.AnnData(
        np.eye(2, 3, dtype=np.float32),
        obs=pd.DataFrame(index=["c1", "c2"]),
        var=pd.DataFrame(index=["g", "g", "h"]),
    )
    adata.write_h5ad(path)
    with pytest.raises(cytoplex.DuplicateIdError) as raised:
        cytoplex.convert(path, tmp_path / "out.cpx", layout="folder")
    assert "features" in _error(raised, "CP-E101")
    cytoplex.convert(
        path, tmp_path / "out.cpx", on_duplicate_ids="suffix", layout="folder"
    )
    feature_ids = pl.read_parquet(tmp_path / "out.cpx" / "features.parquet")[
        "feature_id"
    ]
    adata.var_names_make_unique()
    assert feature_ids.to_list() == list(adata.var_names)


def test_invalid_utf8_ids(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")

    def keep_x(file: Any) -> None:
        file.create_dataset("X", data=np.ones((2, 3), np.float32))
        file["X"].attrs["encoding-type"] = "array"
        file["X"].attrs["encoding-version"] = "0.2.0"

    path = _h5ad_with_x(tmp_path / "utf8.h5ad", keep_x)
    with h5py.File(path, "r+") as file:
        del file["obs/_index"]
        dataset = file["obs"].create_dataset(
            "_index", data=[b"ok", b"\xff\xfe"], dtype=h5py.string_dtype("utf-8")
        )
        dataset.attrs["encoding-type"] = "string-array"
        dataset.attrs["encoding-version"] = "0.2.0"
        file["obs"].attrs["_index"] = "_index"
    with pytest.raises(cytoplex.InputFileError) as raised:
        cytoplex.convert(path, tmp_path / "out.cpx", layout="folder")
    assert "element 1" in _error(raised, "CP-E121")
    assert not (tmp_path / "out.cpx").exists()


@pytest.mark.parametrize("form", ["csr", "csc", "dense"])
def test_boolean_matrices_become_uint32(tmp_path: Path, form: str) -> None:
    # Issue #11: they were refused with CP-E120.
    anndata = pytest.importorskip("anndata")
    import scipy.sparse as sp

    values = np.random.default_rng(0).random((50, 20)) < 0.3
    matrix = {"csr": sp.csr_matrix, "csc": sp.csc_matrix, "dense": np.asarray}[form](
        values
    )
    adata = anndata.AnnData(matrix, layers={"mask": matrix})
    adata.write_h5ad(tmp_path / "in.h5ad")
    cytoplex.convert(tmp_path / "in.h5ad", tmp_path / "out.cpx", layout="folder")
    atlas = cytoplex.scan(tmp_path / "out.cpx")
    for layer in ("counts", "mask"):
        stored = atlas.layer(layer).to_scipy()
        assert stored.dtype == np.uint32
        np.testing.assert_array_equal(stored.toarray(), values)


@pytest.mark.parametrize("form", ["csr", "csc"])
def test_repeated_boolean_entries_stay_true(tmp_path: Path, form: str) -> None:
    def repeated(file: Any) -> None:
        group = file.create_group("X")
        group.attrs["encoding-type"] = f"{form}_matrix"
        group.attrs["encoding-version"] = "0.1.0"
        group.attrs["shape"] = np.array([2, 3])
        majors = 2 if form == "csr" else 3
        group["indptr"] = np.array([0, 3, 3, 3][: majors + 1], np.int32)
        group["indices"] = np.array([1, 1, 0], np.int32)
        group["data"] = np.array([True, True, False])

    path = _h5ad_with_x(tmp_path / "in.h5ad", repeated)
    cytoplex.convert(path, tmp_path / "out.cpx", layout="folder")
    stored = cytoplex.scan(tmp_path / "out.cpx").layer("counts").to_scipy().toarray()
    expected = np.zeros((2, 3), np.uint32)
    expected[(0, 1) if form == "csr" else (1, 0)] = 1
    np.testing.assert_array_equal(stored, expected)


def _tenx_h5(path: Path, data: Any = None, **features: Any) -> Path:
    """A 10x v3 ``.h5`` of 3 cells x 2 features, with extra ``matrix/features`` columns."""
    h5py = pytest.importorskip("h5py")
    with h5py.File(path, "w") as file:
        matrix = file.create_group("matrix")
        matrix["barcodes"] = np.array([b"AAAC-1", b"AAAG-1", b"AAAT-1"])
        matrix["data"] = np.array([5, 7, 9], np.int32) if data is None else data
        matrix["indices"] = np.array([0, 1, 0], np.int64)
        matrix["indptr"] = np.array([0, 1, 1, 3], np.int64)
        matrix["shape"] = np.array([2, 3], np.int32)
        group = matrix.create_group("features")
        group["id"] = np.array([b"ENSG1|CD3E|a", b"ENSG1|CD3E|b"])
        group["name"] = np.array([b"CD3E|a", b"CD3E|b"])
        group["feature_type"] = np.array([b"Gene Expression"] * 2)
        group["genome"] = np.array([b"GRCh38"] * 2)
        for name, values in features.items():
            group[name] = values
    return path


@pytest.mark.parametrize(
    ("values", "dtype"),
    [
        (np.array([True, False]), pl.Boolean),
        (np.array([-3, 4], np.int8), pl.Int8),
        (np.array([3, 2**40], np.int64), pl.Int64),
        (np.array([0, 2**32 - 1], np.uint32), pl.UInt32),
        (np.array([0.5, 2.0], np.float64), pl.Float64),
    ],
)
def test_10x_feature_columns_keep_their_type(
    tmp_path: Path, values: Any, dtype: pl.DataType
) -> None:
    # Issue #15: any extra feature column that is not text was CP-E120.
    source = _tenx_h5(tmp_path / "in.h5", extra=values)
    cytoplex.convert(source, tmp_path / "out.cpx", layout="folder")
    features = cytoplex.scan(tmp_path / "out.cpx").features.to_polars()
    assert features["extra"].dtype == dtype
    assert features["extra"].to_list() == values.tolist()


def test_10x_gene_id_column_becomes_probe_gene_id(tmp_path: Path) -> None:
    # Issue #15: the file's own gene_id column was CP-E110, "could not read input".
    source = _tenx_h5(tmp_path / "in.h5", gene_id=np.array([b"ENSG1", b"ENSG1"]))
    cytoplex.convert(source, tmp_path / "out.cpx", layout="folder")
    features = cytoplex.scan(tmp_path / "out.cpx").features.to_polars()
    assert features["feature_id"].to_list() == ["ENSG1|CD3E|a", "ENSG1|CD3E|b"]
    assert features["probe_gene_id"].to_list() == ["ENSG1", "ENSG1"]
    # Without a gene_id of its own, a file may use the name probe_gene_id.
    source = _tenx_h5(tmp_path / "own.h5", probe_gene_id=np.array([b"P1", b"P2"]))
    cytoplex.convert(source, tmp_path / "own.cpx", layout="folder")
    features = cytoplex.scan(tmp_path / "own.cpx").features.to_polars()
    assert features["probe_gene_id"].to_list() == ["P1", "P2"]


@pytest.mark.parametrize(
    ("columns", "clash"),
    [(["symbol"], "symbol"), (["gene_id", "probe_gene_id"], "probe_gene_id")],
)
def test_10x_feature_column_name_clashes(
    tmp_path: Path, columns: list[str], clash: str
) -> None:
    # Issue #15: a clash with a column convert() makes read like a disk error.
    extra = {name: np.array([b"a", b"b"]) for name in columns}
    source = _tenx_h5(tmp_path / "in.h5", **extra)
    with pytest.raises(cytoplex.InputFileError) as raised:
        cytoplex.convert(source, tmp_path / "out.cpx", layout="folder")
    message = _error(raised, "CP-E120")
    assert f"in.h5:/matrix/features/{clash}" in message
    assert "rename" in message
    assert not (tmp_path / "out.cpx").exists()


@pytest.mark.parametrize("dtype", [np.bool_, np.uint8, np.int64])
def test_10x_filtered_barcodes_become_a_boolean_cell_column(
    tmp_path: Path, dtype: type[np.generic]
) -> None:
    # Issue #67: the flag was dropped.
    h5py = pytest.importorskip("h5py")
    source = _tenx_h5(tmp_path / "in.h5")
    with h5py.File(source, "a") as file:
        file["matrix/filtered_barcodes"] = np.array([1, 0, 1], dtype)
    cytoplex.convert(source, tmp_path / "out.cpx", layout="folder")
    cells = cytoplex.scan(tmp_path / "out.cpx").cells.to_polars()
    assert cells["filtered_barcodes"].dtype == pl.Boolean
    assert cells["filtered_barcodes"].to_list() == [True, False, True]


def test_10x_filtered_barcodes_of_another_length_are_refused(tmp_path: Path) -> None:
    h5py = pytest.importorskip("h5py")
    source = _tenx_h5(tmp_path / "in.h5")
    with h5py.File(source, "a") as file:
        file["matrix/filtered_barcodes"] = np.array([True, False])
    with pytest.raises(cytoplex.InputFileError) as raised:
        cytoplex.convert(source, tmp_path / "out.cpx", layout="folder")
    assert "filtered_barcodes" in _error(raised, "CP-E121")
    assert not (tmp_path / "out.cpx").exists()


def test_10x_boolean_matrix_becomes_uint32(tmp_path: Path) -> None:
    # Issue #11 fixed .h5ad matrices; a 10x .h5 takes the same path.
    source = _tenx_h5(tmp_path / "in.h5", data=np.array([True, False, True]))
    cytoplex.convert(source, tmp_path / "out.cpx", layout="folder")
    stored = cytoplex.scan(tmp_path / "out.cpx").layer("counts").to_scipy()
    assert stored.dtype == np.uint32
    np.testing.assert_array_equal(stored.toarray(), [[1, 0], [0, 0], [1, 0]])
