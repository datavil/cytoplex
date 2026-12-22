"""Issue #77, part 3: what goes into a store comes back out.

hypothesis draws tables with every column type a store holds (missing values, unused and
ordered categories, any text), layers and names; the comparisons are those of
``tests/test_concat.py``. Modelled on anndata's round trips
(``tests/test_readwrite.py::test_readwrite_roundtrip`` of anndata 0.13.4) and its
``tests/test_concatenate.py::test_concat_roundtrip``; no upstream code is copied.

What does not come back by design (text as categories, numeric categories, 64-bit matrix
values) is in ``deviations.md`` and in those comparisons.
"""

# anndata, pandas, scipy and h5py ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from pathlib import Path
from typing import Any, Literal

import cytoplex
import numpy as np
import pytest
from cytoplex import cell_column
from hypothesis import given
from hypothesis import strategies as st

pytest.importorskip("scanpy")

import pandas as pd
from anndata import AnnData, read_h5ad
from parity.side_by_side import to_dense
from property_settings import property_cases
from scipy.sparse import csc_matrix, csr_matrix
from test_concat import (
    _assert_csr_equal,  # pyright: ignore[reportPrivateUsage]
    _assert_frames_equal,  # pyright: ignore[reportPrivateUsage]
)

# Any text HDF5 can hold; no lone surrogates.
_CHARACTERS = st.characters(exclude_characters="\0", exclude_categories=("Cs",))
_IDS = st.text(_CHARACTERS, min_size=1, max_size=8)
# "/" is refused on export and ":" on import, by name (test_stress_inputs.py has both).
_COLUMNS = st.text(
    st.characters(exclude_characters="\0/:", exclude_categories=("Cs",)),
    min_size=1,
    max_size=8,
).filter(lambda name: name not in {".", "..", "_index", "cell_id", "feature_id"})
_LABELS = st.lists(
    st.text(_CHARACTERS, max_size=5), min_size=1, max_size=4, unique=True
)
_INTEGERS = ("int8", "int16", "int32", "int64", "uint8", "uint16", "uint32", "uint64")


@st.composite
def _column(draw: st.DrawFn, n: int) -> Any:
    """A pandas column of ``n`` rows, of any type a store holds."""
    kind = draw(
        st.sampled_from(("integer", "float", "boolean", "nullable", "text", "category"))
    )
    missing = np.array(draw(st.lists(st.booleans(), min_size=n, max_size=n)), bool)
    if kind in ("integer", "nullable"):
        dtype = draw(st.sampled_from(_INTEGERS))
        limits = np.iinfo(dtype)
        cells = st.integers(int(limits.min), int(limits.max))
        values = np.array(draw(st.lists(cells, min_size=n, max_size=n)), dtype)
        if kind == "integer":
            return pd.Series(values)
        if draw(st.booleans()):
            return pd.Series(pd.arrays.BooleanArray(values % 2 == 0, missing))
        return pd.Series(pd.arrays.IntegerArray(values, missing))
    if kind == "float":
        dtype = draw(st.sampled_from(("float32", "float64")))
        cells = st.floats(width=32 if dtype == "float32" else 64)
        return pd.Series(np.array(draw(st.lists(cells, min_size=n, max_size=n)), dtype))
    if kind == "boolean":
        return pd.Series(~missing)
    labels = draw(_LABELS)
    codes = np.array(
        draw(st.lists(st.integers(0, len(labels) - 1), min_size=n, max_size=n)), int
    )
    if kind == "text":
        return pd.Series([labels[code] for code in codes], dtype=object)
    return pd.Series(
        pd.Categorical.from_codes(
            np.where(missing, -1, codes), labels, ordered=draw(st.booleans())
        )
    )


@st.composite
def _table(draw: st.DrawFn, n: int) -> pd.DataFrame:
    ids = draw(st.lists(_IDS, min_size=n, max_size=n, unique=True))
    # Names that differ by case only are one name to pandas' HDF5 layout, not to us.
    names = draw(st.lists(_COLUMNS, max_size=3, unique=True))
    columns = {name: draw(_column(n)).array for name in names}
    return pd.DataFrame(columns, index=ids)


@st.composite
def _objects(draw: st.DrawFn) -> AnnData:
    """An AnnData of up to 12 cells and 6 features, with ``X`` and up to two layers."""
    n_cells, n_features = draw(st.integers(0, 12)), draw(st.integers(0, 6))

    def matrix() -> Any:
        rng = np.random.default_rng(draw(st.integers(0, 2**32 - 1)))
        counts = rng.poisson(0.7, (n_cells, n_features))
        values = counts.astype(draw(st.sampled_from(("float32", "int64", "uint16"))))
        form = draw(st.sampled_from((csr_matrix, csc_matrix, np.asarray)))
        return form(values)

    names = draw(
        st.lists(st.sampled_from(("a", "b.c", "D-1")), max_size=2, unique=True)
    )
    return AnnData(
        matrix(),
        obs=draw(_table(n_cells)),
        var=draw(_table(n_features)),
        layers={name: matrix() for name in names},
    )


def _as_stored(frame: pd.DataFrame) -> pd.DataFrame:
    """``frame`` with the dtypes of the export: a nullable column without a missing value
    is a plain one (``deviations.md``, ".h5ad export tables")."""
    result = frame.copy()
    for name in result.columns:
        dtype = result[name].dtype
        plain = getattr(dtype, "numpy_dtype", None)
        nullable = isinstance(dtype, pd.api.extensions.ExtensionDtype)
        if nullable and plain is not None and not np.any(result[name].isna()):
            result[name] = result[name].astype(plain)
    return result


def _assert_back(back: Any, expected: Any) -> None:
    _assert_frames_equal(back.obs, _as_stored(expected.obs))
    _assert_frames_equal(back.var, _as_stored(expected.var))
    layers = {str(name): expected.layers[name] for name in expected.layers if name}
    assert {str(name) for name in back.layers if name} == set(layers)
    for found, matrix in [
        (back.X, expected.X),
        *((back.layers[name], layers[name]) for name in layers),
    ]:
        whole = np.issubdtype(matrix.dtype, np.integer)
        _assert_csr_equal(found, matrix, "uint32" if whole else "float32")


@property_cases(base_examples=20)
@given(adata=_objects(), data=st.data())
def test_h5ad_to_store_to_h5ad(
    tmp_path_factory: pytest.TempPathFactory, adata: AnnData, data: st.DataObject
) -> None:
    folder = tmp_path_factory.mktemp("round_trip")
    adata.write_h5ad(folder / "in.h5ad")
    adata = read_h5ad(folder / "in.h5ad")  # text as the categories anndata writes
    cytoplex.convert(folder / "in.h5ad", folder / "in.cpx")
    atlas = cytoplex.scan(folder / "in.cpx").with_default_layer("counts")
    atlas.sink_h5ad(folder / "out.h5ad")
    _assert_back(read_h5ad(folder / "out.h5ad"), adata)
    _assert_back(atlas.to_anndata(), adata)
    # Through a second store, with some of the cells: every category stays.
    kept = [row for row in range(adata.n_obs) if data.draw(st.booleans())]
    part = adata[kept].copy()
    atlas.take_cells([adata.obs_names[row] for row in kept]).sink_zarr(
        folder / "part.cpx"
    )
    again = cytoplex.scan(folder / "part.cpx").with_default_layer("counts")
    for frame, whole in ((part.obs, adata.obs), (part.var, adata.var)):
        for name in frame.columns:
            if isinstance(whole[name].dtype, pd.CategoricalDtype):
                # A copied view of an AnnData forgets the categories it does not use.
                frame[name] = frame[name].cat.set_categories(whole[name].cat.categories)
    _assert_back(again.to_anndata(), part)


# 10x ----------------------------------------------------------------------------------


@property_cases(base_examples=8)
@given(
    counts=st.integers(0, 2**32 - 1),
    n_cells=st.integers(0, 12),
    features=st.lists(_IDS, min_size=1, max_size=6, unique=True),
    symbols=st.lists(_IDS, min_size=6, max_size=6),
    version=st.sampled_from((2, 3)),
    dtype=st.sampled_from(("int32", "int64")),
)
def test_10x_h5_to_store(
    tmp_path_factory: pytest.TempPathFactory,
    counts: int,
    n_cells: int,
    features: list[str],
    symbols: list[str],
    version: Literal[2, 3],
    dtype: str,
) -> None:
    """Cell Ranger's two layouts, against what ``scanpy.read_10x_h5`` reads."""
    import h5py
    import scanpy as sc

    n_features = len(features)
    symbols = symbols[:n_features]
    drawn = np.random.default_rng(counts).poisson(0.8, (n_cells, n_features))
    matrix = csr_matrix(drawn.astype(dtype))
    source = tmp_path_factory.mktemp("tenx") / "matrix.h5"

    def text(values: list[str]) -> Any:
        encoded = [value.encode() for value in values]
        return np.array(encoded, f"S{max(map(len, encoded), default=1)}")

    with h5py.File(source, "w") as file:
        group = file.create_group("matrix" if version == 3 else "GRCh38")
        group["barcodes"] = text([f"AAAC{cell}-1" for cell in range(n_cells)])
        group["data"], group["indices"] = matrix.data, matrix.indices.astype("i8")
        group["indptr"] = matrix.indptr.astype("i8")
        group["shape"] = np.array([n_features, n_cells], "i4")
        if version == 3:
            table = group.create_group("features")
            table["id"], table["name"] = text(features), text(symbols)
            table["feature_type"] = text(["Gene Expression"] * n_features)
            table["genome"] = text(["GRCh38"] * n_features)
        else:
            group["genes"], group["gene_names"] = text(features), text(symbols)
    cytoplex.convert(source, source.with_suffix(".cpx"))
    atlas = cytoplex.scan(source.with_suffix(".cpx"))
    table = atlas.features.to_polars()
    assert atlas.cell_ids().to_list() == [f"AAAC{cell}-1" for cell in range(n_cells)]
    assert table["feature_id"].to_list() == features
    assert table["symbol"].to_list() == symbols
    stored = atlas.layer("counts").to_scipy()
    np.testing.assert_array_equal(stored.toarray(), drawn)
    if all(name.isascii() for name in (*features, *symbols)):
        # scanpy reads these names as ASCII and fails on others.
        expected: Any = sc.read_10x_h5(source)
        assert expected.var["gene_ids"].tolist() == features
        assert expected.var_names.tolist() == symbols
        np.testing.assert_array_equal(expected.X.toarray(), drawn)


# concat -------------------------------------------------------------------------------


@property_cases(base_examples=8)
@given(
    parts=st.lists(_objects(), min_size=1, max_size=4),
    join=st.sampled_from(("inner", "outer")),
    stores=st.booleans(),
)
def test_concat_then_each_part(
    tmp_path_factory: pytest.TempPathFactory,
    parts: list[AnnData],
    join: Literal["inner", "outer"],
    stores: bool,
) -> None:
    """Each part selected by its key is the part: its cells in order, its values (0 for
    a feature it lacks), its own columns (missing where only others have them)."""
    folder = tmp_path_factory.mktemp("concat")
    sources: list[Path] = []
    for number, part in enumerate(list(parts)):
        # Features f0, f1, ... of which each part lacks one and has its own order.
        part.var = pd.DataFrame(
            index=[f"f{number + row}" for row in range(part.n_vars)]
        )
        part.obs_names = [f"{number}:{name}" for name in part.obs_names]
        # One kind of column per name: text beside numbers is refused (deviations.md).
        part.obs.columns = [
            f"{part.obs[name].dtype.kind}{row}" for row, name in enumerate(part.obs)
        ]
        for name in list(part.layers):
            if name:
                del part.layers[name]
        part.write_h5ad(folder / f"{number}.h5ad")
        parts[number] = read_h5ad(folder / f"{number}.h5ad")
        sources.append(folder / f"{number}.h5ad")
        if stores:
            cytoplex.convert(sources[-1], folder / f"{number}.cpx")
            sources[-1] = folder / f"{number}.cpx"
    keys = [f"key {number}" for number in range(len(parts))]
    cytoplex.concat(sources, folder / "all.cpx", join=join, keys=keys, label="part")
    atlas = cytoplex.scan(folder / "all.cpx").with_default_layer("counts")
    assert atlas.count_cells() == sum(part.n_obs for part in parts)
    names = [part.var_names.tolist() for part in parts]
    shared = set(names[0]).intersection(*names[1:])
    wanted = shared if join == "inner" else set(names[0]).union(*names[1:])
    features = atlas.feature_ids().to_list()
    assert sorted(features) == sorted(wanted)
    for key, part in zip(keys, parts, strict=True):
        one = atlas.filter(cell_column("part") == key)
        assert one.cell_ids().to_list() == part.obs_names.tolist()
        dense = pd.DataFrame(to_dense(part.X), part.obs_names, part.var_names).reindex(
            columns=features, fill_value=0
        )
        np.testing.assert_array_equal(
            one.layer("counts").to_scipy().toarray(), dense.to_numpy(np.float32)
        )
        cells = one.cells.to_polars()
        for name in set(cells.columns) - {"cell_id", "part"}:
            found = cells[name].to_list()
            if name not in part.obs:
                assert found == [None] * part.n_obs
                continue
            column = part.obs[name]
            expected = [None if pd.isna(value) else value for value in column]
            found = [None if pd.isna(value) else value for value in found]
            assert found == expected, name
