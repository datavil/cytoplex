"""``cytoplex.scan`` of an ``.h5ad`` file itself (task 2.10).

Every result is compared with the same plan over the store ``cytoplex.convert`` writes
for the file: the schema, the tables, the layers, and every byte of a pipeline's sunk
store. The files cover what anndata and h5py write (gzip, LZF, shuffle, checksums, one
contiguous run, dense, float64 and integer values, unsorted and repeated indices, stored
zeros).
"""

# h5py, pandas and anndata ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import hashlib
import json
import os
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import cytoplex
import numpy as np
import pytest
from cytoplex import _cytoplex
from cytoplex.errors import CytoplexError
from fixtures.registry import FIXTURE_NAMES, FixtureName, load_fixture
from polars.testing import assert_frame_equal

anndata = pytest.importorskip("anndata")
h5py = pytest.importorskip("h5py")
sparse = pytest.importorskip("scipy.sparse")

ALL_THREADS = os.cpu_count() or 1

# How ``X``'s arrays are stored: h5py's create_dataset arguments.
STORAGE: dict[str, dict[str, Any]] = {
    "plain": {"chunks": (5000,)},
    "contiguous": {},
    "gzip": {"chunks": (3125,), "compression": "gzip"},
    "gzip_shuffle": {"chunks": (3125,), "compression": "gzip", "shuffle": True},
    "lzf": {"chunks": (3125,), "compression": "lzf"},
    "lzf_shuffle_checksum": {
        "chunks": (4096,),
        "compression": "lzf",
        "shuffle": True,
        "fletcher32": True,
    },
    "one_chunk": {"chunks": True, "maxshape": (None,), "compression": "gzip"},
    # Read through the HDF5 library: no direct reader for scale-offset.
    "scaleoffset": {"chunks": (3125,), "scaleoffset": 0},
}


def _source(name: FixtureName) -> Any:
    """The fixture as anndata writes it; synthetic gets every column encoding, an
    integer and a dense float64 layer."""
    from fixtures.import_inputs import (
        _with_extra_columns,  # pyright: ignore[reportPrivateUsage]
    )
    from fixtures.interop import to_anndata

    adata: Any = to_anndata(load_fixture(name))
    if name == "synthetic":
        adata = _with_extra_columns(adata)
        adata.layers["counts_int"] = adata.X.astype(np.int32)
        adata.layers["dense_float64"] = adata.X.toarray().astype(np.float64)
    return adata


def _restore(path: Path, arrays: dict[str, Any], **how: Any) -> None:
    """Write ``X``'s arrays again as ``arrays`` (the stored ones by default), ``how``."""
    with h5py.File(path, "r+") as file:
        group = file["X"]
        for part in ("data", "indices", "indptr"):
            values = arrays.get(part, group[part][()])
            attributes = dict(group[part].attrs)
            del group[part]
            options = how if part != "indptr" else {}
            dataset = group.create_dataset(part, data=values, **options)
            dataset.attrs.update(attributes)


def _converted(source: Path) -> Path:
    target = source.with_suffix(".cpx")
    cytoplex.convert(source, target)
    return target


def _code(call: Callable[[], object]) -> str:
    with pytest.raises(CytoplexError) as raised:
        call()
    return raised.value.code


def _assert_same_atlas(
    source: Path,
    store: Path,
    *,
    exact_sizes: bool = True,
    layer: str | None = None,
    on_duplicate_ids: Literal["error", "suffix"] | None = None,
) -> None:
    """The file and its converted store: same schema, tables and layers."""
    direct = cytoplex.scan(source, layer=layer, on_duplicate_ids=on_duplicate_ids)
    stored = cytoplex.scan(store)
    actual, expected = direct.schema(), stored.schema()
    for got, want in zip(actual["layers"], expected["layers"], strict=True):
        assert got["nnz"] >= want["nnz"]
        if not exact_sizes:
            got["nnz"] = want["nnz"]
    assert actual == expected
    assert_frame_equal(direct.cells.to_polars(), stored.cells.to_polars())
    assert_frame_equal(direct.features.to_polars(), stored.features.to_polars())
    for threads in (1, 4):
        for described in expected["layers"]:
            got = direct.layer(described["name"]).to_scipy(threads=threads)
            want = stored.layer(described["name"]).to_scipy(threads=threads)
            assert got.dtype == want.dtype
            for part in ("indptr", "indices", "data"):
                np.testing.assert_array_equal(getattr(got, part), getattr(want, part))


def _pipeline(path: Path) -> _cytoplex.Atlas:
    return (
        cytoplex.scan(path)
        .with_default_layer("counts")
        .with_cells(total=cytoplex.qc.total_counts())
        .filter(cytoplex.cell_column("total") > 0)
        .normalize_total(1e4)
        .log1p()
        .highly_variable_genes(n_top_genes=300)
        .pca(
            n_components=10, seed=0, features=cytoplex.feature_column("highly_variable")
        )
    )


def _checksums(store: Path) -> dict[str, str]:
    """SHA-256 of every file but ``provenance.json``, which names the scanned path."""
    return {
        path.relative_to(store).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in sorted(store.rglob("*"))
        if path.is_file() and path.name != "provenance.json"
    }


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_file_reads_as_its_converted_store(tmp_path: Path, name: FixtureName) -> None:
    source = tmp_path / "source.h5ad"
    _source(name).write_h5ad(source)
    # The dense layer's size is an upper bound: its zeros are not counted.
    _assert_same_atlas(source, _converted(source), exact_sizes=name != "synthetic")


@pytest.mark.parametrize("name", FIXTURE_NAMES)
def test_pipeline_writes_the_same_bytes(tmp_path: Path, name: FixtureName) -> None:
    """normalize_total, log1p, highly_variable_genes and pca over the file write every
    byte they write over its store, on one thread and on all."""
    source = tmp_path / "source.h5ad"
    _source(name).write_h5ad(source, compression="gzip")
    expected = tmp_path / "expected.cpx"
    _pipeline(_converted(source)).sink_zarr(expected)
    for threads in (1, ALL_THREADS):
        target = tmp_path / f"direct{threads}.cpx"
        _pipeline(source).sink_zarr(target, threads=threads)
        assert _checksums(target) == _checksums(expected)


@pytest.mark.parametrize("storage", STORAGE)
def test_every_storage_reads_the_same(tmp_path: Path, storage: str) -> None:
    source = tmp_path / "source.h5ad"
    _source("pbmc3k").write_h5ad(source)
    store = _converted(source)
    _restore(source, {}, **STORAGE[storage])
    _assert_same_atlas(source, store)


@pytest.mark.parametrize("dtype", ["float64", "int64", "int32", "uint8", "bool"])
def test_value_dtypes_are_the_importers(tmp_path: Path, dtype: str) -> None:
    source = tmp_path / "source.h5ad"
    adata = _source("synthetic")
    adata.X = adata.X.minimum(200).astype(dtype)
    adata.write_h5ad(source)
    _assert_same_atlas(source, _converted(source), exact_sizes=False)


def test_dense_matrix_reads_the_same(tmp_path: Path) -> None:
    source = tmp_path / "source.h5ad"
    adata = _source("synthetic")
    adata.X = adata.X.toarray()
    adata.write_h5ad(source, compression="gzip")
    _assert_same_atlas(source, _converted(source), exact_sizes=False)


@pytest.mark.parametrize("dtype", ["float32", "float64", "int32"])
def test_rows_out_of_order_are_put_in_order(tmp_path: Path, dtype: str) -> None:
    """Unsorted and repeated indices, stored zeros and values that narrow to zero:
    sorted, summed and dropped as ``convert`` does."""
    generator = np.random.default_rng(0)
    n_cells, n_features, per_cell = 9000, 50, 12
    indices = generator.integers(0, n_features, (n_cells, per_cell)).ravel()
    values = generator.integers(0, 4, n_cells * per_cell).astype(dtype)
    if dtype == "float64":
        values[::7] = 1e-300
        values[1::7] = 0.1
    matrix = sparse.csr_matrix(
        sparse.random(
            n_cells, n_features, 0.1, format="csr", dtype=dtype, random_state=0
        )
    )
    source = tmp_path / "source.h5ad"
    anndata.AnnData(matrix).write_h5ad(source)
    arrays = {
        "indptr": np.arange(n_cells + 1) * per_cell,
        "indices": indices,
        "data": values,
    }
    _restore(source, arrays, chunks=(5000,), compression="gzip")
    _assert_same_atlas(source, _converted(source), exact_sizes=False)


@pytest.mark.parametrize("index_dtype", ["int32", "int64"])
@pytest.mark.parametrize("dtype", ["float32", "float64", "int32"])
@pytest.mark.parametrize("block", [0, 1, 2])
def test_one_cell_block_out_of_order_moves_the_ones_after_it(
    tmp_path: Path, block: int, dtype: str, index_dtype: str
) -> None:
    """``to_scipy`` reads blocks of sorted rows straight to their place (issue #72). A
    block with unsorted rows and stored zeros gives fewer entries than it stores, so every
    later block starts earlier."""
    generator = np.random.default_rng(block)
    n_cells, per_cell, rows = 10_000, 9, 4096
    indices = np.sort(
        generator.permuted(np.tile(np.arange(60), (n_cells, 1)), axis=1)[:, :per_cell]
    )
    values = generator.integers(1, 200, (n_cells, per_cell)).astype(dtype)
    here = slice(block * rows, (block + 1) * rows)
    indices[here] = indices[here, ::-1]
    values[here, ::4] = 0
    expected = sparse.csr_matrix(
        (values.ravel(), indices.ravel(), np.arange(n_cells + 1) * per_cell),
        shape=(n_cells, 60),
    )
    source = tmp_path / "source.h5ad"
    anndata.AnnData(expected.copy()).write_h5ad(source)
    arrays = {
        "indptr": expected.indptr.copy(),
        "indices": expected.indices.astype(index_dtype),
        "data": expected.data.copy(),
    }
    _restore(source, arrays, chunks=(5000,))
    expected.sort_indices()
    expected.eliminate_zeros()
    got = cytoplex.scan(source).layer("counts").to_scipy()
    for part in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(got, part), getattr(expected, part))
    _assert_same_atlas(source, _converted(source), exact_sizes=False)


def test_values_a_layer_cannot_hold_are_the_importers_error(tmp_path: Path) -> None:
    source = tmp_path / "source.h5ad"
    adata = _source("synthetic")
    adata.X = -adata.X.astype(np.int32)
    adata.write_h5ad(source)
    with pytest.raises(CytoplexError) as converting:
        cytoplex.convert(source, tmp_path / "out.cpx")
    with pytest.raises(CytoplexError) as reading:
        cytoplex.scan(source).layer("counts").to_scipy()
    assert reading.value.code == converting.value.code == "CP-E121"
    assert str(reading.value) == str(converting.value)


@pytest.mark.parametrize("compression", ["gzip", "lzf"])
def test_a_damaged_chunk_is_a_coded_error(tmp_path: Path, compression: str) -> None:
    source = tmp_path / "source.h5ad"
    _source("synthetic").write_h5ad(source, compression=compression)
    with h5py.File(source) as file:
        chunk = file["X/data"].id.get_chunk_info(0)
    with source.open("r+b") as raw:
        raw.seek(chunk.byte_offset)
        raw.write(b"\xff" * chunk.size)
    with pytest.raises(CytoplexError, match="chunk 0: ") as raised:
        cytoplex.scan(source).layer("counts").to_scipy()
    assert raised.value.code == "CP-E121"


def test_zstd_matrices_read_the_same(tmp_path: Path) -> None:
    """Frames as the registered HDF5 filter 32015 stores them. h5py has no zstd either,
    so the chunks are compressed here and written as they are."""
    numcodecs = pytest.importorskip("numcodecs")
    source = tmp_path / "source.h5ad"
    _source("pbmc3k").write_h5ad(source)
    store = _converted(source)
    with h5py.File(source, "r+") as file:
        group = file["X"]
        for part in ("data", "indices", "indptr"):
            values, attributes = group[part][()], dict(group[part].attrs)
            size = min(3125, len(values))
            del group[part]
            plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
            plist.set_chunk((size,))
            plist.set_filter(32015, h5py.h5z.FLAG_OPTIONAL, (3,))
            space = h5py.h5s.create_simple(values.shape)
            stored_type = h5py.h5t.py_create(values.dtype)
            dataset = h5py.h5d.create(
                group.id, part.encode(), stored_type, space, plist
            )
            for start in range(0, len(values), size):
                chunk = np.zeros(size, values.dtype)
                piece = values[start : start + size]
                chunk[: len(piece)] = piece
                frame = bytes(numcodecs.Zstd(level=3).encode(chunk))
                dataset.write_direct_chunk((start,), frame)
            group[part].attrs.update(attributes)
    _assert_same_atlas(source, store)


def test_a_checksum_is_checked(tmp_path: Path) -> None:
    """One flipped bit in a chunk with a Fletcher-32 checksum: refused, as ``convert``
    refuses it, never read as another value."""
    source = tmp_path / "source.h5ad"
    _source("synthetic").write_h5ad(source)
    _restore(source, {}, chunks=(1000,), fletcher32=True)
    with h5py.File(source) as file:
        chunk = file["X/data"].id.get_chunk_info(0)
    with source.open("r+b") as raw:
        raw.seek(chunk.byte_offset + 10)
        (byte,) = raw.read(1)
        raw.seek(chunk.byte_offset + 10)
        raw.write(bytes([byte ^ 1]))
    with pytest.raises(CytoplexError) as converting:
        cytoplex.convert(source, tmp_path / "out.cpx")
    with pytest.raises(CytoplexError) as reading:
        cytoplex.scan(source).layer("counts").to_scipy()
    assert reading.value.code == converting.value.code == "CP-E110"


@pytest.mark.parametrize("index", [-1, 400, 1 << 40])
def test_an_index_outside_the_features_is_the_importers_error(
    tmp_path: Path, index: int
) -> None:
    source = tmp_path / "source.h5ad"
    _source("synthetic").write_h5ad(source)
    with h5py.File(source) as file:
        indices = file["X/indices"][()].astype(np.int64)
    indices[1234] = index
    _restore(source, {"indices": indices})
    with pytest.raises(CytoplexError) as converting:
        cytoplex.convert(source, tmp_path / "out.cpx")
    with pytest.raises(CytoplexError) as reading:
        cytoplex.scan(source).layer("counts").to_scipy()
    assert str(reading.value) == str(converting.value)


def test_indices_stored_as_floats_read_the_same(tmp_path: Path) -> None:
    source = tmp_path / "source.h5ad"
    _source("synthetic").write_h5ad(source)
    with h5py.File(source) as file:
        indices = file["X/indices"][()].astype(np.float32)
    _restore(source, {"indices": indices})
    _assert_same_atlas(source, _converted(source), exact_sizes=False)


def test_matrix_stored_by_feature_is_refused_with_advice(tmp_path: Path) -> None:
    source = tmp_path / "source.h5ad"
    adata = _source("synthetic")
    adata.X = adata.X.tocsc()
    adata.write_h5ad(source)
    with pytest.raises(CytoplexError, match="convert the file once") as raised:
        cytoplex.scan(source)
    assert raised.value.code == "CP-E120"
    # What `convert` refuses too comes first: converting would not help.
    assert _code(lambda: cytoplex.scan(source, layer="a/b")) == "CP-E102"
    adata.layers["counts"] = adata.X.copy()
    adata.write_h5ad(source)
    assert _code(lambda: cytoplex.scan(source)) == "CP-E103"
    del adata.layers["counts"]
    adata.obs_names = ["same", *adata.obs_names[2:], "same"]
    adata.write_h5ad(source)
    assert _code(lambda: cytoplex.scan(source)) == "CP-E101"


def test_names_and_missing_files(tmp_path: Path) -> None:
    source = tmp_path / "source.h5ad"
    adata = _source("synthetic")
    adata.layers["counts"] = adata.X.copy()
    adata.write_h5ad(source)
    # ``layers`` has a counts: X needs another name, as in ``convert``.
    assert _code(lambda: cytoplex.scan(source)) == "CP-E103"
    assert (
        _code(lambda: cytoplex.convert(source, tmp_path / "refused.cpx")) == "CP-E103"
    )
    store = tmp_path / "named.cpx"
    cytoplex.convert(source, store, layer="X")
    _assert_same_atlas(source, store, layer="X", exact_sizes=False)
    assert _code(lambda: cytoplex.scan(source, layer="a/b")) == "CP-E102"
    with pytest.raises(CytoplexError) as raised:
        cytoplex.scan(tmp_path / "missing.h5ad")
    assert raised.value.code == "CP-E110"


def test_repeated_ids_are_refused_or_suffixed_as_by_convert(tmp_path: Path) -> None:
    source = tmp_path / "source.h5ad"
    adata = _source("pbmc3k")
    cells, features = list(adata.obs_names), list(adata.var_names)
    cells[5] = cells[2]
    features[7] = features[8] = features[1]
    adata.obs_names, adata.var_names = cells, features
    adata.write_h5ad(source)
    assert _code(lambda: cytoplex.scan(source)) == "CP-E101"
    store = tmp_path / "suffixed.cpx"
    cytoplex.convert(source, store, on_duplicate_ids="suffix")
    _assert_same_atlas(source, store, on_duplicate_ids="suffix")
    atlas = cytoplex.scan(source, on_duplicate_ids="suffix")
    # The renamed IDs resolve, through the plan's JSON too, and a run on part of the
    # columns keeps them.
    renamed = [f"{features[1]}-1", f"{features[1]}-2"]
    again = cytoplex.from_json(atlas.to_json())
    for plan in (atlas, again):
        pulled = plan.with_default_layer("counts").pull_features(renamed)
        expected = (
            cytoplex.scan(store).with_default_layer("counts").pull_features(renamed)
        )
        assert_frame_equal(pulled, expected)
    wrong: Any = "rename"
    assert _code(lambda: cytoplex.scan(source, on_duplicate_ids=wrong)) == "CP-E104"


def test_file_arguments_are_refused_for_a_store(tmp_path: Path) -> None:
    source = tmp_path / "source.h5ad"
    _source("pbmc3k").write_h5ad(source)
    store = _converted(source)
    assert _code(lambda: cytoplex.scan(store, layer="counts")) == "CP-E215"
    assert _code(lambda: cytoplex.scan(store, on_duplicate_ids="error")) == "CP-E215"
    assert _code(lambda: cytoplex.scan(store, symbol="symbol")) == "CP-E215"
    assert _code(lambda: cytoplex.scan(store, raw_layer="raw")) == "CP-E215"


def test_plan_json_names_how_the_file_is_read(tmp_path: Path) -> None:
    source = tmp_path / "source.h5ad"
    _source("pbmc3k").write_h5ad(source)
    atlas = cytoplex.scan(source, layer="umis").log1p(layer="umis", into="logged")
    text = atlas.to_json()
    scan = json.loads(text)["nodes"][0]["step"]
    assert scan["h5ad"]["layer"] == "umis"
    assert scan["h5ad"]["on_duplicate_ids"] == "error"
    assert cytoplex.validate_plan(text) == []
    again = cytoplex.from_json(text)
    assert again.to_json() == text
    target = tmp_path / "logged.cpx"
    again.sink_zarr(target)
    # A store written from a file records the plan, which runs again.
    cytoplex.scan(target).provenance().sink_zarr(tmp_path / "again.cpx")
    assert _checksums(tmp_path / "again.cpx") == _checksums(target)
    # A store's plan has no new key: a cytoplex without it still reads it.
    stored = json.loads(cytoplex.scan(_converted(source)).to_json())
    assert "h5ad" not in stored["nodes"][0]["step"]


def test_a_file_has_no_provenance_and_says_so(tmp_path: Path) -> None:
    source = tmp_path / "source.h5ad"
    _source("pbmc3k").write_h5ad(source)
    with pytest.raises(CytoplexError, match=r"it is an \.h5ad file") as raised:
        cytoplex.scan(source).provenance()
    assert raised.value.code == "CP-E304"
    with pytest.raises(CytoplexError, match=r"it is an \.h5ad file") as raised:
        cytoplex.scan(source).metadata()
    assert raised.value.code == "CP-E110"


def test_the_scanned_file_is_never_the_target(tmp_path: Path) -> None:
    source = tmp_path / "source.h5ad"
    _source("synthetic").write_h5ad(source)
    before = source.read_bytes()
    with pytest.raises(CytoplexError) as raised:
        cytoplex.scan(source).with_default_layer("counts").sink_h5ad(
            source, overwrite=True
        )
    assert raised.value.code == "CP-E123"
    assert source.read_bytes() == before


# Terminals that read the file: its tables, its matrices, or both.
READS: dict[str, Callable[[_cytoplex.Atlas, Path], object]] = {
    "cells": lambda atlas, _: atlas.cells.to_polars(),
    "features": lambda atlas, _: atlas.features.to_polars(),
    "layer": lambda atlas, _: atlas.layer("counts").to_scipy(),
    "dense_layer": lambda atlas, _: atlas.layer("dense_float64").to_scipy(),
    "pull_features": lambda atlas, _: atlas.with_default_layer("counts").pull_features(
        [json.loads(atlas.to_json())["nodes"][0]["step"]["feature_ids"][0]]
    ),
    "sink_zarr": lambda atlas, folder: atlas.log1p(
        layer="counts", into="log1p"
    ).sink_zarr(folder / "out.cpx"),
    "sink_h5ad": lambda atlas, folder: atlas.with_default_layer("counts").sink_h5ad(
        folder / "out.h5ad"
    ),
}


def _edit(path: Path) -> None:
    """Double the counts in place: same length, same shape, other values."""
    length = path.stat().st_size
    with h5py.File(path, "r+") as file:
        file["X/data"][...] = file["X/data"][...] * 2
    assert path.stat().st_size == length


@pytest.mark.parametrize("read", READS)
@pytest.mark.parametrize("how", ["edited", "replaced"])
def test_a_changed_file_is_refused(tmp_path: Path, how: str, read: str) -> None:
    """Both changes keep the schema, so only the length and the time tell."""
    source = tmp_path / "source.h5ad"
    adata = _source("synthetic")
    adata.write_h5ad(source)
    atlas = cytoplex.scan(source)
    READS[read](atlas, tmp_path)  # unchanged: runs
    for written in ("out.cpx", "out.h5ad"):
        assert (tmp_path / written).exists() == (written == _written(read))
    if how == "edited":
        _edit(source)
    else:
        other = tmp_path / "other.h5ad"
        adata.X = adata.X * 2
        adata.write_h5ad(other)
        other.replace(source)
    again = tmp_path / "again"
    again.mkdir()
    with pytest.raises(CytoplexError, match=r"source\.h5ad' changed since") as raised:
        READS[read](atlas, again)
    assert raised.value.code == "CP-E127"
    assert list(again.iterdir()) == []
    # Its JSON remembers the file too; a new scan reads the new one.
    assert _code(lambda: READS[read](cytoplex.from_json(atlas.to_json()), again)) == (
        "CP-E127"
    )
    READS[read](cytoplex.scan(source), again)


def _written(read: str) -> str | None:
    return {"sink_zarr": "out.cpx", "sink_h5ad": "out.h5ad"}.get(read)


def test_a_plan_saved_without_the_stamp_still_runs(tmp_path: Path) -> None:
    """Without the new fields, or with no ``h5ad`` key at all, nothing is checked."""
    source = tmp_path / "source.h5ad"
    _source("synthetic").write_h5ad(source)
    text = cytoplex.scan(source).to_json()
    before = cytoplex.from_json(text).layer("counts").to_scipy()
    stamp = json.loads(text)["nodes"][0]["step"]["h5ad"]["file"]
    assert stamp["bytes"] == source.stat().st_size
    assert stamp["modified_ns"] == source.stat().st_mtime_ns
    no_time, no_stamp, no_key = json.loads(text), json.loads(text), json.loads(text)
    del no_time["nodes"][0]["step"]["h5ad"]["file"]["modified_ns"]
    del no_stamp["nodes"][0]["step"]["h5ad"]["file"]
    del no_key["nodes"][0]["step"]["h5ad"]
    _edit(source)
    for plan in (no_time, no_stamp, no_key):
        saved = json.dumps(plan)
        assert cytoplex.validate_plan(saved) == []
        after = cytoplex.from_json(saved).layer("counts").to_scipy()
        np.testing.assert_array_equal(after.data, before.data * 2)


def test_a_moved_file_keeps_its_stamp_and_a_removed_one_is_missing(
    tmp_path: Path,
) -> None:
    source, moved = tmp_path / "source.h5ad", tmp_path / "moved.h5ad"
    _source("pbmc3k").write_h5ad(source)
    atlas = cytoplex.scan(source)
    source.rename(moved)
    assert _code(atlas.cells.to_polars) == "CP-E110"
    moved.rename(source)
    atlas.cells.to_polars()


def test_the_file_is_not_locked_after_a_scan(tmp_path: Path) -> None:
    """No HDF5 handle or lock stays: the file can be written to after a run, and a new
    scan reads what it then holds."""
    source = tmp_path / "source.h5ad"
    _source("synthetic").write_h5ad(source)
    atlas = cytoplex.scan(source)
    before = atlas.layer("counts").to_scipy()
    _edit(source)
    after = cytoplex.scan(source).layer("counts").to_scipy()
    np.testing.assert_array_equal(after.data, before.data * 2)
