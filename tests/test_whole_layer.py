"""``Matrix.to_scipy`` of a scanned layer, read whole (issue #72), against the same layer
read in blocks by ``to_batches``: the same arrays, bit for bit, whatever is scanned.

The inputs are stores in both layouts, ``.h5ad`` files and AnnData Zarr folders (v2 and v3),
each with rows as a layer holds them, which are read straight to their place, and with rows
that are not, which are sorted there or, where they repeat a feature, fall back. Also: a source replaced while it is read gives one version or
an error, never both.
"""

# zarr, h5py and anndata ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import os
import shutil
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import pytest

anndata = pytest.importorskip("anndata")
h5py = pytest.importorskip("h5py")
numcodecs = pytest.importorskip("numcodecs")
sparse = pytest.importorskip("scipy.sparse")
zarr = pytest.importorskip("zarr")

# Three cell blocks of 4096, the last one partial.
N_CELLS, N_FEATURES, PER_CELL = 9_000, 60, 9
# Not a divisor of the entries of a cell block.
CHUNK = 5_000
BLOSC = 32_001


def _parts(rows: str) -> dict[str, np.ndarray[Any, Any]]:
    """The arrays of a CSR matrix, as stored."""
    rng = np.random.default_rng(72)
    order = np.tile(np.arange(N_FEATURES), (N_CELLS, 1))
    indices = np.sort(rng.permuted(order, axis=1)[:, :PER_CELL], axis=1)
    data = rng.integers(1, 200, (N_CELLS, PER_CELL)).astype(np.float32) / 8
    data[3, 1], data[5000, 0] = np.nan, np.inf
    dtypes = (np.float32, np.int32)
    if rows == "wide":
        dtypes = (np.float64, np.int64)
    if rows in ("unsorted", "repeated"):
        # Only in the second block, which keeps fewer entries than it stores.
        block = slice(4096, 8192)
        indices[block] = indices[block, ::-1]
        data[block, ::4] = 0
        dtypes = (np.float64, np.int32)
    if rows == "repeated":
        indices[4100, 1] = indices[4100, 0]
        dtypes = (np.float32, np.int32)
    return {
        "data": data.ravel().astype(dtypes[0]),
        "indices": indices.ravel().astype(dtypes[1]),
        "indptr": np.arange(N_CELLS + 1, dtype=np.int64) * PER_CELL,
    }


def _empty() -> Any:
    """An ``AnnData`` of the shape, whose arrays are then replaced."""
    return anndata.AnnData(sparse.csr_matrix((N_CELLS, N_FEATURES), dtype=np.float32))


def _h5ad(path: Path, parts: dict[str, Any], how: str) -> None:
    _empty().write_h5ad(path)
    with h5py.File(path, "r+") as file:
        group = file["X"]
        for name, values in parts.items():
            del group[name]
            if how == "blosc":
                _blosc(group, name, values)
            elif how == "gzip":
                group.create_dataset(
                    name, data=values, chunks=(CHUNK,), compression="gzip"
                )
            else:
                group.create_dataset(name, data=values)


def _blosc(group: Any, name: str, values: Any) -> None:
    """A dataset compressed as anndata-rs does; h5py itself has no Blosc."""
    size = values.dtype.itemsize
    settings = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
    settings.set_chunk((CHUNK,))
    options = (2, 2, size, CHUNK * size, 5, 1, 1)
    settings.set_filter(BLOSC, h5py.h5z.FLAG_OPTIONAL, options)
    dataset = h5py.h5d.create(
        group.id,
        name.encode(),
        h5py.h5t.py_create(values.dtype),
        h5py.h5s.create_simple(values.shape),
        settings,
    )
    codec = numcodecs.Blosc(cname="lz4", clevel=5, shuffle=1)
    for start in range(0, len(values), CHUNK):
        chunk = np.zeros(CHUNK, values.dtype)
        part = values[start : start + CHUNK]
        chunk[: len(part)] = part
        dataset.write_direct_chunk((start,), codec.encode(chunk))


def _zarr(path: Path, parts: dict[str, Any], version: int, sharded: bool) -> None:
    before = anndata.settings.zarr_write_format
    anndata.settings.zarr_write_format = version
    try:
        _empty().write_zarr(path)
    finally:
        anndata.settings.zarr_write_format = before
    group = zarr.open_group(path, mode="r+", use_consolidated=False)["X"]
    shards: dict[str, Any] = {"shards": (4 * CHUNK,)} if sharded else {}
    for name, values in parts.items():
        del group[name]
        array = group.create_array(
            name, shape=values.shape, dtype=values.dtype, chunks=(CHUNK,), **shards
        )
        array[...] = values


SOURCES: dict[str, Callable[[Path, dict[str, Any]], None]] = {
    "plain.h5ad": lambda path, parts: _h5ad(path, parts, "plain"),
    "gzip.h5ad": lambda path, parts: _h5ad(path, parts, "gzip"),
    "blosc.h5ad": lambda path, parts: _h5ad(path, parts, "blosc"),
    "v2.zarr": lambda path, parts: _zarr(path, parts, 2, False),
    "v3.zarr": lambda path, parts: _zarr(path, parts, 3, False),
    "sharded.zarr": lambda path, parts: _zarr(path, parts, 3, True),
}


def _assert_same_bits(left: Any, right: Any) -> None:
    for part in ("indptr", "indices", "data"):
        one, other = getattr(left, part), getattr(right, part)
        assert one.dtype == other.dtype
        assert one.tobytes() == other.tobytes(), part


@pytest.mark.parametrize("rows", ["sorted", "wide", "unsorted", "repeated"])
@pytest.mark.parametrize("name", SOURCES)
def test_a_layer_read_whole_is_the_layer_read_in_blocks(
    tmp_path: Path, name: str, rows: str
) -> None:
    parts = _parts(rows)
    source = tmp_path / name
    SOURCES[name](source, parts)
    # What SciPy makes of the arrays; float32 values as a layer's.
    expected = sparse.csr_matrix(
        (parts["data"].copy(), parts["indices"].copy(), parts["indptr"].copy()),
        (N_CELLS, N_FEATURES),
    )
    expected.sum_duplicates()
    expected.eliminate_zeros()
    expected = expected.astype(np.float32)
    file, folder = tmp_path / "file.cpx", tmp_path / "folder.cpx"
    cytoplex.convert(source, file, layout="file")
    cytoplex.convert(source, folder, layout="folder")
    for scanned in (source, file, folder):
        matrix = cytoplex.scan(scanned).layer("counts")
        whole = matrix.to_scipy()
        blocks = sparse.vstack(list(matrix.to_batches(n_cells=1_000)), format="csr")
        assert whole.shape == (N_CELLS, N_FEATURES)
        _assert_same_bits(whole, blocks)
        for part in ("indptr", "indices", "data"):
            np.testing.assert_array_equal(getattr(whole, part), getattr(expected, part))


@pytest.mark.parametrize("name", ["file.cpx", "folder.cpx", "in.h5ad", "in.zarr"])
def test_a_source_replaced_while_it_is_read_gives_one_version(
    tmp_path: Path, name: str
) -> None:
    """The source is compared with the one scanned after the read (issue #77)."""
    if os.name == "nt":
        pytest.skip("Windows does not replace a file that is open")
    # Two versions of one shape: every value 1, or every value 2.
    parts = _parts("sorted")
    for version in (1, 2):
        parts["data"] = np.full(N_CELLS * PER_CELL, version, dtype=np.float32)
        kind = "v3.zarr" if name.endswith("zarr") else "plain.h5ad"
        made = tmp_path / f"{version}-{name}"
        if name.endswith(".cpx"):
            _h5ad(tmp_path / f"{version}.h5ad", parts, "plain")
            layout: Any = name.removesuffix(".cpx")
            cytoplex.convert(tmp_path / f"{version}.h5ad", made, layout=layout)
        else:
            SOURCES[kind](made, parts)

    target = tmp_path / name

    def put(version: int, turn: int) -> None:
        """Version `version` at the target, as a writer replaces it: by a rename."""
        copy = tmp_path / f"copy-{name}"
        made = tmp_path / f"{version}-{name}"
        if not made.is_dir():
            shutil.copy(made, copy)
            os.replace(copy, target)
            return
        shutil.copytree(made, copy)
        old = tmp_path / f"old-{turn}"
        if target.exists():
            target.rename(old)
        copy.rename(target)
        shutil.rmtree(old, ignore_errors=True)

    put(1, 0)
    done = threading.Event()

    def replace() -> None:
        turn = 0
        while not done.is_set():
            turn += 1
            put(turn % 2 + 1, turn)
            # So that some reads fit between two versions, and others do not.
            done.wait(0.001 * (turn % 12))

    writer = threading.Thread(target=replace)
    writer.start()
    found: list[str] = []
    try:
        for _ in range(150):
            try:
                read = cytoplex.scan(target).layer("counts").to_scipy()
            except (cytoplex.CytoplexError, FileNotFoundError):
                found.append("refused")
                continue
            assert read.nnz == N_CELLS * PER_CELL
            found.append(str(np.unique(read.data)))
    finally:
        done.set()
        writer.join()
    print({what: found.count(what) for what in set(found)})
    assert set(found) <= {"[1.]", "[2.]", "refused"}, found
    # A plan of a source since replaced is refused, not read as the new one.
    atlas = cytoplex.scan(target)
    there = int(atlas.layer("counts").to_scipy().data[0])
    put(3 - there, -1)
    with pytest.raises(cytoplex.CytoplexError) as raised:
        atlas.layer("counts").to_scipy()
    assert raised.value.code == "CP-E127"
