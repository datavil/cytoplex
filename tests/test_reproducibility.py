"""Reproducibility (task 8.7, R11): the same input, plan and seed give a byte-identical
store, on one thread and on every core, in both sinks.

The Done-when: a reference pipeline on pbmc3k that reaches every kind of sink member
(layers, cell and feature table columns, cell and feature embeddings, graphs:
``normalize_total -> log1p -> highly_variable_genes -> pca -> neighbors -> leiden ->
umap``) is written twice, at ``threads=1`` and at one thread per core, and the two
writes' checksums are compared. The checksum covers the bytes format.md section 10.3
names: every file of a ``.cpx`` store, with ``provenance.json`` taken without its
``run`` object (timestamps and timings) and its ``source.path``; every byte of an
``.h5ad`` file (cytoplex's HDF5 writer records no object times, so nothing else varies).
"""

import hashlib
import json
import os
import tarfile
from pathlib import Path
from typing import Any, Protocol, cast

import cytoplex
import h5py  # pyright: ignore[reportMissingTypeStubs]
import pytest
from cytoplex import _cytoplex
from fixtures.pbmc import _MEMBER_PREFIX, fetch_pbmc3k  # pyright: ignore[reportPrivateUsage]


@pytest.fixture(scope="module")
def pbmc3k(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """pbmc3k as a store, converted from its 10x matrix directory."""
    directory = tmp_path_factory.mktemp("pbmc3k")
    matrix = directory / "hg19"
    matrix.mkdir()
    with tarfile.open(fetch_pbmc3k()) as archive:
        for name in ["matrix.mtx", "genes.tsv", "barcodes.tsv"]:
            member = archive.extractfile(_MEMBER_PREFIX + name)
            assert member is not None
            (matrix / name).write_bytes(member.read())
    store = directory / "pbmc3k.cpx"
    cytoplex.convert(matrix, store)
    return store


def _pipeline(store: Path) -> _cytoplex.Atlas:
    """The reference pipeline: two layers, feature and cell columns, cell and feature
    embeddings, two graphs, every seeded step seeded."""
    return (
        _cytoplex.scan(store)
        .with_default_layer("counts")
        .with_cells(total=cytoplex.qc.total_counts())
        .normalize_total(1e4, into="normalized")
        .log1p(layer="normalized", into="log1p")
        .highly_variable_genes(layer="log1p", n_top_genes=1000)
        .pca(
            layer="log1p",
            into="X_pca",
            n_components=30,
            seed=0,
            features=cytoplex.feature_column("highly_variable"),
        )
        .neighbors("X_pca", n_neighbors=15, search="approximate", seed=1)
        .leiden(into="leiden", seed=2)
        .umap(into="X_umap", n_epochs=100, seed=3)
    )


def _bare_pipeline(store: Path) -> _cytoplex.Atlas:
    """``_pipeline`` with no ``layer=``, ``into=`` or embedding on any step: each step
    reads what the one before it wrote and names its output after itself (7.10)."""
    return (
        _cytoplex.scan(store)
        .with_default_layer("counts")
        .with_cells(total=cytoplex.qc.total_counts())
        .normalize_total(1e4)
        .log1p()
        .highly_variable_genes(n_top_genes=1000)
        .pca(
            n_components=30, seed=0, features=cytoplex.feature_column("highly_variable")
        )
        .neighbors(n_neighbors=15, search="approximate", seed=1)
        .leiden(seed=2)
        .umap(n_epochs=100, seed=3)
    )


def _cytoplex_checksums(store: Path) -> dict[str, str]:
    """SHA-256 of every file of ``store`` by relative path (format.md section 10.3):
    every ``provenance.json`` (a modality has its own) is hashed without ``run`` and ``source.path``, the rest as is."""
    checksums: dict[str, str] = {}
    for path in sorted(store.rglob("*")):
        if not path.is_file():
            continue
        data = path.read_bytes()
        if path.name == "provenance.json":
            provenance = json.loads(data)
            del provenance["run"]
            if provenance["source"] is not None:
                del provenance["source"]["path"]
            data = json.dumps(provenance).encode()
        checksums[path.relative_to(store).as_posix()] = hashlib.sha256(data).hexdigest()
    return checksums


def _file_checksum(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class _ObjectInfo(Protocol):
    """The part of h5py's ``ObjInfo`` read here (h5py ships no stubs)."""

    atime: int
    btime: int
    ctime: int
    mtime: int


def _object_times(path: Path) -> dict[str, tuple[int, int, int, int]]:
    """Access, birth, change and modification time of every object of an HDF5 file
    (0 when the object records none), by object path."""
    times: dict[str, tuple[int, int, int, int]] = {}

    def record(name: str, item: Any) -> None:
        info = cast(_ObjectInfo, h5py.h5o.get_info(item.id))  # pyright: ignore[reportUnknownMemberType, reportAttributeAccessIssue]
        times[name] = (info.atime, info.btime, info.ctime, info.mtime)

    with h5py.File(path, "r") as file:
        record("/", file)
        file.visititems(lambda name, item: record("/" + name, item))  # pyright: ignore[reportUnknownMemberType, reportUnknownLambdaType, reportUnknownArgumentType]
    return times


ALL_THREADS = os.cpu_count() or 1


def test_cytoplex_store_is_byte_identical_on_any_thread_count(
    pbmc3k: Path, tmp_path: Path
) -> None:
    pipeline = _pipeline(pbmc3k)
    one, every = tmp_path / "one.cpx", tmp_path / "every.cpx"
    pipeline.sink_zarr(one, threads=1)
    pipeline.sink_zarr(every, threads=ALL_THREADS)

    first, second = _cytoplex_checksums(one), _cytoplex_checksums(every)
    assert first.keys() == second.keys()
    assert [name for name in first if first[name] != second[name]] == []
    # The pipeline reached every kind of member, so all of them were compared.
    members = {
        name.split("/")[0] + "/" + name.split("/")[1] for name in first if "/" in name
    }
    assert {
        "layers/normalized",
        "layers/log1p",
        "embeddings/X_pca",
        "embeddings/X_umap",
        "embeddings/X_pca_loadings",
        "graphs/distances",
        "graphs/connectivities",
    } <= members
    assert {"cells.parquet", "features.parquet", "provenance.json"} <= first.keys()


def test_h5ad_is_byte_identical_on_any_thread_count(
    pbmc3k: Path, tmp_path: Path
) -> None:
    pipeline = _pipeline(pbmc3k)
    one, every = tmp_path / "one.h5ad", tmp_path / "every.h5ad"
    pipeline.sink_h5ad(one, threads=1)
    pipeline.sink_h5ad(every, threads=ALL_THREADS)
    assert _file_checksum(one) == _file_checksum(every)
    # HDF5 stamps times in whole seconds, so two quick writes could match by chance:
    # check that no object (root, groups, datasets) carries a time at all.
    times = _object_times(one)
    assert times.keys() > {"/", "/obs", "/X/data"}
    assert set(times.values()) == {(0, 0, 0, 0)}


def test_bare_pipeline_is_the_explicit_one(pbmc3k: Path, tmp_path: Path) -> None:
    """7.10's Done-when: the chain-derived defaults build the explicit plan (same JSON,
    same explain()) and write the same bytes."""
    explicit, bare = _pipeline(pbmc3k), _bare_pipeline(pbmc3k)
    assert bare.to_json() == explicit.to_json()
    assert str(bare.explain()) == str(explicit.explain())
    first, second = tmp_path / "explicit.cpx", tmp_path / "bare.cpx"
    explicit.sink_zarr(first, threads=ALL_THREADS)
    bare.sink_zarr(second, threads=ALL_THREADS)
    assert _cytoplex_checksums(first) == _cytoplex_checksums(second)


def _h5_content(path: Path) -> dict[str, tuple[str, Any]]:
    """Every object of an HDF5 file by path: its attributes, and a dataset's dtype,
    shape and values (as bytes, so ``NaN`` compares equal to itself)."""
    import numpy as np
    import numpy.typing as npt

    content: dict[str, tuple[str, Any]] = {}

    def attributes(item: Any) -> dict[str, Any]:
        return {key: np.asarray(item.attrs[key]).tolist() for key in item.attrs}

    def record(name: str, item: Any) -> None:
        if isinstance(item, h5py.Dataset):
            values: npt.NDArray[Any] = np.asarray(cast(Any, item)[()])
            data = values.tolist() if values.dtype.kind == "O" else values.tobytes()
            content[name] = (
                "dataset",
                (attributes(item), str(values.dtype), values.shape, data),
            )
        else:
            content[name] = ("group", attributes(item))

    with h5py.File(path, "r") as file:
        record("/", file)
        file.visititems(record)  # pyright: ignore[reportUnknownMemberType]
    return content


def test_h5ad_streamed_equals_the_export_of_its_store(
    pbmc3k: Path, tmp_path: Path
) -> None:
    """Task 12.8: ``sink_h5ad`` writes the ``.h5ad`` from the stream (no temporary
    store). Every object, attribute and value equals what 2.7's export gives for the
    store ``sink_zarr`` writes, and anndata and scanpy read it back the same."""
    anndata = pytest.importorskip("anndata")
    pipeline = _pipeline(pbmc3k)
    store, exported = tmp_path / "out.cpx", tmp_path / "exported.h5ad"
    streamed = tmp_path / "streamed.h5ad"
    pipeline.sink_zarr(store, threads=ALL_THREADS)
    _cytoplex.sink_h5ad(store, exported, x_layer="counts", overwrite=False)
    pipeline.sink_h5ad(streamed, threads=ALL_THREADS)
    expected, actual = _h5_content(exported), _h5_content(streamed)
    assert expected.keys() == actual.keys()
    assert {
        "/X/data",
        "/layers/log1p/indptr",
        "/obsm/X_umap",
        "/obsp/distances/data",
    } <= {"/" + name for name in actual}
    for name, value in expected.items():
        assert actual[name] == value, name

    def read(path: Path) -> Any:
        return anndata.read_h5ad(path)

    sc = pytest.importorskip("scanpy")
    for reader in (read, sc.read_h5ad):
        old, new = reader(exported), reader(streamed)
        assert (old.X != new.X).nnz == 0 and old.X.dtype == new.X.dtype
        assert old.layers.keys() == new.layers.keys()
        for layer in old.layers:
            assert (old.layers[layer] != new.layers[layer]).nnz == 0
        assert old.obs.equals(new.obs) and old.var.equals(new.var)
        assert old.obsm.keys() == new.obsm.keys() and old.obsp.keys() == new.obsp.keys()
