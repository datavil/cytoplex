"""AnnData ``.zarr`` folders in ``cytoplex.convert``, ``scan`` and ``concat`` (issue 76).

Every result is compared with the same ``AnnData`` written as ``.h5ad``: the stores
``convert`` writes are the same to the byte, and a scan of the folder gives what a scan of the
file gives. The folders are written by anndata itself, in Zarr v2 and v3, and by
zarr-python with other codecs, chunk sizes, shards and orders.
"""

# zarr, pandas and anndata ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import hashlib
import json
import os
import shutil
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import pytest
from cytoplex.errors import CytoplexError
from polars.testing import assert_frame_equal

anndata = pytest.importorskip("anndata")
pandas = pytest.importorskip("pandas")
sparse = pytest.importorskip("scipy.sparse")
zarr = pytest.importorskip("zarr")

N_CELLS, N_FEATURES = 300, 70
VERSIONS = (2, 3)


def _adata(seed: int = 0, prefix: str = "") -> Any:
    """Every column encoding, ``raw`` of the same features, and CSR, CSC, dense and boolean
    layers."""
    rng = np.random.default_rng(seed)
    counts = rng.poisson(0.4, (N_CELLS, N_FEATURES)).astype(np.float32)
    group = [("b", "a", None)[i] for i in rng.integers(0, 3, N_CELLS)]
    missing = rng.random(N_CELLS) < 0.2
    size = rng.normal(size=N_CELLS)
    size[missing] = np.nan
    obs = pandas.DataFrame(
        {
            "group": pandas.Categorical(
                group, categories=["b", "a", "unused"], ordered=True
            ),
            "year": pandas.Categorical(rng.choice([2020, 2021], N_CELLS)),
            "size": size,
            "size32": size.astype(np.float32),
            "rank": rng.integers(-5, 5, N_CELLS).astype(np.int16),
            "large": np.full(N_CELLS, 2**63 + 5, dtype=np.uint64),
            "kept": rng.random(N_CELLS) < 0.5,
            "text": [f"é{i % 7}" if i % 5 else "" for i in range(N_CELLS)],
            "score": pandas.array(np.arange(N_CELLS), dtype="Int64"),
            "flag": pandas.array(rng.random(N_CELLS) < 0.5, dtype="boolean"),
        },
        index=[f"{prefix}cell{i}" for i in range(N_CELLS)],
    )
    obs.loc[missing, ["score", "flag"]] = pandas.NA
    var = pandas.DataFrame(
        {"symbol": [f"G{i}" for i in range(N_FEATURES)]},
        index=[f"ENSG{i}" for i in range(N_FEATURES)],
    )
    adata = anndata.AnnData(sparse.csr_matrix(counts), obs=obs, var=var)
    adata.raw = adata.copy()
    adata.X = sparse.csr_matrix(np.log1p(counts))
    adata.layers["by_feature"] = sparse.csc_matrix(counts.astype(np.int32))
    adata.layers["dense"] = counts.astype(np.float64)
    adata.layers["dense_int"] = counts.astype(np.int64)
    adata.layers["present"] = sparse.csr_matrix(counts > 0)
    adata.layers["dense_present"] = counts > 0
    return adata


def _write(adata: Any, folder: Path, version: int) -> Path:
    """``adata.write_zarr`` in Zarr ``version``."""
    before = anndata.settings.zarr_write_format
    anndata.settings.zarr_write_format = version
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            adata.write_zarr(folder)
    finally:
        anndata.settings.zarr_write_format = before
    return folder


def _files(store: Path) -> dict[str, str]:
    """SHA-256 of every file but ``provenance.json``, which names the input."""
    return {
        str(path.relative_to(store)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(store.rglob("*"))
        if path.is_file() and path.name != "provenance.json"
    }


def _assert_same_store(source: Path, h5ad: Path, **options: Any) -> None:
    """``convert`` writes the same bytes for both."""
    made: list[Path] = []
    for path in (source, h5ad):
        target = path.with_name(path.name + ".cpx")
        cytoplex.convert(path, target, layout="folder", overwrite=True, **options)
        made.append(target)
    assert _files(made[0]) == _files(made[1])


def _assert_same_scan(source: Path, h5ad: Path, **options: Any) -> None:
    """A scan gives the schema, tables and layers of the file's."""
    got, want = cytoplex.scan(source, **options), cytoplex.scan(h5ad, **options)
    assert got.schema() == want.schema()
    assert_frame_equal(got.cells.to_polars(), want.cells.to_polars())
    assert_frame_equal(got.features.to_polars(), want.features.to_polars())
    for described in want.schema()["layers"]:
        for threads in (1, 4):
            left = got.layer(described["name"]).to_scipy(threads=threads)
            right = want.layer(described["name"]).to_scipy(threads=threads)
            assert left.dtype == right.dtype
            for part in ("indptr", "indices", "data"):
                np.testing.assert_array_equal(getattr(left, part), getattr(right, part))


def _error(call: Callable[[], object], code: str) -> str:
    with pytest.raises(CytoplexError) as raised:
        call()
    assert raised.value.code == code, raised.value
    return str(raised.value)


def _rewrite(folder: Path, member: str, **how: Any) -> None:
    """Write the array ``member`` again with zarr-python's ``create_array`` arguments."""
    root = zarr.open_group(folder, mode="r+", use_consolidated=False)
    values, attributes = root[member][...], dict(root[member].attrs)
    del root[member]
    array = root.create_array(member, shape=values.shape, dtype=values.dtype, **how)
    array[...] = values
    array.attrs.update(attributes)


@pytest.mark.parametrize("version", VERSIONS)
def test_the_store_of_a_folder_is_that_of_the_file(
    tmp_path: Path, version: int
) -> None:
    adata = _adata()
    adata.write_h5ad(tmp_path / "in.h5ad")
    # Told by its content: the name says nothing.
    folder = _write(adata, tmp_path / "in.data", version)
    _assert_same_store(folder, tmp_path / "in.h5ad")
    _assert_same_store(
        folder, tmp_path / "in.h5ad", layer="lognorm", raw_layer="counts"
    )
    recorded = json.loads((tmp_path / "in.data.cpx" / "provenance.json").read_text())
    source = recorded["source"]
    assert source["kind"] == "anndata_zarr"
    # As docs/format.md section 9 defines it for a folder.
    digest = hashlib.sha256()
    names = [p.relative_to(folder).as_posix() for p in folder.rglob("*") if p.is_file()]
    for name in sorted(names, key=lambda name: name.encode()):
        content = (folder / name).read_bytes()
        digest.update(name.encode() + b"\0" + len(content).to_bytes(8, "little"))
        digest.update(content)
    assert source["sha256"] == digest.hexdigest()


@pytest.mark.parametrize("version", VERSIONS)
def test_a_scan_of_a_folder_is_that_of_the_file(tmp_path: Path, version: int) -> None:
    adata = _adata()
    del adata.layers["by_feature"]
    adata.write_h5ad(tmp_path / "in.h5ad")
    folder = _write(adata, tmp_path / "in.zarr", version)
    _assert_same_scan(folder, tmp_path / "in.h5ad")
    _assert_same_scan(folder, tmp_path / "in.h5ad", layer="lognorm", raw_layer="counts")

    def pipeline(path: Path) -> Any:
        return (
            cytoplex.scan(path, layer="lognorm", raw_layer="counts")
            .with_cells(total=cytoplex.qc.total_counts(layer="counts"))
            .filter(cytoplex.cell_column("total") > 20)
            .with_default_layer("counts")
            .normalize_total(1e4)
            .log1p()
        )

    for name in ("in.zarr", "in.h5ad"):
        pipeline(tmp_path / name).sink_zarr(tmp_path / f"{name}.out", layout="folder")
    assert _files(tmp_path / "in.zarr.out") == _files(tmp_path / "in.h5ad.out")
    # A saved plan reads the folder too.
    saved = cytoplex.from_json(pipeline(folder).to_json())
    assert_frame_equal(
        saved.cells.to_polars(), pipeline(tmp_path / "in.h5ad").cells.to_polars()
    )


def test_a_scan_refuses_a_matrix_stored_by_feature(tmp_path: Path) -> None:
    folder = _write(_adata(), tmp_path / "in.zarr", 3)
    text = _error(lambda: cytoplex.scan(folder), "CP-E120")
    assert "layers/by_feature" in text


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("matrix", ["csr", "csc", "dense"])
def test_every_kind_of_x(tmp_path: Path, version: int, matrix: str) -> None:
    adata = _adata()
    values = adata.X.toarray()
    adata.X = {"csr": sparse.csr_matrix, "csc": sparse.csc_matrix, "dense": np.asarray}[
        matrix
    ](values)
    adata.layers.clear()
    adata.write_h5ad(tmp_path / "in.h5ad")
    folder = _write(adata, tmp_path / "in.zarr", version)
    _assert_same_store(folder, tmp_path / "in.h5ad")
    if matrix != "csc":
        _assert_same_scan(folder, tmp_path / "in.h5ad")


def _codecs(version: int) -> dict[str, dict[str, Any]]:
    """How the arrays of a matrix are stored: codecs, chunks, shards and orders."""
    if version == 2:
        codecs = pytest.importorskip("numcodecs")
        return {
            "none": {"compressors": None},
            "zstd": {"compressors": codecs.Zstd(3)},
            "gzip": {"compressors": codecs.GZip(4)},
            "zlib": {"compressors": codecs.Zlib(4)},
            "blosc_bits": {
                "compressors": codecs.Blosc(cname="zstd", clevel=3, shuffle=2)
            },
            "blosc_snappy": {
                "compressors": codecs.Blosc(cname="lz4hc", clevel=3, shuffle=0)
            },
            "column_order": {"order": "F"},
        }
    codecs = zarr.codecs
    return {
        "none": {"compressors": None},
        "gzip": {"compressors": codecs.GzipCodec(level=4)},
        "blosc": {"compressors": codecs.BloscCodec(cname="zlib", clevel=3)},
        "checksum": {"compressors": [codecs.ZstdCodec(), codecs.Crc32cCodec()]},
        "big_endian": {"serializer": codecs.BytesCodec(endian="big")},
        "transposed": {"filters": "transpose"},
        "shards": {"shards": 4},
    }


@pytest.mark.parametrize(
    ("version", "how"),
    [(version, how) for version in VERSIONS for how in _codecs(version)],
)
@pytest.mark.parametrize("chunk", [7, 64, 100_000])
def test_codecs_and_chunks(tmp_path: Path, version: int, how: str, chunk: int) -> None:
    adata = _adata()
    del adata.layers["by_feature"]
    adata.write_h5ad(tmp_path / "in.h5ad")
    folder = _write(adata, tmp_path / "in.zarr", version)
    for member in ("X/data", "X/indices", "X/indptr", "layers/dense", "obs/size"):
        options = dict(_codecs(version)[how])
        ndim = 2 if member == "layers/dense" else 1
        options["chunks"] = (chunk, 13)[:ndim]
        if "shards" in options:
            options["shards"] = tuple(4 * length for length in options["chunks"])
        if "filters" in options:
            order = tuple(reversed(range(ndim)))
            options["filters"] = [zarr.codecs.TransposeCodec(order=order)]
        _rewrite(folder, member, **options)
    _assert_same_store(folder, tmp_path / "in.h5ad")
    _assert_same_scan(folder, tmp_path / "in.h5ad")


@pytest.mark.parametrize("height", [1000, 5000, 20_000])
@pytest.mark.parametrize("sharded", [False, True])
def test_many_blocks_of_cells(tmp_path: Path, height: int, sharded: bool) -> None:
    """Chunks that end inside the blocks of 4096 cells, and hold several of them."""
    rng = np.random.default_rng(1)
    counts = rng.poisson(0.5, (18_000, 30)).astype(np.float32)
    adata = anndata.AnnData(sparse.csr_matrix(counts), layers={"dense": counts})
    adata.write_h5ad(tmp_path / "in.h5ad")
    folder = _write(adata, tmp_path / "in.zarr", 3)
    for member, chunks in (
        ("X/data", (height * 3,)),
        ("X/indices", (height * 3 + 1,)),
        ("layers/dense", (height, 7)),
    ):
        shards = {"shards": tuple(3 * n for n in chunks)} if sharded else {}
        _rewrite(folder, member, chunks=chunks, **shards)
    _assert_same_store(folder, tmp_path / "in.h5ad")
    _assert_same_scan(folder, tmp_path / "in.h5ad")
    # A limit makes the blocks of cells smaller.
    for layer in ("counts", "dense"):
        totals = (
            cytoplex.scan(folder)
            .with_cells(total=cytoplex.qc.total_counts(layer=layer))
            .cells.to_polars(threads=4, memory_limit="1GB")
        )
        np.testing.assert_allclose(totals["total"].to_numpy(), counts.sum(axis=1))


@pytest.mark.parametrize("dtype", ["<f8", "<i8", "|u1", ">i4", ">f4"])
def test_matrix_dtypes(tmp_path: Path, dtype: str) -> None:
    adata = _adata()
    adata.layers.clear()
    values = adata.raw.X.copy()
    adata.X = values
    adata.write_h5ad(tmp_path / "in.h5ad")
    folder = _write(adata, tmp_path / "in.zarr", 2)
    integer = np.dtype(dtype).kind in "iu"
    root = zarr.open_group(folder, mode="r+", use_consolidated=False)
    for member, data in (("X/data", values.data), ("X/indices", values.indices)):
        attributes = dict(root[member].attrs)
        kind = dtype if member == "X/data" else "<i8"
        array = root.create_array(
            member, shape=data.shape, dtype=np.dtype(kind), overwrite=True
        )
        array[...] = data.astype(kind)
        array.attrs.update(attributes)
    got = cytoplex.scan(folder).layer("counts").to_scipy()
    assert got.dtype == (np.uint32 if integer else np.float32)
    np.testing.assert_array_equal(got.toarray(), values.toarray())
    cytoplex.convert(folder, tmp_path / "out.cpx")
    stored = cytoplex.scan(tmp_path / "out.cpx").layer("counts").to_scipy()
    np.testing.assert_array_equal(stored.toarray(), values.toarray())


@pytest.mark.parametrize("version", VERSIONS)
def test_half_precision_is_refused_as_in_a_file(tmp_path: Path, version: int) -> None:
    adata = anndata.AnnData(np.ones((5, 4), dtype=np.float16))
    adata.write_h5ad(tmp_path / "in.h5ad")
    for source in (tmp_path / "in.h5ad", _write(adata, tmp_path / "in.zarr", version)):
        _error(lambda s=source: cytoplex.convert(s, tmp_path / "out.cpx"), "CP-E120")
        _error(lambda s=source: cytoplex.scan(s), "CP-E120")


def test_unsorted_and_repeated_entries(tmp_path: Path) -> None:
    """Rows as scipy allows them: in any order, repeated, with zeros."""
    rng = np.random.default_rng(3)
    lengths = rng.integers(0, 40, N_CELLS)
    indptr = np.concatenate([[0], np.cumsum(lengths)])
    indices = rng.integers(0, N_FEATURES, indptr[-1])
    data = rng.integers(0, 4, indptr[-1]).astype(np.float32)
    x = sparse.csr_matrix((data, indices, indptr), shape=(N_CELLS, N_FEATURES))
    adata = anndata.AnnData(x)
    adata.write_h5ad(tmp_path / "in.h5ad")
    for version in VERSIONS:
        folder = _write(adata, tmp_path / f"v{version}.zarr", version)
        _assert_same_store(folder, tmp_path / "in.h5ad")
        _assert_same_scan(folder, tmp_path / "in.h5ad")


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize(("n_cells", "n_features"), [(0, 3), (3, 0), (0, 0), (2, 2)])
def test_empty_inputs(
    tmp_path: Path, version: int, n_cells: int, n_features: int
) -> None:
    for name, x in {
        "sparse": sparse.csr_matrix((n_cells, n_features), dtype=np.float32),
        "dense": np.zeros((n_cells, n_features), dtype=np.float32),
    }.items():
        adata = anndata.AnnData(x)
        adata.obs_names = [f"c{i}" for i in range(n_cells)]
        adata.var_names = [f"f{i}" for i in range(n_features)]
        adata.write_h5ad(tmp_path / f"{name}.h5ad")
        folder = _write(adata, tmp_path / f"{name}.zarr", version)
        _assert_same_store(folder, tmp_path / f"{name}.h5ad")
        _assert_same_scan(folder, tmp_path / f"{name}.h5ad")


@pytest.mark.parametrize("version", VERSIONS)
def test_options_mean_what_they_mean_for_a_file(tmp_path: Path, version: int) -> None:
    adata = _adata()
    del adata.layers["by_feature"]
    adata.var = adata.var.rename(columns={"symbol": "feature_name"})
    names = list(adata.obs_names)
    names[5] = names[4]
    adata.obs_names = names
    adata.write_h5ad(tmp_path / "in.h5ad")
    folder = _write(adata, tmp_path / "in.zarr", version)
    _error(lambda: cytoplex.scan(folder), "CP-E101")
    _error(lambda: cytoplex.convert(folder, tmp_path / "out.cpx"), "CP-E101")
    options: dict[str, Any] = {"on_duplicate_ids": "suffix", "symbol": "feature_name"}
    _assert_same_store(folder, tmp_path / "in.h5ad", **options)
    _assert_same_scan(folder, tmp_path / "in.h5ad", **options)


@pytest.mark.parametrize("version", VERSIONS)
def test_the_name_an_export_records_for_x(tmp_path: Path, version: int) -> None:
    """As for a file: `X` gets its layer name back, which is the default layer (#80)."""
    adata = _adata()
    del adata.layers["by_feature"]
    start = cytoplex.scan(_write(adata, tmp_path / "start.zarr", version))
    exported = start.normalize_total(1e4, layer="counts").log1p().to_anndata()
    assert exported.uns["cytoplex_x_layer"] == "log1p"
    file, folder = tmp_path / "in.h5ad", _write(exported, tmp_path / "in.zarr", version)
    exported.write_h5ad(file)
    for source in (file, folder):
        atlas = cytoplex.scan(source)
        assert atlas.default_layer == "log1p"
        assert "log1p" in atlas.layers
        assert cytoplex.scan(source, layer="mine").default_layer is None
    _assert_same_store(folder, file)
    _assert_same_store(folder, file, layer="mine")
    cytoplex.concat(
        [folder, file],
        tmp_path / "both.cpx",
        on_duplicate_ids="suffix",
        keys=["a", "b"],
    )
    assert cytoplex.scan(tmp_path / "both.cpx").default_layer == "log1p"
    # A record that is no layer name is ignored.
    del exported.layers["counts"]
    for value in (3, "", ["log1p"]):
        exported.uns["cytoplex_x_layer"] = value
        atlas = cytoplex.scan(_write(exported, tmp_path / "in.zarr", version))
        assert "counts" in atlas.layers
        assert atlas.default_layer is None


def test_concat_reads_folders(tmp_path: Path) -> None:
    for name, seed in (("a", 1), ("b", 2)):
        adata = _adata(seed, prefix=name)
        adata.write_h5ad(tmp_path / f"{name}.h5ad")
        _write(adata, tmp_path / f"{name}.zarr", 2 if name == "a" else 3)
    for kind in ("h5ad", "zarr"):
        cytoplex.concat(
            [tmp_path / f"a.{kind}", tmp_path / f"b.{kind}"],
            tmp_path / f"{kind}.cpx",
            keys=["a", "b"],
            layout="folder",
        )
    assert _files(tmp_path / "zarr.cpx") == _files(tmp_path / "h5ad.cpx")


@pytest.mark.parametrize("version", VERSIONS)
def test_a_codec_that_cannot_be_read_is_named(tmp_path: Path, version: int) -> None:
    codecs = pytest.importorskip("numcodecs")
    adata = _adata()
    adata.layers.clear()
    folder = _write(adata, tmp_path / "in.zarr", version)
    if version == 2:
        _rewrite(folder, "X/data", compressors=codecs.LZMA())
    else:
        path = folder / "X" / "data" / "zarr.json"
        metadata = json.loads(path.read_text())
        metadata["codecs"][-1] = {"name": "numcodecs.lzma", "configuration": {}}
        path.write_text(json.dumps(metadata))
    for call in (
        lambda: cytoplex.scan(folder),
        lambda: cytoplex.convert(folder, tmp_path / "out.cpx"),
    ):
        text = _error(call, "CP-E120")
        assert "lzma" in text
        assert "in.zarr:/X/data" in text
    assert not (tmp_path / "out.cpx").exists()


def test_folders_of_no_known_kind(tmp_path: Path) -> None:
    empty = tmp_path / "empty"
    empty.mkdir()
    plain = tmp_path / "plain.zarr"
    zarr.create_group(plain).create_array("x", shape=(3,), dtype="f4")
    store = tmp_path / "store.cpx"
    _adata().write_h5ad(tmp_path / "in.h5ad")
    cytoplex.convert(tmp_path / "in.h5ad", store, layout="folder")
    for folder in (empty, plain):
        for call in (
            lambda folder=folder: cytoplex.convert(folder, tmp_path / "out.cpx"),
            lambda folder=folder: cytoplex.concat([folder], tmp_path / "out.cpx"),
        ):
            text = _error(call, "CP-E120")
            for kind in ("cytoplex store", "anndata", "10x"):
                assert kind in text
        assert "anndata" in _error(lambda f=folder: cytoplex.scan(f), "CP-E116")
    text = _error(lambda: cytoplex.convert(store, tmp_path / "out.cpx"), "CP-E120")
    assert "is a cytoplex store already" in text


def test_damaged_folders(tmp_path: Path) -> None:
    adata = _adata()
    adata.layers.clear()
    whole = _write(adata, tmp_path / "whole.zarr", 3)

    def damaged(member: str, content: bytes | None) -> Path:
        folder = tmp_path / "in.zarr"
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(whole, folder)
        if content is None:
            shutil.rmtree(folder / member)
        else:
            (folder / member).write_bytes(content)
        return folder

    out = tmp_path / "out.cpx"
    for member, content, code in (
        ("X/data/c/0", b"not a chunk", "CP-E121"),
        ("X/data", None, "CP-E120"),
        ("obs/size", None, "CP-E120"),
        ("obs/zarr.json", b"{", "CP-E110"),
        ("X/indices/zarr.json", b"{", "CP-E110"),
    ):
        folder = damaged(member, content)
        text = _error(lambda f=folder: cytoplex.convert(f, out), code)
        assert member.split("/zarr.json")[0].split("/c/")[0] in text
        assert not out.exists()
    atlas = cytoplex.scan(damaged("X/data/c/0", b"not a chunk"))
    assert "X/data" in _error(lambda: atlas.layer("counts").to_scipy(), "CP-E121")


@pytest.mark.parametrize("version", VERSIONS)
@pytest.mark.parametrize("key", ["shape", "chunks"])
@pytest.mark.parametrize("length", [2**31, 2**45, 2**61, 2**62])
def test_a_damaged_length_is_refused_before_it_is_read(
    tmp_path: Path, version: int, key: str, length: int
) -> None:
    adata = anndata.AnnData(np.ones((5, 4), dtype=np.float32))
    adata.obs["number"] = np.arange(5)
    adata.obs["text"] = [f"t{i}" for i in range(5)]
    adata.obs["kind"] = adata.obs["text"].astype("category")
    adata.obs["perhaps"] = adata.obs["number"].astype("Int64")
    whole = _write(adata, tmp_path / "whole.zarr", version)
    columns = ["number", "text", "kind/codes", "perhaps/values", "perhaps/mask"]
    members = [f"obs/{name}" for name in columns] + ["X"]
    if length > 2**31:  # A table can hold that many rows.
        members.append("obs/_index")
    elif key == "chunks":  # All false, so not stored: chunks of any size are right.
        members.remove("obs/perhaps/mask")
    for name in members:
        member = name
        folder = tmp_path / "in.zarr"
        shutil.rmtree(folder, ignore_errors=True)
        shutil.copytree(whole, folder)
        if (folder / member / "values").is_dir():  # A nullable array is a group.
            member = f"{member}/values"
        file = folder / member / ("zarr.json" if version == 3 else ".zarray")
        metadata = json.loads(file.read_text())
        if key == "shape":
            metadata["shape"][0] = length
        elif version == 2:
            metadata["chunks"][0] = length
        else:
            metadata["chunk_grid"]["configuration"]["chunk_shape"][0] = length
        file.write_text(json.dumps(metadata))
        with pytest.raises(CytoplexError) as error:
            cytoplex.convert(folder, tmp_path / "out.cpx")
        assert error.value.code in ("CP-E104", "CP-E120", "CP-E121"), (
            member,
            error.value,
        )
        assert not (tmp_path / "out.cpx").exists()


def test_links_and_pipes_in_a_folder(tmp_path: Path) -> None:
    folder = _write(
        anndata.AnnData(np.ones((5, 4), dtype=np.float32)), tmp_path / "in.zarr", 2
    )
    (folder / "uns" / "again").symlink_to(folder / "uns", target_is_directory=True)
    (folder / "uns" / "up").symlink_to(folder, target_is_directory=True)
    (folder / "uns" / "nothing").symlink_to(folder / "missing")
    if hasattr(os, "mkfifo"):
        os.mkfifo(folder / "uns" / "pipe")
    cytoplex.convert(folder, tmp_path / "out.cpx")
    assert cytoplex.scan(tmp_path / "out.cpx").shape == (5, 4)


@pytest.mark.parametrize("version", VERSIONS)
def test_a_changed_folder_is_refused(tmp_path: Path, version: int) -> None:
    adata = _adata()
    del adata.layers["by_feature"]
    folder = _write(adata, tmp_path / "in.zarr", version)
    atlas = cytoplex.scan(folder)
    saved = atlas.to_json()
    layer = atlas.layer("counts").to_scipy()
    # Moved with its times: still the folder scanned.
    shutil.move(folder, tmp_path / "moved.zarr")
    _error(lambda: atlas.layer("counts").to_scipy(), "CP-E110")
    shutil.move(tmp_path / "moved.zarr", folder)
    np.testing.assert_array_equal(
        atlas.layer("counts").to_scipy().toarray(), layer.toarray()
    )
    shutil.rmtree(folder)
    _write(adata, folder, version)
    for name in os.listdir(folder):  # A coarse clock could give the same time.
        if (folder / name).is_file():
            os.utime(folder / name, ns=(1, 1))
    for call in (
        lambda: atlas.layer("counts").to_scipy(),
        lambda: atlas.cells.to_polars(),
        lambda: cytoplex.from_json(saved).cells.to_polars(),
    ):
        _error(call, "CP-E127")


def test_a_folder_is_never_written_to(tmp_path: Path) -> None:
    folder = _write(_adata(), tmp_path / "in.zarr", 3)
    before = _files(folder)
    for target in (folder, folder / "out.cpx"):
        _error(lambda t=target: cytoplex.convert(folder, t, overwrite=True), "CP-E118")
    atlas = cytoplex.scan(_write_scannable(tmp_path))
    _error(lambda: atlas.sink_zarr(tmp_path / "scan.zarr", overwrite=True), "CP-E118")
    assert _files(folder) == before


def _write_scannable(folder: Path) -> Path:
    adata = _adata()
    del adata.layers["by_feature"]
    return _write(adata, folder / "scan.zarr", 3)
