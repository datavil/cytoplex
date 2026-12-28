"""AnnData whose root has no ``encoding-type`` (issue 70), as anndata-rs writes them.

Checks: a file anndata-rs wrote, Blosc and all; a root stripped of its attributes, in an
``.h5ad`` file and in Zarr folders, read as before; files that are something else, refused.
"""

import json
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex.errors import CytoplexError
from fixtures.make_anndata_rs import TARGET, content
from polars.testing import assert_frame_equal

anndata = pytest.importorskip("anndata")
h5py = pytest.importorskip("h5py")


def _refused(source: Path, target: Path) -> str:
    messages: list[str] = []
    for call in (
        lambda: cytoplex.scan(source),
        lambda: cytoplex.convert(source, target),
        lambda: cytoplex.concat([source], target),
    ):
        with pytest.raises(CytoplexError) as raised:
            call()
        assert raised.value.code == "CP-E120"
        messages.append(str(raised.value))
    assert not target.exists()
    assert len(set(messages)) == 1
    return messages[0]


def test_a_file_anndata_rs_wrote(tmp_path: Path) -> None:
    expected = content()
    cytoplex.convert(TARGET, tmp_path / "converted.cpx")
    cytoplex.concat([TARGET], tmp_path / "joined.cpx")
    for source in (TARGET, tmp_path / "converted.cpx", tmp_path / "joined.cpx"):
        atlas = cytoplex.scan(source)
        cells, features = atlas.cells.to_polars(), atlas.features.to_polars()
        assert cells["cell_id"].to_list() == expected["obs_names"]
        assert features["feature_id"].to_list() == expected["var_names"]
        text = pl.col("batch", "kind").cast(pl.String)
        names = expected["obs"].columns
        assert_frame_equal(
            cells.select(names).with_columns(text), expected["obs"].with_columns(text)
        )
        assert features["symbol"].to_list() == expected["var"]["symbol"].to_list()
        for layer, factor in (("counts", 1), ("doubled", 2)):
            np.testing.assert_array_equal(
                atlas.layer(layer).to_scipy().toarray(),
                expected["counts"].toarray() * factor,
            )


def _adata() -> Any:
    rng = np.random.default_rng(0)
    adata = anndata.AnnData(rng.poisson(1.0, (12, 5)).astype(np.float32))
    adata.obs["group"] = ["a", "b"] * 6
    adata.layers["more"] = adata.X + 1
    return adata


def test_a_root_without_attributes(tmp_path: Path) -> None:
    source = tmp_path / "in.h5ad"
    _adata().write_h5ad(source)
    cytoplex.convert(source, tmp_path / "with.cpx")
    with h5py.File(source, "r+") as file:
        for key in list(file.attrs):
            del file.attrs[key]
    assert anndata.read_h5ad(source).shape == (12, 5)
    cytoplex.convert(source, tmp_path / "without.cpx")
    _assert_same(tmp_path / "with.cpx", tmp_path / "without.cpx")
    _assert_same(tmp_path / "with.cpx", source)


@pytest.mark.parametrize("version", [2, 3])
def test_a_zarr_root_without_attributes(tmp_path: Path, version: int) -> None:
    source = tmp_path / "in.zarr"
    before = anndata.settings.zarr_write_format
    anndata.settings.zarr_write_format = version
    try:
        _adata().write_zarr(source)
    finally:
        anndata.settings.zarr_write_format = before
    cytoplex.convert(source, tmp_path / "with.cpx")
    if version == 2:
        (source / ".zattrs").write_text("{}")
    else:
        root = json.loads((source / "zarr.json").read_text())
        root["attributes"] = {}
        (source / "zarr.json").write_text(json.dumps(root))
    _assert_same(tmp_path / "with.cpx", source)
    cytoplex.convert(source, tmp_path / "without.cpx")
    _assert_same(tmp_path / "with.cpx", tmp_path / "without.cpx")


def _assert_same(left: Path, right: Path) -> None:
    one, other = cytoplex.scan(left), cytoplex.scan(right)
    assert_frame_equal(one.cells.to_polars(), other.cells.to_polars())
    assert_frame_equal(one.features.to_polars(), other.features.to_polars())
    assert one.layers == other.layers
    for layer in one.layers:
        np.testing.assert_array_equal(
            one.layer(layer).to_scipy().toarray(),
            other.layer(layer).to_scipy().toarray(),
        )


def test_what_is_no_anndata_is_refused(tmp_path: Path) -> None:
    source, target = tmp_path / "in.h5ad", tmp_path / "out.cpx"
    with h5py.File(source, "w") as file:
        file["values"] = np.arange(3)
    assert "no encoding-type attribute" in _refused(source, target)
    # As anndata < 0.8: the members have no encodings either, or older ones.
    _adata().write_h5ad(source)
    with h5py.File(source, "r+") as file:
        for node in (file, file["obs"], file["var"]):
            del node.attrs["encoding-type"]
    assert "save it again with write_h5ad" in _refused(source, target)
    with h5py.File(source, "r+") as file:
        for node in (file["obs"], file["var"]):
            node.attrs["encoding-type"] = "dataframe"
            node.attrs["encoding-version"] = "0.1.0"
    assert "save it again with write_h5ad" in _refused(source, target)
    # A root that says it is something else.
    _adata().write_h5ad(source)
    with h5py.File(source, "r+") as file:
        file.attrs["encoding-type"] = "raw"
    assert "'raw' is not supported" in _refused(source, target)
    # One that says it is a MuData, which `convert` alone reads.
    with h5py.File(source, "r+") as file:
        file.attrs["encoding-type"] = "MuData"
    with pytest.raises(CytoplexError, match="does not hold a MuData") as raised:
        cytoplex.convert(source, target)
    assert raised.value.code == "CP-E120"
    with pytest.raises(CytoplexError, match="not scanned in place") as raised:
        cytoplex.scan(source)
    assert raised.value.code == "CP-E120"


def test_a_filter_that_is_not_read_is_named(tmp_path: Path) -> None:
    source = tmp_path / "in.h5ad"
    adata = _adata()
    adata.obs["n"] = np.arange(12)
    adata.write_h5ad(source)
    with h5py.File(source, "r+") as file:
        attributes = dict(file["obs/n"].attrs)
        del file["obs/n"]
        plist = h5py.h5p.create(h5py.h5p.DATASET_CREATE)
        plist.set_chunk((12,))
        plist.set_filter(32015, h5py.h5z.FLAG_OPTIONAL, (3,))
        dataset = h5py.h5d.create(
            file["obs"].id,
            b"n",
            h5py.h5t.NATIVE_INT64,
            h5py.h5s.create_simple((12,)),
            plist,
        )
        dataset.write_direct_chunk((0,), b"zstd frame")
        file["obs/n"].attrs.update(attributes)
    message = _refused(source, tmp_path / "out.cpx")
    assert "obs/n" in message
    assert "filter 32015" in message
