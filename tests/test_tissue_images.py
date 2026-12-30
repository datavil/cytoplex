"""Tissue images (issue 97, docs/format.md section 6.1): stored, carried, read and written back.

What it does: compares images and scale factors with the ``AnnData`` they come from, through
every way in and out of a store, and refuses damaged ones. What it does not: test the pixels'
chunks and types one by one (the unit tests of ``image_io.rs`` do).
"""

# h5py, pandas and anndata ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportAttributeAccessIssue=false

import _thread
import hashlib
import json
import signal
import threading
import zipfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import pytest
from cytoplex import CytoplexError, col
from fixtures.tissue import section, tissue

anndata = pytest.importorskip("anndata")

import h5py

pytestmark = pytest.mark.filterwarnings("ignore::FutureWarning")

Reader = Callable[[Any, Path], Path]


def _from_object(adata: Any, folder: Path) -> Path:
    cytoplex.from_anndata(adata, folder / "in.cpx")
    return folder / "in.cpx"


def _from_h5ad(adata: Any, folder: Path) -> Path:
    adata.write_h5ad(folder / "in.h5ad")
    cytoplex.convert(folder / "in.h5ad", folder / "in.cpx")
    return folder / "in.cpx"


def _from_zarr(adata: Any, folder: Path) -> Path:
    adata.write_zarr(folder / "in.zarr")
    cytoplex.convert(folder / "in.zarr", folder / "in.cpx")
    return folder / "in.cpx"


def _scanned_h5ad(adata: Any, folder: Path) -> Path:
    adata.write_h5ad(folder / "in.h5ad")
    return folder / "in.h5ad"


readers = pytest.mark.parametrize(
    "read", [_from_object, _from_h5ad, _from_zarr, _scanned_h5ad]
)


@pytest.fixture
def store(tmp_path: Path) -> Path:
    return tissue(tmp_path / "tissue.cpx")


def _same(found: Any, expected: Any) -> None:
    """``found`` holds the libraries, pixels, dtypes and factors of ``expected``."""
    assert set(found) == set(expected)
    for name, library in expected.items():
        images = library.get("images", {})
        assert set(found[name]["images"]) == set(images)
        for image, pixels in images.items():
            back = found[name]["images"][image]
            assert back.dtype == pixels.dtype
            np.testing.assert_array_equal(back, pixels)
        factors = library.get("scalefactors", {})
        assert {
            key: float(value) for key, value in found[name]["scalefactors"].items()
        } == factors


def _refused(call: Callable[[], object], code: str) -> str:
    with pytest.raises(CytoplexError) as raised:
        call()
    assert raised.value.code == code, str(raised.value)
    return str(raised.value)


def _root_version(store: Path) -> str:
    with zipfile.ZipFile(store) as file:
        root = json.loads(file.read("zarr.json"))
    return root["attributes"]["cytoplex"]["format_version"]


@readers
def test_every_kind_of_image_comes_back_as_it_was(tmp_path: Path, read: Reader) -> None:
    random = np.random.default_rng(1)
    adata = section()
    levels = random.integers(0, 256, (600, 530, 3))
    adata.uns["spatial"] = {
        "Slice 1 (left)": {
            "images": {
                "grey": random.integers(0, 256, (7, 5), dtype=np.uint8),
                "one_channel": random.integers(0, 256, (7, 5, 1), dtype=np.uint8),
                "rgba": random.integers(0, 256, (7, 5, 4), dtype=np.uint8),
                # Exact multiples of 1/255, stored as uint8, and others, stored as they are.
                "hires": (levels / 255).astype(np.float32),
                "divided": levels.astype(np.float32) / np.float32(255),
                "others": random.random((9, 8, 3), dtype=np.float32),
                "odd": np.array([[np.nan, -0.0], [np.inf, 7.5]], np.float32),
            },
            "scalefactors": {"tissue_hires_scalef": 0.17, "fiducial_diameter": 3.0},
        },
        "Ünal.2": {"images": {"hires": np.zeros((1, 1, 3), np.uint8)}},
        "only factors": {"scalefactors": {"spot_diameter_fullres": 89.5}},
    }
    atlas = cytoplex.scan(read(adata, tmp_path))
    assert atlas.images["only factors"] == []
    assert atlas.scale_factors("only factors") == {"spot_diameter_fullres": 89.5}
    assert atlas.scale_factors("Ünal.2") == {}
    image = atlas.image("hires", library="Ünal.2")
    assert (image.scale, image.spot_diameter) == (None, None)
    _same(atlas.to_anndata().uns["spatial"], adata.uns["spatial"])
    for name, pixels in adata.uns["spatial"]["Slice 1 (left)"]["images"].items():
        image = atlas.image(name, library="Slice 1 (left)")
        assert image.pixels.dtype == pixels.dtype
        assert image.pixels.tobytes() == pixels.tobytes()
    crop = atlas.image("hires", library="Slice 1 (left)", crop=(500, 530, 505, 600))
    np.testing.assert_array_equal(
        crop.pixels, (levels / 255).astype(np.float32)[505:600, 500:530]
    )
    assert crop.scale == 0.17


def test_float64_is_read_as_float32_and_what_is_no_image_is_named(
    tmp_path: Path,
) -> None:
    adata = section()
    pixels = np.random.default_rng(2).random((5, 4, 3))
    library = adata.uns["spatial"]["section_1"]
    library["images"] = {
        "wide": pixels,
        "table": np.zeros((2, 2, 7), np.uint8),
        "deep": np.zeros((2, 2, 3), np.int16),
        "flat": np.zeros(4, np.uint8),
        "text": "path/to.png",
    }
    library["scalefactors"] = {"tissue_wide_scalef": np.float32(0.5), "bad": np.inf}
    library["metadata"] = {"chemistry": "v1"}
    adata.uns["spatial"]["a/b"] = {"images": {}}
    adata.uns["spatial"]["loose"] = 3
    with pytest.warns(UserWarning, match="not imported") as caught:
        store = _from_object(adata, tmp_path)
    said = " ".join(str(warning.message) for warning in caught)
    for name in ("table", "deep", "flat", "text"):
        assert f"uns/spatial/section_1/images/{name} (" in said
    for name in ("section_1/scalefactors/bad", "section_1/metadata", "a/b", "loose"):
        assert f"uns/spatial/{name} (" in said
    assert "wide" not in said
    atlas = cytoplex.scan(store)
    assert atlas.images == {"section_1": ["wide"]}
    np.testing.assert_array_equal(
        atlas.image("wide").pixels, pixels.astype(np.float32), strict=True
    )
    assert atlas.scale_factors() == {"tissue_wide_scalef": 0.5}


def test_steps_and_sinks_leave_images_alone(store: Path, tmp_path: Path) -> None:
    expected = section().uns["spatial"]
    atlas = cytoplex.scan(store)
    plan = (
        atlas.with_cells(total=cytoplex.qc.total_counts(layer="counts"))
        .filter(col("total") > 5)
        .normalize_total(1e4, layer="counts")
    )
    assert plan.images == atlas.images
    assert plan.image("lowres").pixels.shape == (4, 6, 3)
    collected = plan.collect()
    plan.sink_h5ad(tmp_path / "out.h5ad")
    plan.sink_zarr(tmp_path / "out.cpx")
    plan.sink_zarr(tmp_path / "folder.cpx", layout="folder")
    cytoplex.pack(tmp_path / "folder.cpx", tmp_path / "packed.cpx")
    cytoplex.unpack(tmp_path / "packed.cpx", tmp_path / "unpacked.cpx")
    again = collected.collect()
    for saved in (
        plan,
        collected,
        again,
        cytoplex.from_json(plan.to_json()),
        cytoplex.scan(tmp_path / "out.h5ad"),
        *(
            cytoplex.scan(tmp_path / f"{name}.cpx")
            for name in ("out", "folder", "packed", "unpacked")
        ),
    ):
        _same(saved.to_anndata().uns["spatial"], expected)
        np.testing.assert_array_equal(
            saved.image("hires", crop=(3, 9, 2, 30)).pixels,
            expected["section_1"]["images"]["hires"][2:30, 3:9],
        )
    # Rows of an aggregated atlas are groups, which lie nowhere on the tissue.
    groups = atlas.aggregate(by="cell_id", layer="counts")
    assert groups.images == {}
    _refused(lambda: groups.image("hires"), "CP-E109")
    _refused(lambda: groups.scale_factors(), "CP-E109")


def test_only_stores_with_images_are_format_0_4(store: Path, tmp_path: Path) -> None:
    adata = section()
    del adata.uns["spatial"]
    without = _from_object(adata, tmp_path)
    assert (_root_version(store), _root_version(without)) == ("0.4", "0.3")
    with zipfile.ZipFile(without) as file:
        assert not [name for name in file.namelist() if name.startswith("images")]
        schema = json.loads(file.read("schema.json"))
    assert "images" not in schema
    assert cytoplex.scan(without).images == {}
    # As the writer of 0.5.0 gives them: that release must still open such a store.
    folder = tmp_path / "folder.cpx"
    cytoplex.unpack(without, folder)
    assert (folder / "zarr.json").read_text() == (
        '{\n  "zarr_format": 3,\n  "node_type": "group",\n  "attributes": {\n'
        '    "cytoplex": {\n      "format_version": "0.3"\n    }\n  }\n}'
    )
    assert " ".join(sorted(schema)) == (
        "cells embeddings features graphs layers n_cells n_features tiling"
    )
    assert " ".join(sorted(path.name for path in folder.iterdir())) == (
        "cells.parquet embeddings features.parquet graphs layers provenance.json "
        "schema.json zarr.json"
    )


def test_every_write_gives_the_same_bytes(tmp_path: Path) -> None:
    def digests(store: Path) -> dict[str, str]:
        with zipfile.ZipFile(store) as file:
            return {
                name: hashlib.sha256(file.read(name)).hexdigest()
                for name in file.namelist()
                if name != "provenance.json"  # It has the time.
            }

    first = tissue(tmp_path / "first.cpx")
    second = tissue(tmp_path / "second.cpx")
    assert digests(first) == digests(second)
    atlas = cytoplex.scan(first)
    atlas.sink_zarr(tmp_path / "one.cpx", threads=1)
    atlas.sink_zarr(tmp_path / "many.cpx", threads=4)
    images = [name for name in digests(first) if name.startswith("images/")]
    assert len(images) >= 4
    one, many = digests(tmp_path / "one.cpx"), digests(tmp_path / "many.cpx")
    assert one == many
    assert {name: one[name] for name in images} == {
        name: digests(first)[name] for name in images
    }
    for name in ("a", "b"):
        atlas.sink_h5ad(tmp_path / f"{name}.h5ad")
    assert (tmp_path / "a.h5ad").read_bytes() == (tmp_path / "b.h5ad").read_bytes()


def test_concat_keeps_every_library_apart(tmp_path: Path) -> None:
    parts = {
        "left": section(1, prefix="l"),
        "right/2": section(2, prefix="r"),
        "other": section(3, prefix="o", library="section_9"),
        "none": section(4, prefix="n"),
    }
    del parts["none"].uns["spatial"]
    sources: list[Path] = []
    for index, adata in enumerate(parts.values()):
        folder = tmp_path / str(index)
        folder.mkdir()
        # A store and a file, which concat reads in different ways.
        sources.append((_scanned_h5ad if index == 1 else _from_object)(adata, folder))
    target = tmp_path / "joined.cpx"
    cytoplex.concat(sources, target, keys=list(parts), label="sample")
    joined = cytoplex.scan(target)
    names = {"left": "section_1-left", "right/2": "section_1-right_2"}
    names["other"] = "section_9"
    for key, library in names.items():
        for image in ("hires", "lowres"):
            [(_, given)] = parts[key].uns["spatial"].items()
            np.testing.assert_array_equal(
                joined.image(image, library=library).pixels, given["images"][image]
            )
    assert list(joined.images) == sorted(names.values())
    cells = joined.cells.to_polars()
    assert cells["library_id"].to_list() == [
        names.get(key) for key in cells["sample"].to_list()
    ]
    # Joined again with itself: the column follows the new names.
    cytoplex.concat(
        [target, sources[0]],
        tmp_path / "twice.cpx",
        keys=["x", "y"],
        on_duplicate_ids="suffix",
        label="run",
    )
    twice = cytoplex.scan(tmp_path / "twice.cpx")
    assert set(twice.cells.to_polars()["library_id"].drop_nulls()) == set(twice.images)
    # Keys that differ, but not in a name.
    message = _refused(
        lambda: cytoplex.concat(
            [sources[0], sources[1]], tmp_path / "bad.cpx", keys=["a/b", "a_b"]
        ),
        "CP-E104",
    )
    assert "section_1-a_b" in message
    assert not (tmp_path / "bad.cpx").exists()


def test_concat_labelled_library_id_names_the_libraries(tmp_path: Path) -> None:
    sources: list[Path] = []
    for index in range(2):
        (tmp_path / str(index)).mkdir()
        sources.append(
            _from_object(section(index, prefix=str(index)), tmp_path / str(index))
        )

    def join(sources: list[Path], keys: list[str]) -> None:
        cytoplex.concat(
            sources,
            tmp_path / "joined.cpx",
            label="library_id",
            keys=keys,
            on_duplicate_ids="suffix",
            overwrite=True,
        )

    join(sources, ["left", "right"])
    joined = cytoplex.scan(tmp_path / "joined.cpx")
    assert list(joined.images) == ["left", "right"]
    ids = joined.cells.to_polars()["library_id"].to_list()
    assert ids == ["left"] * 6 + ["right"] * 6
    _refused(lambda: join(sources, ["a/b", "c"]), "CP-E104")
    (tmp_path / "joined.cpx").rename(tmp_path / "two.cpx")
    _refused(lambda: join([tmp_path / "two.cpx", sources[0]], ["x", "y"]), "CP-E104")


def test_concat_without_images_adds_no_column(tmp_path: Path) -> None:
    sources: list[Path] = []
    for index in range(2):
        adata = section(index, prefix=str(index))
        del adata.uns["spatial"]
        (tmp_path / str(index)).mkdir()
        sources.append(_from_object(adata, tmp_path / str(index)))
    cytoplex.concat(sources, tmp_path / "joined.cpx", keys=["a", "b"])
    assert "library_id" not in cytoplex.scan(tmp_path / "joined.cpx").cells.names()
    assert _root_version(tmp_path / "joined.cpx") == "0.3"


def test_images_stay_with_their_modality(store: Path, tmp_path: Path) -> None:
    expected = section().uns["spatial"]
    adata = section()
    del adata.uns["spatial"], adata.obsm["spatial"]
    protein = _from_object(adata, tmp_path)
    both = {"rna": cytoplex.scan(store), "protein": cytoplex.scan(protein)}
    cytoplex.sink_modalities(both, tmp_path / "cite.cpx", cells="shared")
    cite = cytoplex.scan(tmp_path / "cite.cpx")
    assert _root_version(tmp_path / "cite.cpx") == "0.4"
    assert (cite.images, cite.modality("protein").images) == ({}, {})
    cite.sink_h5mu(tmp_path / "cite.h5mu")
    cytoplex.convert(tmp_path / "cite.h5mu", tmp_path / "back.cpx")
    cite.sink_zarr(tmp_path / "again.cpx")
    for name in ("cite", "back", "again"):
        rna = cytoplex.scan(tmp_path / f"{name}.cpx").modality("rna")
        _same(rna.to_anndata().uns["spatial"], expected)
    # Joint images, as muon keeps joint coordinates, belong to the root.
    with h5py.File(tmp_path / "cite.h5mu", "r+") as file:
        file.require_group("uns")
        file.move("mod/rna/uns/spatial", "uns/spatial")
    cytoplex.convert(tmp_path / "cite.h5mu", tmp_path / "joint.cpx")
    cytoplex.scan(tmp_path / "joint.cpx").sink_h5mu(tmp_path / "joint.h5mu")
    cytoplex.convert(tmp_path / "joint.h5mu", tmp_path / "joint2.cpx")
    for name in ("joint", "joint2"):
        joint = cytoplex.scan(tmp_path / f"{name}.cpx")
        assert joint.modality("rna").images == {}
        np.testing.assert_array_equal(
            joint.image("hires").pixels, expected["section_1"]["images"]["hires"]
        )
    cytoplex.concat(
        [tmp_path / "cite.cpx", tmp_path / "again.cpx"],
        tmp_path / "two.cpx",
        keys=["a", "b"],
        on_duplicate_ids="suffix",
    )
    rna = cytoplex.scan(tmp_path / "two.cpx").modality("rna")
    assert list(rna.images) == ["section_1-a", "section_1-b"]


def test_a_crop_reads_only_its_chunks(tmp_path: Path) -> None:
    adata = section()
    pixels = np.random.default_rng(0).integers(0, 256, (1100, 1100, 3), dtype=np.uint8)
    adata.uns["spatial"]["section_1"]["images"] = {"hires": pixels}
    cytoplex.unpack(_from_object(adata, tmp_path), tmp_path / "folder.cpx")
    [array] = (tmp_path / "folder.cpx" / "images").glob("*/hires")
    chunks = sorted(path for path in array.rglob("*") if path.is_file())
    chunks = [path for path in chunks if path.name != "zarr.json"]
    assert len(chunks) == 9
    kept = [path for path in chunks if path.parts[-3:] == ("1", "2", "0")]
    assert len(kept) == 1
    for path in chunks:
        if path not in kept:
            path.unlink()
    atlas = cytoplex.scan(tmp_path / "folder.cpx")
    np.testing.assert_array_equal(
        atlas.image("hires", crop=(1024, 1100, 512, 1024)).pixels,
        pixels[512:1024, 1024:1100],
    )
    message = _refused(
        lambda: atlas.image("hires", crop=(1023, 1100, 512, 1024)), "CP-E126"
    )
    assert "hires" in message
    # Nothing else of the store is touched by the damage, and a copy of it is refused.
    assert atlas.shape == (6, 3)
    _refused(lambda: atlas.sink_zarr(tmp_path / "copy.cpx"), "CP-E126")
    assert not (tmp_path / "copy.cpx").exists()


def _folder(store: Path, target: Path) -> Path:
    cytoplex.unpack(store, target)
    [array] = (target / "images").glob("*/hires")
    return array


def test_damaged_and_absurd_images_are_refused(store: Path, tmp_path: Path) -> None:
    array = _folder(store, tmp_path / "damaged.cpx")
    [chunk] = [p for p in array.rglob("*") if p.is_file() and p.name != "zarr.json"]
    good = chunk.read_bytes()
    # A zstd frame that says it holds 16 EiB, one cut short, no zstd at all, and nothing.
    huge = bytes([0x28, 0xB5, 0x2F, 0xFD, 0xE0]) + b"\xff" * 8 + good[8:]
    for bad in (huge, good[: len(good) // 2], b"not zstd" * 9, b""):
        chunk.write_bytes(bad)
        atlas = cytoplex.scan(tmp_path / "damaged.cpx")
        _refused(lambda atlas=atlas: atlas.image("hires"), "CP-E126")
        _refused(lambda atlas=atlas: atlas.to_anndata(), "CP-E126")
        assert atlas.image("lowres").pixels.shape == (4, 6, 3)
    chunk.write_bytes(good)

    # Metadata and schema that agree on a size no image has.
    schema_path = tmp_path / "damaged.cpx" / "schema.json"
    schema_text, array_text = schema_path.read_text(), (array / "zarr.json").read_text()
    for shape in ([2**40, 2**20, 3], [2**63, 2, 3], [40, 60, 9], [0, 60, 3]):
        schema, metadata = json.loads(schema_text), json.loads(array_text)
        [library] = schema["images"]
        [hires] = [image for image in library["images"] if image["name"] == "hires"]
        hires["shape"] = metadata["shape"] = shape
        schema_path.write_text(json.dumps(schema))
        (array / "zarr.json").write_text(json.dumps(metadata))
        with pytest.raises(CytoplexError):
            cytoplex.scan(tmp_path / "damaged.cpx").image("hires")
    # The array alone says another size than the schema.
    schema_path.write_text(schema_text)
    metadata = json.loads(array_text) | {"shape": [41, 60, 3]}
    (array / "zarr.json").write_text(json.dumps(metadata))
    with pytest.raises(CytoplexError):
        cytoplex.scan(tmp_path / "damaged.cpx").image("hires")


def test_an_absurd_image_of_a_file_is_left_out(tmp_path: Path) -> None:
    source = tmp_path / "in.h5ad"
    section().write_h5ad(source)
    with h5py.File(source, "r+") as file:
        images = file["uns/spatial/section_1/images"]
        # Nothing is written for it: HDF5 would fill 3 TiB with zeros.
        images.create_dataset("huge", (2**20, 2**20, 3), np.uint8, chunks=(64, 64, 3))
        images.create_dataset("chunk", (2**15, 2**16), np.uint8, chunks=(2**15, 2**16))
    with pytest.warns(UserWarning, match="not imported") as caught:
        cytoplex.convert(source, tmp_path / "out.cpx")
    said = " ".join(str(warning.message) for warning in caught)
    assert "images/huge (" in said
    assert "images/chunk (" in said
    assert cytoplex.scan(tmp_path / "out.cpx").images == {
        "section_1": ["hires", "lowres"]
    }


def test_arguments_of_image(store: Path) -> None:
    atlas = cytoplex.scan(store)
    assert "did you mean 'hires'" in _refused(lambda: atlas.image("hirez"), "CP-E109")
    _refused(lambda: atlas.image("hires", library="section_2"), "CP-E109")
    _refused(lambda: atlas.scale_factors("section_2"), "CP-E109")
    for crop in ((0, 61, 0, 1), (5, 5, 0, 1), (-1, 5, 0, 1), (0, 1, 0, 41)):
        assert "60 columns and 40 rows" in _refused(
            lambda crop=crop: atlas.image("hires", crop=crop), "CP-E215"
        )
    _refused(lambda: atlas.image("hires", memory_limit="1MB"), "CP-E401")
    _refused(lambda: atlas.image("hires", memory_limit="much"), "CP-E215")
    assert atlas.image("hires", memory_limit="20MB").pixels.shape == (40, 60, 3)
    # The array is the caller's own.
    image = atlas.image("lowres")
    image.pixels[:] = 0
    assert atlas.image("lowres").pixels.any()


def test_a_store_replaced_after_scan_is_refused(store: Path, tmp_path: Path) -> None:
    atlas = cytoplex.scan(store)
    other = section(5)
    other.uns["spatial"]["section_1"]["images"]["hires"] = np.zeros((4, 4), np.uint8)
    (tmp_path / "other").mkdir()
    _from_object(other, tmp_path / "other").replace(store)
    _refused(lambda: atlas.image("hires"), "CP-E127")
    _refused(lambda: atlas.scale_factors(), "CP-E127")


@pytest.fixture
def default_sigint() -> Iterator[None]:
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


@pytest.mark.usefixtures("default_sigint")
def test_ctrl_c_stops_reading_and_writing(tmp_path: Path) -> None:
    adata = section()
    # Zeros: a few files of nothing much, but 1.2 GB of pixels to decode.
    pixels = np.zeros((20_000, 20_000, 3), np.uint8)
    adata.uns["spatial"]["section_1"]["images"] = {"hires": pixels}
    atlas = cytoplex.scan(_from_object(adata, tmp_path))
    for call in (
        lambda: atlas.image("hires"),
        lambda: atlas.sink_zarr(tmp_path / "out.cpx"),
    ):
        presser = threading.Timer(0.1, _thread.interrupt_main, (signal.SIGINT,))
        presser.start()
        with pytest.raises(KeyboardInterrupt):
            call()
        presser.join()
    assert not (tmp_path / "out.cpx").exists()
    assert atlas.image("hires", crop=(0, 9, 0, 9)).pixels.shape == (9, 9, 3)


@pytest.mark.filterwarnings("ignore")
def test_cellestial_and_scanpy_find_images_and_spots(store: Path) -> None:
    atlas = cytoplex.scan(store).with_default_layer("counts")
    adata: Any = atlas.to_anndata()
    _same(adata.uns["spatial"], section().uns["spatial"])
    np.testing.assert_allclose(adata.obsm["spatial"], section().obsm["spatial"])
    cellestial = pytest.importorskip("cellestial")
    for image in ("lowres", "hires"):
        svg = cellestial.spatial(adata, "CD3E", image_key=image).to_svg()
        assert "<image" in svg
