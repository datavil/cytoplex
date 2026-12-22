"""Issue 75: a store is one ``.cpx`` file or a folder, and nothing else differs.

Done when: every writer writes either form; the reference pipeline gives the same results
from a packed store as from a folder, and the same file on 1, 2 and 8 threads; what one form
refuses, the other refuses too. The container itself is tested in Rust
(``crates/cytoplex-store/tests/it/one_file_*.rs``); here Python's ``zipfile`` reads it.
"""

import json
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any, Literal, cast

import cytoplex as cp
import polars as pl
import pytest
from cytoplex import _cytoplex
from test_reproducibility import (
    _pipeline,  # pyright: ignore[reportPrivateUsage]
    pbmc3k,  # noqa: F401  # pyright: ignore[reportUnusedImport]
)

FIXTURES = Path(__file__).parent / "fixtures" / "stores"
Layout = Literal["file", "folder"]


def _masked(name: str, data: bytes) -> bytes:
    """``provenance.json`` without ``run``, the only part that may vary (format.md 10.3)."""
    if not name.endswith("provenance.json"):
        return data
    provenance = json.loads(data)
    del provenance["run"]
    return json.dumps(provenance).encode()


def _files(store: Path) -> dict[str, bytes]:
    """Every file of a store in either form, by name."""
    if store.is_dir():
        found = {
            path.relative_to(store).as_posix(): path.read_bytes()
            for path in store.rglob("*")
            if path.is_file()
        }
    else:
        with zipfile.ZipFile(store) as archive:
            assert archive.testzip() is None
            found = {name: archive.read(name) for name in archive.namelist()}
    return {name: _masked(name, data) for name, data in found.items()}


def _order(store: Path) -> list[str]:
    """The entries of a one-file store in the order they lie in it."""
    with zipfile.ZipFile(store) as archive:
        entries = sorted(archive.infolist(), key=lambda entry: entry.header_offset)
    return [entry.filename for entry in entries]


@pytest.fixture
def small(tmp_path: Path) -> Path:
    """Three cells and features from Matrix Market, as an importer input."""
    folder = tmp_path / "input"
    folder.mkdir()
    (folder / "matrix.mtx").write_text(
        "%%MatrixMarket matrix coordinate integer general\n3 3 4\n1 1 5\n3 1 1\n2 2 7\n3 3 2\n"
    )
    (folder / "barcodes.tsv").write_text("c1\nc2\nc3\n")
    (folder / "genes.tsv").write_text("g1\tA\ng2\tB\ng3\tC\n")
    return folder


def test_the_reference_pipeline_from_and_to_one_file(
    pbmc3k: Path,  # noqa: F811
    tmp_path: Path,
) -> None:
    folder = tmp_path / "folder.cpx"
    _pipeline(pbmc3k).sink_zarr(folder, layout="folder")
    expected = _files(folder)

    packed = tmp_path / "packed.cpx"
    _cytoplex.scan(pbmc3k).sink_zarr(packed, layout="file")
    orders: list[list[str]] = []
    for threads in (1, 2, 8):
        target = tmp_path / f"threads-{threads}.cpx"
        _pipeline(packed).sink_zarr(target, layout="file", threads=threads)
        found = _files(target)
        assert found.keys() == expected.keys()
        # The plan in provenance.json names the store it read.
        different = {name for name in found if found[name] != expected[name]}
        assert different <= {"provenance.json"}, threads
        orders.append(_order(target))
    assert orders[0] == orders[1] == orders[2]

    # What reads a store reads this one: handles, tables, graphs, the export.
    one = _cytoplex.scan(tmp_path / "threads-8.cpx").with_default_layer("log1p")
    other = _cytoplex.scan(folder).with_default_layer("log1p")
    assert one.cells.to_polars().equals(other.cells.to_polars())
    feature = cp.col("CD3E", by="symbol")
    assert one.pull(feature).to_list() == other.pull(feature).to_list()
    one.sink_h5ad(tmp_path / "one.h5ad")
    other.sink_h5ad(tmp_path / "other.h5ad")
    assert (tmp_path / "one.h5ad").read_bytes() == (
        tmp_path / "other.h5ad"
    ).read_bytes()
    assert one.provenance() is not None


@pytest.mark.parametrize("version", ["format_0_1", "format_0_2"])
def test_a_store_of_an_older_format_reads_from_one_file(
    version: str, tmp_path: Path
) -> None:
    folder = FIXTURES / version / "store.cpx"
    file = tmp_path / "store.cpx"
    with zipfile.ZipFile(file, "w") as archive:
        for path in sorted(folder.rglob("*")):
            if path.is_file():
                archive.write(path, path.relative_to(folder).as_posix())
    left, right = _cytoplex.scan(folder), _cytoplex.scan(file)
    assert left.cells.to_polars().equals(right.cells.to_polars())
    assert left.features.to_polars().equals(right.features.to_polars())
    targets = [tmp_path / "left.cpx", tmp_path / "right.cpx"]
    for atlas, target in zip((left, right), targets, strict=True):
        atlas.with_default_layer("counts").normalize_total(
            1e4, into="scaled"
        ).sink_zarr(target)
    found = [_files(target) for target in targets]
    different = {name for name in found[0] if found[0][name] != found[1][name]}
    assert different <= {"provenance.json"}


def test_every_writer_takes_a_layout(small: Path, tmp_path: Path) -> None:
    anndata = pytest.importorskip("anndata")
    stores: dict[str, dict[str, Path]] = {"file": {}, "folder": {}}
    for layout in ("file", "folder"):
        made = stores[layout]
        made["convert"] = tmp_path / f"convert-{layout}.cpx"
        cp.convert(small, made["convert"], layout=layout)
        made["concat"] = tmp_path / f"concat-{layout}.cpx"
        sources = [stores["file"]["convert"], small]
        cp.concat(
            sources,
            made["concat"],
            keys=["a", "b"],
            on_duplicate_ids="suffix",
            layout=layout,
        )
        made["sink"] = tmp_path / f"sink-{layout}.cpx"
        cp.scan(stores["file"]["convert"]).sink_zarr(made["sink"], layout=layout)
        made["from_anndata"] = tmp_path / f"anndata-{layout}.cpx"
        adata: Any = anndata.AnnData(
            pl.DataFrame({"a": [1, 0], "b": [0, 2]}).to_numpy()
        )
        cp.from_anndata(adata, made["from_anndata"], layout=layout)
    for writer, file in stores["file"].items():
        folder = stores["folder"][writer]
        assert file.is_file()
        assert folder.is_dir()
        found, expected = _files(file), _files(folder)
        if writer == "from_anndata":
            # The hash of a temporary .h5ad, whose bytes anndata does not fix.
            found.pop("provenance.json")
            expected.pop("provenance.json")
        assert found == expected, writer


def test_a_bad_layout_names_both(small: Path, tmp_path: Path) -> None:
    store = tmp_path / "store.cpx"
    cp.convert(small, store, layout="file")
    bad = cast(Layout, "zip")
    target = tmp_path / "bad.cpx"
    for write in (
        lambda: cp.convert(small, target, layout=bad),
        lambda: cp.concat([small], target, layout=bad),
        lambda: cp.scan(store).sink_zarr(target, layout=bad),
    ):
        with pytest.raises(cp.StoreInputError, match=r"(?s)CP-E104.*'file'.*'folder'"):
            write()
    assert not target.exists()


def test_a_plan_never_replaces_the_file_it_reads(small: Path, tmp_path: Path) -> None:
    store = tmp_path / "store.cpx"
    cp.convert(small, store, layout="file")
    before = store.read_bytes()
    atlas = cp.scan(store)
    for layout in ("file", "folder"):
        with pytest.raises(cp.StoreInputError, match="CP-E118"):
            atlas.sink_zarr(store, layout=layout, overwrite=True)
        with pytest.raises(cp.StoreInputError, match="CP-E118"):
            atlas.sink_zarr(store / "inside.cpx", layout=layout)
    assert store.read_bytes() == before


def test_a_cancelled_sink_leaves_the_old_file(
    pbmc3k: Path,  # noqa: F811
    small: Path,
    tmp_path: Path,
) -> None:
    target = tmp_path / "target.cpx"
    cp.convert(small, target, layout="file")
    before = target.read_bytes()
    calls: list[tuple[int, int]] = []

    def stop(done: int, total: int) -> None:
        calls.append((done, total))
        if done:
            raise KeyboardInterrupt

    with pytest.raises(KeyboardInterrupt):
        _pipeline(pbmc3k).sink_zarr(
            target, layout="file", overwrite=True, progress=stop
        )
    # In the middle: a run that finished has replaced the store.
    assert calls[-1][0] < calls[-1][1]
    assert target.read_bytes() == before
    assert sorted(path.name for path in tmp_path.iterdir()) == ["input", "target.cpx"]


def test_a_store_replaced_while_it_is_read(small: Path, tmp_path: Path) -> None:
    """A plan on a file that another process replaced is refused, as for a folder."""
    store = tmp_path / "store.cpx"
    cp.convert(small, store, layout="file")
    atlas = cp.scan(store)
    script = (
        "import sys, cytoplex as cp\n"
        "cp.convert(sys.argv[1], sys.argv[2], layout='file', overwrite=True, layer='x')"
    )
    subprocess.run([sys.executable, "-c", script, small, store], check=True)
    with pytest.raises(cp.CytoplexError):
        atlas.with_default_layer("counts").cells.to_polars()
        atlas.pull("counts:g1")
    assert cp.scan(store).pull("x:g1").to_list() == [5, 0, 0]


def test_pack_and_unpack_keep_every_byte(small: Path, tmp_path: Path) -> None:
    folder, file, back = (tmp_path / name for name in ("a.cpx", "b.cpx", "c.cpx"))
    cp.convert(small, folder, layout="folder")
    cp.pack(folder, file)
    cp.unpack(file, back)
    assert _files(folder) == _files(file) == _files(back)
    raw = {path.relative_to(folder): path for path in folder.rglob("*")}
    for name, path in raw.items():
        assert path.is_dir() or (back / name).read_bytes() == path.read_bytes()
    # What Python's zipfile unpacks is the folder too.
    with zipfile.ZipFile(file) as archive:
        archive.extractall(tmp_path / "d.cpx")
    assert cp.scan(tmp_path / "d.cpx").pull("counts:g1").to_list() == [5, 0, 0]

    for again in (lambda: cp.pack(folder, file), lambda: cp.unpack(file, back)):
        with pytest.raises(cp.StoreInputError, match="CP-E118"):
            again()
    cp.pack(folder, file, overwrite=True)
    cp.unpack(file, back, overwrite=True)
    with pytest.raises(cp.StoreInputError, match="CP-E104"):
        cp.pack(file, tmp_path / "e.cpx")


def test_what_the_scan_error_advises_works(small: Path, tmp_path: Path) -> None:
    """A zip made with a common tool: compressed, or the store in one more folder."""
    folder = tmp_path / "store.cpx"
    cp.convert(small, folder, layout="folder")
    names = [path for path in folder.rglob("*") if path.is_file()]
    for number, (method, root) in enumerate(
        [(zipfile.ZIP_DEFLATED, folder), (zipfile.ZIP_STORED, tmp_path)]
    ):
        zipped = tmp_path / f"zipped-{number}.cpx"
        with zipfile.ZipFile(zipped, "w", method) as archive:
            for path in names:
                archive.write(path, path.relative_to(root).as_posix())
        with pytest.raises(cp.CytoplexError, match=r"CP-E116(?s:.*)cytoplex\.pack"):
            cp.scan(zipped)
        unzipped = tmp_path / f"unzipped-{number}"
        with zipfile.ZipFile(zipped) as archive:
            archive.extractall(unzipped)
        top = unzipped if root == folder else unzipped / "store.cpx"
        packed = tmp_path / f"packed-{number}.cpx"
        cp.pack(top, packed)
        assert cp.scan(packed).pull("counts:g1").to_list() == [5, 0, 0]
