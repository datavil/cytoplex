"""Issue #77, part 5: stores and runs under pressure.

- a write that is cancelled, killed or runs out of disk leaves the old store intact and no
  broken one;
- a store with a missing, cut, extended or changed file gives a coded error or the right
  values, never wrong ones;
- several processes read one store while another replaces it;
- a run with a ``memory_limit`` of some GB stays below it, or is refused before it starts.

Two tests are expected to fail (``xfail``, to be taken off once cytoplex is fixed): a
changed byte in a value, and ``.h5ad`` writes that keep failing in one process.

On purpose only: ``CYTOPLEX_LARGE_CELLS`` (cells of the large store, 1500000 needs a few
GB of disk and removes them) and ``CYTOPLEX_SMALL_DISK`` (a folder on an empty volume of
at most 1 GB, which the test fills up and empties again).
Does not: repeat the fixed cases of ``test_memory_limit.py``, ``test_missing_files.py``,
``test_run_control.py`` and ``store_writer_kill.rs``.
"""

# pandas, scipy and anndata ship without complete type information; strict pyright
# sees their members as unknown.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false

import _thread
import contextlib
import json
import os
import shutil
import signal
import subprocess
import sys
import threading
import time
import zipfile
from collections import Counter
from collections.abc import Callable, Generator, Iterator
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import pytest
from cytoplex import Atlas, qc

anndata = pytest.importorskip("anndata")
pandas = pytest.importorskip("pandas")
scipy_sparse = pytest.importorskip("scipy.sparse")

from property_settings import attempt, positive
from test_memory_limit import (
    _in_fresh_process,  # pyright: ignore[reportPrivateUsage]
    _needed,  # pyright: ignore[reportPrivateUsage]
    _write,  # pyright: ignore[reportPrivateUsage]
    needs_peak,
)

N_CELLS = 12_000
N_FEATURES = 200
SCALE = positive("CYTOPLEX_PROPERTY_SCALE", 1)


def _rng() -> np.random.Generator:
    return np.random.default_rng(positive("CYTOPLEX_PROPERTY_SEED", 77))


def _version(value: int, folder: Path) -> Path:
    """A store whose every count and cell column ``version`` are ``value``: whatever is
    read of it says which one it is. All versions have the same schema and size."""
    matrix = scipy_sparse.random(
        N_CELLS, N_FEATURES, 0.1, format="csr", random_state=0, dtype=np.float32
    )
    matrix.data[:] = value
    cells = pandas.DataFrame(
        {"version": np.full(N_CELLS, value)}, index=[f"c{i}" for i in range(N_CELLS)]
    )
    anndata.AnnData(matrix, obs=cells).write_h5ad(folder / "source.h5ad")
    cytoplex.convert(folder / "source.h5ad", folder / f"{value}.cpx", layer="counts")
    (folder / "source.h5ad").unlink()
    return folder / f"{value}.cpx"


@pytest.fixture(scope="module")
def versions(tmp_path_factory: pytest.TempPathFactory) -> tuple[Path, Path]:
    folder = tmp_path_factory.mktemp("versions")
    return _version(1, folder), _version(2, folder)


def _found(adata: Any) -> set[int]:
    """The versions in what was read, after checking that nothing is missing."""
    assert adata.shape == (N_CELLS, N_FEATURES)
    matrix = adata.layers["counts"]
    assert matrix.nnz == N_CELLS * N_FEATURES // 10
    return {int(v) for v in np.unique(matrix.data)} | {
        int(v) for v in np.unique(adata.obs["version"])
    }


def _version_at(target: Path) -> int:
    """The version of the whole store or ``.h5ad`` file at ``target``."""
    if target.suffix == ".h5ad":
        adata = anndata.read_h5ad(target)
    else:
        adata = cytoplex.scan(target).to_anndata()
    (version,) = _found(adata)
    return version


def _remove(store: Path) -> None:
    """Delete a store: one file or a folder."""
    if store.is_dir():
        shutil.rmtree(store)
    else:
        store.unlink()


def _leftovers(folder: Path) -> list[str]:
    return sorted(path.name for path in folder.iterdir() if ".cpx-" in path.name)


# --- A write that does not finish --------------------------------------------------------

WRITES: dict[str, Callable[[Path, Path], object]] = {
    "store.cpx": lambda source, target: cytoplex.scan(source).sink_zarr(
        target, overwrite=True
    ),
    "folder.cpx": lambda source, target: cytoplex.scan(source).sink_zarr(
        target, layout="folder", overwrite=True
    ),
    "file.h5ad": lambda source, target: cytoplex.scan(source).sink_h5ad(
        target, overwrite=True
    ),
}


@pytest.fixture
def default_sigint() -> Iterator[None]:
    before = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, before)


@pytest.mark.usefixtures("default_sigint")
@pytest.mark.parametrize("name", WRITES)
def test_cancelled_at_any_moment(
    versions: tuple[Path, Path], tmp_path: Path, name: str
) -> None:
    old, new = versions
    target = tmp_path / name
    WRITES[name](old, target)
    start = time.perf_counter()
    WRITES[name](old, target)
    lasts = time.perf_counter() - start
    outcomes: Counter[str] = Counter()
    for delay in _rng().uniform(0, lasts, 6 * SCALE):
        timer = threading.Timer(delay, _thread.interrupt_main)
        before = _version_at(target)
        source = new if before == 1 else old
        # The outer one catches a Ctrl-C that comes after the write.
        with contextlib.suppress(KeyboardInterrupt):
            timer.start()
            try:
                WRITES[name](source, target)
                outcomes["finished"] += 1
            except KeyboardInterrupt:
                outcomes["cancelled"] += 1
            timer.join()
            time.sleep(0.001)
        assert _version_at(target) in (1, 2)
        assert _leftovers(tmp_path) == []
    print(name, dict(outcomes))


def _kill_during_writes(old: Path, new: Path, target: Path, delay: float) -> None:
    """Kill a process that writes to ``target``, whose name is one of ``WRITES``."""
    child = subprocess.Popen(
        [sys.executable, __file__, "write", str(old), str(new), str(target)],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        assert child.stdout is not None
        assert child.stdout.readline() == "writing\n"
        time.sleep(delay)
        assert child.poll() is None, "the writer ended by itself"
    finally:
        child.kill()
        child.wait()


@pytest.mark.parametrize("name", ["store.cpx", "folder.cpx"])
def test_killed_at_any_moment(
    versions: tuple[Path, Path], tmp_path: Path, name: str
) -> None:
    old, new = versions
    target = tmp_path / name
    outcomes: Counter[str] = Counter()
    for delay in _rng().uniform(0, 0.3, 2 * SCALE):
        _kill_during_writes(old, new, target, delay)
        # A first write that was killed leaves nothing or a whole store.
        for fresh in tmp_path.glob("fresh*.cpx"):
            assert _version_at(fresh) in (1, 2)
            _remove(fresh)
        aside = [path for path in tmp_path.iterdir() if ".cpx-old-" in path.name]
        if target.exists():
            assert _version_at(target) in (1, 2)
            outcomes["whole"] += 1
        elif aside:
            # Killed between the two renames: the old store is whole beside its place
            # (docs/format.md, 10.1).
            (kept,) = aside
            assert _version_at(kept) in (1, 2)
            outcomes["set aside"] += 1
        else:
            outcomes["not written yet"] += 1
        for path in aside:
            _remove(path)
        # The next write works and removes what the killed one left.
        WRITES[name](new, target)
        assert _version_at(target) == 2
        assert [n for n in _leftovers(tmp_path) if n.startswith(f".{name}")] == []
    print(dict(outcomes))


@contextlib.contextmanager
def _files_of_at_most(n_bytes: int) -> Generator[None]:
    """No file of this process can grow past ``n_bytes``: the write that tries fails, as
    on a full disk (Python ignores the signal that comes with it)."""
    resource = pytest.importorskip("resource")
    soft, hard = resource.getrlimit(resource.RLIMIT_FSIZE)
    resource.setrlimit(resource.RLIMIT_FSIZE, (n_bytes, hard))
    try:
        yield
    finally:
        resource.setrlimit(resource.RLIMIT_FSIZE, (soft, hard))


def _fails(name: str, source: Path, target: Path, at_most: int | None = None) -> None:
    """The write ``name`` fails with ``CP-E110``: no file may pass ``at_most`` bytes, or
    the disk is full already. An ``.h5ad`` is written in a process of its own: several
    failures in one process can end it (:func:`test_h5ad_writes_that_keep_failing`)."""
    if name == "file.h5ad":
        assert _failing_h5ad(source, target, at_most, 1).returncode == 0
        return
    limited = (
        contextlib.nullcontext() if at_most is None else _files_of_at_most(at_most)
    )
    with limited, pytest.raises(cytoplex.CytoplexError) as raised:
        OUT_OF_DISK[name](source, target)
    assert raised.value.code == "CP-E110"


def _failing_h5ad(
    source: Path, target: Path, at_most: int | None, times: int
) -> subprocess.CompletedProcess[str]:
    limit = -1 if at_most is None else at_most
    arguments = [str(source), str(target), str(limit), str(times)]
    return subprocess.run(
        [sys.executable, __file__, "fail", *arguments],
        capture_output=True,
        text=True,
        check=False,
    )


OUT_OF_DISK: dict[str, Callable[[Path, Path], object]] = {
    **WRITES,
    "convert.cpx": lambda source, target: cytoplex.convert(
        source.with_suffix(".h5ad"), target, layer="counts", overwrite=True
    ),
    "concat.cpx": lambda source, target: cytoplex.concat(
        [source], target, overwrite=True
    ),
}


@pytest.mark.skipif(sys.platform == "win32", reason="no file size limit there")
@pytest.mark.parametrize("name", OUT_OF_DISK)
def test_a_write_that_fails(
    versions: tuple[Path, Path], tmp_path: Path, name: str
) -> None:
    old, new = versions
    target = tmp_path / name
    if not new.with_suffix(".h5ad").exists():
        cytoplex.scan(new).sink_h5ad(new.with_suffix(".h5ad"))
    WRITES["file.h5ad" if name == "file.h5ad" else "store.cpx"](old, target)
    files = [target] if target.is_file() else [p for p in target.rglob("*")]
    largest = max(path.stat().st_size for path in files if path.is_file())
    count = SCALE if name == "file.h5ad" else 3 * SCALE
    for limit in [0, *_rng().integers(1, largest, count).tolist()]:
        _fails(name, new, target, limit)
        assert _version_at(target) == 1
        assert _leftovers(tmp_path) == []
    OUT_OF_DISK[name](new, target)
    assert _version_at(target) == 2


@pytest.mark.skipif(sys.platform == "win32", reason="no file size limit there")
@pytest.mark.xfail(
    # Not strict: it reads freed memory, which need not crash on every system.
    strict=False,
    reason="HDF5 2.2.0 crashes after several files it could not write (h5py too)",
)
def test_h5ad_writes_that_keep_failing(
    versions: tuple[Path, Path], tmp_path: Path
) -> None:
    child = _failing_h5ad(versions[0], tmp_path / "file.h5ad", 97, 12)
    assert child.returncode == 0, child.stderr[:200]


@pytest.mark.skipif(
    "CYTOPLEX_SMALL_DISK" not in os.environ,
    reason="on purpose only: CYTOPLEX_SMALL_DISK names a folder on a small volume",
)
@pytest.mark.parametrize("name", OUT_OF_DISK)
def test_a_full_disk(versions: tuple[Path, Path], name: str) -> None:
    old, new = versions
    folder = Path(os.environ["CYTOPLEX_SMALL_DISK"]) / "cytoplex-full-disk"
    assert shutil.disk_usage(folder.parent).total <= 2**30, "a volume of at most 1 GB"
    folder.mkdir()
    try:
        target, filler = folder / name, folder / "filler"
        if not new.with_suffix(".h5ad").exists():
            cytoplex.scan(new).sink_h5ad(new.with_suffix(".h5ad"))
        WRITES["file.h5ad" if name == "file.h5ad" else "store.cpx"](old, target)
        files = [target] if target.is_file() else [p for p in target.rglob("*")]
        size = sum(path.stat().st_size for path in files if path.is_file())
        for share in _rng().uniform(0, 0.9, 4):
            with filler.open("wb", buffering=0) as file, contextlib.suppress(OSError):
                while shutil.disk_usage(folder).free > share * size:
                    file.write(os.urandom(2**16))
            _fails(name, new, target)
            filler.unlink()
            assert _version_at(target) == 1
            assert _leftovers(folder) == []
        OUT_OF_DISK[name](new, target)
        assert _version_at(target) == 2
    finally:
        shutil.rmtree(folder)


# --- Damaged stores ----------------------------------------------------------------------


@pytest.fixture(scope="module")
def analysed(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A small store with layers, tables, an embedding, its loadings and two graphs, as a
    folder: its files are damaged one by one. ``one_file`` is the same store in one."""
    folder = tmp_path_factory.mktemp("analysed")
    rng = np.random.default_rng(1)
    cells = pandas.DataFrame(
        {
            "group": pandas.Categorical(rng.choice(["a", "b"], 120)),
            "score": rng.random(120),
        },
        index=[f"c{i}" for i in range(120)],
    )
    counts = scipy_sparse.csr_matrix(rng.poisson(0.7, (120, 60)).astype(np.float32))
    anndata.AnnData(counts, obs=cells).write_h5ad(folder / "source.h5ad")
    cytoplex.convert(folder / "source.h5ad", folder / "source.cpx", layer="counts")
    atlas = cytoplex.scan(folder / "source.cpx").with_default_layer("counts")
    atlas = atlas.log1p(layer="counts", into="log")
    atlas = atlas.pca(layer="log", n_components=4, seed=0).neighbors(n_neighbors=5)
    atlas.sink_zarr(folder / "store.cpx", layout="folder")
    return folder / "store.cpx"


@pytest.fixture(scope="module")
def one_file(analysed: Path) -> Path:
    cytoplex.pack(analysed, analysed.with_name("one.cpx"))
    return analysed.with_name("one.cpx")


def _everything(store: Path) -> dict[str, bytes]:
    """All a store holds and one computed column, as bytes."""
    atlas = cytoplex.scan(store)
    schema = atlas.schema()
    frames = {"cells": atlas.cells, "features": atlas.features}
    means = atlas.with_features(mean=qc.feature_mean_counts(layer="counts"))
    frames["means"] = means.features
    found: dict[str, str | bytes] = {
        name: json.dumps(table.to_polars().to_dict(as_series=False), default=str)
        for name, table in frames.items()
    }
    for layer in schema["layers"]:
        found[f"layer {layer['name']}"] = _bytes(atlas.layer(layer["name"]).to_scipy())
    for graph in schema["graphs"]:
        found[f"graph {graph['name']}"] = _bytes(atlas.graph(graph["name"]).to_scipy())
    for embedding in schema["embeddings"]:
        name = embedding["name"]
        found[f"embedding {name}"] = atlas.embedding(name).to_numpy().tobytes()
    return {
        name: value.encode() if isinstance(value, str) else value
        for name, value in found.items()
    }


def _bytes(matrix: Any) -> bytes:
    parts = [matrix.indptr, matrix.indices, matrix.data]
    return repr(matrix.shape).encode() + b"".join(part.tobytes() for part in parts)


def _files(store: Path) -> list[Path]:
    files = sorted(p.relative_to(store) for p in store.rglob("*") if p.is_file())
    assert files, "not a store folder"
    return files


def _holds_values(file: Path) -> bool:
    """Whether ``file`` holds values, and not only what describes them."""
    return file.suffix == ".parquet" or "c" in file.parts


@contextlib.contextmanager
def _damaged(file: Path, content: bytes | None) -> Generator[None]:
    """``file`` with other content (``None``: gone), put back afterwards."""
    before = file.read_bytes()
    if content is None:
        file.unlink()
    else:
        file.write_bytes(content)
    try:
        yield
    finally:
        file.write_bytes(before)


def test_missing_cut_and_extended_files(analysed: Path) -> None:
    expected, rng = _everything(analysed), _rng()
    refused: Counter[bool] = Counter()
    for file in _files(analysed):
        content = (analysed / file).read_bytes()
        cuts = [0, len(content) - 1, *rng.integers(0, len(content), SCALE).tolist()]
        damages = [None, content + b"\0", content * 2, *(content[:cut] for cut in cuts)]
        for damage in damages:
            with _damaged(analysed / file, damage):
                found = attempt(lambda: _everything(analysed))
            refused[found is None] += 1
            assert found is None or found == expected, (file, damage and len(damage))
            if damage is None and _holds_values(file):
                assert found is None, f"{file} is gone and nothing said so"
    assert refused[True] > refused[False]


def _changed(content: bytes, rng: np.random.Generator) -> bytes:
    """``content`` with one byte changed."""
    changed = bytearray(content)
    changed[int(rng.integers(len(content)))] ^= int(rng.integers(1, 256))
    return bytes(changed)


def test_a_changed_byte_never_crashes(analysed: Path) -> None:
    """Any byte of any file; where it only describes values, no value is wrong either."""
    expected, rng = _everything(analysed), _rng()
    for file in _files(analysed):
        content = (analysed / file).read_bytes()
        for _ in range(2 * SCALE):
            with _damaged(analysed / file, _changed(content, rng)):
                found = attempt(lambda: _everything(analysed))
            if found is not None and not _holds_values(file):
                assert found == expected, file


def test_a_cut_or_extended_one_file_store(one_file: Path) -> None:
    expected, content = _everything(one_file), one_file.read_bytes()
    cuts = [0, 1, 21, len(content) - 1, *_rng().integers(0, len(content), 20 * SCALE)]
    for damage in [content + b"\0", content * 2, *(content[: int(c)] for c in cuts)]:
        with _damaged(one_file, damage):
            found = attempt(lambda: _everything(one_file))
        assert found is None or found == expected, len(damage)
        if len(damage) < len(content):
            assert found is None, f"cut to {len(damage)} bytes and nothing said so"


def test_a_changed_byte_in_a_one_file_store(one_file: Path) -> None:
    """In the list of contents and the headers before the entries: no wrong value, but
    for the checksums and dates, which reading does not use. Anywhere: no crash."""
    expected, rng = _everything(one_file), _rng()
    content = one_file.read_bytes()
    with zipfile.ZipFile(one_file) as store:
        start = store.start_dir
        headers = [entry.header_offset for entry in store.infolist()]
    listed = [int(p) for p in rng.integers(start, len(content), 60 * SCALE)]
    headed = [at + int(rng.integers(30)) for at in headers]
    for position in listed + headed:
        changed = bytearray(content)
        changed[position] ^= int(rng.integers(1, 256))
        with _damaged(one_file, bytes(changed)):
            found = attempt(lambda: _everything(one_file))
        assert found is None or found == expected, position
    for _ in range(20 * SCALE):
        with _damaged(one_file, _changed(content, rng)):
            attempt(lambda: _everything(one_file))


@pytest.mark.parametrize("table", ["cells", "features"])
def test_a_damaged_table_footer(analysed: Path, table: str) -> None:
    """Every byte of the footer: Polars panicked on some (``thrift bool field``).

    Not with a change of 0x01: there Polars ends the process on some byte (issue 77's
    report), which no caller can catch."""
    file = analysed / f"{table}.parquet"
    content = file.read_bytes()
    footer = 8 + int.from_bytes(content[-8:-4], "little")
    for position in range(len(content) - footer, len(content)):
        for change in (0x02, 0x10):
            changed = bytearray(content)
            changed[position] ^= change
            with _damaged(file, bytes(changed)):
                atlas = attempt(lambda: cytoplex.scan(analysed))
                if atlas is not None:
                    attempt(getattr(atlas, table).to_polars)
                    attempt(atlas.cell_ids)
                    total = qc.total_counts(layer="counts")
                    attempt(lambda a=atlas, n=total: a.with_cells(n=n).count_cells())


@pytest.mark.xfail(
    strict=True, reason="chunks have no checksum: a decision about the store format"
)
@pytest.mark.parametrize(
    "file",
    [
        "layers/counts/data/c/0",
        "graphs/connectivities/data/c/0",
        "embeddings/X_pca/c/0/0",
    ],
)
def test_a_changed_byte_in_a_value_is_refused(analysed: Path, file: str) -> None:
    expected, rng = _everything(analysed), np.random.default_rng(0)
    content = (analysed / file).read_bytes()
    for _ in range(30):
        with _damaged(analysed / file, _changed(content, rng)):
            found = attempt(lambda: _everything(analysed))
        assert found is None or found == expected


# --- Several processes -------------------------------------------------------------------


def _readers(store: Path, count: int, seconds: float) -> list[subprocess.Popen[str]]:
    command = [sys.executable, __file__, "read", str(store), str(seconds)]
    return [
        subprocess.Popen(command, stdout=subprocess.PIPE, text=True)
        for _ in range(count)
    ]


def _reports(readers: list[subprocess.Popen[str]]) -> Counter[str]:
    total: Counter[str] = Counter()
    for reader in readers:
        output, _ = reader.communicate(timeout=300)
        assert reader.returncode == 0
        total.update(json.loads(output))
    return total


def test_several_processes_read_one_store(versions: tuple[Path, Path]) -> None:
    reports = _reports(_readers(versions[0], 3, 0.2 * SCALE))
    assert set(reports) == {"[1]"}


@pytest.mark.parametrize("name", ["store.cpx", "folder.cpx"])
def test_replaced_while_others_read(
    versions: tuple[Path, Path], tmp_path: Path, name: str
) -> None:
    """Every read ends in the values of one version or a coded error, never in a mix of
    both or a part of one, and no write fails."""
    target = tmp_path / name
    WRITES[name](versions[0], target)
    readers = _readers(target, 3, 0.7 * SCALE)
    writes = 0
    while any(reader.poll() is None for reader in readers):
        writes += 1
        WRITES[name](versions[writes % 2], target)
    reports = _reports(readers)
    print(f"{writes} writes, reads: {dict(reports)}")
    assert set(reports) <= {"[1]", "[2]", "refused"}
    # The last write is whole once nobody writes.
    assert _version_at(target) == writes % 2 + 1


READS: dict[str, Callable[[Atlas], object]] = {
    "cells": lambda atlas: atlas.cells.to_polars(),
    "lazy cells": lambda atlas: atlas.cells.lazy().collect(),
    "features": lambda atlas: atlas.features.to_polars(),
    "layer": lambda atlas: atlas.layer("counts").to_scipy(),
    "batches": lambda atlas: list(atlas.layer("counts").to_batches(n_cells=5000)),
    "to_anndata": lambda atlas: atlas.to_anndata(),
    "cell_ids": lambda atlas: atlas.cell_ids(),
    "select": lambda atlas: atlas.select("0"),
    "metadata": lambda atlas: atlas.metadata(),
    "collect": lambda atlas: atlas.log1p(layer="counts", into="log").collect(),
}


@pytest.mark.parametrize("name", ["store.cpx", "folder.cpx"])
def test_a_replaced_store_is_refused(
    versions: tuple[Path, Path], tmp_path: Path, name: str
) -> None:
    """Else one plan gives the cells of one store and the matrix of another."""
    target = tmp_path / name
    WRITES[name](versions[0], target)
    atlas = cytoplex.scan(target).with_default_layer("counts")
    for read in READS.values():
        read(atlas)
    WRITES[name](versions[1], target)
    for what, read in READS.items():
        with pytest.raises(cytoplex.CorruptStoreError) as raised:
            read(atlas)
        assert raised.value.code == "CP-E127", what
    # The new store has to be scanned. A saved plan reads the store it first finds.
    assert _version_at(target) == 2
    saved = cytoplex.from_json(cytoplex.scan(target).to_json())
    assert _found(saved.to_anndata()) == {2}
    WRITES[name](versions[0], target)
    with pytest.raises(cytoplex.CorruptStoreError):
        saved.to_anndata()


@pytest.mark.parametrize("name", ["store.cpx", "folder.cpx"])
@pytest.mark.parametrize("sink", ["file.h5ad", "store.cpx"])
def test_replaced_during_a_run(
    versions: tuple[Path, Path], tmp_path: Path, name: str, sink: str
) -> None:
    """The run that reads the store is refused too, and leaves no target; one that had read
    everything by then gives the first version alone."""
    source, target = tmp_path / name, tmp_path / f"out-{sink}"
    WRITES[name](versions[0], source)
    replaced: list[int] = []

    def replace(done: int, total: int) -> None:
        if not replaced:
            replaced.append(total - done)
            WRITES[name](versions[1], source)

    plan = cytoplex.scan(source).log1p(layer="counts", into="log")
    plan = plan.pca(layer="log", n_components=2, seed=0)
    write = plan.sink_h5ad if sink.endswith(".h5ad") else plan.sink_zarr
    try:
        write(target, progress=replace, threads=1)
    except cytoplex.CorruptStoreError as error:
        assert error.code == "CP-E127"
        assert not target.exists()
    else:
        assert _version_at(target) == 1
    assert replaced
    assert _leftovers(tmp_path) == []


# --- Memory limits of some GB ------------------------------------------------------------


@pytest.fixture(scope="module")
def large_store(tmp_path_factory: pytest.TempPathFactory) -> Iterator[Path]:
    """``CYTOPLEX_LARGE_CELLS`` cells of 200 entries, joined from parts of 100000."""
    if "CYTOPLEX_LARGE_CELLS" not in os.environ:
        pytest.skip("on purpose only: CYTOPLEX_LARGE_CELLS is not set")
    folder = tmp_path_factory.mktemp("large")
    _write(folder / "part.cpx", 100_000, 4_096)
    parts = max(1, positive("CYTOPLEX_LARGE_CELLS", 1) // 100_000)
    cytoplex.concat(
        [folder / "part.cpx"] * parts,
        folder / "large.cpx",
        label="part",
        keys=[f"part{number}" for number in range(parts)],
        on_duplicate_ids="suffix",
    )
    yield folder / "large.cpx"
    shutil.rmtree(folder)


@needs_peak
@pytest.mark.parametrize("gigabytes", [1, 2, 4])
@pytest.mark.parametrize(
    "terminal", ["sink_zarr", "copy_zarr", "to_numpy", "to_polars", "to_scipy"]
)
def test_a_large_run_stays_within_its_limit(
    large_store: Path, tmp_path: Path, terminal: str, gigabytes: int
) -> None:
    limit = gigabytes * 10**9
    needed = _needed(large_store, terminal, tmp_path / "never", threads=4)
    if needed > limit:
        with pytest.raises(AssertionError, match="CP-E401"):
            _in_fresh_process(large_store, terminal, tmp_path / "never", limit, 1)
        print(f"{terminal}: {gigabytes} GB refused, {needed / 1e9:.2f} GB needed")
        assert not list(tmp_path.iterdir())
        return
    report = _in_fresh_process(large_store, terminal, tmp_path / "out", limit, 1)
    (run,) = report["runs"]
    added = run["peak"] - run["start"]
    shutil.rmtree(tmp_path)
    print(f"{terminal}: {gigabytes} GB accepted, {added / 1e9:.2f} GB used")
    assert 0 < added <= limit


# --- The other processes -----------------------------------------------------------------


def _write_until_killed(old: str, new: str, target: str) -> None:
    print("writing", flush=True)
    layout = "folder" if Path(target).name == "folder.cpx" else "file"
    sources = [cytoplex.scan(old), cytoplex.scan(new)]
    number = os.getpid() * 1000
    while True:
        number += 1
        source: Atlas = sources[number % 2]
        source.sink_zarr(target, layout=layout, overwrite=True)
        source.sink_zarr(Path(target).with_name(f"fresh{number}.cpx"), layout=layout)


def _fail_h5ad(source: str, target: str, at_most: str, times: str) -> None:
    for _ in range(int(times)):
        limited = (
            contextlib.nullcontext()
            if int(at_most) < 0
            else _files_of_at_most(int(at_most))
        )
        with limited, pytest.raises(cytoplex.CytoplexError) as raised:
            WRITES["file.h5ad"](Path(source), Path(target))
        assert raised.value.code == "CP-E110"


def _read_for(store: str, seconds: str) -> None:
    """Count what whole reads gave: the versions in them, or a coded refusal."""
    found: Counter[str] = Counter()
    end = time.monotonic() + float(seconds)
    while not found or time.monotonic() < end:
        adata: Any = attempt(lambda: cytoplex.scan(store).to_anndata())
        if adata is None:
            found["refused"] += 1
        elif adata.layers["counts"].nnz != N_CELLS * N_FEATURES // 10:
            found["incomplete"] += 1
        else:
            found[str(sorted(_found(adata)))] += 1
    print(json.dumps(found))


if __name__ == "__main__":
    {"write": _write_until_killed, "read": _read_for, "fail": _fail_h5ad}[sys.argv[1]](
        *sys.argv[2:]
    )
