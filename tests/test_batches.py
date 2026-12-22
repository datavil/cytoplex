"""Issue #22: ``Matrix.to_batches`` gives a layer in batches of cells.

The store has 9,000 cells in cell blocks of 4,096, so a batch is tested smaller than,
equal to and larger than a block, and the last block and the last batch are short. Peak
memory under a limit is checked in ``tests/test_memory_limit.py``.
"""

import signal
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import pytest
from cytoplex import Atlas
from cytoplex.qc import total_counts

# pandas, scipy and anndata ship without complete type information; strict pyright
# sees their members as unknown.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false
anndata = pytest.importorskip("anndata")
pandas = pytest.importorskip("pandas")
scipy_sparse = pytest.importorskip("scipy.sparse")

N_CELLS = 9_000
N_FEATURES = 30
BLOCK = 4_096


def _write(target: Path, seed: int, *, overwrite: bool = False) -> Path:
    """A store of random counts: one seed, one set of values, always the same entries."""
    matrix = scipy_sparse.random(
        N_CELLS, N_FEATURES, density=0.2, format="csr", random_state=0
    )
    generator = np.random.default_rng(seed)
    matrix.data = generator.integers(1, 100, size=matrix.nnz).astype(np.float32)
    adata = anndata.AnnData(
        matrix,
        obs=pandas.DataFrame(
            {"group": pandas.Categorical([f"g{i % 7}" for i in range(N_CELLS)])},
            index=[f"c{cell}" for cell in range(N_CELLS)],
        ),
        var=pandas.DataFrame(index=[f"G{feature}" for feature in range(N_FEATURES)]),
    )
    source = target.with_suffix(".source.h5ad")
    adata.write_h5ad(source)
    cytoplex.convert(
        source, target, layer="counts", overwrite=overwrite, layout="folder"
    )
    return target


@pytest.fixture(scope="module")
def shared(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The store, for tests that only read it."""
    return _write(tmp_path_factory.mktemp("batches") / "atlas.cpx", seed=1)


@pytest.fixture
def temporary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The system temporary folder, empty and of this test alone."""
    folder = tmp_path / "temporary"
    folder.mkdir()
    for name in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(name, str(folder))
    return folder


@pytest.fixture
def default_sigint() -> Iterator[None]:
    """Ctrl-C raises ``KeyboardInterrupt``, whatever handler the runner installed."""
    previous = signal.signal(signal.SIGINT, signal.default_int_handler)
    yield
    signal.signal(signal.SIGINT, previous)


def _scan(store: Path) -> Atlas:
    return cytoplex.scan(store).with_default_layer("counts")


def _steps(store: Path) -> Atlas:
    """A plan with steps, which a terminal runs into a temporary store."""
    return _scan(store).log1p(into="log1p")


def _filtered(store: Path) -> Atlas:
    return _steps(store).filter(total_counts(layer="counts") > 300)


def _equal(left: Any, right: Any) -> None:
    """The same CSR matrix, array by array."""
    assert left.shape == right.shape
    assert left.dtype == right.dtype
    for name in ("indptr", "indices", "data"):
        np.testing.assert_array_equal(getattr(left, name), getattr(right, name))


def _collected(store: Path) -> Atlas:
    return _filtered(store).collect()


def _aggregated(store: Path) -> Atlas:
    return _scan(store).aggregate("group")


PLANS = {
    "scan": (_scan, "counts"),
    "steps": (_steps, "log1p"),
    "filter": (_filtered, "log1p"),
    "collect": (_collected, "log1p"),
    "aggregate": (_aggregated, "counts"),
}


@pytest.mark.parametrize("plan", PLANS)
@pytest.mark.parametrize("n_cells", [3, 1_000, BLOCK, 5_000, 2**64 - 1])
def test_batches_stack_to_the_matrix(shared: Path, plan: str, n_cells: int) -> None:
    make, layer = PLANS[plan]
    atlas = make(shared)
    matrix = atlas.layer(layer)
    expected = matrix.to_scipy()
    if plan == "filter":
        assert BLOCK < expected.shape[0] < N_CELLS
    batches: list[Any] = list(matrix.to_batches(n_cells=n_cells))
    rows = [batch.shape[0] for batch in batches]
    total = expected.shape[0]
    assert rows[:-1] == [n_cells] * (len(rows) - 1)
    assert rows[-1] == (total - 1) % n_cells + 1
    for batch in batches:
        assert type(batch) is scipy_sparse.csr_matrix
        assert batch.has_sorted_indices
        assert batch.indices.dtype == batch.indptr.dtype == np.int32
    _equal(scipy_sparse.vstack(batches, format="csr"), expected)
    assert len(atlas.cell_ids()) == total


def test_batches_follow_cell_ids(shared: Path) -> None:
    """Row ``i`` of the batches is cell ``i`` of ``cell_ids()``."""
    atlas = _filtered(shared)
    counts = cytoplex.scan(shared).layer("counts").to_scipy()
    kept = [int(cell[1:]) for cell in atlas.cell_ids()]
    batches = atlas.layer("counts").to_batches(n_cells=700)
    _equal(scipy_sparse.vstack(list(batches), format="csr"), counts[kept])


def test_h5ad_file(shared: Path) -> None:
    file = shared.with_suffix(".source.h5ad")
    matrix = cytoplex.scan(file, layer="counts").layer("counts")
    batches = list(matrix.to_batches(n_cells=2_500))
    assert len(batches) == 4
    _equal(scipy_sparse.vstack(batches, format="csr"), matrix.to_scipy())


def test_no_cells_give_no_batch(shared: Path, temporary: Path) -> None:
    atlas = _steps(shared).filter(total_counts(layer="counts") < 0)
    assert atlas.layer("log1p").to_scipy().shape == (0, N_FEATURES)
    batches = atlas.layer("log1p").to_batches(n_cells=10)
    assert list(temporary.iterdir()) == []
    assert list(batches) == []


def test_the_same_batches_on_any_number_of_threads(shared: Path) -> None:
    matrix = _filtered(shared).layer("log1p")
    one = list(matrix.to_batches(n_cells=1_500, threads=1))
    many = list(matrix.to_batches(n_cells=1_500, threads=7))
    assert len(one) == len(many) > 1
    for left, right in zip(one, many, strict=True):
        _equal(left, right)


def test_a_batch_is_the_callers(shared: Path) -> None:
    """Changing a batch changes no later batch and no later read (R2)."""
    matrix = cytoplex.scan(shared).layer("counts")
    expected = matrix.to_scipy()
    stacked = []
    for batch in matrix.to_batches(n_cells=1_000):
        stacked.append(batch.copy())
        for array in (batch.data, batch.indices, batch.indptr):
            assert array.flags.writeable
            array[:] = 0
    _equal(scipy_sparse.vstack(stacked, format="csr"), expected)
    _equal(matrix.to_scipy(), expected)


@pytest.mark.parametrize("n_cells", [0, -1, 1.5, True, "10", None])
def test_n_cells_is_checked(shared: Path, n_cells: Any) -> None:
    with pytest.raises(cytoplex.PlanError, match="n_cells") as raised:
        _steps(shared).layer("log1p").to_batches(n_cells=n_cells)
    assert raised.value.code == "CP-E215"


@pytest.mark.parametrize("make", [_scan, _steps])
def test_a_small_limit_is_refused_before_anything_runs(
    shared: Path, temporary: Path, make: Any
) -> None:
    calls: list[tuple[int, int]] = []

    def progress(done: int, total: int) -> None:
        calls.append((done, total))

    with pytest.raises(cytoplex.MemoryLimitError) as raised:
        make(shared).layer("counts").to_batches(
            n_cells=100, memory_limit=1_000, progress=progress
        )
    assert raised.value.code == "CP-E401"
    assert calls == []
    assert list(temporary.iterdir()) == []


# The temporary store.


def test_a_plain_scan_writes_nothing(shared: Path, temporary: Path) -> None:
    for _ in cytoplex.scan(shared).layer("counts").to_batches(n_cells=BLOCK):
        assert list(temporary.iterdir()) == []


def test_the_last_batch_deletes_the_temporary_store(
    shared: Path, temporary: Path
) -> None:
    batches = _steps(shared).layer("log1p").to_batches(n_cells=BLOCK)
    for n_left in (2, 1, 0):
        assert len(list(temporary.iterdir())) == 1
        assert next(batches) is not None
        assert len(list(temporary.iterdir())) == min(n_left, 1)
    assert next(batches, None) is None
    assert next(batches, None) is None


def test_leaving_early_deletes_the_temporary_store(
    shared: Path, temporary: Path
) -> None:
    matrix = _steps(shared).layer("log1p")
    for _ in matrix.to_batches(n_cells=10):
        assert len(list(temporary.iterdir())) == 1
        break
    assert list(temporary.iterdir()) == []
    batches = matrix.to_batches(n_cells=10)
    assert len(list(temporary.iterdir())) == 1
    del batches
    assert list(temporary.iterdir()) == []


def test_an_error_deletes_the_temporary_store(shared: Path, temporary: Path) -> None:
    batches = _steps(shared).layer("log1p").to_batches(n_cells=10)
    next(batches)
    (schema,) = temporary.rglob("schema.json")
    schema.unlink()
    with pytest.raises(cytoplex.CorruptStoreError) as raised:
        next(batches)
    assert raised.value.code == "CP-E127"
    assert list(temporary.iterdir()) == []
    assert next(batches, None) is None

    def fail() -> None:
        for _ in _steps(shared).layer("log1p").to_batches(n_cells=10):
            raise RuntimeError("the caller's")

    with pytest.raises(RuntimeError, match="the caller's"):
        fail()
    assert list(temporary.iterdir()) == []


@pytest.mark.usefixtures("default_sigint")
def test_ctrl_c_deletes_the_temporary_store(shared: Path, temporary: Path) -> None:
    matrix = _steps(shared).layer("log1p")

    def press(done: int, total: int) -> None:
        signal.raise_signal(signal.SIGINT)

    with pytest.raises(KeyboardInterrupt):
        matrix.to_batches(n_cells=10, progress=press)
    assert list(temporary.iterdir()) == []

    def loop() -> None:
        for _ in matrix.to_batches(n_cells=10):
            assert len(list(temporary.iterdir())) == 1
            signal.raise_signal(signal.SIGINT)

    with pytest.raises(KeyboardInterrupt):
        loop()
    assert list(temporary.iterdir()) == []


# A store replaced while it is read.


@pytest.mark.parametrize("n_cells", [100, BLOCK, 5_000])
def test_a_store_replaced_between_batches_is_refused(
    tmp_path: Path, n_cells: int
) -> None:
    """Even by one of the same cells, features and number of entries."""
    store = _write(tmp_path / "atlas.cpx", seed=1)
    matrix = cytoplex.scan(store).layer("counts")
    expected = matrix.to_scipy()
    batches = matrix.to_batches(n_cells=n_cells)
    _equal(next(batches), expected[:n_cells])
    schema = (store / "schema.json").read_bytes()
    _write(store, seed=2, overwrite=True)
    assert (store / "schema.json").read_bytes() == schema
    with pytest.raises(cytoplex.CorruptStoreError) as raised:
        next(batches)
    assert raised.value.code == "CP-E127"
    assert next(batches, None) is None


def test_a_store_replaced_before_the_first_batch_is_refused(tmp_path: Path) -> None:
    store = _write(tmp_path / "atlas.cpx", seed=1)
    batches = cytoplex.scan(store).layer("counts").to_batches(n_cells=10)
    _write(store, seed=2, overwrite=True)
    with pytest.raises(cytoplex.CorruptStoreError) as raised:
        next(batches)
    assert raised.value.code == "CP-E127"


@pytest.mark.parametrize("memory_limit", [None, "4GB"])
def test_a_store_changed_since_the_scan_is_refused(
    tmp_path: Path, shared: Path, memory_limit: str | None
) -> None:
    store = _write(tmp_path / "atlas.cpx", seed=1)
    matrix = cytoplex.scan(store).layer("counts")
    few = cytoplex.scan(shared).filter(total_counts(layer="counts") > 300)
    few.sink_zarr(store, overwrite=True, layout="folder")
    with pytest.raises(cytoplex.CorruptStoreError) as raised:
        matrix.to_batches(n_cells=10, memory_limit=memory_limit)
    assert raised.value.code == "CP-E127"
