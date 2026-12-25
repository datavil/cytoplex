"""Issue #36: ``Matrix.to_shuffled_batches`` gives a layer in shuffled batches of cells.

What it does: check that every cell comes once per epoch with the row of the layer it
names, on every kind of plan, for batches and pools smaller and larger than a cell block
and than the store; that seed and epoch alone give the order; how well the cells of
samples stored one after another are mixed; the arguments; the temporary store; a store
replaced while it is read; and that the training page (``docs/guide/training.md``) runs.

What it does not: measure memory (``tests/test_memory_limit.py``), or read torch, which is
not a dependency: its snippet runs only where torch is installed.
"""

import re
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import pytest
from cytoplex import cell_column
from cytoplex.qc import total_counts
from numpy.typing import NDArray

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
PAGE = Path(__file__).resolve().parents[1] / "docs" / "guide" / "training.md"


def _write(target: Path, seed: int, n_cells: int = N_CELLS, **options: Any) -> Path:
    """Random counts, some cells empty, of 10 samples stored one after another."""
    generator = np.random.default_rng(seed)
    counts = generator.poisson(0.2, (n_cells, N_FEATURES)).astype(np.float32)
    counts[::97] = 0
    adata = anndata.AnnData(
        scipy_sparse.csr_matrix(counts),
        obs=pandas.DataFrame(
            {"sample": pandas.Categorical(np.arange(n_cells) * 10 // n_cells)},
            index=[f"c{cell}" for cell in range(n_cells)],
        ),
        var=pandas.DataFrame(index=[f"G{feature}" for feature in range(N_FEATURES)]),
    )
    source = target.with_suffix(".source.h5ad")
    adata.write_h5ad(source)
    cytoplex.convert(source, target, layer="counts", layout="folder", **options)
    return target


@pytest.fixture(scope="module")
def shared(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """The store, for tests that only read it."""
    return _write(tmp_path_factory.mktemp("shuffled") / "atlas.cpx", seed=1)


@pytest.fixture
def temporary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The system temporary folder, empty and of this test alone."""
    folder = tmp_path / "temporary"
    folder.mkdir()
    for name in ("TMPDIR", "TEMP", "TMP"):
        monkeypatch.setenv(name, str(folder))
    return folder


def _scan(store: Path) -> cytoplex.Atlas:
    return cytoplex.scan(store).with_default_layer("counts")


def _steps(store: Path) -> cytoplex.Atlas:
    return _scan(store).log1p()


def _filtered(store: Path) -> cytoplex.Atlas:
    return _steps(store).filter(total_counts(layer="counts") > 4)


def _collected(store: Path) -> cytoplex.Atlas:
    return _filtered(store).collect()


def _aggregated(store: Path) -> cytoplex.Atlas:
    return _scan(store).aggregate("sample")


def _h5ad(store: Path) -> cytoplex.Atlas:
    return cytoplex.scan(store.with_suffix(".source.h5ad"), layer="counts")


PLANS = {
    "scan": (_scan, "counts"),
    "steps": (_steps, "log1p"),
    "filter": (_filtered, "log1p"),
    "collect": (_collected, "log1p"),
    "aggregate": (_aggregated, "counts"),
    "h5ad": (_h5ad, "counts"),
}


def _order(matrix: Any, **options: Any) -> NDArray[np.int64]:
    """The cells in the order they come."""
    return np.concatenate(
        [rows for _, rows in matrix.to_shuffled_batches(n_cells=500, **options)]
    )


@pytest.mark.parametrize("plan", PLANS)
@pytest.mark.parametrize(
    ("n_cells", "mix_blocks"), [(7, 2), (1_000, 1), (5_000, 2), (2**64 - 1, 2**64 - 1)]
)
def test_every_cell_comes_once_with_its_row(
    shared: Path, plan: str, n_cells: int, mix_blocks: int
) -> None:
    make, layer = PLANS[plan]
    matrix = make(shared).layer(layer)
    expected: Any = matrix.to_scipy()
    total = expected.shape[0]
    batches = list(
        matrix.to_shuffled_batches(n_cells=n_cells, seed=3, mix_blocks=mix_blocks)
    )
    sizes = [len(rows) for _, rows in batches]
    assert sizes[:-1] == [n_cells] * (len(sizes) - 1)
    assert sizes[-1] == (total - 1) % n_cells + 1
    order = np.concatenate([rows for _, rows in batches])
    np.testing.assert_array_equal(np.sort(order), np.arange(total))
    if total > 100:
        assert (order != np.arange(total)).mean() > 0.9
    for batch, rows in batches:
        assert type(batch) is scipy_sparse.csr_matrix
        assert batch.shape == (len(rows), expected.shape[1])
        assert batch.dtype == expected.dtype
        assert batch.has_sorted_indices
        assert rows.dtype == np.int64
        picked = expected[rows]
        for name in ("indptr", "indices", "data"):
            np.testing.assert_array_equal(getattr(batch, name), getattr(picked, name))


def test_rows_find_ids_and_labels(shared: Path) -> None:
    atlas = _filtered(shared)
    ids = atlas.cell_ids()
    samples = atlas.pull(cell_column("sample")).cast(str).to_numpy()
    counts: Any = cytoplex.scan(shared).layer("counts").to_scipy()
    for batch, rows in atlas.layer("counts").to_shuffled_batches(n_cells=700, seed=0):
        stored = np.array([int(cell_id[1:]) for cell_id in ids[rows]])
        assert (batch != counts[stored]).nnz == 0
        np.testing.assert_array_equal(
            samples[rows], (stored * 10 // N_CELLS).astype(str)
        )


def test_the_seed_and_the_epoch_give_the_batches(shared: Path) -> None:
    matrix = _filtered(shared).layer("log1p")
    first = _order(matrix, seed=1)
    for same in (
        {"seed": 1, "epoch": 0, "mix_blocks": 16, "threads": 1},
        {"seed": 1, "threads": 7},
        {"seed": 1, "memory_limit": "4GB"},
    ):
        np.testing.assert_array_equal(_order(matrix, **same), first)
    others = [
        _order(matrix, seed=seed, epoch=epoch) for seed in (1, 2) for epoch in (1, 2)
    ]
    for index, order in enumerate([first, *others]):
        for other in others[index:]:
            assert (order != other).mean() > 0.99
    # The batch size only cuts the order.
    batches = matrix.to_shuffled_batches(n_cells=333, seed=1)
    np.testing.assert_array_equal(np.concatenate([rows for _, rows in batches]), first)


def test_more_blocks_mix_better(tmp_path: Path) -> None:
    """How far the samples of a batch are from the store's, whose cells lie sample after
    sample: half the sum of the differences of the shares, 0.9 in the stored order."""
    n_cells = 40 * BLOCK
    store = _write(tmp_path / "sorted.cpx", 2, n_cells)
    matrix = cytoplex.scan(store).layer("counts")

    def distance(order: NDArray[np.int64]) -> float:
        shares = [
            np.bincount(batch * 10 // n_cells, minlength=10) / len(batch)
            for batch in np.split(order, 40)
        ]
        return float(np.abs(np.array(shares) - 0.1).sum(axis=1).mean() / 2)

    by_blocks = [
        distance(_order(matrix, seed=0, mix_blocks=mix_blocks))
        for mix_blocks in (1, 4, 16, 40)
    ]
    random = distance(np.random.default_rng(0).permutation(n_cells))
    print("distance by blocks", by_blocks, "at random", random)
    assert distance(np.arange(n_cells)) == pytest.approx(0.9)
    assert by_blocks == sorted(by_blocks, reverse=True)
    assert by_blocks[0] > 0.6
    assert by_blocks[2] < 0.25
    assert by_blocks[3] < 1.3 * random


def test_a_batch_is_the_callers(shared: Path) -> None:
    """Changing a batch changes no later batch and no later read (R2)."""
    matrix = cytoplex.scan(shared).layer("counts")
    expected: Any = matrix.to_scipy()
    for batch, rows in matrix.to_shuffled_batches(n_cells=1_000, seed=0):
        assert (batch != expected[rows]).nnz == 0
        for array in (batch.data, batch.indices, batch.indptr, rows):
            assert array.flags.writeable
            array[:] = 0


@pytest.mark.parametrize(
    ("parameter", "values"),
    [
        ("n_cells", (0, -1, 1.5, True, "10", None)),
        ("seed", (-1, 1.5, None)),
        ("epoch", (-1, "1")),
        ("mix_blocks", (0, -1, 2.0)),
    ],
)
def test_arguments_are_checked(
    shared: Path, parameter: str, values: tuple[Any, ...]
) -> None:
    for value in values:
        arguments: dict[str, Any] = {"n_cells": 10, "seed": 0, parameter: value}
        with pytest.raises(cytoplex.PlanError) as raised:
            _steps(shared).layer("log1p").to_shuffled_batches(**arguments)
        assert raised.value.code == "CP-E215"
        assert raised.value.fields["parameter"] == parameter


def test_a_limit_counts_the_blocks_held(shared: Path, temporary: Path) -> None:
    matrix = _steps(shared).layer("log1p")
    needed: list[Any] = []
    for mix_blocks in (1, 2, 3, 100):
        with pytest.raises(cytoplex.MemoryLimitError) as raised:
            matrix.to_shuffled_batches(
                n_cells=10, seed=0, mix_blocks=mix_blocks, memory_limit=1
            )
        assert raised.value.code == "CP-E401"
        needed.append(raised.value.fields["required_bytes"])
    # The store has 3 blocks: no more can be held.
    assert needed[0] < needed[1] < needed[2] == needed[3]
    assert list(temporary.iterdir()) == []


def test_no_cells_give_no_batch(shared: Path, temporary: Path) -> None:
    atlas = _steps(shared).filter(total_counts(layer="counts") < 0)
    batches = atlas.layer("log1p").to_shuffled_batches(n_cells=10, seed=0)
    assert list(temporary.iterdir()) == []
    assert list(batches) == []


def test_the_temporary_store_is_deleted(shared: Path, temporary: Path) -> None:
    """With the last batch, when the loop is left early, and on an error."""
    scanned = cytoplex.scan(shared).layer("counts")
    next(scanned.to_shuffled_batches(n_cells=10, seed=0))
    assert list(temporary.iterdir()) == []
    matrix = _steps(shared).layer("log1p")
    batches = matrix.to_shuffled_batches(n_cells=BLOCK, seed=0)
    for n_left in (2, 1, 0):
        assert len(list(temporary.iterdir())) == 1
        next(batches)
        assert len(list(temporary.iterdir())) == min(n_left, 1)
    assert next(batches, None) is None
    for _ in matrix.to_shuffled_batches(n_cells=10, seed=0):
        assert len(list(temporary.iterdir())) == 1
        break
    assert list(temporary.iterdir()) == []
    batches = matrix.to_shuffled_batches(n_cells=10, seed=0)
    next(batches)
    (schema,) = temporary.rglob("schema.json")
    schema.unlink()
    with pytest.raises(cytoplex.CorruptStoreError) as raised:
        next(batches)
    assert raised.value.code == "CP-E127"
    assert list(temporary.iterdir()) == []
    assert next(batches, None) is None


def test_a_store_replaced_between_batches_is_refused(tmp_path: Path) -> None:
    store = _write(tmp_path / "atlas.cpx", seed=1)
    batches = (
        cytoplex.scan(store).layer("counts").to_shuffled_batches(n_cells=9, seed=0)
    )
    next(batches)
    _write(store, seed=2, overwrite=True)
    with pytest.raises(cytoplex.CorruptStoreError) as raised:
        next(batches)
    assert raised.value.code == "CP-E127"
    assert next(batches, None) is None


@pytest.mark.parametrize("library", ["numpy", "torch"])
def test_the_training_page_runs(
    tmp_path: Path, shared: Path, monkeypatch: pytest.MonkeyPatch, library: str
) -> None:
    pytest.importorskip(library)
    snippets = re.findall(
        r"^```python\n(.*?)^```", PAGE.read_text("utf-8"), re.MULTILINE | re.DOTALL
    )
    assert ["torch" in code for code in snippets] == [False, False, True]
    monkeypatch.chdir(tmp_path)
    _scan(shared).with_cells(cell_type=cell_column("sample")).sink_zarr("atlas.cpx")
    names: dict[str, Any] = {}
    for code in snippets if library == "torch" else snippets[:2]:
        exec(compile(code, str(PAGE), "exec"), names)  # noqa: S102
    assert names["x"].shape == (N_CELLS % 1_024, 20)
    assert names["y"].shape == (N_CELLS % 1_024,)
