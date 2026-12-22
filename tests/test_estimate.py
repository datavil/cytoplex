"""Task 4.6: ``Atlas.estimate()`` gives passes, bytes read, peak memory and device.

``peak_memory`` is what ``collect()`` adds to the process (issue #2): the store writer and
the allocator's share are in it.

From Python, the plans that can be built are scans, ``with_default_layer`` and
``filter_features``. Nothing is read: the store is deleted before ``estimate()`` runs.
The model and every node kind are covered by the Rust tests
(``crates/cytoplex-plan/tests/it/estimate.rs``), and the check against measured memory on
the fixtures by ``crates/cytoplex-exec/tests/estimate_fixtures.rs`` (the executor, task 5.5).
"""

import gzip
import shutil
from pathlib import Path

import cytoplex
import pytest
from cytoplex import _cytoplex, col, feature_column

# One pass over the 3-entry `uint32` layer: entries (8 bytes each), one tile's
# `indptr` (4 097 x 4) and `tile_offsets` (2 x 8).
_PASS_BYTES = 3 * 8 + 4097 * 4 + 2 * 8
# Opening the layer decodes one 65 536-value `tile_offsets` chunk and copies it.
_BLOCKS = 2 * 65536 * 8
# The store writer (issue #2): the 3 entries of the cell block it gathers and its 4 097 row
# positions, a shard of 2^20 entries, the 3 entries compressed (10 bytes each), the
# tile's `indptr` twice and `tile_offsets`.
_WRITER = 3 * 8 + 4097 * 8 + 2**20 * 8 + 3 * 10 + 2 * 4097 * 4 + 2 * 8
# Held until the run ends: the reader's 2 `tile_offsets`, and both tables, which a sink
# writes (task 5.10). The feature table: `feature_id`
# at 40 bytes a String value, and the Enum columns `symbol` (3 categories) and
# `feature_type` (2) at a 4-byte code per feature and 160 bytes per category.
_FEATURE_TABLE = 3 * 40 + (3 * 4 + 3 * 160) + (3 * 4 + 2 * 160)
# The cell table: `cell_id` of 2 cells.
_CELL_TABLE = 2 * 40
_RESIDENT = 2 * 8 + _FEATURE_TABLE + _CELL_TABLE


def _peak(resident: int) -> int:
    """What a run with `resident` bytes held to its end adds to the process: 100% more
    than the blocks and the writer, 15% more than what is held, and 10 MB."""
    return 2 * _BLOCKS + 2 * _WRITER + (115 * resident + 99) // 100 + 10_000_000


# 3 entries and 3 row positions of 8 bytes and the tables, a quarter more, 120 bytes a
# row of an index, and 10 MB.
_RESULT = (
    (125 * (3 * 8 + 3 * 8 + _FEATURE_TABLE + _CELL_TABLE) + 99) // 100
    + 120 * 5
    + 10_000_000
)


@pytest.fixture
def store(tmp_path: Path) -> Path:
    """A 2-cell, 3-feature store with a ``feature_type`` feature column."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "matrix.mtx").write_text(
        "%%MatrixMarket matrix coordinate integer general\n3 2 3\n1 1 5\n3 1 1\n2 2 7\n"
    )
    (source / "barcodes.tsv").write_text("AAAC-1\nAAAG-1\n")
    features = (
        b"ENSG01\tCD3E\tGene Expression\nENSG02\tCD4\tGene Expression\n"
        b"ENSG03\tMS4A1\tAntibody Capture\n"
    )
    (source / "features.tsv.gz").write_bytes(gzip.compress(features))
    target = tmp_path / "pbmc.cpx"
    cytoplex.convert(source, target, layer="counts", layout="folder")
    return target


def test_estimates_read_nothing(store: Path) -> None:
    atlas = _cytoplex.scan(store)
    plans = [
        atlas,
        atlas.with_default_layer("counts"),
        atlas.filter(feature_column("feature_type") == "Gene Expression"),
        atlas.with_default_layer("counts").filter(
            col("AAAC-1", layer="counts") > 0, axis="features"
        ),
    ]
    shutil.rmtree(store)  # estimate() reads nothing
    # The filter on a cell's values makes a statistics pass and keeps 8 bytes per feature;
    # its two passes read the store once, holding it (task 12.10): the 3 entries and
    # their indices, 8 bytes a cell of `indptr` and of position, 1 block.
    held = 3 * 8 + 2 * 8 + 512 + 2 * 8
    expected = [
        (0, _peak(_RESIDENT)),
        (0, _peak(_RESIDENT)),
        (0, _peak(_RESIDENT)),
        (held, _peak(_RESIDENT + 3 * 8 + held)),
    ]
    for plan, (held_memory, peak) in zip(plans, expected, strict=True):
        assert plan.estimate() == {
            "passes": 1,
            "bytes_read": _PASS_BYTES,
            "peak_memory": peak,
            "held_memory": held_memory,
            # `to_anndata()`: the layer, both tables and the two indexes of pandas.
            "result_memory": _RESULT,
            "passes_saved": 1 if held_memory else 0,
            "device": "cpu",
        }


def test_estimate_types(store: Path) -> None:
    estimate = _cytoplex.scan(store).estimate()
    assert list(estimate) == [
        "passes",
        "bytes_read",
        "peak_memory",
        "held_memory",
        "result_memory",
        "passes_saved",
        "device",
    ]
    assert all(
        type(estimate[key]) is int
        for key in (
            "passes",
            "bytes_read",
            "peak_memory",
            "held_memory",
            "result_memory",
            "passes_saved",
        )
    )
    # A new dict each call.
    assert estimate is not _cytoplex.scan(store).estimate()


def test_pca_holds_its_input(store: Path) -> None:
    """Task 5.12: ``pca`` holds its input; ``explain()`` and ``estimate()`` say so."""
    atlas = _cytoplex.scan(store).log1p(layer="counts", into="log1p")
    plan = atlas.pca(layer="log1p", into="X_pca", n_components=2, seed=0)
    shutil.rmtree(store)  # estimate() and explain() read nothing
    pca_line = next(
        line for line in plan.explain().splitlines() if line.lstrip().startswith("#")
    )
    assert pca_line.endswith("input held]"), pca_line
    nodes = plan.explain(format="json")["optimized"]["nodes"]
    # The scan holds the store too (task 12.10): the plan passes over it twice.
    assert [node["holds_input"] for node in nodes] == [True, False, True]
    estimate = plan.estimate()
    # PCA's: the 3 `float32` entries and `u32` indices, 2 cells (16 bytes each), 1
    # block; the store's: the same entries, 8 bytes a cell twice, 1 block.
    assert estimate["held_memory"] == (3 * 8 + 2 * 16 + 512) + (
        3 * 8 + 2 * 8 + 512 + 2 * 8
    )
    # At most 32 statistics passes (issue #1), read once, and one final pass for the layers: the held
    # store reads the store once for both.
    assert estimate["passes_saved"] == 32
    assert estimate["passes"] == 1
    assert atlas.estimate()["held_memory"] == 0


def test_threads_estimate_a_run(store: Path) -> None:
    """Task 5.14: ``threads`` estimates a run on that many threads."""
    atlas = _cytoplex.scan(store)
    shutil.rmtree(store)  # estimate() reads nothing
    assert atlas.estimate(threads=2) == atlas.estimate()
    one, many = atlas.estimate(threads=1), atlas.estimate(threads=10)
    # The same passes and bytes; the blocks in flight change only the peak.
    assert {key: one[key] for key in ("passes", "bytes_read")} == {
        key: many[key] for key in ("passes", "bytes_read")
    }
    with pytest.raises(cytoplex.PlanError) as raised:
        atlas.estimate(threads=0)
    assert raised.value.code == "CP-E215"
