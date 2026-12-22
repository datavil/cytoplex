"""Issue #21: ``join_cells`` and ``join_features`` add columns computed outside cytoplex.

A left join by ID: the axis keeps its cells and order, a cell the frame does not have gets
null, an ID the store does not have is ignored. The results are compared with Polars' own
left join. The joined columns work with the rest of a plan: filters before and after,
aggregates, marker genes, a store's ``provenance()`` (also after ``collect()`` and
``aggregate()``), the plan JSON, ``memory_limit`` and any number of threads.
"""

import datetime
import json
from collections.abc import Callable
from pathlib import Path

import cytoplex
import polars as pl
import pytest
from cytoplex import Atlas, cell_column, feature_column, from_json, qc, scan
from cytoplex.errors import ExpressionError, MemoryLimitError, PlanError
from fixtures.registry import load_fixture
from polars.testing import assert_frame_equal

pytest.importorskip("anndata")

from fixtures.interop import to_anndata


@pytest.fixture
def store(tmp_path: Path) -> Path:
    """The synthetic fixture as a store."""
    source = tmp_path / "source.h5ad"
    to_anndata(load_fixture("synthetic")).write_h5ad(source)
    target = tmp_path / "store.cpx"
    cytoplex.convert(source, target, layout="folder")
    return target


def _labels(atlas: Atlas) -> pl.DataFrame:
    """Labels for two of three cells, in reverse order, and one for an unknown cell."""
    ids = [cell for at, cell in enumerate(atlas.cell_ids()) if at % 3 != 1][::-1]
    rows = range(len(ids) + 1)
    return pl.DataFrame(
        {
            "barcode": [*ids, "nobody"],
            "cell_type": [["T cell", "B cell", None][at % 3] for at in rows],
            "doublet_score": [at / 7 for at in rows],
            "rank": pl.Series([at % 100 for at in rows], dtype=pl.Int8),
            "kept": [at % 2 == 0 for at in rows],
        }
    )


def _files(root: Path) -> dict[str, bytes]:
    """Every file below ``root``; ``provenance.json`` without ``run``."""
    found = {
        str(p.relative_to(root)): p.read_bytes() for p in root.rglob("*") if p.is_file()
    }
    provenance = json.loads(found["provenance.json"])
    del provenance["run"]
    found["provenance.json"] = json.dumps(provenance).encode()
    return found


def test_a_join_is_polars_left_join(store: Path) -> None:
    atlas = scan(store)
    labels = _labels(atlas)
    joined = atlas.join_cells(labels, on="barcode")
    assert joined.cell_ids().to_list() == atlas.cell_ids().to_list()
    names = ["cell_type", "doublet_score", "rank", "kept"]
    found = joined.cells.to_polars().select("cell_id", *names)
    expected = pl.DataFrame({"cell_id": atlas.cell_ids()}).join(
        labels, left_on="cell_id", right_on="barcode", how="left", maintain_order="left"
    )
    assert_frame_equal(found.cast({"cell_type": pl.String}), expected)
    # Text is an Enum with sorted categories, as a store holds it.
    assert found["cell_type"].dtype == pl.Enum(["B cell", "T cell"])
    assert found["cell_type"].null_count() > 0


def test_features_join_by_id(store: Path) -> None:
    atlas = scan(store)
    features = atlas.features.to_polars()["feature_id"].to_list()
    frame = pl.DataFrame(
        {"feature": [features[2], features[0], "none"], "weight": [2.5, 0.5, 9.0]}
    )
    joined = atlas.join_features(frame, on="feature")
    weights = joined.features.to_polars()["weight"].to_list()
    assert weights == [0.5, None, 2.5] + [None] * (len(features) - 3)
    kept = joined.filter(feature_column("weight") > 1).features.to_polars()
    assert kept["feature_id"].to_list() == [features[2]]
    # Every feature of the frame was removed before the join: nulls, not an error.
    others = atlas.select_features([features[3], features[1]]).join_features(
        frame, on="feature"
    )
    assert others.features.to_polars()["weight"].to_list() == [None, None]


def test_labels_land_on_their_cells_around_filters(store: Path) -> None:
    atlas = scan(store).with_default_layer("counts")
    labels = _labels(atlas)
    truth = dict(zip(labels["barcode"], labels["doublet_score"], strict=True))
    totals = atlas.with_cells(t=qc.total_counts()).cells.to_polars()["t"].to_list()
    keep = qc.total_counts() > sorted(totals)[len(totals) // 2]
    before = atlas.filter(keep).join_cells(labels, on="barcode")
    after = atlas.join_cells(labels, on="barcode").filter(keep)
    for joined in (before, after):
        found = joined.cells.to_polars()
        assert 0 < found.height < atlas.count_cells()
        assert found["doublet_score"].to_list() == [
            truth.get(c) for c in found["cell_id"]
        ]
    selected = atlas.join_cells(labels, on="barcode").filter(
        (cell_column("doublet_score") > 1) & (cell_column("cell_type") == "T cell")
    )
    expected = labels.filter(
        pl.col("doublet_score") > 1, pl.col("cell_type") == "T cell"
    )
    assert set(selected.cell_ids()) == set(expected["barcode"]) - {"nobody"}


def test_an_existing_column_is_replaced_and_missing_cells_are_null(store: Path) -> None:
    atlas = scan(store).with_cells(
        score=cell_column("cell_id") == cell_column("cell_id")
    )
    first, *rest = atlas.cell_ids()
    joined = atlas.join_cells(pl.DataFrame({"id": [first], "score": [1.5]}), on="id")
    assert joined.cells.to_polars()["score"].to_list() == [1.5] + [None] * len(rest)
    again = joined.join_cells(pl.DataFrame({"id": [first], "score": ["x"]}), on="id")
    names = again.cells.to_polars().columns
    assert names.count("score") == 1
    assert again.pull("score").to_list()[0] == "x"


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        ({"id": ["a", "a"], "x": [1, 2]}, "'a'.*more than one row"),
        ({"id": ["a", None], "x": [1, 2]}, "row 1 is null"),
        ({"other": ["a"], "x": [1]}, "on='id'.*no column of that name"),
        ({"id": [1], "x": [1]}, "Int64, and IDs are text"),
        ({"id": ["a"]}, "no column to add"),
        ({"id": ["a"], "cell_id": ["b"]}, "reserved"),
        ({"id": ["a"], "a:b": [1]}, "a:b"),
        ({"id": ["a"], "day": [datetime.date(2026, 1, 1)]}, "'day'.*dtype Date"),
        ({"id": ["a"], "many": [[1, 2]]}, "'many'.*dtype List"),
        ({"id": ["a"], "nothing": [None]}, "'nothing'.*dtype Null"),
        (
            {"id": pl.Series([], dtype=pl.String), "x": pl.Series([], dtype=pl.Int64)},
            "no row",
        ),
    ],
)
def test_bad_frames_are_refused_when_the_plan_is_built(
    store: Path, frame: dict[str, list[object]], message: str
) -> None:
    with pytest.raises(PlanError, match=message) as error:
        scan(store).join_cells(pl.DataFrame(frame), on="id")
    assert error.value.code == "CP-E215"


def test_only_a_polars_frame_is_accepted(store: Path) -> None:
    lazy = pl.DataFrame({"id": ["a"], "x": [1]}).lazy()
    with pytest.raises(ExpressionError, match=r"polars\.DataFrame") as error:
        scan(store).join_cells(lazy, on="id")  # pyright: ignore[reportArgumentType]
    assert error.value.code == "CP-E205"


def test_a_frame_that_matches_nothing_is_refused(store: Path) -> None:
    atlas = scan(store)
    ids = atlas.cell_ids()
    wrong = pl.DataFrame({"id": [f"{cell}-x" for cell in ids], "x": 1})
    joined = atlas.join_cells(wrong, on="id")
    with pytest.raises(PlanError, match=f"'{ids[0]}-x'.*'{ids[0]}'") as error:
        joined.pull("x")
    assert error.value.code == "CP-E215"
    with pytest.raises(PlanError, match="none of its IDs is a feature"):
        atlas.join_features(wrong, on="id")
    # A filter that leaves only cells without a label is fine.
    one = pl.DataFrame({"id": ids[:1], "x": [1]})
    rest = atlas.take_cells(ids[1:3].to_list()).join_cells(one, on="id")
    assert rest.pull("x").to_list() == [None, None]
    none = atlas.join_cells(_labels(atlas), on="barcode").filter(
        cell_column("rank") > 101
    )
    assert none.pull("cell_type").dtype == pl.Enum(["B cell", "T cell"])


def _joined(store: Path) -> Atlas:
    atlas = scan(store).with_default_layer("counts")
    return atlas.join_cells(_labels(atlas), on="barcode")


def _collected(store: Path) -> Atlas:
    atlas = (
        scan(store)
        .with_default_layer("counts")
        .filter(qc.total_counts() > 20)
        .collect()
    )
    return atlas.join_cells(_labels(atlas), on="barcode").filter(cell_column("kept"))


def _collected_later(store: Path) -> Atlas:
    return (
        _joined(store)
        .filter(cell_column("rank") >= 3)
        .collect()
        .with_cells(r=qc.total_counts())
    )


def _aggregated(store: Path) -> Atlas:
    groups = _joined(store).aggregate("cell_type", how="sum")
    frame = pl.DataFrame(
        {"group": ["B cell", "other"], "lineage": ["lymphoid", "none"]}
    )
    return groups.join_cells(frame, on="group")


@pytest.mark.parametrize("build", [_joined, _collected, _collected_later, _aggregated])
def test_provenance_replays_and_threads_change_nothing(
    store: Path, tmp_path: Path, build: Callable[[Path], Atlas]
) -> None:
    first, second = tmp_path / "first.cpx", tmp_path / "second.cpx"
    build(store).sink_zarr(first, threads=4, layout="folder")
    replay = scan(first).provenance()
    assert from_json(replay.to_json()).to_json() == replay.to_json()
    replay.sink_zarr(second, threads=1, layout="folder")
    assert _files(first) == _files(second)


def test_a_wrong_join_after_an_aggregate_is_refused_when_it_runs(store: Path) -> None:
    groups = _joined(store).aggregate("cell_type", how="sum")
    joined = groups.join_cells(pl.DataFrame({"id": ["t cell"], "x": [1]}), on="id")
    with pytest.raises(PlanError, match="'t cell'.*'B cell'"):
        joined.pull("x")


def test_later_steps_read_the_columns(store: Path) -> None:
    joined = _joined(store).normalize_total(1e4).log1p()
    sizes = joined.aggregate("cell_type", how="mean").count_cells()
    assert sizes == 2
    markers = (
        joined.filter(cell_column("cell_type").is_not_null())
        .rank_genes_groups("cell_type")
        .collect()
    )
    assert set(markers["group"].unique()) == {"B cell", "T cell"}
    assert "JOIN_CELLS" in joined.explain()


def test_estimate_and_memory_limit_count_the_frame(store: Path) -> None:
    atlas = scan(store)
    ids = atlas.cell_ids()
    frame = pl.DataFrame({"id": [*ids, *(f"none-{at}" for at in range(50_000))]})
    joined = atlas.join_cells(frame.with_columns(x=pl.lit(1.0)), on="id")
    plain, with_frame = (
        atlas.estimate()["peak_memory"],
        joined.estimate()["peak_memory"],
    )
    assert with_frame > plain + 50_000 * 100
    with pytest.raises(MemoryLimitError):
        joined.collect(memory_limit=plain)
