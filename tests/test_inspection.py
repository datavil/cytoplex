"""Task 8.3: ``schema()``, ``peek(n)``, ``features()``, ``estimate()`` and
``explain()`` read metadata only.

Done when: the I/O counter shows zero matrix-tile reads for each call. Two checks.
The executor test ``crates/cytoplex-exec/tests/it/inspection.rs`` counts every key
``peek``'s run reads through the storage: none under ``layers/``, ``embeddings/`` or
``graphs/``. Here, at the Python surface, the store's ``layers``, ``embeddings`` and
``graphs`` folders are deleted before the calls, so no matrix tile exists to be read,
and every call still gives what it gave on the whole store (a call that does read
the matrix then fails, which shows the deletion is felt).

``Atlas.schema()`` and ``Atlas.peek(n)`` are new with this task: the plan's output
schema as a dict, and the first ``n`` rows of its cell table from the store's tables
alone (``CP-E219`` when the cell table needs the matrix).
"""

import shutil
from pathlib import Path

import cytoplex
import polars as pl
import pytest
from cytoplex import _cytoplex, cell_column, feature_column
from cytoplex.errors import CytoplexError, PlanError, StaleColumnError
from cytoplex.qc import total_counts
from fixtures.celltypist_models import model_bytes
from fixtures.label_references import write_reference

N_CELLS = 30
N_FEATURES = 8


def _count(cell: int, feature: int) -> int:
    """The count of ``feature`` in ``cell``; 0 for most pairs."""
    return (cell * 7 + feature * 3) % 11 if (cell + 2 * feature) % 3 == 0 else 0


@pytest.fixture
def store(tmp_path: Path) -> Path:
    """A store with three layers, two cell columns, an embedding and two graphs."""
    source = tmp_path / "source"
    source.mkdir()
    entries = [
        f"{feature + 1} {cell + 1} {_count(cell, feature)}"
        for cell in range(N_CELLS)
        for feature in range(N_FEATURES)
        if _count(cell, feature) > 0
    ]
    (source / "matrix.mtx").write_text(
        "%%MatrixMarket matrix coordinate integer general\n"
        f"{N_FEATURES} {N_CELLS} {len(entries)}\n" + "\n".join(entries) + "\n"
    )
    (source / "barcodes.tsv").write_text(
        "".join(f"cell_{cell:02d}\n" for cell in range(N_CELLS))
    )
    (source / "features.tsv").write_text(
        "".join(
            f"ENSG{feature:02d}\tSYM{feature}\tGene Expression\n"
            for feature in range(N_FEATURES)
        )
    )
    raw = tmp_path / "raw.cpx"
    cytoplex.convert(source, raw, layer="counts", layout="folder")
    target = tmp_path / "analysed.cpx"
    (
        cytoplex.scan(raw)
        .with_default_layer("counts")
        .with_cells(depth=total_counts(), deep=total_counts() >= 10)
        .normalize_total(1e4, into="norm")
        .log1p(layer="norm", into="log1p")
        .pca(layer="log1p", into="X_pca", n_components=2, seed=0)
        .neighbors("X_pca", n_neighbors=3)
        .sink_zarr(target, layout="folder")
    )
    return target


def _plans(atlas: _cytoplex.Atlas) -> list[_cytoplex.Atlas]:
    """Plans whose cell table needs metadata only: a scan, metadata steps, and steps
    on the matrix that change no cell column."""
    deep = atlas.filter(cell_column("deep")).with_cells(
        twice=cell_column("depth") * 2, shallow=~cell_column("deep")
    )
    return [
        atlas,
        deep,
        deep.take_cells(deep.peek(9)["cell_id"].to_list()[1:]),
        deep.filter(feature_column("symbol") != "SYM3"),
        atlas.with_default_layer("counts")
        .normalize_total(1e4, into="again")
        .scale(layer="log1p", into="scaled")
        .pca(layer="log1p", into="X_other", n_components=2, seed=1)
        .neighbors("X_other", n_neighbors=3, into="other")
        .filter(cell_column("depth") > 0),
    ]


def _inspect(atlas: _cytoplex.Atlas) -> list[object]:
    """What every inspection call gives."""
    return [
        atlas.schema(),
        atlas.peek(4).to_dict(as_series=False),
        atlas.peek(4).schema,
        atlas.names().rows(),
        atlas.estimate(),
        atlas.explain(),
        atlas.explain(format="json"),
        repr(atlas),
    ]


def test_inspection_reads_no_matrix_data(store: Path) -> None:
    built = _plans(cytoplex.scan(store))
    whole = [_inspect(atlas) for atlas in built]
    assert len(whole[0][1]["cell_id"]) == 4  # type: ignore[index]

    for member in ("layers", "embeddings", "graphs"):
        assert any((store / member).iterdir()), member
        shutil.rmtree(store / member)

    # Plans built before and after the matrix data went answer the same.
    assert [_inspect(atlas) for atlas in built] == whole
    assert [_inspect(atlas) for atlas in _plans(cytoplex.scan(store))] == whole

    # The deletion is felt: what reads the matrix now fails.
    atlas = cytoplex.scan(store)
    with pytest.raises(CytoplexError):
        atlas.pull(total_counts(layer="counts"))
    with pytest.raises(CytoplexError):
        atlas.embedding("X_pca").to_numpy()


def test_peek_is_the_head_of_the_cell_table(store: Path) -> None:
    for atlas in _plans(cytoplex.scan(store)):
        table = atlas.cells.to_polars()
        assert table.height > 6
        for n in (0, 1, 6, table.height, table.height + 5):
            peeked = atlas.peek(n)
            assert isinstance(peeked, pl.DataFrame)
            assert peeked.columns == table.columns
            expected = table.head(n)
            assert peeked.height == min(n, table.height)
            assert peeked.to_dict(as_series=False) == expected.to_dict(as_series=False)
            if n > 0:
                assert peeked.schema == expected.schema
        assert atlas.peek().equals(atlas.peek(5))
        assert atlas.peek().height == 5


def test_peek_of_a_plan_keeping_no_cell(store: Path) -> None:
    atlas = cytoplex.scan(store).filter(cell_column("depth") < 0)
    peeked = atlas.peek(3)
    assert peeked.height == 0
    assert peeked.columns == ["cell_id", "depth", "deep"]


def test_peek_leaves_out_a_stale_column_as_the_cell_table_does(store: Path) -> None:
    # `depth` and `deep` record their layer (lineage); a feature filter makes them
    # stale, so a sink and `cells.to_polars()` drop them and `select` refuses them
    # (CP-E301).
    atlas = cytoplex.scan(store).filter(feature_column("symbol") != "SYM3")
    fresh = atlas.with_cells(batch=cell_column("cell_id") != "cell_00")
    assert atlas.peek(2).columns == atlas.cells.to_polars().columns == ["cell_id"]
    assert fresh.peek(2).columns == fresh.cells.to_polars().columns
    assert fresh.peek(2).rows() == [("cell_00", False), ("cell_01", True)]
    with pytest.raises(StaleColumnError):
        atlas.select("depth")


def test_peek_keeps_the_checks_a_run_makes_at_its_end(store: Path) -> None:
    # `take_cells` of a cell that an earlier filter removed is known only when the
    # run ends (CP-E210): `peek` must not answer for a plan that cannot run.
    atlas = cytoplex.scan(store)
    deep = atlas.filter(cell_column("deep"))
    kept = deep.cell_ids().to_list()
    gone = [cell for cell in atlas.cell_ids().to_list() if cell not in kept]
    plan = deep.take_cells([*kept[:3], gone[-1]])
    with pytest.raises(CytoplexError) as collected:
        plan.cells.to_polars()
    with pytest.raises(CytoplexError) as peeked:
        plan.peek(1)
    assert peeked.value.code == collected.value.code == "CP-E210"


def test_peek_returns_a_copy(store: Path) -> None:
    atlas = cytoplex.scan(store)
    first = atlas.peek(2)
    first = first.with_columns(pl.lit(0.0).alias("depth"))
    assert atlas.peek(2)["depth"].to_list() != [0.0, 0.0]


def test_peek_after_collect(store: Path) -> None:
    collected = (
        cytoplex.scan(store)
        .filter(cell_column("deep"))
        .with_cells(total=total_counts(layer="counts"))
        .collect()
    )
    peeked = collected.peek(3)
    assert peeked.columns == ["cell_id", "depth", "deep", "total"]
    assert peeked["total"].to_list() == peeked["depth"].to_list()
    assert peeked["deep"].to_list() == [True, True, True]


@pytest.mark.parametrize(
    ("step", "member"),
    [
        ("with_cells", "layer:counts"),
        ("filter_cells", "layer:log1p"),
        ("with_cells", "embedding:X_pca"),
        ("leiden", "graph:connectivities"),
        ("scrublet", "layer:counts"),
        ("score_genes", "layer:counts"),
        ("annotate_cell_types", "layer:counts"),
        ("transfer_labels", "layer:log1p"),
        ("with_cells", "layer:fresh"),
    ],
)
def test_peek_refuses_a_cell_table_that_needs_the_matrix(
    store: Path, step: str, member: str
) -> None:
    atlas = cytoplex.scan(store)
    model = store.parent / "model.pkl"
    model.write_bytes(model_bytes(["A", "B"], ["ENSG01"], [[1.0]], [0.0]))
    plans = {
        ("with_cells", "layer:counts"): atlas.with_cells(
            total=total_counts(layer="counts")
        ),
        ("filter_cells", "layer:log1p"): atlas.filter(
            cytoplex.col("ENSG01", layer="log1p") > 0
        ).filter(cell_column("deep")),
        ("with_cells", "embedding:X_pca"): atlas.with_cells(
            first=cytoplex.cell_embedding("X_pca", 0)
        ),
        ("leiden", "graph:connectivities"): atlas.leiden(seed=0, into="cluster"),
        ("scrublet", "layer:counts"): atlas.scrublet(layer="counts", seed=0),
        ("score_genes", "layer:counts"): atlas.score_genes(
            ["ENSG01"], layer="counts", seed=0
        ),
        ("annotate_cell_types", "layer:counts"): atlas.annotate_cell_types(
            model, layer="counts"
        ),
        ("transfer_labels", "layer:log1p"): atlas.transfer_labels(
            write_reference(store.parent / f"{step}.cpx"),
            "cell_type",
            layer="log1p",
            n_neighbors=2,
            embedding_into="X_new",
        ),
        ("with_cells", "layer:fresh"): atlas.log1p(
            layer="counts", into="fresh"
        ).with_cells(total=total_counts(layer="fresh")),
    }
    plan = plans[(step, member)]
    with pytest.raises(PlanError) as raised:
        plan.peek()
    error = raised.value
    assert error.code == "CP-E219"
    assert isinstance(error, ValueError)
    text = str(error)
    assert f"needs '{member}', which '{step}' reads" in text
    assert "cells.to_polars()" in text
    assert f"before '{step}'" in text
    # The same plan still inspects, and the plan before the step still peeks.
    assert plan.schema()["cells"]["columns"]
    assert atlas.peek(1).height == 1


@pytest.mark.parametrize("n", [-1, True, 1.5, "3", 2**64])
def test_peek_refuses_an_n_that_is_not_a_count(store: Path, n: object) -> None:
    with pytest.raises(PlanError) as raised:
        cytoplex.scan(store).peek(n)  # type: ignore[arg-type]
    assert raised.value.code == "CP-E215"
    assert "peek(..., n=" in str(raised.value)
    assert "an int of 0 or more" in str(raised.value)


def test_schema_of_a_scan_is_the_store_schema(store: Path) -> None:
    schema = cytoplex.scan(store).schema()
    assert schema["n_cells"] == N_CELLS
    assert schema["n_features"] == N_FEATURES
    assert set(schema["tiling"]) == {"cell_block_size", "feature_block_size"}
    atlas = cytoplex.scan(store)
    assert schema["cells"] == atlas.cells.schema()
    assert schema["features"] == atlas.features.schema()
    assert [column["name"] for column in schema["cells"]["columns"]] == [
        "cell_id",
        "depth",
        "deep",
    ]
    assert schema["layers"] == [
        atlas.layer(name).schema() for name in ("counts", "log1p", "norm")
    ]
    assert schema["embeddings"] == [
        atlas.embedding(name).schema() for name in ("X_pca", "X_pca_loadings")
    ]
    assert schema["graphs"] == [
        atlas.graph(name).schema() for name in ("connectivities", "distances")
    ]
    assert schema["modalities"] == []
    assert list(schema) == [
        "n_cells",
        "n_features",
        "tiling",
        "default_layer",
        "cells",
        "features",
        "layers",
        "embeddings",
        "graphs",
        "images",
        "modalities",
    ]


def test_default_layer(store: Path) -> None:
    """Issue 48: the layer ``with_default_layer`` set, whatever the steps write."""
    atlas = cytoplex.scan(store)
    # The store was written by a plan that set it (issue 80).
    assert atlas.default_layer == "counts"
    assert atlas.schema()["default_layer"] == "counts"
    plan = atlas.with_default_layer("counts").log1p(into="fresh")
    for found in (plan, cytoplex.from_json(plan.to_json()), plan.collect()):
        assert found.default_layer == "counts"
        assert found.schema()["default_layer"] == "counts"
    assert plan.with_default_layer("fresh").default_layer == "fresh"
    assert plan.default_layer == "counts"


def test_schema_follows_the_plan(store: Path) -> None:
    atlas = cytoplex.scan(store)
    plan = (
        atlas.filter(cell_column("deep"))
        .with_cells(twice=cell_column("depth") * 2)
        .log1p(layer="counts", into="fresh")
        .pca(layer="fresh", into="X_fresh", n_components=2, seed=0)
    )
    schema = plan.schema()
    assert schema["n_cells"] is None
    assert schema["n_features"] == N_FEATURES
    assert schema["cells"]["columns"][-1] == {"name": "twice", "dtype": "Float64"}
    assert [layer["name"] for layer in schema["layers"]][-1] == "fresh"
    assert "X_fresh" in [embedding["name"] for embedding in schema["embeddings"]]
    features = atlas.filter(feature_column("symbol") != "SYM3").schema()
    assert (features["n_cells"], features["n_features"]) == (N_CELLS, None)
    selected = atlas.select_features(["ENSG01", "ENSG05"]).schema()
    assert selected["n_features"] == 2
    # The earlier plan is unchanged (R2), and each call gives a new dict.
    assert atlas.schema()["n_cells"] == N_CELLS
    schema["layers"].clear()
    schema["cells"]["columns"].clear()
    assert plan.schema()["layers"] and plan.schema()["cells"]["columns"]
