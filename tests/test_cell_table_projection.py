"""A run decodes only the cell columns its steps read (issue 18).

``select``, ``pull``, ``pull_features`` and the steps below them read the cell table's
columns they use, never the whole table: one text column with a value per cell would
otherwise dominate them. Checked without a clock: a copy of a store has the pages of two
columns destroyed, so decoding either one fails. A read that does not use them gives what
the intact store gives; the outputs that hold every column still fail.

``cells.lazy()`` and ``features.lazy()`` of a stored table read only the columns the query
on the lazy frame uses, when it is collected.
"""

# pandas, anndata and pyarrow ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import gc
import shutil
from collections.abc import Callable
from pathlib import Path

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import (
    _cytoplex,
    cell_column,
    cell_embedding,
    col,
    feature_column,
    qc,
)
from cytoplex.errors import CytoplexError
from polars.testing import assert_frame_equal, assert_series_equal
from scipy.sparse import csr_matrix

pytest.importorskip("anndata")
pytest.importorskip("pyarrow")

import anndata
import pandas as pd
import pyarrow.parquet as pq

N_CELLS = 60
UNREAD = ("joinid", "weight")


def _break_columns(table: Path, names: tuple[str, ...]) -> None:
    """Overwrite the pages of the columns ``names`` (the footer stays as it is)."""
    metadata = pq.read_metadata(table)
    content = bytearray(table.read_bytes())
    for group in range(metadata.num_row_groups):
        for index in range(metadata.num_columns):
            chunk = metadata.row_group(group).column(index)
            if chunk.path_in_schema in names:
                start = chunk.dictionary_page_offset or chunk.data_page_offset
                size = chunk.total_compressed_size
                content[start : start + size] = b"\xff" * size
    table.write_bytes(content)


@pytest.fixture(scope="module")
def atlases(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[_cytoplex.Atlas, _cytoplex.Atlas]:
    """The same store twice: intact, and with the columns ``UNREAD`` undecodable."""
    directory = tmp_path_factory.mktemp("projection")
    generator = np.random.default_rng(0)
    cells = pd.DataFrame(
        {
            "joinid": [f"unique{i}" for i in range(N_CELLS)],
            "group": pd.Categorical(np.array(["a", "b"])[np.arange(N_CELLS) % 2]),
            "score": generator.normal(size=N_CELLS),
            "weight": generator.normal(size=N_CELLS),
        },
        index=[f"c{i}" for i in range(N_CELLS)],
    )
    counts = csr_matrix(generator.poisson(1.0, (N_CELLS, 20)).astype(np.float32))
    features = pd.DataFrame(index=[f"g{i}" for i in range(20)])
    anndata.AnnData(counts, obs=cells, var=features).write_h5ad(directory / "a.h5ad")
    cytoplex.convert(directory / "a.h5ad", directory / "intact.cpx", layout="folder")
    shutil.copytree(directory / "intact.cpx", directory / "broken.cpx")
    _break_columns(directory / "broken.cpx" / "cells.parquet", UNREAD)
    intact, broken = (
        cytoplex.scan(directory / name).with_default_layer("counts")
        for name in ("intact.cpx", "broken.cpx")
    )
    return intact, broken


def _harmony(atlas: _cytoplex.Atlas) -> pl.DataFrame:
    values = np.random.default_rng(1).normal(size=(N_CELLS, 3)).astype(np.float32)
    return (
        atlas.with_embedding("X_given", values)
        .harmony_integrate("group", "X_given", n_clusters=2, seed=0)
        .select(first=cell_embedding("X_pca_harmony", 0))
    )


READS: dict[str, Callable[[_cytoplex.Atlas], pl.DataFrame]] = {
    "select": lambda atlas: atlas.select("meta:group", "meta:score"),
    "pull": lambda atlas: atlas.pull("meta:group").to_frame(),
    "pull cell_id": lambda atlas: atlas.pull("cell_id").to_frame(),
    "pull_features": lambda atlas: atlas.pull_features(["g0", "g3"]),
    # Steps reading different columns: each gets its own, read once.
    "filters": lambda atlas: (
        atlas.filter(cell_column("group") == "a")
        .filter((cell_column("score") > -1.0) & (col("g1") >= 0.0))
        .select("meta:group", "meta:score")
    ),
    # A computed column, one replacing a stored column, and a step on both.
    "with_cells": lambda atlas: (
        atlas.with_cells(double=cell_column("score") * 2.0, score=cell_column("score"))
        .filter(cell_column("double") > cell_column("score"))
        .select("meta:double", "meta:group")
    ),
    "take_cells": lambda atlas: atlas.take_cells(["c7", "c2"]).select("meta:group"),
    "sample": lambda atlas: atlas.sample(2, by="group", seed=0).select("meta:score"),
    # The input and the group column of an outlier flag.
    "is_outlier": lambda atlas: atlas.select(
        flag=qc.is_outlier(cell_column("score"), 1.0, by="group")
    ),
    "batch_key": lambda atlas: (
        atlas.highly_variable_genes(
            flavor="seurat_v3", n_top_genes=5, batch_key="group"
        )
        .pull(feature_column("variances_norm"))
        .to_frame()
    ),
    "harmony_integrate": _harmony,
    # Outputs without a cell column, through a temporary store (issue 49).
    "features": lambda atlas: atlas.with_features(
        m=qc.feature_mean_counts(layer="counts")
    ).features.to_polars(),
    "layer": lambda atlas: pl.DataFrame(
        atlas.filter(cell_column("group") == "a")
        .select_features(["g0", "g3"])
        .layer("counts")
        .to_scipy()
        .toarray()
    ),
}


@pytest.mark.parametrize("name", READS)
def test_columns_not_read_are_not_decoded(
    atlases: tuple[_cytoplex.Atlas, _cytoplex.Atlas], name: str
) -> None:
    intact, broken = atlases
    expected = READS[name](intact)
    assert expected.height > 0
    assert_frame_equal(READS[name](broken), expected)


def test_outputs_of_every_column_still_read_them(
    atlases: tuple[_cytoplex.Atlas, _cytoplex.Atlas], tmp_path: Path
) -> None:
    intact, broken = atlases
    kept = cell_column("group") == "a"
    table = intact.filter(kept).cells.to_polars()
    assert table.columns == ["cell_id", "joinid", "group", "score", "weight"]
    assert_frame_equal(table, intact.cells.to_polars().filter(pl.col("group") == "a"))
    for read in (
        lambda: broken.select("meta:joinid"),
        lambda: broken.cells.to_polars(),
        lambda: broken.filter(kept).cells.to_polars(),
        lambda: broken.filter(kept).sink_zarr(tmp_path / "out.cpx", layout="folder"),
    ):
        with pytest.raises(CytoplexError) as caught:
            read()
        assert caught.value.code == "CP-E110"


# Queries on the lazy table that use neither column of UNREAD.
QUERIES: dict[str, Callable[[pl.LazyFrame], pl.LazyFrame]] = {
    "one column": lambda lazy: lazy.select("group"),
    "another order": lambda lazy: lazy.select("score", "cell_id"),
    "filter": lambda lazy: lazy.filter(pl.col("group") == "b").select("score"),
    "filter and head": lambda lazy: (
        lazy.filter(pl.col("score") > 0).select("cell_id").head(3)
    ),
    "slice": lambda lazy: lazy.select("cell_id", "group").slice(5, 7),
    "group_by": lambda lazy: (
        lazy.group_by("group").agg(pl.col("score").sum()).sort("group")
    ),
    "drop": lambda lazy: lazy.drop(UNREAD),
    "self join": lambda lazy: lazy.select("cell_id", "group").join(
        lazy.select("cell_id", "score"), on="cell_id", maintain_order="left"
    ),
}


@pytest.mark.parametrize("name", QUERIES)
def test_lazy_table_reads_the_columns_of_the_query(
    atlases: tuple[_cytoplex.Atlas, _cytoplex.Atlas], name: str
) -> None:
    intact, broken = atlases
    expected = QUERIES[name](intact.cells.to_polars().lazy()).collect()
    assert expected.height > 0
    assert_frame_equal(QUERIES[name](intact.cells.lazy()).collect(), expected)
    assert_frame_equal(QUERIES[name](broken.cells.lazy()).collect(), expected)


def test_lazy_table_is_the_whole_table(
    atlases: tuple[_cytoplex.Atlas, _cytoplex.Atlas],
) -> None:
    intact, broken = atlases
    for table in (intact.cells, intact.features):
        frame = table.to_polars()
        # The dtypes, with the categories of an Enum column, need no rows.
        assert table.lazy().collect_schema() == frame.schema
        assert_frame_equal(table.lazy().collect(), frame)
        assert table.lazy().select(pl.len()).collect().item() == frame.height
    assert broken.cells.lazy().collect_schema() == intact.cells.to_polars().schema
    for query in (broken.cells.lazy(), broken.cells.lazy().select("joinid")):
        with pytest.raises(CytoplexError) as caught:
            query.collect()
        assert caught.value.code == "CP-E110"


def test_lazy_features_read_the_columns_of_the_query(tmp_path: Path) -> None:
    store, broken = tmp_path / "intact.cpx", tmp_path / "broken.cpx"
    _write_store(store, ["a", "b"], [1.0, 2.0])
    shutil.copytree(store, broken)
    _break_columns(broken / "features.parquet", ("note",))
    lazy = cytoplex.scan(broken).features.lazy()
    assert_frame_equal(
        lazy.select("feature_id").collect(),
        cytoplex.scan(store).features.to_polars().select("feature_id"),
    )


def test_lazy_table_of_a_collected_atlas_keeps_its_store(
    atlases: tuple[_cytoplex.Atlas, _cytoplex.Atlas],
) -> None:
    intact, _ = atlases
    kept = intact.filter(cell_column("group") == "a")
    # The collected Atlas is gone when the query runs.
    lazy = kept.collect().cells.lazy()
    gc.collect()
    assert_frame_equal(lazy.collect(), kept.cells.to_polars())


def _write_store(path: Path, groups: list[str], scores: list[float]) -> None:
    cells = pd.DataFrame(
        {"group": pd.Categorical(groups), "score": scores},
        index=[f"c{i}" for i in range(len(groups))],
    )
    counts = csr_matrix(np.ones((len(groups), 2), dtype=np.float32))
    features = pd.DataFrame({"note": ["n0", "n1"]}, index=["g0", "g1"])
    h5ad = path.with_suffix(".h5ad")
    anndata.AnnData(counts, obs=cells, var=features).write_h5ad(h5ad)
    cytoplex.convert(h5ad, path, overwrite=True, layout="folder")


@pytest.mark.parametrize(
    "groups",
    [
        pytest.param(["a", "b", "a"], id="another schema"),
        # The same schema.json: only the categories in the table differ.
        pytest.param(["a", "z"], id="other categories"),
    ],
)
def test_lazy_table_of_a_replaced_store_is_refused(
    tmp_path: Path, groups: list[str]
) -> None:
    path = tmp_path / "a.cpx"
    _write_store(path, ["a", "b"], [1.0, 2.0])
    lazy = cytoplex.scan(path).cells.lazy()
    _write_store(path, groups, [1.0] * len(groups))
    with pytest.raises(CytoplexError) as caught:
        lazy.select("group").collect()
    assert caught.value.code == "CP-E127"


def test_lazy_table_checks_its_arguments_when_called(
    atlases: tuple[_cytoplex.Atlas, _cytoplex.Atlas],
) -> None:
    intact, _ = atlases
    with pytest.raises(CytoplexError) as caught:
        intact.cells.lazy(memory_limit=1)
    assert caught.value.code == "CP-E401"
    with pytest.raises(CytoplexError) as caught:
        intact.cells.lazy(threads=0)
    assert caught.value.code == "CP-E215"


LAZY_QUERIES: dict[str, Callable[[pl.LazyFrame], pl.LazyFrame]] = {
    "head, filter": lambda table: table.head(20).filter(pl.col("group") == "b"),
    "filter, head": lambda table: table.filter(pl.col("group") == "b").head(20),
    "slice, filter": lambda table: table.slice(5, 20).filter(pl.col("score") > 0),
    "head, filter, select": lambda table: (
        table.head(20).filter(pl.col("group") == "b").select("score")
    ),
    "filter, tail": lambda table: table.filter(pl.col("score") > 0).tail(3),
}


@pytest.mark.parametrize("query", LAZY_QUERIES)
def test_a_lazy_query_gives_the_rows_of_the_same_query_on_the_table(
    atlases: tuple[_cytoplex.Atlas, _cytoplex.Atlas], query: str
) -> None:
    # Polars pushes the first rows and the filter to the source in one call: the rows are
    # counted before the filter.
    cells = atlases[0].cells
    run = LAZY_QUERIES[query]
    assert_frame_equal(
        run(cells.lazy()).collect(), run(cells.to_polars().lazy()).collect()
    )


def test_a_text_column_with_a_value_per_cell(tmp_path: Path) -> None:
    """Issue 33: read back unchanged over several cell blocks, handed over in one chunk."""
    n_cells = 3 * 4096 + 5
    names = np.random.default_rng(0).permutation([f"id{i}" for i in range(n_cells)])
    cells = pd.DataFrame(
        {"joinid": names, "number": np.arange(n_cells)},
        index=[f"c{i}" for i in range(n_cells)],
    )
    counts = csr_matrix(np.ones((n_cells, 1), np.float32))
    features = pd.DataFrame(index=["g0"])
    anndata.AnnData(counts, obs=cells, var=features).write_h5ad(tmp_path / "a.h5ad")
    cytoplex.convert(tmp_path / "a.h5ad", tmp_path / "a.cpx", layout="folder")
    atlas = cytoplex.scan(tmp_path / "a.cpx")
    expected = pl.Series("joinid", names.tolist(), dtype=pl.Enum(sorted(names)))

    table = atlas.cells.to_polars()
    assert table.columns == ["cell_id", "joinid", "number"]
    assert_series_equal(table["joinid"], expected)
    assert_series_equal(
        pl.read_parquet(tmp_path / "a.cpx" / "cells.parquet")["joinid"], expected
    )
    pulled = atlas.pull("joinid")
    assert_series_equal(pulled, expected)
    assert pulled.n_chunks() == 1
    lazy = atlas.cells.lazy().select("joinid").collect()
    assert_series_equal(lazy["joinid"], expected)
    few = atlas.filter(cell_column("number") >= n_cells - 3).cells.to_polars()["joinid"]
    assert_series_equal(few, expected[-3:])
