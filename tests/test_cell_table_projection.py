"""A run decodes only the cell columns its steps read (issue 18).

``select``, ``pull``, ``pull_genes`` and the steps below them read the cell table's
columns they use, never the whole table: one text column with a value per cell would
otherwise dominate them. Checked without a clock: a copy of a store has the pages of two
columns destroyed, so decoding either one fails. A read that does not use them gives what
the intact store gives; the outputs that hold every column still fail.
"""

# pandas, anndata and pyarrow ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import shutil
from collections.abc import Callable
from pathlib import Path

import anndata
import cytoplex
import numpy as np
import pandas as pd
import polars as pl
import pyarrow.parquet as pq
import pytest
from cytoplex import (
    _cytoplex,
    cell_column,
    cell_embedding,
    gene_column,
    gene_expression,
    qc,
)
from cytoplex.errors import CytoplexError
from polars.testing import assert_frame_equal
from scipy.sparse import csr_matrix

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
    genes = pd.DataFrame(index=[f"g{i}" for i in range(20)])
    anndata.AnnData(counts, obs=cells, var=genes).write_h5ad(directory / "a.h5ad")
    cytoplex.convert(directory / "a.h5ad", directory / "intact.cpx")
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
    "pull_genes": lambda atlas: atlas.pull_genes(["g0", "g3"]),
    # Steps reading different columns: each gets its own, read once.
    "filters": lambda atlas: (
        atlas.filter(cell_column("group") == "a")
        .filter((cell_column("score") > -1.0) & (gene_expression("g1") >= 0.0))
        .select("meta:group", "meta:score")
    ),
    # A computed column, one replacing a stored column, and a step on both.
    "with_cells": lambda atlas: (
        atlas.with_cells(double=cell_column("score") * 2.0, score=cell_column("score"))
        .filter(cell_column("double") > cell_column("score"))
        .select("meta:double", "meta:group")
    ),
    "take_cells": lambda atlas: atlas.take_cells(["c7", "c2"]).select("meta:group"),
    # The input and the group column of an outlier flag.
    "is_outlier": lambda atlas: atlas.select(
        flag=qc.is_outlier(cell_column("score"), 1.0, by="group")
    ),
    "batch_key": lambda atlas: (
        atlas.highly_variable_genes(
            flavor="seurat_v3", n_top_genes=5, batch_key="group"
        )
        .pull(gene_column("variances_norm"))
        .to_frame()
    ),
    "harmony_integrate": _harmony,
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
        lambda: broken.filter(kept).sink_zarr(tmp_path / "out.cpx"),
    ):
        with pytest.raises(CytoplexError) as caught:
            read()
        assert caught.value.code == "CP-E110"
