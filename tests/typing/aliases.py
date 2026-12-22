"""Static checks of the short aliases (task 7.11), run by ``uv run pyright``.

Never executed. Each alias must type exactly as its original: the same generic return
type, the same accepted and rejected arguments. Each line marked
``# pyright: ignore[rule]`` must be a type error (``reportUnnecessaryTypeIgnoreComment``
is on for this file), every other line must type-check.
"""
# pyright: reportUnnecessaryTypeIgnoreComment=error
# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false

from typing import assert_type

from cytoplex import cell_col, cell_column, gene_col, gene_column
from cytoplex._cytoplex import Atlas, CellExpr, GeneExpr
from cytoplex.dtypes import Boolean, Unknown


def accepted(atlas: Atlas) -> None:
    assert_type(cell_col("n_features"), CellExpr[Unknown])
    assert_type(gene_col("symbol"), GeneExpr[Unknown])
    assert_type(cell_col("n_features") > 200, CellExpr[Boolean])
    assert_type(gene_col("symbol").str.starts_with("MT-"), GeneExpr[Boolean])
    assert_type(cell_col("a") & cell_column("b"), CellExpr[Boolean])
    assert_type(atlas.filter(gene_col("highly_variable")), Atlas)
    assert_type(atlas.hvg(), Atlas)
    assert_type(atlas.agg("cluster"), Atlas)
    assert_type(atlas.agg(["sample", "cluster"], layer="counts", how="mean"), Atlas)
    assert_type(
        atlas.hvg(layer="log1p", flavor="seurat_v3", n_top_genes=10, batch_key="b"),
        Atlas,
    )


def rejected(atlas: Atlas) -> None:
    _ = cell_col("a") & gene_col("b")  # pyright: ignore[reportOperatorIssue]
    _ = cell_col(name="a")  # pyright: ignore[reportCallIssue]
    _ = gene_column("a") | cell_col("b")  # pyright: ignore[reportOperatorIssue]
    _ = atlas.hvg(flavor="pearson")  # pyright: ignore[reportArgumentType]
    _ = atlas.hvg("log1p")  # pyright: ignore[reportCallIssue]
    _ = atlas.agg("cluster", how="median")  # pyright: ignore[reportArgumentType]
    _ = atlas.agg("cluster", "counts")  # pyright: ignore[reportCallIssue]
    _ = atlas.agg(by=1)  # pyright: ignore[reportArgumentType]
