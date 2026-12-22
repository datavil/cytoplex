"""Whole workflows against scanpy, in several valid orders, checked at every step.

Each workflow chains the steps of :class:`parity.side_by_side.SideBySide`, so the
cells, features, matrix and columns are compared after each of them, up to the clusters
and the ranked genes. They run on synthetic counts with strong batch effects, values
that are not integers, and nearly dense counts (:mod:`parity.matrices`). The README's
workflow on pbmc3k is ``test_readme.py``; scanpy's clustering tutorial is
``test_clustering_tutorial.py``.
"""

from collections.abc import Callable
from pathlib import Path

import cytoplex
import pytest

pytest.importorskip("scanpy")

from parity.matrices import MatrixName
from parity.side_by_side import SideBySide

N_COMPONENTS = 5


def _log_normalized(both: SideBySide) -> None:
    both.filter_cells(min_genes=5)
    both.filter_genes(min_cells=3)
    both.normalize_total(1e4)
    both.log1p()
    both.highly_variable_genes("seurat", both.adata.n_vars // 2)
    both.keep_highly_variable()
    both.pca(N_COMPONENTS)
    both.neighbors(10)
    both.leiden(1.0)
    both.rank_genes_groups("group", "wilcoxon")


def _scaled(both: SideBySide) -> None:
    both.filter_genes(min_cells=3)
    both.filter_cells(min_counts=5)
    both.normalize_total(1e4)
    both.log1p()
    both.highly_variable_genes("cell_ranger", both.adata.n_vars // 2)
    both.keep_highly_variable()
    both.scale()
    both.pca(N_COMPONENTS)
    both.neighbors(15)
    both.leiden(0.5)
    both.rank_genes_groups("group", "t-test")


def _normalized_before_the_feature_filter(both: SideBySide) -> None:
    both.filter_cells(min_genes=1)
    both.normalize_total(1e4)
    both.filter_genes(min_cells=5)
    both.log1p()
    both.highly_variable_genes("seurat", None, "batch")
    both.keep_highly_variable()
    both.scale(zero_center=False, max_value=None)
    both.pca(N_COMPONENTS)


def _normalized_again_after_the_selection(both: SideBySide) -> None:
    both.filter_genes(min_cells=3)
    both.normalize_total(1e4)
    both.log1p()
    both.highly_variable_genes("cell_ranger", both.adata.n_vars // 2, "batch")
    both.keep_highly_variable()
    both.filter_cells(min_genes=3)
    both.normalize_total(100.0)
    both.pca(N_COMPONENTS)


def _one_batch_after_the_log(both: SideBySide) -> None:
    both.normalize_total(1e4)
    both.log1p()
    both.keep_cells("batch", "b0")
    both.filter_genes(min_cells=3)
    both.highly_variable_genes("seurat", both.adata.n_vars // 2)
    both.scale()
    both.rank_genes_groups("group", "wilcoxon", tie_correct=True)


def _pseudobulk(both: SideBySide) -> None:
    both.filter_genes(min_cells=3)
    both.aggregate(["batch", "group"], "sum")
    both.normalize_total(1e6)
    both.log1p()
    both.filter_genes(min_cells=2)
    both.highly_variable_genes("seurat", both.adata.n_vars // 2)
    both.pca(2)


def _group_means_of_the_log(both: SideBySide) -> None:
    both.normalize_total(None)
    both.log1p()
    both.aggregate(["group"], "mean")
    both.filter_genes(min_cells=1)
    both.scale(max_value=None)


def _sums_of_sums(both: SideBySide) -> None:
    both.aggregate(["batch", "group"], "sum")
    both.aggregate(["batch"], "sum")
    both.normalize_total(1e4)


WORKFLOWS = [
    _log_normalized,
    _scaled,
    _normalized_before_the_feature_filter,
    _normalized_again_after_the_selection,
    _one_batch_after_the_log,
    _pseudobulk,
    _group_means_of_the_log,
    _sums_of_sums,
]


@pytest.mark.parametrize("workflow", WORKFLOWS)
@pytest.mark.parametrize("name", ["batches", "fractional", "dense"])
def test_workflow(
    tmp_path: Path, name: MatrixName, workflow: Callable[[SideBySide], None]
) -> None:
    workflow(SideBySide.of(name, tmp_path))


def test_counts_ranked_before_normalising(tmp_path: Path) -> None:
    # `seurat_v3` reads the counts; the flags are used on the log-normalised matrix.
    both = SideBySide.of("dense", tmp_path)
    both.filter_genes(min_cells=3)
    both.highly_variable_genes("seurat_v3", both.adata.n_vars // 3)
    both.normalize_total(None)
    both.log1p()
    both.keep_highly_variable()
    both.pca(N_COMPONENTS)
    both.neighbors(10, "cosine")
    both.leiden(1.0)
    both.rank_genes_groups("batch", "t-test")


def test_a_store_written_and_scanned_between_the_steps(tmp_path: Path) -> None:
    both = SideBySide.of("batches", tmp_path)

    def write_and_scan(name: str) -> None:
        both.atlas.sink_zarr(tmp_path / name)
        both.atlas = cytoplex.scan(tmp_path / name).with_default_layer(both.layer)

    both.filter_cells(min_genes=3)
    write_and_scan("filtered.cpx")
    both.normalize_total(1e4)
    both.log1p()
    both.filter_genes(min_cells=3)
    write_and_scan("log.cpx")
    both.highly_variable_genes("seurat", both.adata.n_vars // 2)
    write_and_scan("features.cpx")
    both.keep_highly_variable()
    both.pca(N_COMPONENTS)
    write_and_scan("pca.cpx")
    both.neighbors(12)
    write_and_scan("graph.cpx")
    both.leiden(1.0)
    both.rank_genes_groups("group", "t-test")
