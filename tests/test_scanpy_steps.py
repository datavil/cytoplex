"""Each step against scanpy on matrices unlike the fixtures, with other parameters.

The fixtures (``synthetic``, ``pbmc3k``) are well-behaved counts, compared mostly at
scanpy's defaults. Here the same steps run on the matrices of :mod:`parity.matrices`
(very sparse with empty cells and genes, nearly dense, strong batch effects, values
that are not integers, few cells, few genes, integers, real log-normalised data), with
the parameters the fixtures do not vary. The comparisons and their tolerances are in
:mod:`parity.side_by_side`.

Left out, because the two sides are known to differ there: ``seurat_v3`` where scanpy's
loess raises (``sparse``) or the layer is not counts (``fractional``, ``pbmc68k``), and
its flagged set where genes tie at the cutoff (``deviations.md``); the neighbours of
``sparse``, where equal cells tie; the PCA of scaled data with many components.
"""

# scanpy, pandas and scipy ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
import pytest

pytest.importorskip("scanpy")

from parity.matrices import (
    COUNT_MATRICES,
    MATRIX_NAMES,
    MatrixName,
    make_matrix,
    paired,
)
from parity.side_by_side import SideBySide

if TYPE_CHECKING:
    from parity.side_by_side import HvgFlavor, TestMethod


@pytest.fixture(scope="module")
def counts(tmp_path_factory: pytest.TempPathFactory) -> dict[MatrixName, SideBySide]:
    """Both sides of every matrix (copy one before running steps on it)."""
    directory = tmp_path_factory.mktemp("matrices")
    return {name: SideBySide.of(name, directory) for name in MATRIX_NAMES}


@pytest.fixture(scope="module")
def log(counts: dict[MatrixName, SideBySide]) -> dict[MatrixName, SideBySide]:
    """The matrices after ``normalize_total(1e4)`` and ``log1p``; ``pbmc68k`` is
    log-normalised already."""
    result: dict[MatrixName, SideBySide] = {}
    for name in MATRIX_NAMES:
        result[name] = counts[name].copy()
        if name != "pbmc68k":
            result[name].normalize_total(1e4)
            result[name].log1p()
    return result


@pytest.mark.parametrize("name", MATRIX_NAMES)
def test_conversion_keeps_the_matrix(
    counts: dict[MatrixName, SideBySide], name: MatrixName
) -> None:
    counts[name].check_matrix()


# Not pbmc68k: its gene totals are float32 sums of fractions in scanpy, 1.1e-6 off.
@pytest.mark.parametrize("name", COUNT_MATRICES)
def test_quality_control(tmp_path: Path, name: MatrixName) -> None:
    adata = make_matrix(name)
    adata.var["chosen"] = np.arange(adata.n_vars) % 7 == 0
    both = SideBySide(adata, paired(adata, tmp_path / "input"))
    both.check_quality_control("chosen", top=(1, 10, 25))


@pytest.mark.parametrize("cells_first", [True, False])
@pytest.mark.parametrize("name", MATRIX_NAMES)
def test_filters_in_both_orders(
    counts: dict[MatrixName, SideBySide], name: MatrixName, cells_first: bool
) -> None:
    # Limits on an observed value, so the comparison is inclusive on both sides; the
    # second filter of the cells sees the genes that are left.
    both = counts[name].copy()
    detected = both.matrix() > 0
    min_genes = int(np.median(detected.sum(axis=1)))
    min_cells = max(int(np.median(detected.sum(axis=0))), 1)
    if cells_first:
        both.filter_cells(min_genes=min_genes)
        both.filter_genes(min_cells=min_cells)
    else:
        both.filter_genes(min_cells=min_cells)
        both.filter_cells(min_genes=min_genes)
    both.check_matrix()
    if name in ("fractional", "pbmc68k"):
        return  # scanpy sums fractions in float32: a total equal to a limit may miss it
    both.filter_cells(min_counts=float(np.median(both.matrix().sum(axis=1))))
    both.filter_genes(min_counts=float(np.median(both.matrix().sum(axis=0))))
    both.check_matrix()


@pytest.mark.parametrize("target_sum", [None, 1.0, 0.37, 1e6])
@pytest.mark.parametrize("name", MATRIX_NAMES)
def test_normalize_total_and_log1p(
    counts: dict[MatrixName, SideBySide], name: MatrixName, target_sum: float | None
) -> None:
    both = counts[name].copy()
    both.normalize_total(target_sum)
    both.log1p()


@pytest.mark.parametrize("max_value", [None, 10.0, 0.5])
@pytest.mark.parametrize("zero_center", [True, False])
@pytest.mark.parametrize("name", MATRIX_NAMES)
def test_scale(
    log: dict[MatrixName, SideBySide],
    name: MatrixName,
    zero_center: bool,
    max_value: float | None,
) -> None:
    log[name].copy().scale(zero_center=zero_center, max_value=max_value)


@pytest.mark.parametrize("batch_key", [None, "batch", "group"])
@pytest.mark.parametrize("share", [None, 0.1, 0.5, 2.0])
@pytest.mark.parametrize("flavor", ["seurat", "cell_ranger"])
@pytest.mark.parametrize("name", MATRIX_NAMES)
def test_highly_variable_genes(
    log: dict[MatrixName, SideBySide],
    name: MatrixName,
    flavor: "HvgFlavor",
    share: float | None,
    batch_key: str | None,
) -> None:
    both = log[name].copy()
    n_top_genes = None if share is None else int(share * both.adata.n_vars)
    if (name, flavor, share, batch_key) == ("narrow", "seurat", 0.5, "group"):
        pytest.skip("two genes per bin: every dispersion is 1/sqrt(2), a tie")
    if (name, flavor) == ("sparse", "cell_ranger") and batch_key != "batch":
        pytest.skip("both refuse it: repeated means give equal bin edges")
    both.highly_variable_genes(flavor, n_top_genes, batch_key)


@pytest.mark.parametrize("batch_key", [None, "batch"])
@pytest.mark.parametrize("name", ["dense", "wide"])
def test_highly_variable_genes_of_counts(
    counts: dict[MatrixName, SideBySide], name: MatrixName, batch_key: str | None
) -> None:
    both = counts[name].copy()
    both.filter_genes(min_cells=3)
    both.highly_variable_genes("seurat_v3", both.adata.n_vars // 10, batch_key)


@pytest.mark.parametrize("metric", ["euclidean", "cosine"])
@pytest.mark.parametrize(
    ("n_neighbors", "n_components"), [(2, None), (5, 3), (40, None)]
)
@pytest.mark.parametrize("name", ["dense", "fractional", "pbmc68k"])
def test_pca_and_neighbors(
    log: dict[MatrixName, SideBySide],
    name: MatrixName,
    n_neighbors: int,
    n_components: int | None,
    metric: Literal["euclidean", "cosine"],
) -> None:
    both = log[name].copy()
    both.pca(10)
    both.neighbors(n_neighbors, metric, n_components)


@pytest.mark.parametrize("name", ["dense", "batches", "wide"])
def test_pca_after_highly_variable_genes_uses_them(
    log: dict[MatrixName, SideBySide], name: MatrixName
) -> None:
    # Issue #73: with no gene argument on either side, scanpy's `mask_var` and
    # cytoplex's `features="auto"` both take `highly_variable`.
    both = log[name].copy()
    both.highly_variable_genes("seurat", both.adata.n_vars // 4)
    assert "features=feature_column('highly_variable')" in str(
        both.atlas.pca(n_components=10, seed=0)
    )
    both.pca(10, defaults=True)


@pytest.mark.parametrize("resolution", [0.05, 0.5, 2.0])
@pytest.mark.parametrize("name", ["dense", "batches", "wide", "pbmc68k"])
def test_leiden_resolutions(
    log: dict[MatrixName, SideBySide], name: MatrixName, resolution: float
) -> None:
    both = log[name].copy()
    both.pca(10)
    both.neighbors(10)
    both.leiden(resolution)


@pytest.mark.parametrize("tie_correct", [False, True])
@pytest.mark.parametrize("reference", ["rest", "g0", "g3"])
@pytest.mark.parametrize("method", ["t-test", "wilcoxon"])
@pytest.mark.parametrize("name", ["sparse", "dense", "batches", "fractional", "narrow"])
def test_rank_genes_groups(
    log: dict[MatrixName, SideBySide],
    name: MatrixName,
    method: "TestMethod",
    reference: str,
    tie_correct: bool,
) -> None:
    # The groups have 40% to 2% of the cells (a handful in the smallest).
    if method == "t-test" and tie_correct:
        pytest.skip("ties are a matter of ranks")
    log[name].copy().rank_genes_groups(
        "group", method, reference=reference, tie_correct=tie_correct
    )


@pytest.mark.parametrize("reference", ["rest", "g3"])
@pytest.mark.parametrize("method", ["t-test", "wilcoxon"])
@pytest.mark.parametrize("name", ["sparse", "dense", "batches", "fractional", "narrow"])
def test_rank_genes_groups_averages_expression(
    log: dict[MatrixName, SideBySide],
    name: MatrixName,
    method: "TestMethod",
    reference: str,
) -> None:
    both = log[name].copy()
    both.rank_genes_groups(
        "group", method, reference=reference, mean_in_log_space=False
    )


@pytest.mark.parametrize("method", ["t-test", "wilcoxon"])
@pytest.mark.parametrize("name", ["dense", "batches"])
def test_rank_some_groups_of_scaled_data(
    log: dict[MatrixName, SideBySide], name: MatrixName, method: "TestMethod"
) -> None:
    both = log[name].copy()
    both.scale()
    both.rank_genes_groups("group", method, groups=["g2", "g4"])
    both.rank_genes_groups("group", method, groups=["g2"], reference="g4")


@pytest.mark.parametrize("how", ["sum", "mean"])
@pytest.mark.parametrize("by", [["group"], ["batch", "group"]])
@pytest.mark.parametrize("name", MATRIX_NAMES)
def test_aggregate(
    counts: dict[MatrixName, SideBySide],
    name: MatrixName,
    by: list[str],
    how: Literal["sum", "mean"],
) -> None:
    counts[name].copy().aggregate(by, how)
