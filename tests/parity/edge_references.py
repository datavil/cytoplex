"""The answers of the reference tools on one small data set (``tests/test_edge_cases.py``).

What it does: each entry of :data:`REFERENCES` and
:data:`LOGGED_REFERENCES` runs one step on cytoplex and on its reference
(scanpy, or the method's formula on dense arrays) and asserts that they agree within
``tolerances.toml``. It gets a :class:`~parity.side_by_side.SideBySide` of the counts.

What it does not: say which data has an answer; a reference that fails raises its own error.

The calls of ``tolerance`` are here for the reason ``side_by_side.py`` gives.
"""

# scanpy, pandas and scipy ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from collections.abc import Callable
from typing import Any, Literal

import numpy as np
import scanpy as sc
from cytoplex import _cytoplex
from numpy.typing import NDArray

from parity import tolerance
from parity.side_by_side import HvgFlavor, SideBySide, assert_close, to_dense

#: The smallest float32 with all its digits: a value below it is rounded.
SMALLEST = float(np.finfo(np.float32).tiny)


def logged(both: SideBySide) -> SideBySide:
    """``both`` after ``log1p`` of 10,000 counts per cell, each step compared."""
    both = both.copy()
    both.normalize_total(1e4)
    both.log1p()
    return both


def _wide(both: SideBySide) -> Any:
    """The AnnData with ``float64`` counts."""
    adata = both.adata.copy()
    adata.X = to_dense(adata.X)
    return adata


def _out(atlas: _cytoplex.Atlas) -> NDArray[np.float64]:
    return to_dense(atlas.layer("out").to_scipy())


def _hvg(
    flavor: HvgFlavor, n_top_genes: int | None, batch_key: str | None = None
) -> Callable[[SideBySide], None]:
    def compare(both: SideBySide) -> None:
        both.highly_variable_genes(flavor, n_top_genes, batch_key, generated=True)

    return compare


def _markers(
    method: Literal["t-test", "wilcoxon"], **more: Any
) -> Callable[[SideBySide], None]:
    return lambda both: both.rank_genes_groups("group", method, **more)


def _pearson_residuals(both: SideBySide) -> None:
    """Where scanpy has 0/0, for a cell or feature without counts, 0 (deviations.md)."""
    expected = sc.experimental.pp.normalize_pearson_residuals(
        _wide(both), inplace=False
    )
    assert expected is not None
    actual = _out(both.atlas.normalize_pearson_residuals(into="out"))
    limit = tolerance("pearson_residuals.values")
    assert_close(
        actual, np.nan_to_num(to_dense(expected["X"])), relative=limit, absolute=limit
    )


def _pearson_features(both: SideBySide) -> None:
    frame = both.atlas.highly_variable_genes(
        flavor="pearson_residuals", n_top_genes=3
    ).features.to_polars()
    expected = sc.experimental.pp.highly_variable_genes(
        _wide(both), n_top_genes=3, inplace=False
    )
    assert expected is not None
    limit = tolerance("pearson_residuals.statistics")
    assert_close(
        frame["residual_variances"],
        expected["residual_variances"],
        relative=limit,
        absolute=limit,
    )


def _regress_out(both: SideBySide) -> None:
    adata = _wide(both)
    size = np.abs(adata.X).max(axis=0, initial=0.0)
    size[size == 0] = 1.0
    sc.pp.regress_out(adata, "number")
    actual = _out(both.atlas.regress_out("number", into="out"))
    assert_close(
        actual / size,
        to_dense(adata.X) / size,
        absolute=tolerance("regress_out.values"),
    )


def _tfidf(both: SideBySide) -> None:
    """muon's formula; 0 for a cell or feature without counts, as muon sets it."""
    counts = to_dense(both.adata.X)
    totals, sums = counts.sum(axis=1, keepdims=True), counts.sum(axis=0)
    shares = counts / np.where(totals == 0, 1.0, totals)
    weights = np.log1p(len(counts) / np.where(sums == 0, 1.0, sums))
    assert_close(
        _out(both.atlas.tfidf(into="out")),
        np.log1p(shares * 1e4) * weights,
        relative=tolerance("tfidf.values"),
        absolute=SMALLEST,
    )


def _clr(per: Literal["cell", "feature"]) -> Callable[[SideBySide], None]:
    def compare(both: SideBySide) -> None:
        counts = to_dense(both.adata.X)
        axis = 1 if per == "cell" else 0
        mean = np.exp(np.log1p(counts).mean(axis=axis, keepdims=True))
        actual = _out(both.atlas.normalize_clr(into="out", per=per))
        assert_close(
            actual,
            np.log1p(counts / mean),
            relative=tolerance("clr.values"),
            absolute=SMALLEST,
        )

    return compare


def _score_genes(both: SideBySide) -> None:
    adata = both.adata.copy()
    adata.X = both.matrix()
    genes = [str(name) for name in adata.var_names[:2]]
    sc.tl.score_genes(adata, genes, ctrl_size=2, n_bins=3, random_state=0)
    actual = both.atlas.score_genes(
        genes, layer=both.layer, ctrl_size=2, n_bins=3, seed=0
    ).cells.to_polars()["score"]
    assert_close(actual, adata.obs["score"], absolute=tolerance("score_genes.values"))


#: The steps that read the counts.
REFERENCES: dict[str, Callable[[SideBySide], object]] = {
    "normalize_total": lambda both: both.normalize_total(None),
    "log1p": logged,
    "scale": lambda both: both.scale(max_value=None),
    "scale, not centred": lambda both: both.scale(zero_center=False),
    "hvg, pearson": _pearson_features,
    "pearson residuals": _pearson_residuals,
    "regress_out": _regress_out,
    "tfidf": _tfidf,
    "clr": _clr("cell"),
    "clr, per feature": _clr("feature"),
    "wilcoxon of counts": lambda both: both.rank_genes_groups("group", "wilcoxon"),
    "aggregate": lambda both: both.aggregate(["group"], "sum"),
    "aggregate, mean": lambda both: both.aggregate(["group"], "mean"),
}

#: The steps that read what :func:`logged` gives.
LOGGED_REFERENCES: dict[str, Callable[[SideBySide], object]] = {
    "hvg": _hvg("seurat", None),
    "hvg, batches": _hvg("seurat", 3, "group"),
    "hvg, cell_ranger": _hvg("cell_ranger", 3),
    "pca": lambda both: both.pca(2, up_to_sign=True),
    "score_genes": _score_genes,
    "wilcoxon": _markers("wilcoxon", tie_correct=True, mean_in_log_space=False),
    "t-test": _markers("t-test"),
}
