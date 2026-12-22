"""Task 6.22: outlier QC by MADs (``qc.is_outlier``) and ``qc.percent_counts_in_top_features``.

Done when: the flags equal scater's ``isOutlier`` and the sc-best-practices book's Python
``is_outlier`` on pbmc3k and a multi-sample fixture (``synthetic``, three batches of
different depth, flagged per batch); ``percent_counts_in_top_features`` matches scanpy's
``calculate_qc_metrics``.

scater's flags are stored (``fixtures/reference/scater``, made by R through
``python -m fixtures.make_scater_reference``, checked against their digests), so the test
runs without R. scater computes its metrics with scuttle in R; cytoplex computes its own, so
the comparison covers the whole path. The book's function runs here on scanpy's columns.
"""

# pandas and anndata ship without complete type information; strict pyright cannot see
# their types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from functools import cache
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import _cytoplex, cell_column, dtypes, feature_column
from cytoplex.qc import (
    features_detected,
    is_outlier,
    percent_counts_in,
    percent_counts_in_top_features,
    total_counts,
)
from numpy.typing import NDArray
from parity import tolerance

MITOCHONDRIAL = feature_column("symbol").str.starts_with("MT-")
SCATER_CONSTANT = 1.4826
# scanpy refuses an n beyond the features (synthetic has 400).
TOP = {"pbmc3k": (1, 20, 50, 100, 200, 500), "synthetic": (1, 20, 50, 100, 200)}
FIXTURES = ("pbmc3k", "synthetic")


@cache
def _store(fixture: str, folder: Path) -> Path:
    """The fixture as a store with layer ``counts`` (cell column ``batch`` for
    ``synthetic``)."""
    from fixtures.interop import to_anndata
    from fixtures.registry import FixtureName, load_fixture

    name: FixtureName = "pbmc3k" if fixture == "pbmc3k" else "synthetic"
    source = folder / f"{fixture}.h5ad"
    to_anndata(load_fixture(name)).write_h5ad(source)
    store = folder / f"{fixture}.cpx"
    cytoplex.convert(source, store, layer="counts", layout="folder")
    return store


@pytest.fixture(scope="module")
def folder(tmp_path_factory: pytest.TempPathFactory) -> Path:
    pytest.importorskip("anndata")
    return tmp_path_factory.mktemp("outlier_qc")


def _metrics() -> dict[str, Any]:
    """The metric of each scater case (``fixtures.make_scater_reference.CASES``), as cytoplex
    computes it, with its ``n_mads`` and side."""
    return {
        "log1p_total_counts": (total_counts().log1p(), 5.0, "both"),
        "log1p_genes_detected": (features_detected().log1p(), 5.0, "both"),
        "percent_top_20": (percent_counts_in_top_features(20), 5.0, "both"),
        "percent_mito_higher": (percent_counts_in(MITOCHONDRIAL), 3.0, "higher"),
        "total_counts_lower": (total_counts(), 3.0, "lower"),
    }


def _codes(flags: pl.Series) -> NDArray[np.int8]:
    """Flags as R's codes: 1 outlier, 0 not, -1 null (R's ``NA``)."""
    return np.array(
        [-1 if flag is None else int(flag) for flag in flags.to_list()], dtype=np.int8
    )


def test_constructors_and_their_checks() -> None:
    flag = is_outlier(total_counts().log1p(), 5, by="sample")
    assert repr(flag) == "is_outlier(total_counts().log1p(), 5.0, by='sample')"
    assert flag.dtype is dtypes.Boolean
    assert isinstance(flag, _cytoplex.CellExpr)
    assert repr(
        is_outlier(cell_column("x"), 3, side="lower", constant=SCATER_CONSTANT)
    ) == ("is_outlier(cell_column('x'), 3.0, side='lower', constant=1.4826)")
    assert repr(percent_counts_in_top_features(50, layer="counts")) == (
        "percent_counts_in_top_features(50, layer='counts')"
    )
    for bad_n_mads in (-1.0, float("nan"), float("inf")):
        with pytest.raises(cytoplex.PlanError) as raised:
            is_outlier(total_counts(), bad_n_mads)
        assert raised.value.code == "CP-E215"
        assert "n_mads" in str(raised.value)
    with pytest.raises(cytoplex.PlanError) as raised:
        is_outlier(total_counts(), 3, constant=0)
    assert raised.value.code == "CP-E215"
    with pytest.raises(cytoplex.ResolutionError) as raised:
        is_outlier(total_counts(), 3, side="upper")  # pyright: ignore[reportArgumentType]
    assert raised.value.code == "CP-E214"
    assert "'higher'" in str(raised.value)
    for bad_input in (total_counts() > 5, is_outlier(total_counts(), 3), "x"):
        with pytest.raises(cytoplex.ExpressionError) as raised:
            is_outlier(bad_input, 3)  # pyright: ignore[reportArgumentType]
        assert raised.value.code == "CP-E205"
    # Issue #10: outside 64 bits it raised OverflowError.
    for n in (0, -1, 2**64, -(10**30)):
        with pytest.raises(cytoplex.PlanError) as raised:
            percent_counts_in_top_features(n)
        assert raised.value.code == "CP-E215"
        assert f"n={n})" in str(raised.value)


def test_names_are_checked_when_the_plan_is_built(folder: Path) -> None:
    atlas = cytoplex.scan(_store("synthetic", folder)).with_default_layer("counts")
    with pytest.raises(cytoplex.ResolutionError) as raised:
        atlas.with_cells(flag=is_outlier(total_counts(), 3, by="batches"))
    assert raised.value.code == "CP-E210"
    assert "'batch'" in str(raised.value)
    # A column's dtype is known only once the plan resolves it.
    with pytest.raises(cytoplex.ExpressionError) as raised:
        atlas.with_cells(flag=is_outlier(cell_column("cell_type"), 3))
    assert raised.value.code == "CP-E205"
    assert "string expression" in str(raised.value)
    # The flag's step takes one statistics pass for its medians.
    plan = atlas.filter(~is_outlier(total_counts(), 3)).explain()
    assert "statistics=1" in plan


@pytest.mark.parametrize("fixture", FIXTURES)
def test_flags_equal_scater_is_outlier(fixture: str, folder: Path) -> None:
    """scater's ``isOutlier(metric, nmads, type, batch)`` (its MAD constant 1.4826),
    per batch on the multi-sample fixture."""
    from fixtures.make_scater_reference import load_scater_reference

    reference = load_scater_reference()
    by = "batch" if fixture == "synthetic" else None
    columns = {
        case: is_outlier(metric, n_mads, by=by, side=side, constant=SCATER_CONSTANT)
        for case, (metric, n_mads, side) in _metrics().items()
    }
    cells = (
        cytoplex.scan(_store(fixture, folder))
        .with_default_layer("counts")
        .with_cells(**columns)
        .cells.to_polars()
    )
    outliers = 0
    for case in columns:
        assert cells.schema[case] == pl.Boolean, case
        expected = reference[f"{fixture}/{case}/flag"]
        actual = _codes(cells[case])
        mismatched = np.flatnonzero(actual != expected)
        assert mismatched.size == 0, (case, mismatched[:10])
        outliers += int((expected == 1).sum())
    assert outliers > 0
    if fixture == "synthetic":
        # Cells without counts: NaN percentages, left out and flagged null (scater: NA).
        assert (reference["synthetic/percent_top_20/flag"] == -1).any()


@pytest.mark.parametrize("fixture", FIXTURES)
def test_scater_limits_are_the_formula_on_cytoplex_metrics(
    fixture: str, folder: Path
) -> None:
    """scater's stored limits equal ``median -/+ n_mads * 1.4826 * MAD`` (cytoplex's
    ``OutlierLimits``) over cytoplex's metric values, per batch: the metrics and the formula
    agree, not only the flags."""
    from fixtures.make_scater_reference import load_scater_reference

    reference = load_scater_reference()
    metrics = _metrics()
    frame = (
        cytoplex.scan(_store(fixture, folder))
        .with_default_layer("counts")
        .with_cells(**{case: metric for case, (metric, _, _) in metrics.items()})
        .cells.to_polars()
    )
    groups = (
        pl.read_parquet(_store(fixture, folder) / "cells.parquet")["batch"].cast(
            pl.String
        )
        if fixture == "synthetic"
        else pl.Series([""] * frame.height)
    )
    for case, (_, n_mads, side) in metrics.items():
        names = reference[f"{fixture}/{case}/group"].tolist()
        for position, group in enumerate(names):
            values = frame[case].filter(groups == group).to_numpy()
            values = values[~np.isnan(values)]
            median = float(np.median(values))
            mad = SCATER_CONSTANT * float(np.median(np.abs(values - median)))
            lower = median - n_mads * mad if side != "higher" else -np.inf
            higher = median + n_mads * mad if side != "lower" else np.inf
            for name, mine in (("lower", lower), ("higher", higher)):
                theirs = float(reference[f"{fixture}/{case}/{name}"][position])
                if np.isinf(theirs):
                    assert mine == theirs, (case, group, name)
                else:
                    np.testing.assert_allclose(
                        mine,
                        theirs,
                        rtol=tolerance("qc.outlier_limits"),
                        err_msg=f"{case} {group} {name}",
                    )


def _book_is_outlier(
    values: NDArray[np.floating[Any]], nmads: float
) -> NDArray[np.bool_]:
    """The sc-best-practices book's ``is_outlier`` (quality-control chapter), on one
    metric's values."""
    from scipy.stats import median_abs_deviation

    return (values < np.median(values) - nmads * median_abs_deviation(values)) | (
        np.median(values) + nmads * median_abs_deviation(values) < values
    )


@pytest.mark.parametrize("fixture", FIXTURES)
def test_flags_equal_the_book_is_outlier(fixture: str, folder: Path) -> None:
    """The book's function (scipy's MAD, constant 1) on scanpy's columns, per batch on
    the multi-sample fixture. The book's numpy medians turn NaN for a cell without
    counts, so both sides first drop those cells (cytoplex's medians are over the cells
    reaching the step)."""
    sc = pytest.importorskip("scanpy")
    from fixtures.interop import to_anndata
    from fixtures.registry import load_fixture

    adata: Any = to_anndata(
        load_fixture("pbmc3k" if fixture == "pbmc3k" else "synthetic")
    )
    adata.var["mt"] = adata.var["symbol"].str.startswith("MT-")
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt"], percent_top=[20], log1p=True, inplace=True
    )
    adata = adata[adata.obs["total_counts"] > 0].copy()
    # The book's cases: n_mads 5 on the counts, features and top-20 share, 3 on the
    # mitochondrial share (scanpy's column, cytoplex's expression).
    cases: dict[str, tuple[str, Any, float]] = {
        "counts": ("log1p_total_counts", total_counts().log1p(), 5.0),
        "features": ("log1p_n_genes_by_counts", features_detected().log1p(), 5.0),
        "top": ("pct_counts_in_top_20_genes", percent_counts_in_top_features(20), 5.0),
        "mito": ("pct_counts_mt", percent_counts_in(MITOCHONDRIAL), 3.0),
    }
    by = "batch" if fixture == "synthetic" else None
    cells = (
        cytoplex.scan(_store(fixture, folder))
        .with_default_layer("counts")
        .filter(total_counts() > 0)
        .with_cells(
            **{
                name: is_outlier(metric, n_mads, by=by)
                for name, (_, metric, n_mads) in cases.items()
            }
        )
        .cells.to_polars()
    )
    assert cells["cell_id"].to_list() == list(adata.obs_names)
    batches = adata.obs["batch"].to_numpy() if by else np.zeros(adata.n_obs)
    outliers = 0
    for name, (column, _, n_mads) in cases.items():
        expected = np.zeros(adata.n_obs, dtype=bool)
        values = adata.obs[column].to_numpy()
        for batch in np.unique(batches):
            members = batches == batch
            expected[members] = _book_is_outlier(values[members], n_mads)
        actual = cells[name].to_numpy()
        assert cells[name].null_count() == 0, name
        mismatched = np.flatnonzero(actual != expected)
        assert mismatched.size == 0, (name, mismatched[:10])
        outliers += int(expected.sum())
    assert outliers > 0


@pytest.mark.parametrize("fixture", FIXTURES)
def test_percent_counts_in_top_features_equals_scanpy(
    fixture: str, folder: Path
) -> None:
    """``pct_counts_in_top_<n>_genes`` of ``calculate_qc_metrics``: bit for bit on
    counts; within ``qc.top_features`` on a ``float32`` layer (scanpy sums the top values
    in ``float32``, cytoplex in ``float64``)."""
    sc = pytest.importorskip("scanpy")
    from fixtures.interop import to_anndata
    from fixtures.registry import load_fixture

    adata: Any = to_anndata(
        load_fixture("pbmc3k" if fixture == "pbmc3k" else "synthetic")
    )
    top = TOP[fixture]
    sc.pp.calculate_qc_metrics(adata, percent_top=list(top), inplace=True)
    atlas = cytoplex.scan(_store(fixture, folder)).with_default_layer("counts")
    cells = atlas.with_cells(
        **{f"top_{n}": percent_counts_in_top_features(n) for n in top}
    ).cells.to_polars()
    for n in top:
        assert cells.schema[f"top_{n}"] == pl.Float64
        expected = adata.obs[f"pct_counts_in_top_{n}_genes"].to_numpy()
        np.testing.assert_array_equal(
            cells[f"top_{n}"].to_numpy(), expected, err_msg=str(n)
        )

    # A float32 layer (normalize_total + log1p): scanpy's float32 sums.
    normalized = atlas.normalize_total(target_sum=1e4).log1p()
    computed = normalized.with_cells(
        **{f"top_{n}": percent_counts_in_top_features(n, layer="log1p") for n in top}
    ).cells.to_polars()
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    sc.pp.calculate_qc_metrics(adata, percent_top=list(top), inplace=True)
    for n in top:
        np.testing.assert_allclose(
            computed[f"top_{n}"].to_numpy(),
            adata.obs[f"pct_counts_in_top_{n}_genes"].to_numpy(),
            rtol=tolerance("qc.top_features"),
            err_msg=str(n),
        )


def test_top_features_beyond_the_features_present_take_every_feature(
    folder: Path,
) -> None:
    """scanpy raises for an n beyond the features; cytoplex sums every value (deviations.md)."""
    cells = (
        cytoplex.scan(_store("synthetic", folder))
        .with_default_layer("counts")
        .with_cells(
            every=percent_counts_in_top_features(400),
            beyond=percent_counts_in_top_features(10_000),
            total=total_counts(),
        )
        .cells.to_polars()
    )
    counted = cells.filter(pl.col("total") > 0)
    assert counted["every"].to_list() == [100.0] * counted.height
    assert counted["beyond"].to_list() == counted["every"].to_list()
    # A cell without counts: 0 / 0, NaN as scanpy.
    assert cells.filter(pl.col("total") == 0)["every"].is_nan().all()


def test_flags_follow_the_cells_reaching_the_step(folder: Path) -> None:
    """The medians are over the cells reaching the flag's step: a filter below it changes
    them, a filter above it does not move below it (the optimizer keeps the order), and
    every thread count gives the same flags (R11)."""
    atlas = cytoplex.scan(_store("synthetic", folder)).with_default_layer("counts")
    flag = is_outlier(total_counts(), 1, by="batch")
    first = atlas.with_cells(flag=flag).filter(cell_column("batch") == "batch_0")
    later = atlas.filter(cell_column("batch") == "batch_0").with_cells(flag=flag)
    first_flags = first.cells.to_polars()["flag"]
    # Per batch: the other batches do not change batch_0's medians.
    assert first_flags.to_list() == later.cells.to_polars()["flag"].to_list()
    pooled = atlas.filter(cell_column("batch") == "batch_0").with_cells(
        flag=is_outlier(total_counts(), 1)
    )
    everyone = atlas.with_cells(flag=is_outlier(total_counts(), 1)).filter(
        cell_column("batch") == "batch_0"
    )
    assert pooled.cells.to_polars()["flag"].to_list() != (
        everyone.cells.to_polars()["flag"].to_list()
    )
    kept = atlas.filter(~is_outlier(total_counts(), 1)).filter(total_counts() > 0)
    counts = {kept.count_cells(threads=threads) for threads in (1, 2, 8)}
    assert len(counts) == 1


def test_a_recomputed_column_inside_the_flag_is_substituted(folder: Path) -> None:
    """``.recompute()`` inside ``is_outlier``'s input runs the column's recipe on the
    features kept, in a filter and in ``with_cells`` (the bug hunt found it refused)."""
    atlas = (
        cytoplex.scan(_store("synthetic", folder))
        .with_default_layer("counts")
        .with_cells(total=total_counts())
        .collect()
    )
    features = atlas.features.to_polars()["feature_id"].to_list()[:100]
    subset = atlas.select_features(features)
    recomputed = is_outlier(cell_column("total").recompute(), 1, by="batch")
    direct = is_outlier(total_counts(), 1, by="batch")
    flags = subset.with_cells(flag=recomputed).cells.to_polars()["flag"]
    assert flags.to_list() == (
        subset.with_cells(flag=direct).cells.to_polars()["flag"].to_list()
    )
    assert flags.sum() > 0
    assert (
        subset.filter(~recomputed).count_cells() == subset.filter(~direct).count_cells()
    )
