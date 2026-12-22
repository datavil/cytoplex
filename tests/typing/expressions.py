"""Static checks of the expression stubs (task 3.3), run by ``uv run pyright``.

Never executed. Each line marked ``# pyright: ignore[rule]`` must be a type error:
``reportUnnecessaryTypeIgnoreComment`` (on for this file below) fails the full check if
one of them stops erroring, for example if ``.str`` becomes available on a numeric
expression. Every other line must type-check. The result of a rejected line has an
unknown type; the two ``reportUnknown*`` rules that would flag that knock-on effect are
off here, so each ignore names only the error under test.
"""
# pyright: reportUnnecessaryTypeIgnoreComment=error
# pyright: reportUnknownVariableType=false, reportUnknownMemberType=false

from cytoplex import cell_column, col, feature_column
from cytoplex._cytoplex import Atlas, CellExpr, ColExpr, FeatureExpr
from cytoplex.dtypes import Boolean, ExprDtype, Numeric, String, Unknown
from cytoplex.qc import (
    cells_detected,
    feature_mean_counts,
    feature_total_counts,
    features_detected,
    percent_counts_in,
    percent_dropout,
    total_counts,
    total_counts_in,
)


def accepted(
    numeric: CellExpr[Numeric], text: FeatureExpr[String], flag: CellExpr[Boolean]
) -> list[CellExpr[ExprDtype] | FeatureExpr[ExprDtype]]:
    """Valid expressions: none of these may error."""
    column: CellExpr[Unknown] = cell_column("n_features")
    symbol: FeatureExpr[Unknown] = feature_column("symbol")
    keep: CellExpr[Boolean] = (column > 200) & ~flag | (numeric / 2 <= 1.5)
    mito: FeatureExpr[Boolean] = symbol.str.starts_with("MT-") | text.str.ends_with(
        "-1"
    )
    shifted: CellExpr[Numeric] = 1 - column * numeric + 0.5
    equal: CellExpr[Boolean] = (column == "B cell") | (numeric != 2) | (flag == True)
    # Issue 81: `is_in` is boolean, `replace` text.
    listed: CellExpr[Boolean] = column.is_in(["1", "2"]) | numeric.is_in([1, 2.5])
    named: FeatureExpr[String] = symbol.replace({"0": "T cells"})
    merged: ColExpr[Boolean] = col("leiden").replace({"0": "T"}).is_in({"T"})
    _ = (listed, named, merged)
    return [keep, mito, shifted, equal, True & flag, text < "Z"]


def rejected(
    numeric: CellExpr[Numeric],
    boolean: FeatureExpr[Boolean],
    other_boolean: FeatureExpr[Boolean],
    text: CellExpr[String],
) -> None:
    """Invalid expressions: each line must be a pyright error."""
    # Done-when of 3.3: `.str` on a numeric expression fails in pyright.
    _ = numeric.str  # pyright: ignore[reportAttributeAccessIssue]
    _ = (cell_column("n_features") + 1).str  # pyright: ignore[reportAttributeAccessIssue]
    _ = boolean.str  # pyright: ignore[reportAttributeAccessIssue]
    # R5: cell and feature expressions never mix (CP-E202 at run time as well).
    _ = cell_column("a") & feature_column("b")  # pyright: ignore[reportOperatorIssue]
    _ = (cell_column("a") > 1) | (feature_column("b") > 1)  # pyright: ignore[reportOperatorIssue]
    # Logic only on booleans, arithmetic only on numbers.
    _ = numeric & (numeric > 1)  # pyright: ignore[reportOperatorIssue]
    _ = ~numeric  # pyright: ignore[reportOperatorIssue]
    _ = numeric.replace({"0": "T"})  # pyright: ignore[reportAttributeAccessIssue]
    _ = text.replace({0: "T"})  # pyright: ignore[reportArgumentType]
    _ = text.is_in(1)  # pyright: ignore[reportArgumentType]
    _ = text + 1  # pyright: ignore[reportOperatorIssue]
    _ = boolean < other_boolean  # pyright: ignore[reportOperatorIssue]
    # Ordering needs both sides of one kind (`==` cannot be checked statically).
    _ = text < 1.5  # pyright: ignore[reportOperatorIssue]
    _ = numeric >= "a"  # pyright: ignore[reportOperatorIssue]
    # An expression has no truth value (CP-E206 at run time).
    if numeric > 1:  # pyright: ignore[reportGeneralTypeIssues]
        pass


def resolved(
    atlas: Atlas, numeric: CellExpr[Numeric], text: FeatureExpr[String]
) -> None:
    """``Atlas.resolve`` keeps the axis and the kind (task 3.5)."""
    cell: CellExpr[Numeric] = atlas.resolve(numeric)
    feature: FeatureExpr[String] = atlas.resolve(text)
    _ = (cell, feature)
    _ = atlas.resolve(numeric).str  # pyright: ignore[reportAttributeAccessIssue]
    _ = atlas.resolve("CD3E")  # pyright: ignore[reportCallIssue, reportArgumentType]


def null_tests(numeric: CellExpr[Numeric], text: FeatureExpr[String]) -> None:
    """Null tests take any kind and give a boolean of the same axis (task 3.7)."""
    missing: CellExpr[Boolean] = numeric.is_null()
    present: FeatureExpr[Boolean] = text.is_not_null()
    keep: CellExpr[Boolean] = ~cell_column("cell_type").is_null() & missing
    _ = (present, keep)
    _ = numeric.is_null().str  # pyright: ignore[reportAttributeAccessIssue]
    _ = numeric.is_null() & text.is_null()  # pyright: ignore[reportOperatorIssue]


def lineage(
    atlas: Atlas, numeric: CellExpr[Numeric], flag: FeatureExpr[Boolean]
) -> None:
    """``recompute`` keeps axis and kind; ``filter`` takes a boolean cell or feature
    expression only (tasks 3.8, 7.2)."""
    again: CellExpr[Numeric] = numeric.recompute()
    filtered: Atlas = atlas.filter(flag)
    _ = (again, filtered)
    _ = atlas.filter(numeric > 1)  # a cell filter (7.2)
    _ = atlas.filter(numeric)  # pyright: ignore[reportCallIssue, reportArgumentType]
    _ = atlas.filter(feature_column("highly_variable"))  # Unknown until resolved
    _ = atlas.filter(feature_column("n_cells") + 1)  # pyright: ignore[reportCallIssue, reportArgumentType]


def names(atlas: Atlas, flag: CellExpr[Boolean], text: FeatureExpr[String]) -> None:
    """``col`` has no axis of its own: it is accepted on both, and takes the axis of the
    expression it is combined with (issue 74); ``by`` takes ``'symbol'`` only."""
    name: ColExpr[Unknown] = col("CD3E", layer="log1p", by="symbol")
    high: ColExpr[Boolean] = name > 1.5
    cells: CellExpr[Boolean] = high & flag
    cells_too: CellExpr[Boolean] = flag & high
    features: FeatureExpr[Boolean] = name == text
    resolved: CellExpr[Unknown] = atlas.resolve(name, axis="cells")
    either: CellExpr[Unknown] | FeatureExpr[Unknown] = atlas.resolve(name)
    kept: Atlas = atlas.filter(high).filter(high, axis="features").filter(flag, axis=0)
    added: Atlas = kept.with_cells(high=high).with_features(high=high)
    _ = (cells, cells_too, features, resolved, either, added)
    _ = col("CD3E", by="name")  # pyright: ignore[reportArgumentType]
    _ = (high & flag) & (text < "Z")  # pyright: ignore[reportOperatorIssue]
    _ = atlas.filter(flag, axis="features")  # pyright: ignore[reportCallIssue, reportArgumentType]
    _ = atlas.filter(high, axis="genes")  # pyright: ignore[reportCallIssue, reportArgumentType]


def qc_metrics(atlas: Atlas) -> None:
    """QC metrics are numeric cell expressions; a feature set is a boolean feature expression
    (task 6.1)."""
    mitochondrial = feature_column("symbol").str.starts_with("MT-")
    total: CellExpr[Numeric] = total_counts(layer="counts")
    detected: CellExpr[Numeric] = features_detected()
    in_set: CellExpr[Numeric] = total_counts_in(mitochondrial, layer="counts")
    percent: CellExpr[Numeric] = percent_counts_in(feature_column("mito"))
    resolved: CellExpr[Numeric] = atlas.resolve(percent)
    _ = (total, detected, in_set, resolved, percent < 5)
    _ = total_counts_in(feature_column("n_cells") + 1)  # pyright: ignore[reportArgumentType]
    _ = percent_counts_in(cell_column("mito"))  # pyright: ignore[reportArgumentType]


def feature_qc_metrics(atlas: Atlas) -> None:
    """Per-feature QC metrics are numeric feature expressions, and ``log1p`` takes numbers
    only (task 6.13)."""
    detected: FeatureExpr[Numeric] = cells_detected(layer="counts")
    total: FeatureExpr[Numeric] = feature_total_counts()
    mean: FeatureExpr[Numeric] = feature_mean_counts()
    dropout: FeatureExpr[Numeric] = percent_dropout(layer="counts")
    logged: FeatureExpr[Numeric] = total.log1p()
    cell_logged: CellExpr[Numeric] = total_counts().log1p()
    resolved: FeatureExpr[Numeric] = atlas.resolve(mean)
    _ = atlas.filter(detected >= 3).with_features(log1p_total_counts=logged)
    _ = (dropout < 99, cell_logged, resolved)
    _ = (detected >= 3).log1p()  # pyright: ignore[reportAttributeAccessIssue]
    _ = detected + total_counts()  # pyright: ignore[reportOperatorIssue]
