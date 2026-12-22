"""Comparisons of categorical columns whose categories differ (issue 7).

``==`` and ``!=`` compare labels, whatever the two category lists; an ordering that has
no answer (a label the ordered column does not have, or an ordered column with other
categories) is ``CP-E205`` when the plan runs, not ``CP-E113``: the table is sound. A
missing value stays null and drops out of a filter (R9, deviations.md "Missing values in
expressions").
"""

# pandas and anndata ship without complete type information; strict pyright cannot see
# their types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import operator
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import pytest
from cytoplex import _cytoplex, cell_column, feature_column, qc
from cytoplex.errors import ExpressionError
from scipy.sparse import csr_matrix

pytest.importorskip("anndata")

import anndata
import pandas as pd

N = 5


@pytest.fixture(scope="module")
def atlas(tmp_path_factory: pytest.TempPathFactory) -> _cytoplex.Atlas:
    """Five cells and five features whose tables hold the same categorical columns."""
    levels = ["lo", "hi"]
    table = pd.DataFrame(
        {
            "a": pd.Categorical(["x", "y", "x", "z", None]),
            "b": pd.Categorical(["x", "x", "x", "y", "x"]),
            "same": pd.Categorical(["x", "x", "x", "z", "y"], categories=list("xyz")),
            "reversed": pd.Categorical(
                ["x", "x", "x", "z", "y"], categories=list("zyx")
            ),
            "o": pd.Categorical(
                ["lo", "hi", "lo", "hi", None], categories=levels, ordered=True
            ),
            "o_same": pd.Categorical(
                ["hi", "hi", "lo", "lo", "lo"], categories=levels, ordered=True
            ),
            "o_more": pd.Categorical(
                ["lo", "hi", "mid", "mid", "lo"],
                categories=["lo", "mid", "hi"],
                ordered=True,
            ),
        },
        index=[f"i{i}" for i in range(N)],
    )
    directory = tmp_path_factory.mktemp("categories")
    counts = csr_matrix(np.ones((N, N), dtype=np.float32))
    anndata.AnnData(counts, obs=table, var=table).write_h5ad(directory / "a.h5ad")
    cytoplex.convert(directory / "a.h5ad", directory / "a.cpx")
    return cytoplex.scan(directory / "a.cpx").with_default_layer("counts")


def _kept(atlas: _cytoplex.Atlas, column: Callable[[str], Any], expr: Any) -> list[int]:
    """The rows a filter on ``expr`` keeps, on the axis ``column`` reads."""
    kept = atlas.filter(expr)
    ids = (
        kept.cells.to_polars()["cell_id"]
        if column is cell_column
        else kept.features.to_polars()["feature_id"]
    )
    return [int(name[1:]) for name in ids]


AXES = pytest.mark.parametrize("column", [cell_column, feature_column])


@AXES
@pytest.mark.parametrize(
    ("other", "equal", "unequal"),
    [
        ("b", [0, 2], [1, 3]),
        ("reversed", [0, 2, 3], [1]),
        ("same", [0, 2, 3], [1]),
    ],
)
def test_equality_compares_labels(
    atlas: _cytoplex.Atlas,
    column: Callable[[str], Any],
    other: str,
    equal: list[int],
    unequal: list[int],
) -> None:
    for left, right in [("a", other), (other, "a")]:
        assert _kept(atlas, column, column(left) == column(right)) == equal
        assert _kept(atlas, column, column(left) != column(right)) == unequal
        # Row 4 of "a" is missing: the comparison is null there, and so is its negation.
        assert _kept(atlas, column, ~(column(left) == column(right))) == unequal
        null = (column(left) == column(right)).is_null()
        assert _kept(atlas, column, null) == [4]


@AXES
def test_an_unordered_label_comparison_beside_an_ordering(
    atlas: _cytoplex.Atlas, column: Callable[[str], Any]
) -> None:
    """Only the ``==`` reads text: ``o`` still compares in category order."""
    expr = (column("o") == column("o_more")) & (column("o") > "lo")
    assert _kept(atlas, column, expr) == [1]


@AXES
def test_a_label_the_column_does_not_have_equals_no_row(
    atlas: _cytoplex.Atlas, column: Callable[[str], Any]
) -> None:
    assert _kept(atlas, column, column("o") == "nope") == []
    assert _kept(atlas, column, column("o") != "nope") == [0, 1, 2, 3]


@AXES
def test_ordering_with_the_columns_own_categories(
    atlas: _cytoplex.Atlas, column: Callable[[str], Any]
) -> None:
    assert _kept(atlas, column, column("o") > "lo") == [1, 3]
    assert _kept(atlas, column, column("o") < column("o_same")) == [0]


@AXES
@pytest.mark.parametrize(
    "compare", [operator.lt, operator.le, operator.gt, operator.ge]
)
def test_ordering_against_an_unknown_label_is_coded(
    atlas: _cytoplex.Atlas,
    column: Callable[[str], Any],
    compare: Callable[[Any, Any], Any],
    tmp_path: Path,
) -> None:
    for expr in [
        compare(column("o"), "nope"),
        column("a").is_null() | compare(column("o"), "nope"),
    ]:
        plan = atlas.filter(expr)  # the plan holds no categories
        with pytest.raises(ExpressionError, match="CP-E205") as raised:
            plan.sink_zarr(tmp_path / "out.cpx")
        message = str(raised.value)
        assert f"a category of {column('o')} ('lo', 'hi')" in message
        assert "the unknown label 'nope'" in message


@AXES
def test_ordering_columns_without_a_common_order_is_coded(
    atlas: _cytoplex.Atlas, column: Callable[[str], Any]
) -> None:
    with pytest.raises(ExpressionError, match="CP-E205") as raised:
        _kept(atlas, column, column("o") < column("o_more"))
    assert "with different categories" in str(raised.value)
    assert "column('o') < " in str(raised.value)


def test_ordering_against_the_ids_names_the_first_unknown_one(
    atlas: _cytoplex.Atlas,
) -> None:
    with pytest.raises(ExpressionError, match="CP-E205.*the unknown label 'i0'"):
        _kept(atlas, cell_column, cell_column("o") < cell_column("cell_id"))


def test_computed_columns_and_feature_sets(atlas: _cytoplex.Atlas) -> None:
    equal = atlas.with_cells(equal=cell_column("a") == cell_column("b"))
    assert equal.cells.to_polars()["equal"].to_list() == [
        True,
        False,
        True,
        False,
        None,
    ]
    features = feature_column("a") == feature_column("b")
    share = atlas.with_cells(share=qc.percent_counts_in(features))
    assert share.cells.to_polars()["share"].to_list() == [40.0] * N
    with pytest.raises(ExpressionError, match="CP-E205"):
        atlas.with_cells(
            share=qc.percent_counts_in(feature_column("o") > "nope")
        ).cells.to_polars()
