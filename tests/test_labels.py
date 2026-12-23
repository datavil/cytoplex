"""Issue 81: ``is_in``, ``replace``, ``select_features(by="symbol")`` and ``Table.pull``.

``is_in`` is ``==`` joined by ``|``; ``replace`` renames labels, before and after a store is
written; a symbol names one feature or is refused; ``pull`` is a column of ``to_polars()``.
"""

# pandas and anndata ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import functools
import operator
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cytoplex as cp
import numpy as np
import polars as pl
import pytest
from cytoplex._cytoplex import Atlas
from cytoplex.errors import (
    CytoplexError,
    ExpressionError,
    PlanError,
    RemovedFeatureError,
    ResolutionError,
)
from polars.testing import assert_frame_equal, assert_series_equal

anndata = pytest.importorskip("anndata")
pd = pytest.importorskip("pandas")

LEIDEN = ["2", "0", None, "1", "10", "0", "2"]
IDS = ["ENSG01", "ENSG02", "ENSG03", "ENSG04", "ENSG05"]
SYMBOLS = ["CD3E", "CST3", "TBCE", "TBCE", None]


@pytest.fixture(scope="module")
def atlas(tmp_path_factory: pytest.TempPathFactory) -> Atlas:
    """7 cells x 5 features. ``leiden`` has a missing label and the unused category 9."""
    folder = tmp_path_factory.mktemp("labels")
    cells = pd.DataFrame(
        {
            "leiden": pd.Categorical(LEIDEN, categories=["0", "1", "2", "9", "10"]),
            "stage": pd.Categorical(
                ["lo", "hi", "lo", "hi", "lo", "hi", "lo"], ["lo", "hi"], ordered=True
            ),
            "n": np.arange(7),
            "score": [0.5, 1.0, np.nan, 2.0, 2.5, 3.0, 0.1],
            "flag": [True, False, True, False, True, False, True],
        },
        index=[f"c{i}" for i in range(7)],
    )
    features = pd.DataFrame({"symbol": SYMBOLS}, index=IDS)
    values = np.arange(35, dtype=np.float32).reshape(7, 5)
    adata = anndata.AnnData(values, obs=cells, var=features)
    return cp.from_anndata(adata, folder / "a.cpx").with_default_layer("counts")


def _code(build: Callable[[], object], kind: type[CytoplexError]) -> str:
    with pytest.raises(kind) as caught:
        build()
    return str(caught.value)


# --- is_in


@pytest.mark.parametrize(
    ("column", "values"),
    [
        ("leiden", ["1", "2"]),
        ("leiden", ["0"]),
        ("leiden", ["0", "0", "not a label"]),
        ("leiden", ["not a label"]),
        ("cell_id", ["c1", "c6", "c99"]),
        ("stage", ["hi", "not a label"]),
        ("n", [1, 5, 99]),
        ("n", [1.0, 2.5]),
        ("score", [0.5, 2]),
        ("score", [0.1, 3]),
        ("flag", [True]),
        ("flag", [True, False]),
    ],
)
def test_is_in_is_equality_joined_by_or(
    atlas: Atlas, column: str, values: list[Any]
) -> None:
    expression = cp.cell_column(column)
    joined = functools.reduce(operator.or_, [expression == value for value in values])
    got = atlas.select(a=expression.is_in(values), b=joined)
    assert got["a"].dtype == pl.Boolean
    assert_series_equal(got["a"], got["b"], check_names=False)
    kept = atlas.filter(expression.is_in(values)).cell_ids()
    assert_series_equal(kept, atlas.filter(joined).cell_ids())


def test_is_in_leaves_missing_values_out_both_ways(atlas: Atlas) -> None:
    label = cp.col("leiden")
    inside = atlas.filter(label.is_in(["0", "1"])).cell_ids().to_list()
    outside = atlas.filter(~label.is_in(["0", "1"])).cell_ids().to_list()
    assert inside == ["c1", "c3", "c5"]
    assert outside == ["c0", "c4", "c6"]
    assert atlas.pull(label.is_in(["0"])).to_list()[2] is None


@pytest.mark.parametrize("column", ["leiden", "n", "flag"])
def test_is_in_of_an_empty_list_matches_nothing(atlas: Atlas, column: str) -> None:
    assert atlas.filter(cp.cell_column(column).is_in([])).count_cells() == 0


def test_is_in_takes_any_iterable(atlas: Atlas) -> None:
    wanted = ["1", "2"]
    expected = atlas.filter(cp.col("leiden").is_in(wanted)).cell_ids()
    for values in (tuple(wanted), iter(wanted), pl.Series(wanted), np.array(wanted)):
        got = atlas.filter(cp.col("leiden").is_in(values)).cell_ids()
        assert_series_equal(got, expected)


def test_is_in_on_features_and_on_measured_values(atlas: Atlas) -> None:
    genes = atlas.filter(cp.col("symbol").is_in(["CST3", "TBCE"]))
    assert genes.feature_ids().to_list() == ["ENSG02", "ENSG03", "ENSG04"]
    measured = atlas.filter(cp.col("ENSG01").is_in([5, 30]))
    assert measured.cell_ids().to_list() == ["c1", "c6"]


def test_is_in_of_thousands_of_values(atlas: Atlas) -> None:
    names = [f"c{i}" for i in range(3, 20_000)]
    assert atlas.filter(cp.col("cell_id").is_in(names)).count_cells() == 4
    assert atlas.filter(cp.col("n").is_in(range(3, 5_000))).count_cells() == 4


@pytest.mark.parametrize(
    "values", ["12", 1, None, ["1", None], [["1"]], ["1", 1], [1, True], cp.col("x")]
)
def test_is_in_refuses_what_is_no_list_of_one_kind(values: Any) -> None:
    assert "CP-E205" in _code(lambda: cp.col("leiden").is_in(values), ExpressionError)


def test_is_in_refuses_values_of_another_kind(atlas: Atlas) -> None:
    for expression in (cp.col("leiden").is_in([1, 2]), cp.col("n").is_in(["1"])):
        message = _code(functools.partial(atlas.filter, expression), ExpressionError)
        assert "CP-E205" in message
        assert "is_in" in message


# --- replace


def _renamed(atlas: Atlas, mapping: dict[str, str]) -> Atlas:
    return atlas.with_cells(name=cp.col("leiden").replace(mapping))


def test_replace_renames_merges_and_keeps_the_rest(
    atlas: Atlas, tmp_path: Path
) -> None:
    # 1 and 0 become one name, which stands where 0 stood; 2 keeps its label.
    mapping = {"1": "T cells", "0": "T cells", "10": "B cells", "77": "nothing"}
    lazy = _renamed(atlas, mapping)
    lazy.sink_zarr(tmp_path / "b.cpx")
    for plan in (lazy, lazy.collect(), cp.scan(tmp_path / "b.cpx")):
        name = plan.pull("name")
        assert name.to_list() == [
            "2", "T cells", None, "T cells", "B cells", "T cells", "2"
        ]  # fmt: skip
        assert name.dtype == pl.Enum(["T cells", "2", "9", "B cells"])
        assert_series_equal(name, plan.cells.to_polars()["name"])


def test_replace_onto_a_label_that_stays(atlas: Atlas) -> None:
    name = _renamed(atlas, {"2": "0"}).pull("name")
    assert name.to_list() == ["0", "0", None, "1", "10", "0", "0"]
    assert name.dtype == pl.Enum(["0", "1", "9", "10"])


def test_replace_swaps_and_does_not_chain(atlas: Atlas) -> None:
    name = _renamed(atlas, {"0": "1", "1": "0"}).pull("name")
    assert name.to_list() == ["2", "1", None, "0", "10", "1", "2"]
    assert name.dtype == pl.Enum(["1", "0", "2", "9", "10"])


def test_replace_twice(atlas: Atlas) -> None:
    label = cp.col("leiden").replace({"0": "a", "1": "b"}).replace({"b": "a"})
    name = atlas.with_cells(name=label).pull("name")
    assert name.to_list() == ["2", "a", None, "a", "10", "a", "2"]
    assert name.dtype == pl.Enum(["a", "2", "9", "10"])


def test_replace_of_nothing_is_the_column(atlas: Atlas) -> None:
    assert_series_equal(
        _renamed(atlas, {}).pull("name"), atlas.pull("leiden"), check_names=False
    )


def test_categories_do_not_depend_on_the_cells_kept(atlas: Atlas) -> None:
    kept = atlas.filter(cp.col("n") >= 5)
    name = _renamed(kept, {"0": "T cells"}).pull("name")
    assert name.to_list() == ["T cells", "2"]
    assert name.dtype == pl.Enum(["T cells", "1", "2", "9", "10"])


def test_the_schema_says_an_unordered_categorical(atlas: Atlas) -> None:
    plan = atlas.with_cells(
        name=cp.col("leiden").replace({"0": "a"}), step=cp.col("stage").replace({})
    )
    columns = {column["name"]: column for column in plan.schema()["cells"]["columns"]}
    assert columns["name"]["dtype"] == "Enum"
    assert columns["step"]["dtype"] == "Enum"
    for atlas_ in (plan, plan.collect()):
        for expression in (cp.col("name") < "b", cp.col("step") < "hi"):
            message = _code(
                functools.partial(atlas_.filter, expression), ExpressionError
            )
            assert "CP-E205" in message
    late = cp.col("stage").replace({"lo": "a"}) < "b"
    assert "CP-E205" in _code(lambda: atlas.filter(late), ExpressionError)


def test_a_replaced_column_is_used_like_any_other(atlas: Atlas) -> None:
    label = cp.col("leiden").replace({"0": "T", "1": "T"})
    assert atlas.filter(label == "T").cell_ids().to_list() == ["c1", "c3", "c5"]
    assert atlas.filter(label.is_in(["T", "10"])).count_cells() == 4
    assert atlas.filter(label.str.starts_with("T")).count_cells() == 3
    plan = _renamed(atlas, {"0": "T", "1": "T"})
    assert plan.filter(cp.col("name") == "T").count_cells() == 3
    groups = plan.aggregate("name", how="sum")
    assert groups.cell_ids().to_list() == ["T", "2", "10"]


def test_replace_may_take_the_place_of_its_column(atlas: Atlas) -> None:
    plan = atlas.with_cells(leiden=cp.col("leiden").replace({"0": "T"}))
    assert plan.pull("leiden").to_list() == ["2", "T", None, "1", "10", "T", "2"]


def test_replace_of_ids_and_of_symbols(atlas: Atlas) -> None:
    plan = atlas.with_features(name=cp.col("symbol").replace({"CD3E": "T"})).with_cells(
        barcode=cp.col("cell_id").replace({"c0": "first"})
    )
    assert plan.features.pull("name").to_list() == ["T", "CST3", "TBCE", "TBCE", None]
    barcodes = ["first", *(f"c{i}" for i in range(1, 7))]
    assert plan.pull("barcode").to_list() == barcodes
    assert plan.collect().pull("barcode").to_list() == barcodes


@pytest.mark.parametrize("mapping", ["a", ["a"], None, {0: "a"}, {"0": 1}, {"0": None}])
def test_replace_refuses_what_is_no_dict_of_text(mapping: Any) -> None:
    assert "CP-E205" in _code(lambda: cp.col("x").replace(mapping), ExpressionError)


def test_replace_refuses_numbers(atlas: Atlas) -> None:
    expression = cp.col("n").replace({"1": "a"})
    message = _code(lambda: atlas.with_cells(a=expression), ExpressionError)
    assert "CP-E205" in message


def test_saved_plans(atlas: Atlas) -> None:
    label = cp.col("leiden").replace({"0": "T", "1": "it's"})
    plan = atlas.with_cells(name=label).filter(
        label.is_in(["T", "2"]) & cp.col("n").is_in([0, 1, 6.0])
        | cp.col("flag").is_in([])
    )
    loaded = cp.from_json(plan.to_json())
    assert loaded.to_json() == plan.to_json()
    assert str(loaded) == str(plan)
    assert "cell_column('leiden').replace({'0': 'T', '1': \"it's\"})" in str(
        plan
    ) or "replace({'0': 'T', '1': 'it\\'s'})" in str(plan)
    assert_frame_equal(loaded.cells.to_polars(), plan.cells.to_polars())
    assert plan.count_cells() == 3


# --- select_features(by="symbol")


def test_select_features_by_symbol(atlas: Atlas) -> None:
    by_symbol = atlas.select_features(["CST3", "CD3E"], by="symbol")
    by_id = atlas.select_features(["ENSG02", "ENSG01"], by="id")
    assert by_symbol.to_json() == by_id.to_json()
    assert by_symbol.feature_ids().to_list() == ["ENSG02", "ENSG01"]


def test_select_features_by_symbol_refuses(atlas: Atlas) -> None:
    def select(symbols: list[str], plan: Atlas = atlas) -> Callable[[], object]:
        return lambda: plan.select_features(symbols, by="symbol")

    shared = _code(select(["CD3E", "TBCE"]), ResolutionError)
    assert "CP-E204" in shared
    assert "ENSG03" in shared
    assert "ENSG04" in shared
    unknown = _code(select(["CD3"]), ResolutionError)
    assert "CP-E210" in unknown
    assert "CD3E" in unknown
    # An ID is no symbol.
    assert "CP-E210" in _code(select(["ENSG01"]), ResolutionError)
    assert "CP-E215" in _code(select(["CD3E", "CD3E"]), PlanError)
    removed = atlas.select_features(["ENSG01"])
    assert "CP-E203" in _code(select(["CST3"], removed), RemovedFeatureError)
    # One of two features that share a symbol is left: the symbol names it.
    one = atlas.select_features(["ENSG01", "ENSG04"])
    assert one.select_features(["TBCE"], by="symbol").feature_ids().to_list() == [
        "ENSG04"
    ]


def test_select_features_refuses_another_by(atlas: Atlas) -> None:
    by: Any = "name"
    message = _code(lambda: atlas.select_features(["CD3E"], by=by), CytoplexError)
    assert "CP-E214" in message


# --- Table.pull


def test_pull_is_a_column_of_the_table(atlas: Atlas) -> None:
    plan = atlas.filter(cp.col("n") > 1).select_features(["ENSG03", "ENSG01"])
    for table in (plan.cells, plan.features):
        frame = table.to_polars()
        for name in table.columns:
            assert_series_equal(table.pull(name), frame[name])


def test_pull_takes_a_column_name_only(atlas: Atlas) -> None:
    column: Any = cp.feature_column("symbol")
    assert "CP-E205" in _code(lambda: atlas.features.pull(column), ExpressionError)
    # A feature and a cell column are no feature columns.
    for name in ("ENSG01", "leiden", "symbl"):
        message = _code(functools.partial(atlas.features.pull, name), ResolutionError)
        assert "CP-E210" in message
