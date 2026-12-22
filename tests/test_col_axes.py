"""Issue 74: ``col(...)`` on either axis and ``Atlas.filter(axis=)``.

On the cells and on the features a name gives the same values as the explicit
constructors; ``filter`` finds the axis the names belong to; and each rejection: a name on
both axes, names of two axes, a name of none, an ``axis`` that disagrees with the
expression or that is not one. The resolver's own tests are in
``crates/cytoplex-core/tests/it/col_axes.rs``.
"""
# pyright: reportMissingTypeStubs=false

import json
from pathlib import Path
from typing import Any, cast

import cytoplex
import numpy as np
import pytest
from cytoplex import (
    Atlas,
    cell_column,
    cell_embedding,
    col,
    feature_column,
    feature_embedding,
    qc,
)

pytest.importorskip("anndata")

import anndata
import pandas as pd

COUNTS = np.array(
    [[5, 0, 1, 2], [0, 7, 3, 0], [4, 4, 0, 0]],
    dtype="float32",
)


@pytest.fixture(name="atlas")
def _atlas(tmp_path: Path) -> Atlas:
    """Three cells by four features; ``batch`` is a column of both tables, the feature
    column ``G4`` is named like a feature, and ``G4`` is also the symbol of ``G3``."""
    data = anndata.AnnData(
        COUNTS,
        obs=pd.DataFrame(
            {"n_counts": [8.0, 10.0, 8.0], "batch": ["a", "b", "a"]},
            index=["c1", "c2", "c3"],
        ),
        var=pd.DataFrame(
            {
                "symbol": ["CD3E", "CD4", "G4", "MS4A1"],
                "keep": [True, False, True, True],
                "batch": ["x", "y", "x", "y"],
                "G4": [1.0, 2.0, 3.0, 4.0],
            },
            index=["G1", "G2", "G3", "G4"],
        ),
    )
    data.write_h5ad(tmp_path / "data.h5ad")
    cytoplex.convert(tmp_path / "data.h5ad", tmp_path / "data.cpx", layer="counts")
    return cytoplex.scan(tmp_path / "data.cpx").with_default_layer("counts")


def _with_pca(atlas: Atlas) -> Atlas:
    """The plan with a cell embedding ``X_pca`` and the features' ``X_pca_loadings``."""
    normalized = atlas.normalize_total(10.0, layer="counts", into="norm")
    return normalized.pca(layer="norm", into="X_pca", n_components=2, seed=0)


def _cells(atlas: Atlas) -> list[str]:
    return atlas.cell_ids().to_list()


def _features(atlas: Atlas) -> list[str]:
    return atlas.feature_ids().to_list()


def test_the_cell_side_reads_columns_and_features(atlas: Atlas) -> None:
    computed = atlas.with_cells(
        column=col("n_counts"),
        by_id=col("G1"),
        by_short_symbol=col("CD3E"),
        in_layer=col("G4", layer="counts"),
        by_symbol=col("G4", by="symbol"),
    )
    frame = computed.select(
        "column", "by_id", "by_short_symbol", "in_layer", "by_symbol"
    )
    assert frame["column"].to_list() == [8.0, 10.0, 8.0]
    assert frame["by_id"].to_list() == [5, 0, 4]
    assert frame["by_short_symbol"].to_list() == [5, 0, 4]
    assert frame["in_layer"].to_list() == [2, 0, 0]
    assert frame["by_symbol"].to_list() == [1, 3, 0]
    assert atlas.pull(col("G1") * 2).to_list() == [10.0, 0.0, 8.0]


def test_the_feature_side_reads_columns_and_cells(atlas: Atlas) -> None:
    computed = atlas.with_features(
        column=col("G4"),
        of_cell=col("c2", layer="counts"),
        full_name=col("counts:c1"),
    )
    values = {
        name: computed.pull(feature_column(name)).to_list()
        for name in ("column", "of_cell", "full_name")
    }
    assert values == {
        "column": [1.0, 2.0, 3.0, 4.0],
        "of_cell": [0, 7, 3, 0],
        "full_name": [5, 0, 1, 2],
    }


def test_components_are_read_on_their_own_axis(atlas: Atlas) -> None:
    embedded = _with_pca(atlas)
    scores = embedded.with_cells(
        name=col("X_pca:1"), explicit=cell_embedding("X_pca", 1)
    ).select("name", "explicit")
    assert scores["name"].to_list() == scores["explicit"].to_list()
    loadings = embedded.with_features(
        name=col("X_pca_loadings:1"), explicit=feature_embedding("X_pca_loadings", 1)
    )
    assert (
        loadings.pull(feature_column("name")).to_list()
        == loadings.pull(feature_column("explicit")).to_list()
    )
    for name, explicit, axis in (
        ("X_pca:0", cell_embedding("X_pca", 0), "cells"),
        ("X_pca_loadings:0", feature_embedding("X_pca_loadings", 0), "features"),
    ):
        assert repr(embedded.resolve(col(name))) == repr(explicit)
        found = embedded.filter(col(name) > 0).to_json()
        assert found == cast(Any, embedded).filter(explicit > 0).to_json()
        assert found == cast(Any, embedded).filter(col(name) > 0, axis=axis).to_json()


def test_a_short_name_that_is_no_feature_column_is_a_cell(atlas: Atlas) -> None:
    computed = atlas.with_features(short=col("c2"), column=col("G4"))
    assert computed.pull(feature_column("short")).to_list() == [0, 7, 3, 0]
    assert computed.pull(feature_column("column")).to_list() == [1.0, 2.0, 3.0, 4.0]
    kept = atlas.filter(col("c2") > 0, axis="features")
    assert _features(kept) == ["G2", "G3"]
    # Without a layer to read, a name is a column or unknown at once.
    bare = cytoplex.scan(str(json.loads(atlas.to_json())["nodes"][0]["step"]["source"]))
    with pytest.raises(cytoplex.ResolutionError) as raised:
        bare.with_features(short=col("c2"))
    assert raised.value.code == "CP-E210"
    assert "for a cell ID, pass layer=" in str(raised.value)


def test_a_name_that_is_both_reads_the_column(tmp_path: Path) -> None:
    data = anndata.AnnData(
        COUNTS,
        obs=pd.DataFrame(index=["c1", "both", "c3"]),
        var=pd.DataFrame({"both": [9.0, 8.0, 7.0, 6.0]}, index=list("abcd")),
    )
    data.write_h5ad(tmp_path / "data.h5ad")
    cytoplex.convert(tmp_path / "data.h5ad", tmp_path / "data.cpx", layer="counts")
    atlas = cytoplex.scan(tmp_path / "data.cpx").with_default_layer("counts")
    computed = atlas.with_features(short=col("both"), cell=col("both", layer="counts"))
    assert computed.pull(feature_column("short")).to_list() == [9.0, 8.0, 7.0, 6.0]
    assert computed.pull(feature_column("cell")).to_list() == [0, 7, 3, 0]


def test_an_unknown_cell_is_found_when_the_plan_runs(atlas: Atlas) -> None:
    for name in (col("kept"), col("kept", layer="counts"), col("counts:kept")):
        plan = atlas.filter(name > 0, axis="features")
        with pytest.raises(cytoplex.ResolutionError) as raised:
            plan.feature_ids()
        assert str(raised.value).splitlines()[0] == (
            "CP-E210: unknown cell 'kept' in col('kept', layer='counts'): the store has "
            "no cell with this ID, and the feature table has no column of this name either"
        )
    # A name that is a column, asked for as a cell.
    plan = atlas.filter(col("keep", layer="counts") > 0, axis="features")
    with pytest.raises(cytoplex.ResolutionError) as raised:
        plan.feature_ids()
    assert "no column of this name" not in str(raised.value)


def test_filter_finds_the_axis_of_the_names(atlas: Atlas) -> None:
    assert _cells(atlas.filter(col("n_counts") > 9)) == ["c2"]
    assert _cells(atlas.filter(col("CD3E") > 0)) == ["c1", "c3"]
    assert _features(atlas.filter(col("keep"))) == ["G1", "G3", "G4"]
    assert _features(atlas.filter(col("symbol") == "CD4")) == ["G2"]
    # Combined with an expression of a known axis, a name takes that axis.
    both = (col("batch") == "a") & (cell_column("n_counts") > 0)
    assert _cells(atlas.filter(both)) == ["c1", "c3"]
    both = (col("batch") == "x") & (qc.cells_detected() >= 1)
    assert _features(atlas.filter(both)) == ["G1", "G3"]


@pytest.mark.parametrize("axis", ["cells", 0])
def test_axis_cells(atlas: Atlas, axis: Any) -> None:
    assert _cells(atlas.filter(col("batch") == "a", axis=axis)) == ["c1", "c3"]
    assert _cells(atlas.filter(col("G4") > 0, axis=axis)) == ["c1"]
    assert _cells(atlas.filter(cell_column("n_counts") > 9, axis=axis)) == ["c2"]


@pytest.mark.parametrize("axis", ["features", 1])
def test_axis_features(atlas: Atlas, axis: Any) -> None:
    assert _features(atlas.filter(col("batch") == "x", axis=axis)) == ["G1", "G3"]
    assert _features(atlas.filter(col("G4") > 2, axis=axis)) == ["G3", "G4"]
    assert _features(atlas.filter(feature_column("keep"), axis=axis)) == [
        "G1",
        "G3",
        "G4",
    ]
    in_cell = col("c2", layer="counts") > 0
    assert _features(atlas.filter(in_cell, axis=axis)) == ["G2", "G3"]


def test_a_name_on_both_axes_asks_for_the_axis(atlas: Atlas) -> None:
    with pytest.raises(cytoplex.ResolutionError) as raised:
        atlas.filter(col("batch") == "a")
    assert raised.value.code == "CP-E222"
    assert str(raised.value).splitlines()[0] == (
        "CP-E222: 'batch' in filter() names something on both axes: "
        "cell_column('batch') and feature_column('batch')"
    )
    assert "axis='cells' or axis='features'" in raised.value.hint
    with pytest.raises(cytoplex.ResolutionError) as raised:
        atlas.filter(col("G4") > 2)
    assert "col('G4', layer='counts') and feature_column('G4')" in str(raised.value)


def test_names_of_two_axes_and_of_none_are_refused(atlas: Atlas) -> None:
    with pytest.raises(cytoplex.AxisError) as mixed:
        atlas.filter((col("n_counts") > 1) & col("keep"))
    assert mixed.value.code == "CP-E202"
    with pytest.raises(cytoplex.ResolutionError) as unknown:
        atlas.filter(col("n_count") > 1)
    assert unknown.value.code == "CP-E210"
    assert "did you mean 'n_counts'" in str(unknown.value)
    for name in (col("c2"), col("c2", layer="counts")):
        with pytest.raises(cytoplex.ResolutionError) as cell:
            atlas.filter(name > 0)
        assert "if it is a cell ID, pass axis='features'" in str(cell.value)
    with pytest.raises(cytoplex.ResolutionError) as typo:
        atlas.filter(col("kep"))
    assert "did you mean 'keep'" in str(typo.value)
    # The suggestions of one axis do not hide those of the other.
    names = atlas.with_cells(symb=1.0 * col("n_counts"), symbo=1.0 * col("n_counts"))
    names = names.with_cells(symbo1=1.0 * col("n_counts"))
    with pytest.raises(cytoplex.ResolutionError) as both:
        names.filter(col("symbl") == "x")
    assert "'symbol'" in str(both.value)
    assert "'symb'" in str(both.value) or "'symbo'" in str(both.value)


def test_an_axis_that_disagrees_with_the_expression_is_refused(atlas: Atlas) -> None:
    call = cast(Any, atlas)
    for expression, axis in (
        (cell_column("n_counts") > 1, "features"),
        (cell_embedding("X_pca", 0) > 1, 1),
        (feature_column("keep"), "cells"),
        (feature_embedding("loadings", 0) > 1, 0),
        ((col("n_counts") > 1) & (cell_column("batch") == "a"), "features"),
    ):
        for method in (call.filter, call.resolve):
            with pytest.raises(cytoplex.AxisError) as raised:
                method(expression, axis=axis)
            assert raised.value.code == "CP-E223"
            assert repr(expression) in str(raised.value)


@pytest.mark.parametrize(
    "axis",
    [
        True,
        False,
        "genes",
        "gene",
        "cell",
        "Cells",
        "obs",
        "",
        2,
        -1,
        10**30,
        1.0,
        ["cells"],
        np.int64(1),
    ],
)
def test_anything_else_is_no_axis(atlas: Atlas, axis: Any) -> None:
    for expression in (col("n_counts") > 1, cell_column("n_counts") > 1):
        with pytest.raises(cytoplex.PlanError) as raised:
            cast(Any, atlas).filter(expression, axis=axis)
        assert raised.value.code == "CP-E215"
        assert "'cells' or 0, or 'features' or 1" in raised.value.hint


def test_resolve_takes_the_axis_too(atlas: Atlas) -> None:
    assert repr(atlas.resolve(col("keep"))) == "feature_column('keep')"
    assert repr(atlas.resolve(col("CD3E"))) == "col('G1', layer='counts')"
    assert repr(atlas.resolve(col("batch"), axis="cells")) == "cell_column('batch')"
    assert (
        repr(atlas.resolve(col("batch"), axis="features")) == "feature_column('batch')"
    )
    with pytest.raises(cytoplex.ResolutionError) as raised:
        atlas.resolve(col("batch"))
    assert raised.value.code == "CP-E222"


def test_a_plan_stores_the_axis_and_the_full_names(atlas: Atlas) -> None:
    plan = atlas.filter(col("CD3E") > 0).filter(col("keep"))
    assert "col('G1', layer='counts') > 0" in str(plan)
    assert "FILTER_FEATURES feature_column('keep')" in str(plan)
    again = cytoplex.from_json(plan.to_json())
    assert again.to_json() == plan.to_json()
    assert _cells(again) == ["c1", "c3"]
    assert _features(again) == ["G1", "G3", "G4"]


def test_col_works_where_a_sided_expression_is_expected(atlas: Atlas) -> None:
    named = atlas.select(total=qc.total_counts_in(col("keep")), high=col("G1") > 0)
    assert named["total"].to_list() == [8.0, 3.0, 4.0]
    assert named["high"].to_list() == [True, False, True]
    flagged = atlas.with_cells(out=qc.is_outlier(col("n_counts"), 3.0))
    assert flagged.pull("out").len() == 3
