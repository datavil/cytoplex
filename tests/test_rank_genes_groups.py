"""``rank_genes_groups``: what its errors say about the groups (issue 17).

The results are checked against scanpy in Rust
(``crates/cytoplex-algo/tests/it/rank_genes_parity.rs``).
"""

from typing import Literal

import cytoplex
import numpy as np
import pytest
from cytoplex import _cytoplex, cell_column

pytest.importorskip("anndata")

import anndata
import pandas as pd

# anndata ships without complete type information.
# pyright: reportUnknownMemberType=false, reportMissingTypeStubs=false

N_CELLS = 24
METHODS: tuple[Literal["t-test", "wilcoxon"], ...] = ("t-test", "wilcoxon")


@pytest.fixture(scope="module")
def atlas(tmp_path_factory: pytest.TempPathFactory) -> _cytoplex.Atlas:
    """``few`` has 3 groups, ``many`` the 8 numbers 4 to 11 (met in descending order),
    ``ordered`` 3 categories in an order of its own and one without cells, ``missing``
    no value at all."""
    folder = tmp_path_factory.mktemp("rank_genes_groups")
    letters = list("abc") * (N_CELLS // 3)
    cells = pd.DataFrame(
        {
            "few": letters,
            "many": [11 - cell % 8 for cell in range(N_CELLS)],
            "ordered": pd.Categorical(letters, categories=["c", "unused", "b", "a"]),
            "missing": pd.Categorical([None] * N_CELLS, categories=["x"]),
        },
        index=[f"c{cell:02}" for cell in range(N_CELLS)],
    )
    features = pd.DataFrame(index=["g0", "g1", "g2"])
    counts = np.random.default_rng(0).poisson(2.0, (N_CELLS, 3)).astype(np.float32)
    anndata.AnnData(counts, obs=cells, var=features).write_h5ad(folder / "cells.h5ad")
    cytoplex.convert(folder / "cells.h5ad", folder / "cells.cpx")
    return _cytoplex.scan(folder / "cells.cpx").with_default_layer("counts")


@pytest.mark.parametrize("method", METHODS)
@pytest.mark.parametrize(
    ("groupby", "known", "accepted", "listed"),
    [
        ("few", "b", ("a", "b", "c"), "'a', 'b', 'c'"),
        ("ordered", "b", ("c", "b", "a"), "'c', 'b', 'a'"),
        (
            "many",
            "10",
            ("4", "5", "6", "7", "8", "..."),
            "'4', '5', '6', '7', '8', ...",
        ),
    ],
)
def test_an_unknown_group_lists_the_groups_of_the_column(
    atlas: _cytoplex.Atlas,
    method: Literal["t-test", "wilcoxon"],
    groupby: str,
    known: str,
    accepted: tuple[str, ...],
    listed: str,
) -> None:
    # Issue 17: only the groups asked for were listed, or none at all.
    for groups, reference, parameter in [
        (["zzz"], None, "groups"),
        ([known, "zzz"], None, "groups"),
        (["zzz"], known, "groups"),
        ([known], "zzz", "reference"),
        (None, "zzz", "reference"),
    ]:
        frame = atlas.rank_genes_groups(
            groupby, method=method, groups=groups, reference=reference
        )
        with pytest.raises(cytoplex.ResolutionError, match="CP-E214") as raised:
            frame.collect()
        assert raised.value.message == (
            f"rank_genes_groups(..., {parameter}='zzz') is not accepted"
        )
        assert raised.value.fields["accepted"] == accepted
        assert raised.value.hint == f"{parameter} takes one of {listed}"


def test_only_groups_with_cells_are_listed(atlas: _cytoplex.Atlas) -> None:
    # A group that a filter removed, or a category without cells, is not accepted.
    kept = atlas.filter(cell_column("few") != "a")
    for groupby, group, accepted in [
        ("few", "a", ("b", "c")),
        ("ordered", "unused", ("c", "b")),
    ]:
        with pytest.raises(cytoplex.ResolutionError, match="CP-E214") as raised:
            kept.rank_genes_groups(groupby, groups=["b", group]).collect()
        assert raised.value.fields["accepted"] == accepted


def test_a_column_without_groups_says_so(atlas: _cytoplex.Atlas) -> None:
    # With `groups`, the hint was "groups takes one of " and nothing.
    for groups in (None, ["x"]):
        with pytest.raises(cytoplex.PlanError, match="CP-E215") as raised:
            atlas.rank_genes_groups("missing", groups=groups).collect()
        assert "no cell has a group" in raised.value.message


def test_pts_adds_the_shares_of_expressing_cells(atlas: _cytoplex.Atlas) -> None:
    lazy = atlas.rank_genes_groups("few", pts=True)
    frame = lazy.collect()
    assert frame.schema == lazy.collect_schema()
    assert frame.columns[-2:] == ["fraction_in_group", "fraction_in_reference"]
    plain = atlas.rank_genes_groups("few").collect()
    assert plain.equals(frame.drop("fraction_in_group", "fraction_in_reference"))
    # Only the columns a query asks for.
    assert lazy.select("fraction_in_reference").collect().width == 1
    counts = atlas.layer("counts").to_scipy().toarray()
    groups = np.array(list("abc") * (N_CELLS // 3))
    for reference in (None, "c"):
        ranked = atlas.rank_genes_groups("few", reference=reference, pts=True)
        for group, feature_id, *fractions in (
            ranked.select(
                "group", "feature_id", "fraction_in_group", "fraction_in_reference"
            )
            .collect()
            .iter_rows()
        ):
            detected = counts[:, int(feature_id[1:])] > 0
            others = groups != group if reference is None else groups == reference
            assert fractions == [
                detected[groups == group].mean(),
                detected[others].mean(),
            ]


def test_the_defaults_and_the_arguments_of_scanpy_1(atlas: _cytoplex.Atlas) -> None:
    """Issue 82: scanpy 2's defaults (Wilcoxon, ties corrected, expression averaged)."""
    default = atlas.rank_genes_groups("few").collect()
    assert default.equals(
        atlas.rank_genes_groups(
            "few", method="wilcoxon", tie_correct=True, mean_in_log_space=False
        ).collect()
    )
    uncorrected = atlas.rank_genes_groups("few", tie_correct=False).collect()
    assert not default["p_value"].equals(uncorrected["p_value"])
    in_log_space = atlas.rank_genes_groups("few", mean_in_log_space=True).collect()
    assert not default["log_fold_change"].equals(in_log_space["log_fold_change"])
    assert default.drop("log_fold_change").equals(in_log_space.drop("log_fold_change"))
    # The t-test has no ties to correct: the argument changes nothing, given or not.
    t_test = atlas.rank_genes_groups("few", method="t-test").collect()
    for tie_correct in (False, True):
        given = atlas.rank_genes_groups(
            "few", method="t-test", tie_correct=tie_correct
        ).collect()
        assert t_test.equals(given)
