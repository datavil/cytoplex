"""``Atlas.differential_abundance`` (issue #93): propeller, the shares of groups of cells
between conditions.

Reference: limma's ``lmFit`` and ``eBayes`` run as speckle's ``propeller`` runs them, stored by
``python -m fixtures.make_propeller_references`` (speckle itself was not run). Limits:
``propeller.*`` in ``tests/parity/tolerances.toml``.
"""

# anndata and pandas ship without complete type information; strict pyright cannot see their
# types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import cell_column
from cytoplex.errors import MissingMemberError, PlanError, ResolutionError

pytest.importorskip("anndata")

from anndata import AnnData
from fixtures.make_propeller_references import Arrays, load_propeller_references
from numpy.typing import NDArray
from parity import tolerance
from parity.side_by_side import assert_close, column
from polars.testing import assert_frame_equal
from scipy.sparse import csr_matrix

CASES = [
    *("absent", "covariate", "even", "many_groups"),
    *("rare_groups", "two_groups", "unequal"),
]
ALL_COLUMNS = ["group", "overall_share", "statistic", "p_value", "adjusted_p_value"]
COLUMNS = [
    *("group", "overall_share", "test_share", "reference_share", "share_ratio"),
    *("statistic", "p_value", "adjusted_p_value"),
]


@pytest.fixture(scope="module")
def r() -> Arrays:
    return load_propeller_references()


def _atlas(folder: Path, **columns: Sequence[Any]) -> cytoplex.Atlas:
    """A store of cells with these columns and one feature."""
    import pandas as pd

    n_cells = len(next(iter(columns.values())))
    obs = pd.DataFrame(index=[f"c{index}" for index in range(n_cells)])
    for name, values in columns.items():
        numbers = all(isinstance(value, float) for value in values)
        obs[name] = np.array(values) if numbers else pd.Categorical(values)
    adata = AnnData(csr_matrix(np.ones((n_cells, 1), np.float32)), obs=obs)
    folder.mkdir(exist_ok=True)
    adata.write_h5ad(folder / "cells.h5ad")
    cytoplex.convert(folder / "cells.h5ad", folder / "cells.cpx")
    return cytoplex.scan(folder / "cells.cpx")


def _cells(
    counts: NDArray[Any], conditions: Sequence[str], **covariates: Sequence[str]
) -> dict[str, list[Any]]:
    """The columns of the cells that a table of samples by groups counts."""
    samples, groups = np.nonzero(counts)
    times = counts[samples, groups]
    # In no order, as cells come.
    order = np.random.default_rng(0).permutation(times.sum())
    samples, groups = np.repeat(samples, times)[order], np.repeat(groups, times)[order]
    return {
        "cell_type": [f"g{group:03d}" for group in groups],
        "donor": [f"s{sample:02d}" for sample in samples],
        "condition": [str(conditions[sample]) for sample in samples],
        **{
            name: [str(values[sample]) for sample in samples]
            for name, values in covariates.items()
        },
    }


def _test(atlas: cytoplex.Atlas, **options: Any) -> pl.DataFrame:
    options = {"groupby": "cell_type", "sample": "donor", **options}
    return atlas.differential_abundance("condition", **options).collect()


def _assert_statistics(frame: pl.DataFrame, expected: NDArray[Any]) -> None:
    assert_close(
        column(frame, "statistic"),
        expected[:, 0],
        relative=tolerance("propeller.statistic"),
        absolute=tolerance("propeller.statistic"),
    )
    for index, name in enumerate(("p_value", "adjusted_p_value"), start=1):
        limit = tolerance("propeller.p_value")
        assert_close(column(frame, name), expected[:, index], relative=limit)


@pytest.mark.parametrize("case", CASES)
def test_matches_limma(r: Arrays, tmp_path: Path, case: str) -> None:
    conditions: list[str] = r[f"{case}/condition"].tolist()
    covariates = ["batch"] if f"{case}/covariate" in r else []
    batch = {name: r[f"{case}/covariate"].tolist() for name in covariates}
    atlas = _atlas(tmp_path, **_cells(r[f"{case}/counts"], conditions, **batch))
    for transform in ("logit", "arcsine"):
        for robust in (False, True):
            name = f"r/{case}_{transform}_{'robust' if robust else 'plain'}"
            options: dict[str, Any] = {
                "covariates": covariates,
                "transform": transform,
                "robust": robust,
            }
            two = _test(atlas, test="b", reference="a", **options)
            assert two.columns == COLUMNS
            expected = r[f"{name}_two"]
            for index, share in enumerate(COLUMNS[1:5]):
                limit = tolerance("propeller.share")
                assert_close(column(two, share), expected[:, index], relative=limit)
            _assert_statistics(two, expected[:, 4:])
            every = _test(atlas, **options)
            assert every.columns == ALL_COLUMNS
            if len(set(conditions)) == 2:
                # Two conditions: the same test, without its direction.
                squared = pl.col("statistic") ** 2
                assert_frame_equal(every, two.with_columns(squared).select(ALL_COLUMNS))
            else:
                _assert_statistics(every, r[f"{name}_all"])


def test_the_cases_take_each_path(r: Arrays) -> None:
    """``robust`` matters from 10 groups on, and where a group's variance is far off."""
    for case, differs in [("many_groups", True), ("even", True), ("unequal", False)]:
        plain, robust = (
            r[f"r/{case}_logit_{kind}_two"] for kind in ("plain", "robust")
        )
        assert (np.abs(plain[:, 5] - robust[:, 5]).max() > 1e-6) == differs
    assert np.isinf(r["r/absent_logit_plain_two"][:, 3]).sum() == 1
    assert (r["r/absent_logit_plain_two"][:, 3] == 0).sum() == 1


COUNTS = np.array(
    [[50, 30, 20], [45, 35, 25], [55, 28, 22], [20, 60, 25], [25, 70, 18], [22, 50, 30]]
)
CONDITIONS = ["ctrl"] * 3 + ["stim"] * 3


def test_a_larger_share_has_a_positive_statistic(tmp_path: Path) -> None:
    atlas = _atlas(tmp_path, **_cells(COUNTS, CONDITIONS))
    frame = _test(atlas, test="stim", reference="ctrl")
    assert (frame["statistic"].sign() == [-1, 1, 1]).all()
    assert (frame["share_ratio"] > 1).to_list() == [False, True, True]
    back = _test(atlas, test="ctrl", reference="stim")
    np.testing.assert_allclose(back["statistic"], -frame["statistic"], rtol=1e-12)
    np.testing.assert_allclose(back["p_value"], frame["p_value"], rtol=1e-12)


def test_cells_without_a_label_count_as_filtered_away(tmp_path: Path) -> None:
    cells = _cells(COUNTS, CONDITIONS)
    whole = _test(_atlas(tmp_path / "whole", **cells), test="stim", reference="ctrl")
    extra = {
        "cell_type": [None, None, "g000", "only here"],
        "donor": ["s00", "s04", None, None],
        # No sample: whatever the condition is, it is not looked at.
        "condition": ["ctrl", "stim", None, "third"],
    }
    more = {name: [*values, *extra[name]] for name, values in cells.items()}
    atlas = _atlas(tmp_path / "more", **more)
    assert_frame_equal(_test(atlas, test="stim", reference="ctrl"), whole)
    # A step before the test, so the plan runs, and labels that are numbers with a NaN.
    numbers = [
        float("nan") if name is None or name == "only here" else float(name[1:])
        for name in more["cell_type"]
    ]
    atlas = _atlas(tmp_path / "numbers", **{**more, "cell_type": numbers})
    atlas = atlas.filter(cell_column("cell_id") != "none")
    found = _test(atlas, test="stim", reference="ctrl")
    assert found["group"].to_list() == ["0.0", "1.0", "2.0"]
    assert_frame_equal(found.drop("group"), whole.drop("group"))


def test_groups_come_in_category_order_and_empty_ones_not_at_all(
    tmp_path: Path,
) -> None:
    import pandas as pd

    cells = _cells(COUNTS, CONDITIONS)
    order = ["g002", "none", "g000", "g001"]
    ordered: Any = pd.Categorical(cells["cell_type"], categories=order)
    frame = _test(_atlas(tmp_path, **{**cells, "cell_type": ordered}))
    assert frame["group"].to_list() == ["g002", "g000", "g001"]
    assert frame["overall_share"].sum() == pytest.approx(1)


def test_the_same_on_a_computed_plan_and_any_threads(tmp_path: Path) -> None:
    atlas = _atlas(tmp_path, **_cells(COUNTS, CONDITIONS))
    expected = _test(atlas)
    steps = atlas.with_cells(kind=cell_column("cell_type")).filter(
        cell_column("cell_id") != "none"
    )
    for threads in (1, 3):
        assert_frame_equal(_test(steps, groupby="kind", threads=threads), expected)
    assert_frame_equal(_test(steps.collect(), groupby="kind"), expected)


@pytest.mark.parametrize(
    ("changes", "problem"),
    [
        (
            {"condition": ["ctrl"] * 3 + ["stim"] * 2 + ["one"]},
            "'one' has a single sample",
        ),
        ({"condition": ["ctrl"] * 6}, "every sample has the condition 'ctrl'"),
        ({"condition": ["ctrl"] * 5 + [None]}, "sample 's05' has no value in column"),
        ({"batch": ["x"] * 3 + ["y"] * 3}, "does not have full rank"),
        ({"batch": list("abcdef")}, "6 samples for 7 coefficients leave no replicate"),
    ],
)
def test_samples_that_cannot_be_compared(
    tmp_path: Path, changes: dict[str, list[Any]], problem: str
) -> None:
    cells = _cells(COUNTS, CONDITIONS)
    sample = [int(name[1:]) for name in cells["donor"]]
    for name, values in changes.items():
        cells[name] = [values[index] for index in sample]
    covariates = [name for name in changes if name == "batch"]
    with pytest.raises(PlanError, match=problem) as raised:
        _test(_atlas(tmp_path, **cells), covariates=covariates)
    assert raised.value.code == "CP-E136"
    assert raised.value.hint


@pytest.mark.parametrize(
    ("value", "problem"),
    [
        ("stim", "sample 's02' has cells with .* and with .*'condition'"),
        (None, "sample 's02' has cells with .*no value.*'condition'"),
    ],
)
def test_a_sample_has_one_condition(
    tmp_path: Path, value: str | None, problem: str
) -> None:
    cells = _cells(COUNTS, CONDITIONS)
    cells["condition"][cells["donor"].index("s02")] = value
    with pytest.raises(PlanError, match=problem) as raised:
        _test(_atlas(tmp_path, **cells))
    assert raised.value.code == "CP-E136"


def test_samples_without_a_group_to_count(tmp_path: Path) -> None:
    cells = _cells(COUNTS, CONDITIONS)
    unlabelled = [
        None if donor == "s04" else group
        for donor, group in zip(cells["donor"], cells["cell_type"], strict=True)
    ]
    atlas = _atlas(tmp_path / "one", **{**cells, "cell_type": unlabelled})
    with pytest.raises(PlanError, match="CP-E136.*no cell of sample 's04'"):
        _test(atlas)
    n_cells = len(unlabelled)
    atlas = _atlas(tmp_path / "all", **{**cells, "cell_type": [float("nan")] * n_cells})
    with pytest.raises(PlanError, match="CP-E136.*no cell has a value in both"):
        _test(atlas)


def test_cells_are_not_samples(tmp_path: Path) -> None:
    atlas = _atlas(tmp_path, **_cells(COUNTS, CONDITIONS))
    with pytest.raises(PlanError, match="CP-E136.*'cell_id' has a single cell"):
        _test(atlas, sample="cell_id")


def test_one_group_only(tmp_path: Path) -> None:
    atlas = _atlas(tmp_path, **_cells(COUNTS[:, :1], CONDITIONS))
    with pytest.raises(PlanError, match="CP-E136.*every cell is in the group 'g000'"):
        _test(atlas)


@pytest.mark.parametrize("transform", ["logit", "arcsine"])
@pytest.mark.parametrize("robust", [False, True])
def test_shares_that_do_not_vary(tmp_path: Path, transform: str, robust: bool) -> None:
    """Samples that are copies of one: no variance, so no test, and never a p-value of 0."""
    counts = np.array([[7, 11, 13, 3]] * 4 + [[7, 11, 13, 3]] * 4)
    conditions = ["ctrl"] * 4 + ["stim"] * 4
    atlas = _atlas(tmp_path / "four", **_cells(counts, conditions))
    with pytest.raises(PlanError, match="CP-E136.*half of the groups or more"):
        _test(atlas, transform=transform, robust=robust)
    # Two groups are not moderated: 0 over 0 is no result.
    atlas = _atlas(tmp_path / "two", **_cells(counts[:, :2], conditions))
    frame = _test(atlas, transform=transform, robust=robust)
    for name in ("statistic", "p_value", "adjusted_p_value"):
        assert frame[name].to_list() == [None, None], name


def test_arguments_are_checked_before_anything_runs(tmp_path: Path) -> None:
    atlas = _atlas(tmp_path, **_cells(COUNTS, CONDITIONS))

    def call(**options: Any) -> pl.LazyFrame:
        options = {"groupby": "cell_type", "sample": "donor", **options}
        return atlas.differential_abundance("condition", **options)

    for options, message in [
        ({"test": "stim"}, "reference=None.*go together"),
        ({"reference": "ctrl"}, "test=None.*go together"),
        ({"test": "stim", "reference": "stim"}, "nothing to compare"),
        ({"covariates": ["donor"]}, "covariates='donor'.*named twice"),
        ({"groupby": "condition"}, "groupby='condition'.*named twice"),
        ({"covariates": "donor"}, "covariates"),
        ({"transform": "asin"}, "transform.*'logit', 'arcsine'"),
        ({"method": "milo"}, "method.*'propeller'"),
        ({"threads": 0}, "threads"),
        ({"memory_limit": "much"}, "memory_limit"),
    ]:
        with pytest.raises(ValueError, match=f"(?s)(CP-E214|CP-E215).*{message}"):
            call(**options)
    with pytest.raises(MissingMemberError, match="CP-E109.*'cell_typ'"):
        call(groupby="cell_typ")
    lazy = call(test="treated", reference="ctrl")
    assert lazy.collect_schema().names() == COLUMNS
    assert call().collect_schema().names() == ALL_COLUMNS
    with pytest.raises(ResolutionError, match="(?s)CP-E214.*'treated'.*'ctrl', 'stim'"):
        lazy.collect()
