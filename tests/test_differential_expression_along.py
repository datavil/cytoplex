"""``Atlas.differential_expression_along`` (issue #91): genes that change along a numeric cell
column.

Reference: base R's ``anova`` of ``lm`` with and without ``splines::ns``, stored by
``python -m fixtures.make_trend_references``, and the same test written with numpy and scipy
on the diffusion pseudotime of pbmc3k. Limits: ``trend.*`` in
``tests/parity/tolerances.toml``.
"""

# anndata, pandas and scipy ship without complete type information; strict pyright cannot see
# their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import cell_column
from cytoplex.errors import (
    MemoryLimitError,
    MissingMemberError,
    PlanError,
    ResolutionError,
)
from cytoplex.qc import total_counts

pytest.importorskip("anndata")

from anndata import AnnData
from fixtures.interop import to_anndata
from fixtures.make_trend_references import (
    DEGREES_OF_FREEDOM,
    Arrays,
    load_trend_references,
)
from fixtures.registry import load_fixture
from numpy.typing import NDArray
from parity import tolerance
from parity.side_by_side import assert_close, column
from polars.testing import assert_frame_equal
from scipy import stats
from scipy.sparse import csr_matrix

COLUMNS = ["feature_id", "correlation", "statistic", "p_value", "adjusted_p_value"]


@pytest.fixture(scope="module")
def r() -> Arrays:
    return load_trend_references()


def _atlas(folder: Path, values: NDArray[Any], **columns: Any) -> cytoplex.Atlas:
    """A store of ``values``, cells by features, with these cell columns."""
    import pandas as pd

    obs = pd.DataFrame(index=[f"c{cell}" for cell in range(len(values))])
    for name, cells in columns.items():
        cells = np.asarray(cells)
        obs[name] = pd.Categorical(cells) if cells.dtype.kind == "U" else cells
    var = pd.DataFrame(index=[f"g{feature}" for feature in range(values.shape[1])])
    adata = AnnData(csr_matrix(values.astype(np.float32)), obs=obs, var=var)
    folder.mkdir(exist_ok=True)
    adata.write_h5ad(folder / "cells.h5ad")
    cytoplex.convert(folder / "cells.h5ad", folder / "cells.cpx")
    return cytoplex.scan(folder / "cells.cpx").with_default_layer("counts")


def _assert_tests(frame: pl.DataFrame, expected: NDArray[Any]) -> None:
    """``expected``: correlation, F, p-value and adjusted p-value, ``NaN`` for no test."""
    assert frame.columns == COLUMNS
    limits = {
        "correlation": tolerance("trend.correlation"),
        "statistic": tolerance("trend.statistic"),
    }
    for index, name in enumerate(COLUMNS[1:]):
        limit = limits.get(name, tolerance("trend.p_value"))
        absolute = limits.get(name, 0.0)
        assert_close(
            column(frame, name), expected[:, index], relative=limit, absolute=absolute
        )


@pytest.mark.parametrize("case", DEGREES_OF_FREEDOM)
def test_matches_r(r: Arrays, tmp_path: Path, case: str) -> None:
    prefix = f"{case}/"
    columns = {
        name.removeprefix(prefix): array
        for name, array in r.items()
        if name.startswith(prefix)
    }
    atlas = _atlas(tmp_path, columns.pop("values"), **columns)
    covariates = [name for name in columns if name != "x"]
    for degrees_of_freedom in DEGREES_OF_FREEDOM[case]:
        frame = atlas.differential_expression_along(
            "x", degrees_of_freedom=degrees_of_freedom, covariates=covariates
        ).collect()
        _assert_tests(frame, r[f"r/{case}_{degrees_of_freedom}"])


def _spline(x: NDArray[Any], degrees_of_freedom: int) -> NDArray[Any]:
    """A natural cubic spline of ``x`` with the knots of R's ``ns``: the truncated powers of
    Hastie et al., The Elements of Statistical Learning, equation 5.4."""
    x = (x - x.min()) / np.ptp(x)
    knots = np.quantile(x, np.linspace(0, 1, degrees_of_freedom + 1))

    def power(knot: int) -> NDArray[Any]:
        above = np.maximum(x - knots[knot], 0) ** 3 - np.maximum(x - knots[-1], 0) ** 3
        return above / (knots[-1] - knots[knot])

    last = power(degrees_of_freedom - 1)
    return np.stack(
        [x, *(power(knot) - last for knot in range(degrees_of_freedom - 1))], axis=1
    )


def _numpy_tests(
    values: NDArray[Any], x: NDArray[Any], degrees_of_freedom: int
) -> NDArray[Any]:
    """The correlation, F and p-value of each column of ``values``."""
    values = values.astype(np.float64)
    values = values - values.mean(axis=0)
    curve = _spline(x, degrees_of_freedom)
    basis = np.linalg.qr(curve - curve.mean(axis=0))[0]
    total = (values**2).sum(axis=0)
    explained = ((basis.T @ values) ** 2).sum(axis=0)
    df = len(x) - 1 - degrees_of_freedom
    f = explained / degrees_of_freedom / ((total - explained) / df)
    along = x - x.mean()
    correlation = along @ values / np.sqrt(total * (along @ along))
    return np.stack([correlation, f, stats.f.sf(f, degrees_of_freedom, df)], axis=1)


def test_matches_numpy_along_the_pseudotime_of_pbmc3k(tmp_path: Path) -> None:
    to_anndata(load_fixture("pbmc3k")).write_h5ad(tmp_path / "source.h5ad")
    cytoplex.convert(tmp_path / "source.h5ad", tmp_path / "store.cpx")
    atlas = cytoplex.scan(tmp_path / "store.cpx").with_default_layer("counts")
    root = atlas.pull("cell_id")[0]
    plan = atlas.normalize_total(1e4).log1p().pca(n_components=20, seed=0)
    plan = plan.neighbors(n_neighbors=15).diffmap(seed=0).dpt(root)
    frame = plan.differential_expression_along("dpt_pseudotime").collect()
    collected = plan.collect()
    values = collected.layer("log1p").to_scipy().toarray()
    x = collected.pull("dpt_pseudotime").to_numpy().astype(np.float64)
    finite = np.isfinite(x)
    varies = np.ptp(values[finite], axis=0) > 0
    assert frame["statistic"].is_null().to_list() == (~varies).tolist()
    tested = frame.filter(pl.col("statistic").is_not_null())
    expected = _numpy_tests(values[finite][:, varies], x[finite], 5)
    adjusted = stats.false_discovery_control(expected[:, 2])
    # Below 1e-300 both are 0 or lose digits.
    small = np.maximum(expected[:, 2], adjusted) < 1e-300
    assert small.any()
    assert (tested["adjusted_p_value"].to_numpy()[small] < 1e-299).all()
    _assert_tests(
        tested.filter(~pl.Series(small)), np.column_stack([expected, adjusted])[~small]
    )
    # The same on the collected atlas.
    assert_frame_equal(
        collected.differential_expression_along(
            "dpt_pseudotime", layer="log1p"
        ).collect(),
        frame,
    )


@pytest.fixture(scope="module")
def large(tmp_path_factory: pytest.TempPathFactory) -> cytoplex.Atlas:
    """10,000 cells, so three cell blocks, and 200 genes, some of which change."""
    rng = np.random.default_rng(3)
    x = rng.uniform(size=10_000)
    mean = 0.4 + np.outer(x, np.repeat([0.0, 0.8], 100))
    values = np.log1p(rng.poisson(mean))
    time = np.where(rng.uniform(size=len(x)) < 0.05, np.inf, x)
    return _atlas(
        tmp_path_factory.mktemp("large"),
        values,
        time=time,
        batch=[f"b{level}" for level in rng.integers(0, 3, len(x))],
    )


def test_same_bits_on_any_threads_and_blocks(large: cytoplex.Atlas) -> None:
    def run(**options: Any) -> pl.DataFrame:
        return large.differential_expression_along(
            "time", covariates=["batch"], **options
        ).collect()

    first = run(threads=1)
    for options in ({"threads": 2}, {"threads": 7}, {}, {"memory_limit": "300MB"}):
        assert_frame_equal(run(**options), first, check_exact=True)
    changing = first["adjusted_p_value"].to_numpy() < 0.01
    assert changing[100:].all()
    assert changing[:100].sum() <= 3
    with pytest.raises(MemoryLimitError, match="CP-E401"):
        run(memory_limit="1MB")


def test_a_filter_gives_what_leaving_out_gives(large: cytoplex.Atlas) -> None:
    whole = large.differential_expression_along("time").collect()
    finite = large.filter(cell_column("time") < 2.0)
    assert_frame_equal(finite.differential_expression_along("time").collect(), whole)


def test_cells_without_a_value_are_left_out(tmp_path: Path) -> None:
    import pandas as pd

    rng = np.random.default_rng(4)
    values, x = rng.poisson(2.0, (60, 5)), rng.uniform(size=60)
    batch = np.array(["a", "b", "c"])[rng.integers(0, 3, 60)]
    missing = x.copy()
    missing[:4] = [np.nan, np.inf, -np.inf, np.nan]
    labels = pd.Categorical([*batch[:9], None, *batch[10:]])
    atlas = _atlas(tmp_path / "all", values, x=missing, batch=labels)
    kept = np.setdiff1d(np.arange(60), [0, 1, 2, 3, 9])
    expected = _atlas(tmp_path / "kept", values[kept], x=x[kept], batch=batch[kept])
    frames = [
        each.differential_expression_along("x", covariates=["batch"]).collect()
        for each in (atlas, expected)
    ]
    assert_frame_equal(*frames)


def test_a_rise_a_fall_and_a_peak(tmp_path: Path) -> None:
    x = np.linspace(0, 1, 200)
    noise = np.random.default_rng(5).normal(scale=0.2, size=(200, 5))
    shapes = [x, 1 - x, np.exp(-(((x - 0.5) / 0.1) ** 2)), 0 * x, 0 * x]
    values = np.stack(shapes, axis=1) + noise
    values[:, 4] = 3.0  # does not vary
    atlas = _atlas(tmp_path, values, x=x)
    frame = atlas.differential_expression_along("x").collect()
    rise, fall, peak, flat, constant = frame.iter_rows(named=True)
    assert rise["correlation"] > 0.7
    assert fall["correlation"] < -0.7
    assert abs(peak["correlation"]) < 0.2
    assert max(row["p_value"] for row in (rise, fall, peak)) < 1e-10
    assert flat["p_value"] > 0.01
    assert [constant[name] for name in COLUMNS[1:]] == [None] * 4
    # A straight line does not find the peak.
    line = atlas.differential_expression_along("x", degrees_of_freedom=1).collect()
    assert line["p_value"][2] > 0.01


def test_a_perfect_fit(tmp_path: Path) -> None:
    x = np.arange(16.0)
    atlas = _atlas(tmp_path, np.stack([x, 15 - x, x % 2], axis=1), x=x)
    frame = atlas.differential_expression_along("x", degrees_of_freedom=2).collect()
    assert frame["statistic"][:2].to_list() == [np.inf, np.inf]
    assert frame["p_value"][:2].to_list() == [0.0, 0.0]
    np.testing.assert_allclose(frame["correlation"][:2], [1, -1], rtol=1e-12)


def test_the_scale_of_the_column_does_not_matter(tmp_path: Path) -> None:
    rng = np.random.default_rng(6)
    x = rng.uniform(-1, 1, 80)
    columns = {"x": x, "huge": x * 1.7e308, "tiny": x * 1e-300, "far": x + 1e6}
    atlas = _atlas(tmp_path, rng.poisson(2.0, (80, 4)), **columns)
    expected = atlas.differential_expression_along("x").collect()
    for name in ("huge", "tiny", "far"):
        frame = atlas.differential_expression_along(name).collect()
        assert_frame_equal(frame, expected, rel_tol=1e-7, abs_tol=1e-9)


def test_most_cells_at_one_value(tmp_path: Path) -> None:
    """Quantiles of the cells would put knots on each other; those of the distinct values do
    not."""
    rng = np.random.default_rng(7)
    x = np.concatenate([np.zeros(150), np.arange(1, 9).repeat(10)]).astype(np.int64)
    values = rng.poisson(2.0, (len(x), 6)).astype(np.float64)
    atlas = _atlas(tmp_path, values, x=x)
    frame = atlas.differential_expression_along("x", degrees_of_freedom=4).collect()
    # The knots are at 0, 2, 4, 6 and 8.
    curve = np.stack(
        [np.maximum(x - knot, 0.0) ** 3 / (8 - knot) for knot in (0, 2, 4, 6)], axis=1
    )
    curve = np.column_stack(
        [np.ones(len(x)), x, *(curve[:, :3] - curve[:, 3:]).T]
    ).astype(np.float64)
    residual = values - curve @ np.linalg.lstsq(curve, values, rcond=None)[0]
    left = (residual**2).sum(axis=0)
    total = ((values - values.mean(axis=0)) ** 2).sum(axis=0)
    expected = (total - left) / 4 / (left / (len(x) - 5))
    np.testing.assert_allclose(frame["statistic"], expected, rtol=1e-10)


def test_as_few_values_as_the_curve_needs(tmp_path: Path) -> None:
    """A curve through every distinct value is a one-way analysis of variance."""
    rng = np.random.default_rng(8)
    x = np.array([0.0, 1.0, 5.0, 6.0]).repeat(6)
    values = rng.poisson(3.0, (24, 5))
    atlas = _atlas(tmp_path, values, x=x)
    frame = atlas.differential_expression_along("x", degrees_of_freedom=3).collect()
    expected = stats.f_oneway(*(values[x == level] for level in np.unique(x)))
    np.testing.assert_allclose(frame["statistic"], expected.statistic, rtol=1e-10)
    np.testing.assert_allclose(frame["p_value"], expected.pvalue, rtol=1e-9)


def test_after_an_aggregate_and_a_feature_filter(tmp_path: Path) -> None:
    rng = np.random.default_rng(9)
    values = rng.poisson(1.0, (120, 6))
    values[:, 2] = 0
    sample = [f"s{cell % 20:02}" for cell in range(120)]
    atlas = _atlas(tmp_path, values, sample=sample)
    samples = atlas.aggregate("sample", layer="counts").with_cells(
        time=total_counts(layer="counts")
    )
    kept = samples.select_features(["g5", "g1", "g2"])
    frame = kept.differential_expression_along("time", degrees_of_freedom=2).collect()
    sums = np.stack([values[cell::20].sum(axis=0) for cell in range(20)])
    ids = [int(name[1:]) for name in frame["feature_id"]]
    assert sorted(ids) == [1, 2, 5]
    tested = [index for index in range(3) if ids[index] != 2]
    x = sums.sum(axis=1).astype(np.float64)
    expected = _numpy_tests(sums[:, [ids[index] for index in tested]], x, 2)
    np.testing.assert_allclose(frame[tested]["statistic"], expected[:, 1], rtol=1e-9)
    assert frame["statistic"].null_count() == 1


@pytest.fixture(scope="module")
def small(tmp_path_factory: pytest.TempPathFactory) -> cytoplex.Atlas:
    n_cells = 1100
    x = np.arange(n_cells) / n_cells
    third = np.arange(n_cells) % 3
    return _atlas(
        tmp_path_factory.mktemp("small"),
        np.random.default_rng(10).poisson(2.0, (n_cells, 3)),
        x=x,
        constant=np.full(n_cells, 2.5),
        nothing=np.full(n_cells, np.inf),
        three=third,
        flag=third == 0,
        batch=[f"b{level}" for level in third],
        own=[f"o{cell}" for cell in range(n_cells)],
    )


@pytest.mark.parametrize(
    ("name", "options", "message"),
    [
        ("constant", {}, "every cell has the same value, 2.5"),
        ("nothing", {}, "no cell has a finite value"),
        ("three", {}, "3 distinct values, .* 5 degrees .* needs 6(.|\n)*freedom=2 or"),
        ("x", {"covariates": ["own"]}, "more than 1000 combinations"),
        (
            "three",
            {"covariates": ["batch"], "degrees_of_freedom": 2},
            "the covariates determine its value",
        ),
    ],
)
def test_cells_that_cannot_be_fitted(
    small: cytoplex.Atlas, name: str, options: dict[str, Any], message: str
) -> None:
    frame = small.differential_expression_along(name, **options)
    with pytest.raises(PlanError, match=message) as raised:
        frame.collect()
    assert raised.value.code == "CP-E137"


def test_too_few_cells(small: cytoplex.Atlas) -> None:
    few = small.filter(cell_column("x") < 5.5 / 1100)
    with pytest.raises(PlanError, match="6 cells .* too few for the 6 coefficients"):
        few.differential_expression_along("x").collect()
    frame = few.differential_expression_along("x", degrees_of_freedom=4).collect()
    assert frame["p_value"].null_count() == 0
    none = small.filter(cell_column("x") > 2.0)
    with pytest.raises(PlanError, match="no cell has a finite value"):
        none.differential_expression_along("x").collect()


@pytest.mark.parametrize(
    ("name", "options", "error", "message"),
    [
        ("batch", {}, PlanError, "CP-E215: .*Enum, not numbers"),
        ("flag", {}, PlanError, "CP-E215: .*Boolean, not numbers"),
        ("time", {}, MissingMemberError, "CP-E109"),
        ("x", {"layer": "log1p"}, MissingMemberError, "CP-E109"),
        ("x", {"covariates": ["x"]}, PlanError, "CP-E215"),
        ("x", {"covariates": ["batch", "batch"]}, PlanError, "CP-E215"),
        ("x", {"covariates": ["constant"]}, PlanError, "CP-E215: .*measurements"),
        ("x", {"degrees_of_freedom": 0}, PlanError, "CP-E215"),
        ("x", {"degrees_of_freedom": 2.5}, PlanError, "CP-E215"),
        ("x", {"method": "loess"}, PlanError, "CP-E215"),
        ("x", {"threads": 0}, PlanError, "CP-E215"),
        ("x", {"memory_limit": "lots"}, PlanError, "CP-E215"),
    ],
)
def test_arguments_are_checked_when_called(
    small: cytoplex.Atlas,
    name: str,
    options: dict[str, Any],
    error: type[Exception],
    message: str,
) -> None:
    with pytest.raises(error, match=message):
        small.differential_expression_along(name, **options)


def test_a_layer_is_needed(tmp_path: Path) -> None:
    _atlas(tmp_path, np.eye(8), x=np.arange(8.0))
    atlas = cytoplex.scan(tmp_path / "cells.cpx")
    with pytest.raises(ResolutionError, match="CP-E211"):
        atlas.differential_expression_along("x")


def test_a_value_that_is_not_finite_is_refused(tmp_path: Path) -> None:
    values = np.ones((12, 2))
    values[3, 1] = np.inf
    atlas = _atlas(tmp_path, values, x=np.arange(12.0))
    with pytest.raises(PlanError, match="CP-E215: .*holds the value inf"):
        atlas.differential_expression_along("x").collect()


def test_a_huge_number_of_degrees_is_refused(small: cytoplex.Atlas) -> None:
    frame = small.differential_expression_along("x", degrees_of_freedom=2**64 - 1)
    with pytest.raises(PlanError, match="1100 distinct values"):
        frame.collect()
