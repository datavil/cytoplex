"""Task 6.20: pseudobulk differential expression, ``aggregate`` over several columns
then ``Atlas.differential_expression(method="deseq2")``.

Done when: log2 fold changes, p-values and adjusted p-values match PyDESeq2 within
stated tolerances on a fixture with replicates; groups below the count threshold are
dropped as edgeR's ``filterByExpr`` does; deviations.md records any difference.

Parity: PyDESeq2 (``DeseqDataSet(...).differential_expression()`` then ``DeseqStats(...).summary()``)
on scanpy's ``get.aggregate`` sums with decoupler's port of edgeR's ``filterByExpr``;
tolerances ``deseq2.base_mean``, ``deseq2.log2_fold_change`` and ``deseq2.tests``
(``tests/parity/tolerances.toml``). The fixtures are synthetic single-cell counts
(gamma-Poisson cells, per-sample biological variation, 10% of features changed in one
cell type) with 4 or 8 samples per condition, so the fit takes each of PyDESeq2's
paths: the parametric and the mean dispersion trend, Cook's outliers dropped (fewer
than 7 replicates) and refitted (7 or more), and a covariate.

Three steps follow R's DESeq2 where PyDESeq2 0.7 does not (issue #65). The tolerances stay;
``_fit_as_r`` gives PyDESeq2 R's genes for the dispersion trend, a feature emptied by the
outlier replacement has a test of its own, and 3 or fewer residual degrees of freedom are
compared with DESeq2's function in the Rust tests (``deseq2_prior.rs``).
"""

# pandas, anndata, scanpy, decoupler and pydeseq2 ship without complete type
# information; strict pyright cannot see their types, so the unknown-type checks are
# relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUnknownParameterType=false, reportMissingParameterType=false
# pyright: reportMissingImports=false, reportAttributeAccessIssue=false

import json
import warnings
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from cytoplex import _cytoplex, cell_column
from cytoplex.errors import MissingMemberError, PlanError, ResolutionError
from parity import tolerance

N_FEATURES = 400
BY = ["sample", "condition", "cell_type"]


def _write(
    path: Path, n_per_condition: int, seed: int, *, outliers: bool = False
) -> Path:
    """A synthetic single-cell store: ``2 * n_per_condition`` samples (``ctrl`` then
    ``stim``), each with cell types ``B`` and ``T`` (5 to 59 cells each), a ``donor``
    (3 donors in turn); 40 features change by 2^(+-1.5) in ``stim`` B cells. With
    ``outliers``, the first cell gets 2000 more counts in its first 5 features."""
    anndata = pytest.importorskip("anndata")
    import pandas as pd
    from scipy.sparse import csr_matrix

    rng = np.random.default_rng(seed)
    base = np.exp(rng.normal(-1.0, 1.6, N_FEATURES))
    log_fold = np.zeros(N_FEATURES)
    changed = rng.choice(N_FEATURES, 40, replace=False)
    log_fold[changed] = rng.choice([-1.5, 1.5], 40)
    blocks: list[Any] = []
    labels: list[tuple[str, str, str, str]] = []
    for index in range(2 * n_per_condition):
        sample = f"s{index:02d}"
        condition = "ctrl" if index < n_per_condition else "stim"
        donor = f"d{index % 3}"
        depth = np.exp(rng.normal(0.0, 0.3))
        biological = np.exp(rng.normal(0.0, 0.35, N_FEATURES))
        for cell_type in ["B", "T"]:
            n_cells = int(rng.integers(5, 60))
            mean = base * depth * biological * (1.5 if cell_type == "T" else 1.0)
            if condition == "stim" and cell_type == "B":
                mean = mean * np.exp(log_fold)
            rate = rng.gamma(2.0, mean / 2.0, size=(n_cells, N_FEATURES))
            blocks.append(rng.poisson(rate))
            labels += [(sample, condition, cell_type, donor)] * n_cells
    counts = np.vstack(blocks).astype(np.float32)
    if outliers:
        counts[0, :5] += 2000
    obs = pd.DataFrame(
        labels,
        columns=["sample", "condition", "cell_type", "donor"],
        index=[f"c{index}" for index in range(len(labels))],
    )
    for column in obs.columns:
        obs[column] = pd.Categorical(obs[column])
    adata = anndata.AnnData(
        csr_matrix(counts),
        obs=obs,
        var=pd.DataFrame(index=[f"g{index}" for index in range(N_FEATURES)]),
    )
    adata.write_h5ad(path / "cells.h5ad")
    import cytoplex

    cytoplex.convert(path / "cells.h5ad", path / "cells.cpx")
    return path


def _pseudobulk(path: Path, covariates: list[str]) -> Any:
    """scanpy's sums of the B cells by sample, as PyDESeq2 takes them (labels as
    categories, ``ctrl`` first)."""
    sc = pytest.importorskip("scanpy")
    anndata = pytest.importorskip("anndata")
    adata = anndata.read_h5ad(path / "cells.h5ad")
    bulk = sc.get.aggregate(adata, by=[*BY, *covariates], func="sum")
    bulk = bulk[bulk.obs["cell_type"] == "B"].copy()
    bulk.X = bulk.layers["sum"]
    bulk.obs = bulk.obs.astype(str).astype("category")
    return bulk


def _fit_as_r(dds: Any) -> None:
    """``dds.deseq2()``, the parametric trend fitted on the genes R's DESeq2 takes.

    PyDESeq2 0.7 starts from every gene and never takes back one it dropped. R
    (``estimateDispersionsFit`` and ``parametricDispersionFit``) leaves out the genes at the
    minimum dispersion and selects again before each fit, the first included; so does
    PyDESeq2 after 0.7 (scverse/PyDESeq2#566 and #575). Only that selection is replaced: the
    GLM and every other step are PyDESeq2's.
    """

    def fit_trend(vst: bool = False) -> None:
        genes = dds.var.loc[dds.non_zero_genes]
        genes = genes[genes["genewise_dispersions"] > 100 * dds.min_disp]
        dispersions = genes["genewise_dispersions"]
        covariate = 1 / genes["_normed_means"]
        coefficients = np.array([0.1, 1.0])
        for _ in range(11):
            old = coefficients
            ratio = dispersions / (old[0] + old[1] * covariate)
            used = (ratio > 1e-4) & (ratio < 15)
            coefficients, _, converged = dds.inference.dispersion_trend_gamma_glm(
                covariate[used], dispersions[used]
            )
            if not converged or (coefficients <= 1e-10).any():
                break
            if (np.log(coefficients / old) ** 2).sum() < 1e-6:
                dds.uns["trend_coeffs"] = dict(
                    zip(("a0", "a1"), map(float, coefficients), strict=True)
                )
                dds.uns["disp_function_type"] = "parametric"
                dds.var["fitted_dispersions"] = (
                    coefficients[0] + coefficients[1] / dds.var["_normed_means"]
                ).where(dds.var["non_zero"])
                return
        dds._fit_mean_dispersion_trend(vst)

    dds._fit_parametric_dispersion_trend = fit_trend
    dds.deseq2()


def _reference(path: Path, covariates: list[str], **filter_options: Any) -> Any:
    """PyDESeq2's results on the features decoupler's ``filter_by_expr`` keeps."""
    pytest.importorskip("pydeseq2")
    decoupler = pytest.importorskip("decoupler")
    import pandas as pd
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    bulk = _pseudobulk(path, covariates)
    keep = decoupler.pp.filter_by_expr(
        bulk, group="condition", inplace=False, **filter_options
    )
    bulk = bulk[:, keep].copy()
    counts = pd.DataFrame(
        np.asarray(bulk.X).astype(np.int64),
        index=bulk.obs_names,
        columns=bulk.var_names,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dds = DeseqDataSet(
            counts=counts,
            metadata=bulk.obs,
            design="~" + " + ".join([*covariates, "condition"]),
            quiet=True,
        )
        _fit_as_r(dds)
        stats = DeseqStats(dds, contrast=["condition", "stim", "ctrl"], quiet=True)
        stats.summary()
    return stats.results_df, dds


def _samples(path: Path, covariates: list[str]) -> _cytoplex.Atlas:
    """The B cells' pseudobulk samples, as cytoplex aggregates them."""
    return (
        _cytoplex.scan(path / "cells.cpx")
        .aggregate([*BY, *covariates], layer="counts")
        .filter(cell_column("cell_type") == "B")
    )


def _assert_close(
    cytoplex: pl.Series, reference: Any, rtol: float, atol: float
) -> None:
    """Equal null/NaN patterns, then values within ``rtol`` or ``atol``."""
    ours = cytoplex.cast(pl.Float64).fill_null(np.nan).to_numpy()
    theirs = np.asarray(reference, dtype=np.float64)
    np.testing.assert_array_equal(np.isnan(ours), np.isnan(theirs))
    np.testing.assert_allclose(ours, theirs, rtol=rtol, atol=atol, equal_nan=True)


# (samples per condition, seed, outliers, covariates, the paths PyDESeq2 takes)
CASES = [
    pytest.param(4, 1, False, [], id="parametric-trend"),
    pytest.param(4, 1, False, ["donor"], id="donor-covariate"),
    pytest.param(4, 7, True, [], id="cooks-outliers-dropped"),
    pytest.param(8, 3, True, [], id="mean-trend-cooks-refit"),
    pytest.param(8, 4, True, [], id="parametric-trend-cooks-refit"),
]


@pytest.mark.parametrize(("per_condition", "seed", "outliers", "covariates"), CASES)
def test_matches_pydeseq2(
    tmp_path: Path,
    per_condition: int,
    seed: int,
    outliers: bool,
    covariates: list[str],
) -> None:
    _write(tmp_path, per_condition, seed, outliers=outliers)
    reference, dds = _reference(tmp_path, covariates)
    frame = (
        _samples(tmp_path, covariates)
        .differential_expression(
            "condition", test="stim", reference="ctrl", covariates=covariates
        )
        .collect()
    )
    # The features filterByExpr keeps, in feature order.
    assert frame["feature_id"].to_list() == reference.index.tolist()
    _assert_close(
        frame["base_mean"],
        reference["baseMean"],
        rtol=tolerance("deseq2.base_mean"),
        atol=0.0,
    )
    _assert_close(
        frame["log2_fold_change"],
        reference["log2FoldChange"],
        rtol=0.0,
        atol=tolerance("deseq2.log2_fold_change"),
    )
    for column, name in [
        ("log2_fold_change_se", "lfcSE"),
        ("statistic", "stat"),
        ("p_value", "pvalue"),
        ("adjusted_p_value", "padj"),
    ]:
        _assert_close(
            frame[column], reference[name], rtol=tolerance("deseq2.tests"), atol=0.0
        )
    # The fixtures take the paths they are named for.
    trend = dds.uns["disp_function_type"]
    if seed == 3:
        assert trend == "mean"
    elif covariates or seed in (1, 4):
        assert trend == "parametric"
    if per_condition == 8:
        assert dds.var["refitted"].sum() > 0
    if seed == 7:
        assert reference["pvalue"].isna().sum() > 0


def test_features_follow_filter_by_expr(tmp_path: Path) -> None:
    """edgeR's rule through decoupler's port, at its defaults and other settings."""
    decoupler = pytest.importorskip("decoupler")
    _write(tmp_path, 8, 5)
    bulk = _pseudobulk(tmp_path, [])
    samples = _samples(tmp_path, [])
    # (min_count, min_total_count, large_n, min_proportion): edgeR's defaults, then
    # higher thresholds, then a share of samples counting from 3 on.
    for min_count, min_total_count, large_n, min_proportion in [
        (10, 15, 10, 0.7),
        (30, 100, 10, 0.7),
        (10, 15, 3, 0.5),
    ]:
        keep = decoupler.pp.filter_by_expr(
            bulk,
            group="condition",
            inplace=False,
            min_count=min_count,
            min_total_count=min_total_count,
            large_n=large_n,
            min_prop=min_proportion,
        )
        frame = samples.differential_expression(
            "condition",
            test="stim",
            reference="ctrl",
            min_count=min_count,
            min_total_count=min_total_count,
            large_n=large_n,
            min_proportion=min_proportion,
        ).collect()
        assert frame["feature_id"].to_list() == list(keep), min_count
    every = samples.differential_expression(
        "condition", test="stim", reference="ctrl", filter_by_expression=False
    ).collect()
    assert every.height == N_FEATURES


def test_groups_with_few_cells_are_dropped(tmp_path: Path) -> None:
    """``n_cells`` counts each group's cells as scanpy's ``n_obs_aggregated``; a
    filter on it drops the small groups before the test."""
    _write(tmp_path, 4, 1)
    bulk = _pseudobulk(tmp_path, [])
    atlas = _samples(tmp_path, [])
    cells = atlas.cells.to_polars()
    assert cells["cell_id"].to_list() == bulk.obs_names.tolist()
    assert (
        cells["n_cells"].to_list() == bulk.obs["n_obs_aggregated"].astype(int).tolist()
    )
    large = atlas.filter(cell_column("n_cells") >= 20)
    kept = large.cells.to_polars()["cell_id"].to_list()
    assert kept == [
        name
        for name, size in zip(cells["cell_id"], cells["n_cells"], strict=True)
        if size >= 20
    ]
    frame = large.differential_expression(
        "condition", test="stim", reference="ctrl"
    ).collect()
    assert frame.height > 0


def test_aggregate_by_several_columns_matches_scanpy(tmp_path: Path) -> None:
    sc = pytest.importorskip("scanpy")
    anndata = pytest.importorskip("anndata")
    _write(tmp_path, 4, 1)
    adata = anndata.read_h5ad(tmp_path / "cells.h5ad")
    by = ["cell_type", "donor", "condition"]
    reference = sc.get.aggregate(adata, by=by, func="sum")
    result = _cytoplex.scan(tmp_path / "cells.cpx").aggregate(by, layer="counts")
    cells = result.cells.to_polars()
    assert cells.columns == ["cell_id", *by, "n_cells"]
    assert cells["cell_id"].to_list() == reference.obs_names.tolist()
    for column in by:
        assert (
            cells[column].cast(pl.String).to_list()
            == reference.obs[column].astype(str).tolist()
        )
    sums = result.to_anndata().X
    assert sums is not None
    np.testing.assert_array_equal(np.asarray(sums.toarray()), reference.layers["sum"])
    assert 'by=["cell_type", "donor", "condition"]' in str(result)


def test_the_result_is_the_same_on_any_thread_count(tmp_path: Path) -> None:
    _write(tmp_path, 8, 4, outliers=True)
    samples = _samples(tmp_path, [])
    frames = [
        samples.differential_expression(
            "condition", test="stim", reference="ctrl", threads=threads
        ).collect()
        for threads in (1, 3, 8)
    ]
    assert frames[0].equals(frames[1])
    assert frames[0].equals(frames[2])


def test_plan_json_round_trips_a_list_of_columns(tmp_path: Path) -> None:
    _write(tmp_path, 4, 1)
    atlas = _samples(tmp_path, [])
    text = atlas.to_json()
    steps = [node["step"] for node in json.loads(text)["nodes"]]
    assert {"method": "aggregate", "by": BY, "layer": "counts", "how": "sum"} in steps
    again = _cytoplex.from_json(text)
    assert again.to_json() == text
    assert again.cells.to_polars().equals(atlas.cells.to_polars())


def test_errors_are_coded(tmp_path: Path) -> None:
    _write(tmp_path, 4, 1)
    scan = _cytoplex.scan(tmp_path / "cells.cpx")
    samples = _samples(tmp_path, [])
    with pytest.raises(PlanError, match=r"CP-E215") as raised:
        samples.differential_expression("condition", test="ctrl", reference="ctrl")
    assert "reference='ctrl'" in str(raised.value)
    with pytest.raises(PlanError, match=r"CP-E215"):
        samples.differential_expression(
            "condition", test="stim", reference="ctrl", covariates=["condition"]
        )
    with pytest.raises(PlanError, match=r"CP-E215"):
        samples.differential_expression(
            "condition", test="stim", reference="ctrl", alpha=1.0
        )
    with pytest.raises(PlanError, match=r"CP-E215"):
        samples.differential_expression(
            "condition", test="stim", reference="ctrl", min_proportion=1.5
        )
    with pytest.raises(PlanError, match=r"CP-E215.*method"):
        samples.differential_expression(
            "condition",
            method="wald",  # pyright: ignore[reportArgumentType]
            test="stim",
            reference="ctrl",
        )
    with pytest.raises(PlanError, match=r"CP-E215.*covariates"):
        samples.differential_expression(
            "condition",
            test="stim",
            reference="ctrl",
            covariates="donor",  # a str, not a list of them
        )
    with pytest.raises(PlanError, match=r"CP-E215"):
        scan.aggregate([], layer="counts")
    with pytest.raises(PlanError, match=r"CP-E215"):
        scan.aggregate(["sample", "sample"], layer="counts")
    with pytest.raises((MissingMemberError, ResolutionError), match=r"CP-E109|CP-E210"):
        samples.differential_expression("treatment", test="stim", reference="ctrl")
    # Found when the frame is collected.
    with pytest.raises(ResolutionError, match=r"CP-E214") as unknown:
        samples.differential_expression(
            "condition", test="treated", reference="ctrl"
        ).collect()
    assert "'ctrl', 'stim'" in str(unknown.value)
    means = (
        scan.aggregate(BY, layer="counts", how="mean")
        .filter(cell_column("cell_type") == "B")
        .differential_expression("condition", test="stim", reference="ctrl")
    )
    with pytest.raises(PlanError, match=r"CP-E129.*whole non-negative"):
        means.collect()
    two = samples.filter(
        (cell_column("sample") == "s00") | (cell_column("sample") == "s04")
    )
    with pytest.raises(PlanError, match=r"CP-E129.*no replicate"):
        two.differential_expression(
            "condition", test="stim", reference="ctrl"
        ).collect()


def test_two_combinations_with_one_name_are_refused(tmp_path: Path) -> None:
    """``("s_1", "T")`` and ``("s", "1_T")`` both join to ``s_1_T``: a coded error,
    not one merged group (scanpy would merge them)."""
    anndata = pytest.importorskip("anndata")
    import cytoplex
    import pandas as pd
    from cytoplex.errors import DuplicateIdError
    from scipy.sparse import csr_matrix

    obs = pd.DataFrame(
        {"sample": ["s_1", "s", "s_1"], "cell_type": ["T", "1_T", "B"]},
        index=["c0", "c1", "c2"],
    )
    adata = anndata.AnnData(
        csr_matrix(np.ones((3, 2), dtype=np.float32)),
        obs=obs,
        var=pd.DataFrame(index=["g0", "g1"]),
    )
    adata.write_h5ad(tmp_path / "names.h5ad")
    cytoplex.convert(tmp_path / "names.h5ad", tmp_path / "names.cpx")
    grouped = _cytoplex.scan(tmp_path / "names.cpx").aggregate(
        ["sample", "cell_type"], layer="counts"
    )
    with pytest.raises(DuplicateIdError, match=r"CP-E130") as raised:
        grouped.cells.to_polars()
    message = str(raised.value)
    assert "'s_1_T'" in message
    assert "('s', '1_T')" in message
    assert "('s_1', 'T')" in message


def test_low_counts_without_the_filter_match_pydeseq2(tmp_path: Path) -> None:
    """Low-count features, ``filter_by_expression=False``, 11 samples: gene-wise
    dispersions reach PyDESeq2's upper bound, ``max(10, n_samples)`` (11 here, not 10),
    which also moved the mean trend this data had before issue #65 (bug-hunter, 6.20: fold
    changes off by 0.06)."""
    anndata = pytest.importorskip("anndata")
    pytest.importorskip("pydeseq2")
    import cytoplex
    import pandas as pd
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    rng = np.random.default_rng(6)
    n_features = 300
    n_ctrl, n_stim = int(rng.integers(3, 9)), int(rng.integers(3, 9))
    condition = np.array(["ctrl"] * n_ctrl + ["stim"] * n_stim)
    base = np.exp(rng.normal(0.0, 1.6, n_features))
    depth = np.exp(rng.normal(0.0, 0.4, condition.size))
    mean = base[None] * depth[:, None]
    mean[condition == "stim", :30] *= 3
    counts = rng.negative_binomial(2, 2 / (2 + mean)).astype(np.float32)
    assert (n_ctrl, n_stim) == (5, 6)
    names = [f"s{index}" for index in range(condition.size)]
    features = [f"g{index}" for index in range(n_features)]
    obs = pd.DataFrame({"condition": pd.Categorical(condition)}, index=names)
    anndata.AnnData(counts, obs=obs, var=pd.DataFrame(index=features)).write_h5ad(
        tmp_path / "bulk.h5ad"
    )
    cytoplex.convert(tmp_path / "bulk.h5ad", tmp_path / "bulk.cpx")
    frame = (
        _cytoplex.scan(tmp_path / "bulk.cpx")
        .differential_expression(
            "condition",
            test="stim",
            reference="ctrl",
            layer="counts",
            filter_by_expression=False,
        )
        .collect()
    )
    table = pd.DataFrame(counts.astype(np.int64), index=names, columns=features)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dds = DeseqDataSet(counts=table, metadata=obs, design="~condition", quiet=True)
        _fit_as_r(dds)
        stats = DeseqStats(dds, contrast=["condition", "stim", "ctrl"], quiet=True)
        stats.summary()
    # On R's genes the trend is parametric, as R's own function finds (issue #65).
    assert dds.uns["disp_function_type"] == "parametric"
    assert bool((dds.var["genewise_dispersions"] > 10).any())
    assert bool((dds.var["dispersions"] > 10).any())
    reference = stats.results_df.loc[frame["feature_id"].to_list()]
    _assert_close(
        frame["log2_fold_change"],
        reference["log2FoldChange"],
        rtol=0.0,
        atol=tolerance("deseq2.log2_fold_change"),
    )
    for column, name in [("p_value", "pvalue"), ("adjusted_p_value", "padj")]:
        _assert_close(
            frame[column], reference[name], rtol=tolerance("deseq2.tests"), atol=0.0
        )


def test_a_feature_with_only_replaced_outliers_has_p_value_1(tmp_path: Path) -> None:
    """Issue #65: a feature whose only count is an outlier has no count left once it is
    replaced. R's DESeq2 gives it fold change 0 and p-value 1 (``results``, after the Cook's
    distance filter); PyDESeq2 0.7 lets that filter discard the p-value, and gives 1 since
    scverse/PyDESeq2#568. Every other feature is PyDESeq2 0.7's."""
    anndata = pytest.importorskip("anndata")
    pytest.importorskip("pydeseq2")
    import cytoplex
    import pandas as pd
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.ds import DeseqStats

    rng = np.random.default_rng(5)
    n_features, n_emptied = 300, 6
    condition = np.repeat(["ctrl", "stim"], 8)
    mean = np.exp(rng.normal(5.0, 1.2, n_features)) * np.ones((16, 1))
    mean[8:, 100:140] *= 3
    counts = rng.negative_binomial(10, 10 / (10 + mean))
    counts[:, :n_emptied] = 0
    counts[3, :n_emptied] = 300
    counts[5, n_emptied : n_emptied + 4] *= 50  # replaced, with counts left
    names = [f"s{index}" for index in range(16)]
    features = [f"g{index}" for index in range(n_features)]
    obs = pd.DataFrame({"condition": pd.Categorical(condition)}, index=names)
    anndata.AnnData(
        counts.astype(np.float32), obs=obs, var=pd.DataFrame(index=features)
    ).write_h5ad(tmp_path / "bulk.h5ad")
    cytoplex.convert(tmp_path / "bulk.h5ad", tmp_path / "bulk.cpx")
    frame = (
        _cytoplex.scan(tmp_path / "bulk.cpx")
        .differential_expression(
            "condition",
            test="stim",
            reference="ctrl",
            layer="counts",
            filter_by_expression=False,
        )
        .collect()
    )
    emptied = frame.head(n_emptied)
    for column, value in [
        ("base_mean", 0.0),
        ("log2_fold_change", 0.0),
        ("log2_fold_change_se", 0.0),
        ("statistic", 0.0),
        ("p_value", 1.0),
    ]:
        assert emptied[column].to_list() == [value] * n_emptied, column

    table = pd.DataFrame(counts, index=names, columns=features)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dds = DeseqDataSet(counts=table, metadata=obs, design="~condition", quiet=True)
        _fit_as_r(dds)
        stats = DeseqStats(dds, contrast=["condition", "stim", "ctrl"], quiet=True)
        stats.summary()
        # The exception: these features only, then PyDESeq2's own adjustment again.
        assert stats.p_values.iloc[:n_emptied].isna().all()
        stats.p_values.iloc[:n_emptied] = 1.0
        stats._independent_filtering()  # pyright: ignore[reportPrivateUsage]
    for column, reference in [
        ("p_value", stats.p_values),
        ("adjusted_p_value", stats.padj),
    ]:
        _assert_close(
            frame[column], reference, rtol=tolerance("deseq2.tests"), atol=0.0
        )
