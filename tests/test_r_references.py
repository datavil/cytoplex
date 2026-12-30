"""cytoplex against results the R packages computed themselves (issue #95).

What it does: compare ``normalize_dsb`` with ``dsb``, ``normalize_clr`` with Seurat,
``differential_expression`` with DESeq2, ``remove_ambient`` with SoupX and ``gsea`` with
fgsea, on inputs and results stored by ``python -m fixtures.make_r_references``.

What it does not: run R, or repeat the tests against the Python tools (``test_dsb.py``,
``test_clr.py``, ``test_deseq2.py``, ``test_ambient_rna.py``, ``test_enrichment.py``).
"""

# anndata, pandas and scipy ship without complete type information; strict pyright cannot
# see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import gsea

pytest.importorskip("anndata")

import pandas as pd
from anndata import AnnData
from fixtures.interop import to_anndata
from fixtures.make_r_references import (
    DESEQ2_CASES,
    SOUPX_SHOWN,
    Arrays,
    load_r_references,
)
from fixtures.registry import load_fixture
from numpy.typing import NDArray
from parity import tolerance
from parity.matrices import paired
from parity.side_by_side import assert_close, column, to_dense
from scipy.sparse import csr_matrix


@pytest.fixture(scope="module")
def r() -> Arrays:
    return load_r_references()


def _atlas(counts: Any, folder: Path, **cells: Any) -> cytoplex.Atlas:
    """The counts in a store, features ``protein0`` on."""
    adata = AnnData(csr_matrix(counts, dtype=np.float32))
    adata.var_names = [f"protein{index}" for index in range(adata.n_vars)]
    adata.obs_names = [f"c{index}" for index in range(adata.n_obs)]
    for name, values in cells.items():
        adata.obs[name] = pd.Categorical(values.astype(str))
    return paired(adata, folder)


def _layer(atlas: cytoplex.Atlas, name: str) -> NDArray[np.float64]:
    return to_dense(atlas.layer(name).to_scipy())


@pytest.mark.parametrize("step", ["background", "denoise", "controls"])
@pytest.mark.parametrize("data", ["simulated", "real"])
def test_dsb(r: Arrays, tmp_path: Path, data: str, step: str) -> None:
    cells, empty = r[f"dsb/{data}/cells"], r[f"dsb/{data}/empty"]
    raw = _atlas(np.vstack([empty, cells]), tmp_path / "raw")
    # The cells are the raw matrix's last droplets, by their names.
    names = [f"c{index}" for index in range(len(empty), len(empty) + len(cells))]
    atlas = raw.filter(cytoplex.cell_column("cell_id").is_in(names))
    background = raw.dsb_background(atlas, min_counts=0, max_counts=1e9)
    controls = [f"protein{index}" for index in r[f"dsb/{data}/controls"]]
    result = atlas.normalize_dsb(
        background,
        denoise=step != "background",
        isotype_controls=controls if step == "controls" else None,
    )
    limit = tolerance("dsb.values")
    expected = r[f"r/dsb_{data}_{step}"]
    assert_close(_layer(result, "dsb"), expected, relative=limit, absolute=limit)


@pytest.mark.parametrize("per", ["cell", "feature"])
def test_seurat_clr(r: Arrays, tmp_path: Path, per: Any) -> None:
    atlas = _atlas(r["clr/counts"], tmp_path).normalize_clr(layer="counts", per=per)
    expected = r[f"r/clr_{per}"]
    assert_close(_layer(atlas, "clr"), expected, relative=tolerance("clr.values"))


@pytest.mark.parametrize("case", DESEQ2_CASES)
def test_deseq2(r: Arrays, tmp_path: Path, case: str) -> None:
    covariates = DESEQ2_CASES[case][3]
    by = ["condition", *covariates]
    counts = r[f"deseq2/{case}/counts"]
    # One cell per sample, so the pseudobulk counts are the stored ones.
    sample = np.array([f"s{index:02d}" for index in range(len(counts))])
    labels = {name: r[f"deseq2/{case}/{name}"] for name in by}
    frame = (
        _atlas(counts, tmp_path, sample=sample, **labels)
        .aggregate(["sample", *by], layer="counts")
        .differential_expression(
            "condition",
            test="stim",
            reference="ctrl",
            covariates=covariates,
            filter_by_expression=False,
        )
        .collect()
    )
    expected = r[f"r/deseq2_{case}"]
    assert_close(
        column(frame, "base_mean"),
        expected[:, 0],
        relative=tolerance("deseq2.base_mean"),
    )
    # R's dispersions are a little off the best ones (deviations.md), so these have limits
    # of their own; test_deseq2.py compares with PyDESeq2 more closely.
    p_value = {"absolute": tolerance("deseq2.r_p_value")}
    limits = {
        "log2_fold_change": {"absolute": tolerance("deseq2.r_log2_fold_change")},
        "log2_fold_change_se": {"relative": tolerance("deseq2.r_standard_error")},
        "statistic": {"absolute": tolerance("deseq2.r_statistic")},
        "p_value": p_value,
        "adjusted_p_value": p_value,
    }
    for index, (name, limit) in enumerate(limits.items(), start=1):
        assert_close(column(frame, name), expected[:, index], **limit)
    significant = expected[:, 5] < 0.05
    assert significant.sum() >= 20
    np.testing.assert_array_equal(column(frame, "adjusted_p_value") < 0.05, significant)


@pytest.mark.parametrize("case", ["estimated", "given"])
def test_soupx(r: Arrays, tmp_path: Path, case: str) -> None:
    adata: Any = to_anndata(load_fixture("pbmc3k"))
    adata.obs["cluster"] = pd.Categorical(r["soupx/clusters"].astype(str))
    atlas = paired(adata, tmp_path)
    counts = np.asarray(csr_matrix(adata.X, dtype=np.float64).sum(axis=0)).ravel()
    profile = pl.DataFrame(
        {
            "feature_id": [str(name) for name in adata.var_names],
            "counts": counts,
            "fraction": counts / counts.sum(),
        }
    )
    given = 0.2 if case == "given" else None
    atlas = atlas.remove_ambient(profile, clusters="cluster", contamination=given)
    if given is None:
        fraction = atlas.cells.to_polars()["contamination"].unique().item()
        assert fraction == pytest.approx(float(r["r/soupx_contamination"]), abs=1e-12)
    corrected: Any = csr_matrix(atlas.layer("corrected").to_scipy(), dtype=np.float64)
    limits = {
        "relative": tolerance("remove_ambient.counts"),
        "absolute": tolerance("remove_ambient.counts_near_zero"),
    }
    for axis, name in [(1, "cells"), (0, "features")]:
        sums = np.asarray(corrected.sum(axis=axis)).ravel()
        assert_close(sums, r[f"r/soupx_{case}_{name}"], **limits)
    shown = f"r/soupx_{case}_shown"
    expected = csr_matrix(
        (r[shown], (r[f"{shown}/row"], r[f"{shown}/column"])),
        shape=(len(SOUPX_SHOWN), corrected.shape[1]),
    )
    assert_close(to_dense(corrected[SOUPX_SHOWN]), to_dense(expected), **limits)


def test_fgsea(r: Arrays) -> None:
    network = pl.DataFrame({"source": r["gsea/source"], "target": r["gsea/target"]})
    ours, theirs = 100_000, 100_000
    for group in ("a", "b"):
        table = pl.DataFrame(
            {
                "feature_id": r["gsea/feature"],
                "statistic": r[f"gsea/statistic/{group}"],
            }
        )
        result = gsea(table, network, n_permutations=ours)
        frame = pl.DataFrame({"source": r["gsea/sets"]}).join(
            result, on="source", how="left", maintain_order="left"
        )
        assert set(frame["source"]) == set(result["source"])
        score, normalized, p_value, _ = r[f"r/gsea_{group}"].T
        assert_close(
            column(frame, "enrichment_score"),
            score,
            absolute=tolerance("gsea.enrichment_score"),
        )
        assert_close(
            column(frame, "normalized_score"),
            normalized,
            relative=tolerance("gsea.normalized_score"),
        )
        # As test_enrichment.py: a third or more of the random scores have the set's sign.
        found = column(frame, "p_value")
        deviation = np.sqrt(p_value * (1 - p_value) * (3 / ours + 3 / theirs))
        limit = tolerance("gsea.p_value_deviations") * deviation + 3 / theirs
        assert (np.abs(found - p_value) <= limit).all()
