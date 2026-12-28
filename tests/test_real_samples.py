"""cytoplex on larger public samples (issue #95): real empty droplets, another species,
many batches.

What it does: compares ``dsb_background`` and ``normalize_dsb`` with the R package dsb, and
``ambient_profile`` and ``remove_ambient`` with SoupX, on a CITE-seq sample with all its
6.8 million droplets (R's results are stored: ``python -m fixtures.make_droplet_references``);
and the usual workflow with scanpy, step by step (:mod:`parity.side_by_side`), on mouse
cells and on human pancreas from nine techniques.

What it does not: download the samples. Each test skips without its files, on GitHub too;
``uv run --directory tests python -m fixtures.real_samples`` gets them (497 MB).
"""

# anndata, scanpy, harmonypy, pandas and scipy ship without complete type information;
# strict pyright cannot see their types, so the unknown-type checks are relaxed in this
# file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import sys
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import feature_column

pytest.importorskip("scanpy")

import pandas as pd
import scanpy as sc
from anndata import AnnData, read_h5ad
from fixtures.make_droplet_references import (
    CONTROLS,
    EVERY,
    Arrays,
    load_droplet_references,
)
from fixtures.real_samples import cached_sample
from numpy.typing import NDArray
from parity import tolerance
from parity.matrices import paired
from parity.side_by_side import SideBySide, assert_close, to_dense
from scipy.sparse import csr_matrix


@pytest.fixture(scope="module")
def r() -> Arrays:
    return load_droplet_references()


@pytest.fixture(scope="module")
def cite(tmp_path_factory: pytest.TempPathFactory) -> dict[str, cytoplex.Atlas]:
    """The CITE-seq sample: every droplet (``raw``) and the cells."""
    folder = tmp_path_factory.mktemp("cite")
    atlases: dict[str, cytoplex.Atlas] = {}
    for name in ("raw", "cells"):
        source = cached_sample(f"cite_{name}")
        cytoplex.convert(source, folder / f"{name}.cpx")
        atlases[name] = cytoplex.scan(folder / f"{name}.cpx").with_default_layer(
            "counts"
        )
    return atlases


def _of(atlas: cytoplex.Atlas, feature_type: str) -> cytoplex.Atlas:
    return atlas.filter(feature_column("feature_type") == feature_type)


@pytest.mark.parametrize("step", ["denoise", "controls"])
def test_dsb_with_real_empty_droplets(
    cite: dict[str, cytoplex.Atlas], r: Arrays, step: str
) -> None:
    raw, cells = (_of(cite[name], "Antibody Capture") for name in ("raw", "cells"))
    background = raw.dsb_background(cells)
    assert background["n_droplets"].unique().to_list() == [int(r["n_empty"])]
    controls = CONTROLS if step == "controls" else None
    result = cells.normalize_dsb(background, isotype_controls=controls)
    limit = tolerance("dsb.values")
    assert_close(
        to_dense(result.layer("dsb").to_scipy())[::EVERY],
        r[f"dsb_{step}"],
        relative=limit,
        absolute=limit,
    )


def test_soupx_with_real_empty_droplets(
    cite: dict[str, cytoplex.Atlas], r: Arrays
) -> None:
    raw, cells = (_of(cite[name], "Gene Expression") for name in ("raw", "cells"))
    groups = pl.DataFrame({"cell_id": cells.cell_ids(), "group": r["groups"]})
    result = cells.join_cells(groups, on="cell_id").remove_ambient(
        raw.ambient_profile(), clusters="group"
    )
    fraction = result.cells.to_polars()["contamination"].unique().item()
    assert fraction == pytest.approx(float(r["soupx_contamination"]), abs=1e-12)
    corrected: Any = csr_matrix(result.layer("corrected").to_scipy(), dtype=np.float64)
    for axis, name in [(1, "cells"), (0, "features")]:
        assert_close(
            np.asarray(corrected.sum(axis=axis)).ravel(),
            r[f"soupx_{name}"],
            relative=tolerance("remove_ambient.counts"),
            absolute=tolerance("remove_ambient.counts_near_zero"),
        )


def test_mouse_against_scanpy(tmp_path: Path) -> None:
    adata = sc.read_10x_h5(cached_sample("mouse"))
    mitochondrial = adata.var_names.str.startswith("mt-")
    assert mitochondrial.sum() == 13
    ids = adata.var["gene_ids"].astype(str).to_list()
    cells = pd.DataFrame(index=adata.obs_names)
    adata = AnnData(adata.X, cells, pd.DataFrame({"mt": mitochondrial}, index=ids))
    both = SideBySide(adata, paired(adata, tmp_path / "counts"))
    both.check_quality_control("mt", (50, 100))
    both.filter_cells(min_genes=200)
    both.filter_genes(min_cells=3)
    both.copy().highly_variable_genes("seurat_v3", 2000)
    both.normalize_total(1e4)
    both.log1p()
    both.copy().highly_variable_genes("cell_ranger", 2000)
    both.highly_variable_genes("seurat", 2000)
    every_gene = both.copy()
    both.keep_highly_variable()
    both.copy().scale()
    both.pca(30)
    both.neighbors(15)
    both.leiden(1.0)

    clusters = both.adata.obs["clusters"].astype(str).to_numpy()
    ranked = AnnData(csr_matrix(every_gene.matrix().astype(np.float32)))
    ranked.var_names = every_gene.adata.var_names.to_list()
    ranked.obs_names = every_gene.adata.obs_names.to_list()
    ranked.obs["cluster"] = pd.Categorical([f"c{name}" for name in clusters])
    both = SideBySide(ranked, paired(ranked, tmp_path / "clusters"))
    both.rank_genes_groups(
        "cluster", "wilcoxon", tie_correct=True, mean_in_log_space=False
    )
    both.rank_genes_groups("cluster", "t-test")


def test_nine_techniques_against_scanpy(tmp_path: Path) -> None:
    """Every fourth gene, so that the dense comparisons stay small."""
    adata: Any = read_h5ad(cached_sample("pancreas"))
    labels = {name: adata.obs[name].astype(str) for name in ("tech", "celltype")}
    adata = AnnData(
        csr_matrix(adata.layers["counts"][:, ::4]),
        pd.DataFrame(labels, index=adata.obs_names).astype("category"),
        pd.DataFrame(index=adata.var_names[::4]),
    )
    assert adata.obs["tech"].nunique() == 9
    both = SideBySide(adata, paired(adata, tmp_path))
    del adata
    both.filter_cells(min_genes=100)
    both.filter_genes(min_cells=3)
    both.copy().aggregate(["tech", "celltype"], "sum")
    both.normalize_total(1e4)
    both.log1p()
    both.copy().highly_variable_genes("cell_ranger", 1000, "tech")
    both.highly_variable_genes("seurat", 1000, "tech")
    both.keep_highly_variable()
    both.copy().scale()
    both.rank_genes_groups(
        "celltype", "wilcoxon", tie_correct=True, mean_in_log_space=False
    )
    both.rank_genes_groups("tech", "t-test")
    both.pca(30)
    _check_harmony(both)


def _check_harmony(both: SideBySide) -> None:
    """As ``test_harmony.py``: harmonypy draws cytoplex's random numbers on macOS only."""
    harmonypy: Any = pytest.importorskip("harmonypy")
    found = both.atlas.harmony_integrate("tech", seed=0)
    ours: NDArray[Any] = found.embedding("X_pca_harmony").to_numpy()
    values = np.asarray(both.adata.obsm["X_pca"], dtype=np.float32)
    batch = both.adata.obs["tech"].astype(str).to_numpy()
    run = harmonypy.run_harmony(
        values, {"batch": batch}, "batch", random_state=0, verbose=False
    )
    theirs = np.asarray(run.Z_corr)
    if sys.platform == "darwin":
        assert_close(ours, theirs, absolute=tolerance("harmony.max_abs"))
    rows = np.linalg.norm(ours - theirs, axis=1) / np.linalg.norm(theirs, axis=1)
    limit = (
        tolerance("harmony.rows")
        if sys.platform == "darwin"
        else tolerance("harmony.rows_other_draws")
    )
    assert np.median(rows) <= limit
