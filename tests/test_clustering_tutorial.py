"""Task 10.7: scanpy's clustering tutorial, end to end, in cytoplex.

Done when: the notebook runs end to end in the full check, and its results are compared with
scanpy's run of the tutorial (QC columns and HVG sets equal; PCA variance to 1e-3;
Leiden adjusted Rand index and UMAP trustworthiness reported).

``docs/tutorials/clustering.py`` runs as a script, in its own process, on the
tutorial's two samples (fetched into the fixture cache, SHA-256 checked) and must draw
every plot. scanpy's run of the same tutorial (``clustering_scanpy.py``) is the
reference: it is computed once per set of reference package versions and cached next
to the samples, since it does not change between cytoplex commits. The comparison table is
printed (``pytest -s``) and the measured values are held to the bounds below.
Skips the comparison without scanpy.
"""

import hashlib
import importlib.metadata
import json
import subprocess
import sys
from pathlib import Path

import polars as pl
import pytest
from fixtures.pbmc import CACHE_DIR
from fixtures.tutorial_samples import TUTORIAL_SAMPLES, fetch_tutorial_samples
from parity import tolerance

anndata = pytest.importorskip("anndata")
pytest.importorskip("cellestial")

TUTORIALS = Path(__file__).parents[1] / "docs" / "tutorials"
PLOTS = (
    "qc_violins",
    "qc_scatter",
    "highly_variable_genes",
    "pca",
    "pca_3_4",
    "umap_sample",
    "umap_leiden",
    "umap_doublets",
    "umap_qc",
    "umap_resolutions",
    "markers_res_0.02",
    "markers_res_0.50",
    "ranked_genes",
    "umap_cluster_7_genes",
)
# The packages whose versions decide scanpy's result; a change recomputes it.
REFERENCE_PACKAGES = (
    "scanpy",
    "anndata",
    "numpy",
    "scipy",
    "scikit-learn",
    "scikit-image",
    "umap-learn",
    "pynndescent",
    "numba",
    "igraph",
    "leidenalg",
)
# Doublets: cytoplex's exact search calls 249 to 255 in s1d1 and 181 to 207 in s1d3 over
# seeds 0 to 5, as scanpy's with `use_approx_neighbors=False`; the tutorial's scanpy run
# (pynndescent) calls 213, of which cytoplex calls 211. Scores correlate 0.987.
DOUBLET_CALLS = (400, 480)
# The comparisons with scanpy's run use the parity table (task 10.2,
# tests/parity/tolerances.toml: `tutorial.*`, each with what was measured).


def _run(script: Path, *arguments: Path) -> None:
    completed = subprocess.run(
        [sys.executable, str(script), *map(str, arguments)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert completed.returncode == 0, completed.stderr[-4000:]


@pytest.fixture(scope="module")
def samples() -> dict[str, Path]:
    return fetch_tutorial_samples()


@pytest.fixture(scope="module")
def cytoplex_run(
    samples: dict[str, Path], tmp_path_factory: pytest.TempPathFactory
) -> Path:
    """The tutorial's output folder, written by the notebook run as a script."""
    output = tmp_path_factory.mktemp("clustering") / "output"
    _run(TUTORIALS / "clustering.py", samples["s1d1"], samples["s1d3"], output)
    return output


def _reference_key() -> str:
    digest = hashlib.sha256()
    digest.update((TUTORIALS / "clustering_scanpy.py").read_bytes())
    for sample in TUTORIAL_SAMPLES:
        digest.update(sample.sha256.encode())
    for package in REFERENCE_PACKAGES:
        digest.update(f"{package}=={importlib.metadata.version(package)}".encode())
    return digest.hexdigest()[:16]


@pytest.fixture(scope="module")
def scanpy_reference(samples: dict[str, Path]) -> Path:
    """scanpy's processed ``AnnData`` of the tutorial, computed once and cached."""
    pytest.importorskip("scanpy")
    path = CACHE_DIR / "clustering_tutorial" / f"scanpy-{_reference_key()}.h5ad"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".part.h5ad")
        _run(
            TUTORIALS / "clustering_scanpy.py",
            samples["s1d1"],
            samples["s1d3"],
            partial,
        )
        partial.replace(path)
    return path


def test_notebook_runs_and_draws_every_plot(cytoplex_run: Path) -> None:
    for name in PLOTS:
        assert (cytoplex_run / f"{name}.png").stat().st_size > 0, name
    run = json.loads((cytoplex_run / "run.json").read_text())
    assert run["total"] > 0
    result = anndata.read_h5ad(cytoplex_run / "cytoplex.h5ad")
    # One plan over every kept feature (task 6.14): PCA on the highly variable genes
    # (`features=`), the ranking and the plots on all of them.
    assert result.n_vars == len(run["kept_features"]) > 2000
    assert int(result.var["highly_variable"].sum()) == 2000
    assert {"X_pca", "X_umap"} <= set(result.obsm)
    ranked = pl.read_parquet(cytoplex_run / "ranked.parquet")
    assert ranked["feature_id"].n_unique() == result.n_vars


def test_matches_scanpys_run(
    cytoplex_run: Path, scanpy_reference: Path, samples: dict[str, Path]
) -> None:
    from clustering_compare import compare, scanpy_gene_ids, table

    run = json.loads((cytoplex_run / "run.json").read_text())
    result = compare(
        anndata.read_h5ad(cytoplex_run / "cytoplex.h5ad"),
        anndata.read_h5ad(scanpy_reference),
        scanpy_gene_ids(samples["s1d1"]),
        run["kept_features"],
        pl.read_parquet(cytoplex_run / "ranked.parquet"),
    )
    print(table(result))

    assert result.same_cells
    assert all(result.qc_counts_equal.values()), result.qc_counts_equal
    # cytoplex's Float64 percentages against scanpy's float32: one float32 rounding.
    qc_percent = tolerance("tutorial.qc_percent")
    assert max(result.qc_percent_error.values()) <= qc_percent, result.qc_percent_error
    assert result.same_features
    assert result.hvg_cytoplex == result.hvg_scanpy == result.hvg_common == 2000
    assert result.pca_variance_error <= tolerance("tutorial.pca_variance")
    for column, (_, _, ari) in result.leiden.items():
        assert ari >= tolerance("tutorial.leiden_ari"), (column, ari)
    for neighbors, (cytoplex, scanpy) in result.trustworthiness.items():
        margin = tolerance("tutorial.trustworthiness_margin")
        assert cytoplex >= scanpy - margin, (neighbors, cytoplex, scanpy)
    cytoplex_calls, scanpy_calls, both, correlation = result.doublets
    assert DOUBLET_CALLS[0] <= cytoplex_calls <= DOUBLET_CALLS[1], result.doublets
    assert both >= tolerance("tutorial.doublet_shared") * scanpy_calls, result.doublets
    assert correlation >= tolerance("tutorial.doublet_score_correlation"), (
        result.doublets
    )
    overlaps = list(result.marker_overlap.values())
    assert sum(overlaps) / len(overlaps) >= tolerance("tutorial.marker_overlap"), (
        overlaps
    )
