"""Run the basic clustering workflow with cytoplex and print timings.

cytoplex is lazy, so the whole plan runs once in ``sink_zarr``; only conversion and the
run are timed separately.
"""

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Literal

import cytoplex as cp
from cytoplex import cell_column, feature_column, qc


def _search(value: str) -> Literal["exact", "approximate"]:
    """The neighbour search named on the command line."""
    if value == "exact":
        return "exact"
    if value == "approximate":
        return "approximate"
    raise SystemExit(f"search must be 'exact' or 'approximate', not {value!r}")


def run(
    input_path: str,
    store_path: str,
    output_path: str,
    search: Literal["exact", "approximate"],
) -> dict[str, float]:
    """Convert, then run QC → normalize → HVG → PCA → neighbours → Leiden → UMAP.

    Parameters
    ----------
    input_path : str
        Counts as ``.h5ad``.
    store_path : str
        Where the converted cytoplex store goes.
    output_path : str
        Where the processed cytoplex store goes.
    search : {"exact", "approximate"}
        Neighbour search, ``"exact"`` or ``"approximate"``.

    Returns
    -------
    dict[str, float]
        Seconds for ``convert`` and ``run``.
    """
    for path in (store_path, output_path):
        shutil.rmtree(path, ignore_errors=True)
    timings: dict[str, float] = {}
    start = time.perf_counter()
    cp.convert(input_path, store_path, layer="counts")
    timings["convert"] = time.perf_counter() - start

    mito = feature_column("symbol").str.starts_with("MT-")
    plan = (
        cp.scan(store_path)
        .with_default_layer("counts")
        .with_cells(
            n_genes_by_counts=qc.features_detected(),
            pct_counts_mt=qc.percent_counts_in(mito),
        )
        .filter(cell_column("n_genes_by_counts") >= 200)
        .filter(cell_column("n_genes_by_counts") < 2500)
        .filter(cell_column("pct_counts_mt") < 5)
        .normalize_total(1e4, into="normalized")
        .log1p(layer="normalized", into="log1p")
        .highly_variable_genes(layer="log1p", n_top_genes=2000)
        .filter(feature_column("highly_variable"))
        .pca(layer="log1p", into="X_pca", n_components=50, seed=0)
        .neighbors("X_pca", n_neighbors=15, search=search, seed=0)
        .leiden(seed=0, into="leiden")
        .umap(into="X_umap", seed=0)
    )
    start = time.perf_counter()
    plan.sink_zarr(output_path)
    timings["run"] = time.perf_counter() - start
    result = cp.scan(output_path)
    timings["n_cells_kept"] = result.count_cells()
    timings["n_clusters"] = result.cells.to_polars()["leiden"].n_unique()
    timings["store_mb"] = (
        sum(f.stat().st_size for f in Path(store_path).rglob("*") if f.is_file()) / 1e6
    )
    return timings


if __name__ == "__main__":
    input_path, store_path, output_path, search = sys.argv[1:5]
    print(json.dumps(run(input_path, store_path, output_path, _search(search))))
