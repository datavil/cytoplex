"""Time cytoplex plan prefixes to attribute run time to steps (each prefix runs from scratch)."""

from __future__ import annotations

import json
import shutil
import sys
import time
from pathlib import Path
from typing import Literal

import cytoplex as cp
from cytoplex import cell_column, feature_column, qc
from cytoplex._cytoplex import Atlas


def build_prefixes(
    store_path: str, search: Literal["exact", "approximate"] = "exact"
) -> dict[str, Atlas]:
    """Return the workflow's plan cut after each step, in order.

    Parameters
    ----------
    store_path : str
        Converted cytoplex store.
    search : {"exact", "approximate"}, default="exact"
        Neighbour search.

    Returns
    -------
    dict[str, cp.Atlas]
        Step name to the plan ending at that step.
    """
    mito = feature_column("symbol").str.starts_with("MT-")
    prefixes: dict[str, Atlas] = {}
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
    )
    prefixes["qc_filter"] = plan
    plan = plan.normalize_total(1e4, into="normalized").log1p(
        layer="normalized", into="log1p"
    )
    prefixes["normalize_log1p"] = plan
    plan = plan.highly_variable_genes(layer="log1p", n_top_genes=2000).filter(
        feature_column("highly_variable")
    )
    prefixes["hvg"] = plan
    plan = plan.pca(layer="log1p", into="X_pca", n_components=50, seed=0)
    prefixes["pca"] = plan
    plan = plan.neighbors("X_pca", n_neighbors=15, search=search, seed=0)
    prefixes["neighbors"] = plan
    plan = plan.leiden(seed=0, into="leiden")
    prefixes["leiden"] = plan
    if "--with-umap" in sys.argv:
        prefixes["umap"] = plan.umap(into="X_umap", seed=0)
    return prefixes


if __name__ == "__main__":
    store_path, output_path = sys.argv[1], sys.argv[2]
    cumulative: dict[str, float] = {}
    for step_name, plan in build_prefixes(store_path).items():
        shutil.rmtree(output_path, ignore_errors=True)
        Path(output_path).unlink(missing_ok=True)
        start = time.perf_counter()
        plan.sink_zarr(output_path)
        cumulative[step_name] = round(time.perf_counter() - start, 2)
        print(step_name, cumulative[step_name], flush=True)
    print(json.dumps(cumulative))
