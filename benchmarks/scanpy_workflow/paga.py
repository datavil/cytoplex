"""Issue #44: cytoplex's ``paga`` against scanpy's on one graph and one clustering.

Run ``harmony.py prepare`` and ``diffusion.py prepare`` first: they write the stores
``graph_N.cpx`` of pbmc3k (2,700 cells), two tutorial samples (17,041) and a simulated tree
(100,000), 15 neighbours each. Both tools get the same graph and the labels of cytoplex's
Leiden. Prints the median seconds of each (cytoplex reads the graph and labels from a store
each time, scanpy has them in memory) and the largest difference:

    uv run python paga.py DIR --cells 100000
"""

# scanpy, anndata and pandas ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import argparse
import statistics
import tempfile
import time
from pathlib import Path
from typing import Any

import anndata
import cytoplex
import numpy as np
import pandas as pd
import scanpy


def main() -> None:
    parser = argparse.ArgumentParser(description="paga against scanpy")
    parser.add_argument("directory", type=Path)
    parser.add_argument("--cells", type=int, required=True)
    parser.add_argument("--resolution", type=float, default=1.0)
    parser.add_argument("--repeats", type=int, default=5)
    options = parser.parse_args()
    sc: Any = scanpy
    with tempfile.TemporaryDirectory() as folder:
        store = Path(folder) / "labelled.cpx"
        cytoplex.scan(options.directory / f"graph_{options.cells}.cpx").leiden(
            resolution=options.resolution, seed=0
        ).sink_zarr(store)
        atlas = cytoplex.scan(store)
        graph: Any = atlas.graph("distances").to_scipy()
        labels = atlas.cells.to_polars()["leiden"]
        dtype: Any = labels.dtype
        names = list(dtype.categories)
        adata = anndata.AnnData(np.zeros((options.cells, 1), dtype=np.float32))
        adata.obs["leiden"] = pd.Categorical(labels.to_list(), categories=names)
        adata.obsp["connectivities"] = adata.obsp["distances"] = graph
        adata.uns["neighbors"] = {
            "connectivities_key": "connectivities",
            "distances_key": "distances",
            "params": {"n_neighbors": 15, "method": "umap"},
        }
        ours: list[float] = []
        theirs: list[float] = []
        edges = atlas.paga("leiden").collect()
        for _ in range(options.repeats):
            start = time.perf_counter()
            edges = atlas.paga("leiden").collect()
            ours.append(time.perf_counter() - start)
            start = time.perf_counter()
            sc.tl.paga(adata, "leiden")
            theirs.append(time.perf_counter() - start)
    found = np.zeros((len(names), len(names)))
    for group, other, value in edges.select(
        "group", "other_group", "connectivity"
    ).iter_rows():
        a, b = names.index(group), names.index(other)
        found[a, b] = found[b, a] = value
    gap = np.abs(found - adata.uns["paga"]["connectivities"].toarray()).max()
    print(
        f"{options.cells} cells, {len(names)} groups: cytoplex "
        f"{statistics.median(ours):.4f} s, scanpy {statistics.median(theirs):.4f} s, "
        f"largest difference {gap}"
    )


if __name__ == "__main__":
    main()
