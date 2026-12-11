"""Compare cytoplex's and scanpy's workflow outputs: cells kept, Leiden clusters, ARI (10.8).

Usage: ``compare_labels.py SCANPY.h5ad CYTOPLEX_STORE``. Run in an environment with both
cytoplex and scanpy (the dev environment). Prints one JSON object.
"""

# anndata and pandas ship without complete type information (as in tests/).
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import json
import sys

import anndata
import cytoplex as cp
import numpy as np
from sklearn.metrics import adjusted_rand_score


def compare(scanpy_path: str, cytoplex_path: str) -> dict[str, object]:
    """Align both outputs by cell ID and compare their Leiden labels.

    Parameters
    ----------
    scanpy_path : str
        scanpy's output ``.h5ad``.
    cytoplex_path : str
        cytoplex's output store.

    Returns
    -------
    dict[str, object]
        Cells and clusters on each side, shared cells, ARI and cluster sizes.
    """
    reference = anndata.read_h5ad(scanpy_path, backed="r")
    scanpy_labels = dict(
        zip(reference.obs_names, reference.obs["leiden"].astype(str), strict=True)
    )
    cells = cp.scan(cytoplex_path).cells.to_polars()
    cytoplex_labels = dict(
        zip(
            cells["cell_id"].to_list(), cells["leiden"].cast(str).to_list(), strict=True
        )
    )
    shared = [cell for cell in cytoplex_labels if cell in scanpy_labels]
    ari = adjusted_rand_score(
        [scanpy_labels[cell] for cell in shared],
        [cytoplex_labels[cell] for cell in shared],
    )
    sizes = {
        "scanpy": sorted(
            np.unique(list(scanpy_labels.values()), return_counts=True)[1].tolist(),
            reverse=True,
        ),
        "cytoplex": sorted(
            np.unique(list(cytoplex_labels.values()), return_counts=True)[1].tolist(),
            reverse=True,
        ),
    }
    return {
        "cells": {
            "scanpy": len(scanpy_labels),
            "cytoplex": len(cytoplex_labels),
            "shared": len(shared),
        },
        "clusters": {
            "scanpy": len(sizes["scanpy"]),
            "cytoplex": len(sizes["cytoplex"]),
        },
        "ari": round(float(ari), 4),
        "cluster_sizes": sizes,
    }


if __name__ == "__main__":
    print(json.dumps(compare(sys.argv[1], sys.argv[2])))
