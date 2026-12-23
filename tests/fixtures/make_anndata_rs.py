"""Write ``reference/anndata_rs.h5ad``, a file by anndata-rs 0.8.2 (issue 70).

Does: build a small AnnData with fixed values (:func:`content`, which the tests compare with)
and, run as a script, write it with anndata-rs: no attributes on the root, and its default
compression, Blosc.

Does not: run in the tests. anndata-rs is no dependency of cytoplex; to write the file again::

    uv run --with anndata-rs==0.8.2 python -m fixtures.make_anndata_rs  # in tests/
"""

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
from scipy import sparse

TARGET = Path(__file__).parent / "reference" / "anndata_rs.h5ad"
N_CELLS, N_FEATURES = 600, 80


def content() -> dict[str, Any]:
    """The values in the file."""
    rng = np.random.default_rng(70)
    counts = sparse.csr_matrix(
        rng.poisson(0.4, (N_CELLS, N_FEATURES)).astype(np.float32)
    )
    weights = rng.random((N_CELLS, N_CELLS)).astype(np.float32)
    links = sparse.csr_matrix(np.where(weights < 0.02, weights, 0))
    return {
        "counts": counts,
        "obs": pl.DataFrame(
            {
                "batch": [("a", "b", "c")[i % 3] for i in range(N_CELLS)],
                "size": np.arange(N_CELLS) * 7,
                "score": rng.random(N_CELLS),
                "keep": [i % 2 == 0 for i in range(N_CELLS)],
                "kind": pl.Series(
                    [("u", "v")[i % 2] for i in range(N_CELLS)], dtype=pl.Categorical
                ),
            }
        ),
        "var": pl.DataFrame({"symbol": [f"GENE{i}" for i in range(N_FEATURES)]}),
        "obs_names": [f"cell{i}" for i in range(N_CELLS)],
        "var_names": [f"ENSG{i}" for i in range(N_FEATURES)],
        "X_pca": rng.normal(size=(N_CELLS, 5)),
        "connectivities": links,
    }


def main() -> None:
    """Write the file."""
    import importlib

    anndata_rs: Any = importlib.import_module("anndata_rs")

    values = content()
    TARGET.unlink(missing_ok=True)
    adata: Any = anndata_rs.AnnData(
        X=values["counts"],
        obs=values["obs"],
        var=values["var"],
        obsm={"X_pca": values["X_pca"]},
        filename=TARGET,
    )
    adata.obs_names = values["obs_names"]
    adata.var_names = values["var_names"]
    adata.layers["doubled"] = values["counts"] * 2
    adata.obsp["connectivities"] = values["connectivities"]
    adata.close()


if __name__ == "__main__":
    main()
