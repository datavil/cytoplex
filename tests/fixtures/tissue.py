"""A made-up tissue section with images for the docstring examples and the tests (issue 97)."""

import warnings
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np


def section(
    seed: int = 0, *, n_cells: int = 6, prefix: str = "spot", library: str = "section_1"
) -> Any:
    """An ``AnnData`` of ``n_cells`` spots by 3 features with counts, their places in
    ``obsm["spatial"]`` and one library in ``uns["spatial"]``: the ``uint8`` RGB images ``hires``
    (40 x 60) and ``lowres`` (4 x 6) and the scale factors scanpy reads."""
    import anndata
    import pandas as pd  # pyright: ignore[reportMissingTypeStubs]
    from scipy import sparse

    random = np.random.default_rng(seed)
    adata: Any = anndata.AnnData(
        sparse.csr_matrix(random.integers(0, 5, (n_cells, 3)).astype(np.float32)),
        obs=pd.DataFrame(index=[f"{prefix}{cell}" for cell in range(n_cells)]),
        var=pd.DataFrame(index=["CD3E", "CD4", "MS4A1"]),
    )
    adata.obsm["spatial"] = random.uniform((0, 0), (120, 80), (n_cells, 2))
    adata.uns["spatial"] = {
        library: {
            "images": {
                "hires": random.integers(0, 256, (40, 60, 3), dtype=np.uint8),
                "lowres": random.integers(0, 256, (4, 6, 3), dtype=np.uint8),
            },
            "scalefactors": {
                "tissue_hires_scalef": 0.5,
                "tissue_lowres_scalef": 0.05,
                "spot_diameter_fullres": 8.0,
            },
        }
    }
    return adata


def tissue(target: Path) -> Path:
    """The one-file store ``target`` of ``section()``: the examples' ``tissue_store``."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", FutureWarning)
        cytoplex.from_anndata(section(), target, layer="counts")
    return target
