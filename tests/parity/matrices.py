"""Seeded count matrices of awkward shapes, as an AnnData and the store made from it.

What it does: :func:`make_matrix` builds one of :data:`MATRIX_NAMES` as an AnnData
(``X`` the matrix, ``obs`` columns ``batch`` and ``group``), and :func:`paired` writes
it to ``.h5ad`` and converts that file, so scanpy and cytoplex start from one input.
The shapes are the ones the two fixtures (``synthetic``, ``pbmc3k``) do not have:

- ``sparse``: 0.6% of the entries, with empty cells and features;
- ``dense``: 97% of the entries, large counts, as an antibody panel or bulk samples;
- ``batches``: feature-specific batch effects of two-fold (one standard
  deviation) and one batch of 53 cells;
- ``fractional``: ``float32`` values that are not integers, as ambient-RNA correction
  (SoupX, CellBender) leaves them;
- ``wide``: 40 cells by 900 features; ``narrow``: 1500 cells by 30 features;
- ``integers``: the ``batches`` counts stored as ``int64`` (a ``uint32`` layer);
- ``pbmc68k``: the 700 cells by 765 features of log-normalised data inside scanpy.

What it does not: give the same matrices on every platform (``poisson`` and ``gamma``
use libm). Both sides read the same file, so no digest is needed.
"""

# scanpy, pandas and scipy ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from pathlib import Path
from typing import Literal

import cytoplex
import numpy as np
import pandas as pd
from anndata import AnnData
from cytoplex import _cytoplex
from numpy.typing import NDArray
from scipy.sparse import csr_matrix

MatrixName = Literal[
    "sparse",
    "dense",
    "batches",
    "fractional",
    "wide",
    "narrow",
    "integers",
    "pbmc68k",
]
MATRIX_NAMES: tuple[MatrixName, ...] = (
    "sparse",
    "dense",
    "batches",
    "fractional",
    "wide",
    "narrow",
    "integers",
    "pbmc68k",
)
#: The matrices that hold counts (integers, or fractions of them).
COUNT_MATRICES: tuple[MatrixName, ...] = MATRIX_NAMES[:-1]


def _counts(
    seed: int,
    n_cells: int,
    n_features: int,
    mean: float,
    *,
    batch_sizes: tuple[float, ...] = (0.6, 0.4),
    batch_effect: float = 0.0,
) -> tuple[NDArray[np.int64], NDArray[np.int64], NDArray[np.int64]]:
    """Gamma-Poisson counts with 5 groups of cells (the last one 2% of them), and each
    cell's group and batch; ``batch_effect`` is the standard deviation of the log2
    fold change between batches."""
    rng = np.random.default_rng(seed)
    group = rng.choice(5, n_cells, p=[0.4, 0.28, 0.2, 0.1, 0.02])
    group[:3] = 4  # the smallest group always has cells
    batch = rng.choice(len(batch_sizes), n_cells, p=batch_sizes)
    level = rng.gamma(0.6, mean / 0.6, n_features) + mean / 50
    marker = np.ones((5, n_features))
    for row in marker:
        row[rng.choice(n_features, max(n_features // 12, 2), replace=False)] = 6.0
    shift = 2.0 ** (batch_effect * rng.standard_normal((len(batch_sizes), n_features)))
    size = rng.lognormal(0.0, 0.45, n_cells)
    rate = level * marker[group] * shift[batch] * size[:, None]
    counts = rng.poisson(rate * rng.gamma(4.0, 0.25, rate.shape))
    return counts.astype(np.int64), group, batch


def make_matrix(name: MatrixName) -> AnnData:
    """Build the matrix ``name`` (a new AnnData, CSR ``X``; see the module docstring)."""
    if name == "pbmc68k":
        import scanpy as sc

        reduced = sc.datasets.pbmc68k_reduced()
        raw = reduced.raw
        assert raw is not None
        return AnnData(
            X=csr_matrix(raw.X, dtype=np.float32),  # pyright: ignore[reportCallIssue, reportArgumentType]
            obs=pd.DataFrame(
                {
                    "batch": reduced.obs["phase"].astype(str).to_numpy(),
                    "group": reduced.obs["bulk_labels"].astype(str).to_numpy(),
                },
                index=reduced.obs_names.astype(str),
            ),
            var=pd.DataFrame(index=raw.var_names.astype(str)),
        )
    if name == "sparse":
        counts, group, batch = _counts(1, 700, 1200, 0.004)
        counts[[5, 300, 699]] = 0
        counts[:, [0, 17, 1199]] = 0
    elif name == "dense":
        counts, group, batch = _counts(2, 300, 220, 60.0)
    elif name == "wide":
        counts, group, batch = _counts(4, 40, 900, 1.5)
    elif name == "narrow":
        counts, group, batch = _counts(5, 1500, 30, 3.0)
    else:
        counts, group, batch = _counts(
            3, 600, 500, 0.8, batch_sizes=(0.55, 0.38, 0.07), batch_effect=1.0
        )
    if name == "fractional":
        rng = np.random.default_rng(6)
        matrix = csr_matrix((counts * rng.uniform(0.3, 1.0, counts.shape)).astype("f4"))
    else:
        matrix = csr_matrix(counts, dtype=np.int64 if name == "integers" else "f4")
    return AnnData(
        X=matrix,
        obs=pd.DataFrame(
            {
                "batch": [f"b{value}" for value in batch],
                "group": [f"g{value}" for value in group],
            },
            index=[f"cell{index}" for index in range(matrix.shape[0])],
        ),
        var=pd.DataFrame(index=[f"feature{index}" for index in range(matrix.shape[1])]),
    )


def paired(adata: AnnData, directory: Path) -> _cytoplex.Atlas:
    """Write ``adata`` to ``directory`` and return the atlas over its conversion, with
    ``X`` as the layer ``counts`` (the default layer)."""
    directory.mkdir(parents=True, exist_ok=True)
    adata.write_h5ad(directory / "input.h5ad")
    cytoplex.convert(directory / "input.h5ad", directory / "input.cpx")
    return cytoplex.scan(directory / "input.cpx").with_default_layer("counts")
