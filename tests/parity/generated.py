"""Hypothesis strategies for matrices nobody chose by hand (issue #77).

What it does: :func:`matrices` draws an AnnData from a few small parameters (size, depth,
kind of values, what is awkward about it), so a failing case shrinks to a small one and
prints as those parameters. The values come from the seeded generator behind
:mod:`parity.matrices`.

What it does not: run anything (:mod:`parity.side_by_side` compares, the
``tests/test_stress_*.py`` files hold the properties).
"""

# pandas and scipy ship without complete type information; strict pyright cannot see
# their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from anndata import AnnData
from hypothesis import strategies as st
from scipy.sparse import csr_matrix

from parity.matrices import (
    _counts,  # pyright: ignore[reportPrivateUsage]
)

Values = Literal["float32", "int64", "fractional"]
Oddity = Literal[
    "empty cells",
    "empty features",
    "full cell",
    "full feature",
    "equal cells",
    "equal features",
    "constant feature",
    "huge count",
]
ODDITIES: tuple[Oddity, ...] = (
    "empty cells",
    "empty features",
    "full cell",
    "full feature",
    "equal cells",
    "equal features",
    "constant feature",
    "huge count",
)


@dataclass(frozen=True)
class Recipe:
    """The parameters of one matrix; its ``repr`` in a failure is enough to rebuild it."""

    seed: int
    n_cells: int
    n_features: int
    mean: float
    values: Values
    oddities: tuple[Oddity, ...]

    def build(self) -> AnnData:
        """The matrix (CSR ``X``) with the columns ``batch`` and ``group`` in ``obs``, no
        value of which has fewer than two cells."""
        counts, group, batch = _counts(
            self.seed, self.n_cells, self.n_features, self.mean, batch_effect=0.5
        )
        rng = np.random.default_rng(self.seed + 1)
        some_cells = rng.choice(self.n_cells, max(self.n_cells // 10, 1), replace=False)
        some_features = rng.choice(
            self.n_features, max(self.n_features // 10, 1), replace=False
        )
        cell, feature = int(some_cells[0]), int(some_features[0])
        for oddity in self.oddities:
            if oddity == "empty cells":
                counts[some_cells] = 0
            elif oddity == "empty features":
                counts[:, some_features] = 0
            elif oddity == "full cell":
                counts[cell] = rng.integers(1, 50, self.n_features)
            elif oddity == "full feature":
                counts[:, feature] = rng.integers(1, 50, self.n_cells)
            elif oddity == "equal cells":
                counts[some_cells] = counts[cell]
            elif oddity == "equal features":
                counts[:, some_features] = counts[:, [feature]]
            elif oddity == "constant feature":
                counts[:, feature] = 3
            else:
                counts[cell, feature] = 1_000_000
        # Each label twice at the start, so that every label has two cells to test.
        for labels in (group, batch):
            present = np.unique(labels)
            labels[: 2 * len(present)] = np.repeat(present, 2)
        if self.values == "fractional":
            matrix = csr_matrix(
                (counts * rng.uniform(0.3, 1.0, counts.shape)).astype(np.float32)
            )
        else:
            matrix = csr_matrix(counts, dtype=self.values)
        return AnnData(
            X=matrix,
            obs=pd.DataFrame(
                {
                    "batch": [f"b{value}" for value in batch],
                    "group": [f"g{value}" for value in group],
                },
                index=[f"cell{index}" for index in range(self.n_cells)],
            ),
            var=pd.DataFrame(
                {"chosen": np.arange(self.n_features) % 3 == 0},
                index=[f"feature{index}" for index in range(self.n_features)],
            ),
        )


@st.composite
def recipes(
    draw: st.DrawFn,
    *,
    cells: tuple[int, int] = (12, 150),
    features: tuple[int, int] = (6, 120),
    values: tuple[Values, ...] = ("float32", "int64", "fractional"),
    means: tuple[float, ...] = (0.05, 0.5, 3.0, 40.0),
    oddities: tuple[Oddity, ...] = ODDITIES,
) -> Recipe:
    """A :class:`Recipe` with sizes in the given ranges (both ends included)."""
    return Recipe(
        seed=draw(st.integers(0, 2**32 - 1)),
        n_cells=draw(st.integers(*cells)),
        n_features=draw(st.integers(*features)),
        mean=draw(st.sampled_from(means)),
        values=draw(st.sampled_from(values)),
        oddities=tuple(
            draw(st.lists(st.sampled_from(oddities), max_size=3, unique=True))
        ),
    )
