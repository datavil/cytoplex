"""A layer with a ``NaN`` or infinite value is refused by every step that reads it (issue #95)."""

# anndata, pandas and scipy ship without complete type information; strict pyright would
# otherwise report every value that comes from them.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import cytoplex
import numpy as np
import pytest
from cytoplex import col
from scipy.sparse import csr_matrix

anndata = pytest.importorskip("anndata")
pd = pytest.importorskip("pandas")

STEPS: dict[str, tuple[str, Callable[[cytoplex.Atlas], object]]] = {
    "normalize_total": (
        "normalize_total",
        lambda atlas: atlas.normalize_total(1e4).collect(),
    ),
    "normalize_total, median": (
        "normalize_total",
        lambda atlas: atlas.normalize_total().collect(),
    ),
    "log1p": ("log1p", lambda atlas: atlas.log1p().collect()),
    "scale": ("scale", lambda atlas: atlas.scale().collect()),
    "hvg": ("highly_variable_genes", lambda atlas: atlas.hvg().collect()),
    "hvg, batches": (
        "highly_variable_genes",
        lambda atlas: atlas.hvg(batch_key="group").collect(),
    ),
    "regress_out": ("regress_out", lambda atlas: atlas.regress_out("group").collect()),
    "scrublet": ("scrublet", lambda atlas: atlas.scrublet(seed=0).collect()),
    "aggregate": ("aggregate", lambda atlas: atlas.aggregate("group").collect()),
    "wilcoxon": (
        "rank_genes_groups",
        lambda atlas: atlas.rank_genes_groups("group").collect(),
    ),
    "t-test": (
        "rank_genes_groups",
        lambda atlas: atlas.rank_genes_groups("group", method="t-test").collect(),
    ),
}


def _atlas(path: Path, value: float | None) -> cytoplex.Atlas:
    """40 cells by 12 genes of small counts, ``value`` in cell ``c7`` and gene ``g3``."""
    values = np.random.default_rng(0).poisson(2.0, (40, 12)).astype(np.float32)
    if value is not None:
        values[7, 3] = value
    adata = anndata.AnnData(
        csr_matrix(values),
        obs=pd.DataFrame(
            {"group": pd.Categorical(["a", "b"] * 20)},
            index=[f"c{cell}" for cell in range(40)],
        ),
        var=pd.DataFrame(index=[f"g{gene}" for gene in range(12)]),
    )
    return cytoplex.from_anndata(adata, path, layer="counts").with_default_layer(
        "counts"
    )


@pytest.mark.parametrize("step", STEPS)
@pytest.mark.parametrize(
    ("value", "shown"), [(np.nan, "NaN"), (np.inf, "inf"), (-np.inf, "-inf")]
)
def test_it_is_refused(tmp_path: Path, step: str, value: float, shown: str) -> None:
    function, run = STEPS[step]
    atlas = _atlas(tmp_path / "bad.cpx", value)
    with pytest.raises(
        cytoplex.PlanError, match=f"it holds the value {shown}"
    ) as raised:
        run(atlas)
    assert raised.value.code == "CP-E215"
    assert raised.value.fields["function"] == function
    assert raised.value.fields["parameter"] == "layer"


@pytest.mark.parametrize("step", [step for step in STEPS if step != "scrublet"])
def test_without_its_cell_the_step_runs(tmp_path: Path, step: str) -> None:
    atlas = _atlas(tmp_path / "bad.cpx", np.nan)
    atlas = atlas.filter(col("cell_id") != "c7")
    STEPS[step][1](atlas)


def test_log1p_of_a_value_without_one(tmp_path: Path) -> None:
    for value in (-1.0, -4.0):
        atlas = _atlas(tmp_path / f"bad{value}.cpx", value)
        with pytest.raises(
            cytoplex.PlanError, match=f"holds the value {value:g}, which has no log1p"
        ):
            atlas.log1p().collect()
    _atlas(tmp_path / "fine.cpx", -0.5).log1p().collect()


def test_a_gene_left_out_later_still_counts_in_the_totals(tmp_path: Path) -> None:
    atlas = _atlas(tmp_path / "bad.cpx", np.nan).normalize_total(1e4)
    with pytest.raises(cytoplex.PlanError, match="normalize_total") as raised:
        atlas.select_features(["g0", "g1"]).collect()
    assert raised.value.code == "CP-E215"
