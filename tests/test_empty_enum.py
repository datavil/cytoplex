"""Issue 19: ``pull``, ``select`` and ``peek`` on a plan that keeps no cells give an
``Enum`` column with the stored categories, as with cells and as ``cells.to_polars()``.
"""

from collections.abc import Callable
from pathlib import Path

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import cell_column
from cytoplex._cytoplex import Atlas
from scipy import sparse

pytest.importorskip("anndata")

import anndata
import pandas

# anndata and scipy ship without complete type information.
# pyright: reportUnknownMemberType=false, reportMissingTypeStubs=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

GROUP = pl.Enum(["b", "a", "unused"])
BATCH = pl.Enum(["y", "x"])


@pytest.fixture
def atlas(tmp_path: Path) -> Atlas:
    """Four cells with two categoricals, neither in alphabetical category order."""
    cells = pandas.DataFrame(
        {
            "group": pandas.Categorical(
                list("baba"), categories=["b", "a", "unused"], ordered=True
            ),
            "batch": pandas.Categorical(list("xxyy"), categories=["y", "x"]),
            "n": np.arange(4),
        },
        index=list("stuv"),
    )
    values = sparse.csr_matrix(np.ones((4, 3), dtype="float32"))
    source = tmp_path / "source.h5ad"
    anndata.AnnData(values, obs=cells).write_h5ad(source)
    cytoplex.convert(source, tmp_path / "store.cpx")
    return cytoplex.scan(tmp_path / "store.cpx")


def _empty(atlas: Atlas) -> Atlas:
    none = atlas.filter(cell_column("cell_id") == "none")
    assert none.count_cells() == 0
    return none


def test_stored_columns_keep_their_categories(atlas: Atlas) -> None:
    none = _empty(atlas)
    table = none.cells.to_polars().schema
    assert (table["group"], table["batch"]) == (GROUP, BATCH)
    for plan in (atlas, none):
        assert plan.pull("group").dtype == GROUP
        assert plan.pull(cell_column("batch")).dtype == BATCH
        frame = plan.select("group", "n", "batch", again=cell_column("group"))
        assert dict(frame.schema) == {
            "cell_id": pl.String,
            "group": GROUP,
            "n": pl.Int64,
            "batch": BATCH,
            "again": GROUP,
        }
        assert frame.height == plan.count_cells()
    assert none.peek().schema == atlas.peek().schema
    # An empty result stacks with a non-empty one.
    assert pl.concat([none.select("group"), atlas.select("group")]).height == 4


def _copy(atlas: Atlas) -> Atlas:
    return atlas.with_cells(copy=cell_column("group"))


def _swapped(atlas: Atlas) -> Atlas:
    return atlas.with_cells(group=cell_column("batch"), batch=cell_column("group"))


def _chained(atlas: Atlas) -> Atlas:
    taken = _copy(atlas).with_cells(group=cell_column("batch"))
    return taken.with_cells(batch=cell_column("copy"))


def _number(atlas: Atlas) -> Atlas:
    return atlas.with_cells(group=cell_column("n") + 1)


def _aggregated(atlas: Atlas) -> Atlas:
    return atlas.aggregate("group", layer="counts")


@pytest.mark.parametrize("step", [_copy, _swapped, _chained, _number, _aggregated])
def test_the_column_the_plan_holds_decides(
    atlas: Atlas, step: Callable[[Atlas], Atlas]
) -> None:
    """A computed copy has the categories of what it copies, not those of the stored
    column whose name it took."""
    plan = step(atlas)
    none = _empty(plan)
    for name in plan.cells.names():
        assert none.pull(cell_column(name)).dtype == plan.pull(cell_column(name)).dtype


def test_aggregated_without_cells(atlas: Atlas) -> None:
    """The filter comes first, so the aggregate's own temporary store has no cells."""
    none = _empty(_chained(atlas)).aggregate(["copy", "group", "batch"], layer="counts")
    for plan in (none, none.aggregate(["copy", "group", "batch"], layer="counts")):
        assert plan.count_cells() == 0
        schema = plan.select("copy", "group", "batch").schema
        assert (schema["copy"], schema["group"], schema["batch"]) == (
            GROUP,
            BATCH,
            GROUP,
        )


def test_a_store_without_cells(atlas: Atlas, tmp_path: Path) -> None:
    _empty(atlas).sink_zarr(tmp_path / "none.cpx")
    stored = cytoplex.scan(tmp_path / "none.cpx")
    assert stored.pull("group").dtype == GROUP
    assert stored.select("batch").schema["batch"] == BATCH


def test_labels_the_plan_computes_have_no_categories(atlas: Atlas) -> None:
    """Known gap: only a run with cells knows the categories of cluster labels."""
    values = np.arange(8, dtype="float32").reshape(4, 2)
    clustered = (
        atlas.with_embedding("X_pca", values).neighbors(n_neighbors=2).leiden(seed=0)
    )
    assert isinstance(clustered.pull("leiden").dtype, pl.Enum)
    none = _empty(clustered)
    assert none.pull("leiden").dtype == pl.Enum([])
    assert none.cells.to_polars().schema["leiden"] == pl.Enum([])
    aggregated = none.aggregate("leiden", layer="counts")
    assert aggregated.pull("leiden").dtype == pl.Enum([])
