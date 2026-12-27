"""``paga`` (issue #44) against scanpy's ``tl.paga`` on the same graph and labels.

The edges are counted in whole numbers, so the connectivities are compared bit for bit, on
pbmc3k with few and with many groups, and the tree of the strongest connections with
scanpy's. Then the cells without a label, a cell filter, the groups' order, a store read
back, scanpy's plotting input rebuilt from the table, and what is refused.
"""

# scipy, scanpy, pandas and anndata ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import _cytoplex, cell_column
from fixtures.registry import load_fixture
from numpy.typing import NDArray

sc: Any = pytest.importorskip("scanpy")
ad: Any = pytest.importorskip("anndata")
pd: Any = pytest.importorskip("pandas")
sparse: Any = pytest.importorskip("scipy.sparse")

from fixtures.interop import to_anndata

SCHEMA = {
    "group": pl.String,
    "other_group": pl.String,
    "connectivity": pl.Float64,
    "n_edges": pl.UInt64,
    "expected_n_edges": pl.Float64,
    "in_tree": pl.Boolean,
}


@pytest.fixture(scope="module")
def pbmc(tmp_path_factory: pytest.TempPathFactory) -> _cytoplex.Atlas:
    """pbmc3k with its graph, 9 or so clusters (``few``) and about 25 (``many``)."""
    source = tmp_path_factory.mktemp("paga") / "source.h5ad"
    to_anndata(load_fixture("pbmc3k")).write_h5ad(source)
    return (
        cytoplex.scan(source)
        .with_default_layer("counts")
        .normalize_total(1e4)
        .log1p()
        .pca(n_components=30, seed=0)
        .neighbors(n_neighbors=15)
        .leiden(resolution=0.5, seed=0, into="few")
        .leiden(resolution=3.0, seed=0, into="many")
        .collect()
    )


def _scanpy(atlas: _cytoplex.Atlas, by: str) -> Any:
    """An AnnData with ``atlas``'s graph and labels, and scanpy's PAGA of them."""
    graph = atlas.graph("distances").to_scipy().tocsr()
    labels = atlas.cells.to_polars()[by]
    dtype: Any = labels.dtype
    categories = list(dtype.categories)
    adata = ad.AnnData(np.zeros((graph.shape[0], 1), dtype=np.float32))
    adata.obs[by] = pd.Categorical(labels.to_list(), categories=categories)
    adata.obsp["connectivities"] = adata.obsp["distances"] = graph
    adata.uns["neighbors"] = {
        "connectivities_key": "connectivities",
        "distances_key": "distances",
        "params": {"n_neighbors": 15, "method": "umap"},
    }
    sc.tl.paga(adata, by)
    return adata


def _matrices(edges: pl.DataFrame, names: list[str]) -> tuple[Any, Any]:
    """scanpy's two matrices from the table, as docs/plotting.md builds them."""
    rows = [names.index(name) for name in edges["group"]]
    columns = [names.index(name) for name in edges["other_group"]]

    def matrix(values: pl.Series) -> Any:
        shape = (len(names), len(names))
        half: Any = sparse.csr_matrix((values.to_numpy(), (rows, columns)), shape=shape)
        return half + half.T

    return (
        matrix(edges["connectivity"]),
        matrix(edges["connectivity"] * edges["in_tree"].cast(pl.Float64)),
    )


@pytest.mark.parametrize("by", ["few", "many"])
def test_the_connections_are_scanpys_on_pbmc3k(pbmc: _cytoplex.Atlas, by: str) -> None:
    lazy = pbmc.paga(by)
    assert isinstance(lazy, pl.LazyFrame)
    assert lazy.collect_schema() == SCHEMA
    edges = lazy.collect()
    assert edges.schema == SCHEMA
    adata = _scanpy(pbmc, by)
    names = list(adata.obs[by].cat.categories)
    theirs: NDArray[Any] = adata.uns["paga"]["connectivities"].toarray()
    ours, tree = (matrix.toarray() for matrix in _matrices(edges, names))
    np.testing.assert_array_equal(ours, theirs)
    assert len(edges) == (theirs > 0).sum() // 2 > len(names)
    # scanpy keeps each edge of the tree in one direction.
    other: NDArray[Any] = adata.uns["paga"]["connectivities_tree"].toarray()
    if by == "few":
        assert edges["connectivity"].n_unique() == len(edges)
        np.testing.assert_array_equal(tree, other + other.T)
    # Of equal connections scipy's sort may take others: the tree costs the same.
    cost = (1 / edges.filter(pl.col("in_tree"))["connectivity"]).sum()
    assert cost == pytest.approx((1 / other[other > 0]).sum(), rel=1e-12)
    assert edges["in_tree"].sum() == len(names) - 1
    # The pairs are in the clusters' order, each once.
    pairs = [
        (names.index(a), names.index(b))
        for a, b in edges.select("group", "other_group").iter_rows()
    ]
    assert pairs == sorted(set(pairs))
    assert all(a < b for a, b in pairs)


def test_cells_without_a_label_are_left_out(pbmc: _cytoplex.Atlas) -> None:
    """As if they had been filtered away: scanpy on the other cells."""
    kept = pbmc.filter(cell_column("few") != "1")
    names = pbmc.cells.to_polars().select(
        "cell_id",
        few_or_none=pl.when(pl.col("few").cast(pl.String) != "1").then(pl.col("few")),
    )
    holes = pbmc.join_cells(names, on="cell_id")
    assert holes.cells.to_polars()["few_or_none"].null_count() > 100
    edges = holes.paga("few_or_none").collect()
    assert edges.equals(kept.paga("few").collect())
    assert "1" not in set(edges["group"]) | set(edges["other_group"])
    adata = _scanpy(kept.collect(), "few")
    categories = list(adata.obs["few"].cat.categories)
    ours = _matrices(edges, categories)[0].toarray()
    np.testing.assert_array_equal(ours, adata.uns["paga"]["connectivities"].toarray())


def test_the_plan_runs_when_collected(pbmc: _cytoplex.Atlas, tmp_path: Path) -> None:
    whole = pbmc.paga("many").collect()
    # Labels and graph computed by the plan itself, on any number of threads.
    plan = pbmc.neighbors(n_neighbors=15).leiden(resolution=3.0, seed=0, into="again")
    for threads in (1, 4):
        assert plan.paga("again", threads=threads).collect().equals(whole)
    # From a store on disk, with Polars reading some columns and rows only.
    pbmc.sink_zarr(tmp_path / "out.cpx")
    stored = cytoplex.scan(tmp_path / "out.cpx").paga("many")
    assert stored.collect().equals(whole)
    strong = stored.filter(pl.col("in_tree")).select("connectivity", "group").collect()
    assert strong.equals(whole.filter(pl.col("in_tree"))["connectivity", "group"])
    # The edges of the other graph are stored in both directions.
    both = pbmc.paga("many", graph="connectivities").collect()
    assert (both["n_edges"] % 2 == 0).all()
    assert not both.equals(whole)


def test_scanpy_draws_the_table(pbmc: _cytoplex.Atlas) -> None:
    """docs/plotting.md's way to scanpy's plot."""
    adata = _scanpy(pbmc, "few")
    sizes = adata.obs["few"].value_counts(sort=False).to_numpy()
    np.testing.assert_array_equal(sizes, adata.uns["few_sizes"])
    names = list(adata.obs["few"].cat.categories)
    connectivities, tree = _matrices(pbmc.paga("few").collect(), names)
    adata.uns["paga"] = {
        "connectivities": connectivities,
        "connectivities_tree": tree,
        "groups": "few",
    }
    adata.uns["few_sizes"] = sizes
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    sc.pl.paga(adata, show=False)
    assert adata.uns["paga"]["pos"].shape == (len(names), 2)


def test_groups_of_numbers_and_single_cells(tmp_path: Path) -> None:
    """Numbers sort by value; NaN is no label; a group may be one cell."""
    # A chain of cells 0 - 1 - 2 - 3 - 4, and cell 5 next to 4.
    chain = sparse.diags([np.ones(5)] * 2, [1, -1], shape=(6, 6), format="csr")
    adata = ad.AnnData(np.ones((6, 1), dtype=np.float32))
    adata.obs_names = [f"c{index}" for index in range(6)]
    adata.obs["value"] = [10.0, 2.0, 2.0, 10.0, 3.0, np.nan]
    adata.obsp["distances"] = chain.astype(np.float32)
    adata.write_h5ad(tmp_path / "chain.h5ad")
    edges = cytoplex.scan(tmp_path / "chain.h5ad").paga("value").collect()
    # Edges leaving 2: 4, 3: 1 (that to cell 5 is left out), 10: 3; 5 labelled cells.
    assert edges.select(
        "group", "other_group", "n_edges", "expected_n_edges"
    ).rows() == [
        ("2.0", "10.0", 4, (4 * 2 + 3 * 2) / 4),
        ("3.0", "10.0", 2, (1 * 2 + 3 * 1) / 4),
    ]
    assert edges["connectivity"].to_list() == [1.0, 1.0]
    assert edges["in_tree"].to_list() == [True, True]


def test_what_is_refused(pbmc: _cytoplex.Atlas) -> None:
    for by, graph in (("nothing", "distances"), ("few", "nothing")):
        with pytest.raises(cytoplex.errors.MissingMemberError) as missing:
            pbmc.paga(by, graph=graph)
        assert missing.value.code == "CP-E109"
    with pytest.raises(cytoplex.errors.PlanError) as raised:
        pbmc.paga("few", threads=0)
    assert raised.value.code == "CP-E215"
    with pytest.raises(cytoplex.errors.PlanError) as raised:
        pbmc.paga("few", memory_limit="much")
    assert raised.value.code == "CP-E215"
    frame = pbmc.paga("few", memory_limit=1000)
    with pytest.raises(cytoplex.errors.MemoryLimitError) as limited:
        frame.collect()
    assert limited.value.code == "CP-E401"
    ids = pbmc.cells.to_polars().select("cell_id", empty=pl.lit(None, pl.String))
    empty = pbmc.join_cells(ids, on="cell_id").paga("empty")
    with pytest.raises(cytoplex.errors.PlanError, match="no cell has a label") as none:
        empty.collect()
    assert none.value.code == "CP-E215"
