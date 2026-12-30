"""``leiden`` and ``louvain`` with ``restrict_to`` (issue #84) against scanpy's
``tl.leiden(restrict_to=)``.

scanpy clusters the graph cytoplex built. On pbmc3k the random streams differ, so the
chosen cells' new labels are compared by the adjusted Rand index and the partitions by
their quality (one cluster has no clear split: scanpy's own seeds agree at 0.50 to 0.90); the label form, the column's name and every other cell's label are equal.
On a graph of separate parts there is one answer, so every label is equal, and so is the
order of the categories. Then what has no reference: missing labels, a cell filter before
the step, labels in a store, the errors, and the plan's JSON.
"""

# scipy, scanpy and anndata ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import json
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import _cytoplex, cell_column
from cytoplex.errors import CytoplexError, PlanError, ResolutionError
from fixtures.registry import load_fixture
from numpy.typing import NDArray
from parity import tolerance

sc: Any = pytest.importorskip("scanpy")
ad: Any = pytest.importorskip("anndata")
pd: Any = pytest.importorskip("pandas")
pytest.importorskip("leidenalg")
metrics: Any = pytest.importorskip("sklearn.metrics")

from fixtures.interop import to_anndata

# Cells per part; parts are far from each other, so no edge joins two of them.
SIZES = {"a": 40, "b": 30, "c": 20, "d": 12}


@pytest.fixture(scope="module")
def pbmc(tmp_path_factory: pytest.TempPathFactory) -> _cytoplex.Atlas:
    """pbmc3k with its neighbour graph and a coarse clustering, computed once."""
    folder = tmp_path_factory.mktemp("subclusters")
    to_anndata(load_fixture("pbmc3k")).write_h5ad(folder / "source.h5ad")
    cytoplex.convert(folder / "source.h5ad", folder / "store.cpx")
    return (
        cytoplex.scan(folder / "store.cpx")
        .with_default_layer("counts")
        .normalize_total(1e4)
        .log1p()
        .pca(n_components=30, seed=0)
        .neighbors(n_neighbors=15)
        .leiden(resolution=0.5, seed=0)
        .collect()
    )


@pytest.fixture(scope="module")
def parts(tmp_path_factory: pytest.TempPathFactory) -> _cytoplex.Atlas:
    """Four separate parts. ``coarse`` calls ``a`` and ``b`` "3", ``c`` "10", ``d`` "9";
    ``gaps`` is the same without a label for every fourth cell."""
    draws = np.random.default_rng(3)
    part = np.repeat(list(SIZES), list(SIZES.values()))
    centre = np.repeat(np.arange(4) * 100.0, list(SIZES.values()))
    points = draws.normal(scale=0.5, size=(part.size, 2)) + centre[:, None]
    order = draws.permutation(part.size)
    names = {"a": "3", "b": "3", "c": "10", "d": "9"}
    coarse = np.array([names[value] for value in part[order]], dtype=object)
    gaps = coarse.copy()
    gaps[::4] = None
    adata = ad.AnnData(np.ones((part.size, 2), dtype=np.float32))
    adata.obs_names = [f"c{index}" for index in range(part.size)]
    adata.obs["part"] = pd.Categorical(part[order])
    adata.obs["coarse"] = pd.Categorical(coarse)
    adata.obs["gaps"] = pd.Categorical(gaps)
    adata.obs["n"] = np.arange(part.size)
    adata.obsm["points"] = points[order].astype(np.float32)
    source = tmp_path_factory.mktemp("parts") / "parts.h5ad"
    adata.write_h5ad(source)
    return cytoplex.scan(source).neighbors("points", n_neighbors=8).collect()


def _scanpy(atlas: _cytoplex.Atlas, column: str) -> Any:
    """An AnnData with ``atlas``'s graph and labels."""
    cells = atlas.cells.to_polars()
    graph = atlas.graph("connectivities").to_scipy().tocsr()
    adata = ad.AnnData(np.zeros((graph.shape[0], 1), dtype=np.float32))
    adata.obs_names = cells["cell_id"].to_list()
    adata.obs[column] = pd.Categorical(cells[column].to_list())
    adata.obsp["connectivities"] = adata.obsp["distances"] = graph
    adata.uns["neighbors"] = {
        "connectivities_key": "connectivities",
        "distances_key": "distances",
        "params": {"n_neighbors": 15, "method": "umap"},
    }
    return adata


def _labels(atlas: _cytoplex.Atlas, column: str) -> pl.Series:
    return atlas.cells.to_polars()[column]


def _quality(graph: Any, labels: NDArray[Any], resolution: float) -> float:
    """The modularity with a resolution of a symmetric ``graph``."""
    codes = np.unique(labels, return_inverse=True)[1]
    strength = np.asarray(graph.sum(axis=1), dtype=np.float64).ravel()
    rows, columns = graph.nonzero()
    same = codes[rows] == codes[columns]
    inside = np.asarray(graph[rows, columns], dtype=np.float64).ravel()[same].sum()
    total = strength.sum()
    expected = (np.bincount(codes, weights=strength) ** 2).sum() / total
    return float((inside - resolution * expected) / total)


@pytest.mark.parametrize("n_groups", [1, 2])
def test_the_new_labels_are_scanpys_on_pbmc3k(
    pbmc: _cytoplex.Atlas, n_groups: int
) -> None:
    groups = ["0", "1"][:n_groups]
    adata = _scanpy(pbmc, "leiden")
    sc.tl.leiden(
        adata,
        restrict_to=("leiden", groups),
        flavor="leidenalg",
        random_state=0,
        resolution=1.0,
    )
    theirs = adata.obs["leiden_R"].astype(str).to_numpy()
    old = _labels(pbmc, "leiden").cast(pl.String).to_numpy()
    found = _labels(pbmc.leiden(restrict_to=("leiden", groups), seed=0), "leiden_R")
    ours = found.cast(pl.String).to_numpy()

    chosen = np.isin(old, groups)
    np.testing.assert_array_equal(ours[~chosen], old[~chosen])
    np.testing.assert_array_equal(theirs[~chosen], old[~chosen])
    prefix = "-".join(groups) + ","
    numbers = {int(label.removeprefix(prefix)) for label in set(ours[chosen])}
    assert numbers == set(range(len(numbers)))
    assert len(numbers) > 1

    graph = adata.obsp["connectivities"][chosen][:, chosen]
    ari = metrics.adjusted_rand_score(theirs[chosen], ours[chosen])
    mine, reference = (_quality(graph, l[chosen], 1.0) for l in (ours, theirs))
    print(
        f"{groups}: {chosen.sum()} cells, {len(numbers)} clusters (scanpy "
        f"{len(set(theirs[chosen]))}), ARI {ari:.3f}, quality {mine:.4f} vs {reference:.4f}"
    )
    assert ari >= tolerance("subclusters.leiden_ari")
    assert mine >= reference - tolerance("subclusters.quality_slack")


def test_the_chosen_cells_are_clustered_as_if_alone(pbmc: _cytoplex.Atlas) -> None:
    """Bit for bit the labels of a filter to those cells and a plain ``leiden``."""
    alone = pbmc.filter(cell_column("leiden").is_in(["0", "2"])).leiden(
        resolution=0.8, seed=3, into="alone"
    )
    expected = alone.cells.to_polars().select(
        "cell_id", new="0-2," + pl.col("alone").cast(pl.String)
    )
    plan = pbmc.leiden(restrict_to=("leiden", ["0", "2"]), resolution=0.8, seed=3)
    found = plan.cells.to_polars().select(
        "cell_id", new=pl.col("leiden_R").cast(pl.String)
    )
    chosen = found.filter(pl.col("new").str.starts_with("0-2,"))
    assert chosen.equals(expected)


def test_every_label_is_scanpys_on_separate_parts(parts: _cytoplex.Atlas) -> None:
    for groups in (["3"], ["10"], ["9", "3"], ["3", "10", "9"]):
        adata = _scanpy(parts, "coarse")
        sc.tl.leiden(
            adata,
            restrict_to=("coarse", groups),
            flavor="leidenalg",
            random_state=0,
            resolution=0.1,
        )
        ours = _labels(
            parts.leiden(restrict_to=("coarse", groups), resolution=0.1, seed=0),
            "leiden_R",
        )
        assert ours.to_list() == adata.obs["leiden_R"].astype(str).to_list(), groups
        assert isinstance(ours.dtype, pl.Enum)
        categories = ours.dtype.categories.to_list()
        assert categories == adata.obs["leiden_R"].cat.categories.to_list(), groups


def test_louvain_restricts_too(parts: _cytoplex.Atlas) -> None:
    labels = _labels(
        parts.louvain(restrict_to=("coarse", ["3"]), resolution=0.1, seed=0),
        "louvain_R",
    )
    part = _labels(parts, "part").cast(pl.String).to_list()
    expected = {"a": "3,0", "b": "3,1", "c": "10", "d": "9"}
    assert labels.to_list() == [expected[value] for value in part]


def test_missing_labels_stay_missing(parts: _cytoplex.Atlas) -> None:
    old = _labels(parts, "gaps")
    assert old.null_count() > 0
    plan = parts.leiden(restrict_to=("gaps", ["3"]), resolution=0.1, seed=0)
    new = _labels(plan, "leiden_R")
    assert new.is_null().to_list() == old.is_null().to_list()
    untouched = (old != "3").fill_null(value=False)
    assert new.filter(untouched).to_list() == old.filter(untouched).to_list()
    chosen = new.filter((old == "3").fill_null(value=False)).cast(pl.String)
    assert chosen.str.starts_with("3,").all()


def test_a_filter_before_the_step_and_a_store_after_it(
    parts: _cytoplex.Atlas, tmp_path: Path
) -> None:
    kept = parts.filter(cell_column("n") >= 10)
    plan = kept.leiden(restrict_to=("coarse", ["3"]), resolution=0.1, seed=0)
    direct = _labels(plan, "leiden_R")
    assert direct.len() == kept.count_cells() == sum(SIZES.values()) - 10
    names = {"a": "3,0", "b": "3,1", "c": "10", "d": "9"}
    part = _labels(kept, "part").cast(pl.String).to_list()
    assert direct.to_list() == [names[value] for value in part]
    # The same from a store, where the labels, their dtype and the plan's record hold.
    plan.sink_zarr(tmp_path / "out.cpx")
    assert _labels(cytoplex.scan(tmp_path / "out.cpx"), "leiden_R").equals(direct)
    # And as the input of the next step: a sub-cluster split again.
    again = plan.leiden(
        restrict_to=("leiden_R", ["3,0"]), resolution=0.1, seed=0, into="again"
    )
    assert set(_labels(again, "again")) == {"3,0,0", "3,1", "10", "9"}


def test_labels_computed_by_the_plan_and_replaced(parts: _cytoplex.Atlas) -> None:
    """The restricted column may be one the same plan computes, and may be replaced."""
    plan = parts.leiden(resolution=0.1, seed=0).leiden(
        restrict_to=("leiden", ["0"]), resolution=0.1, seed=0, into="leiden"
    )
    part = _labels(parts, "part").cast(pl.String).to_list()
    names = {"a": "0,0", "b": "1", "c": "2", "d": "3"}
    assert _labels(plan, "leiden").to_list() == [names[value] for value in part]


def test_the_plan_reads_back_from_json(parts: _cytoplex.Atlas) -> None:
    plan = parts.leiden(restrict_to=("coarse", ("9", "3")), seed=0)
    line = str(plan).splitlines()[0]
    assert line == (
        'LEIDEN "connectivities" -> "leiden_R" resolution=1 seed=0 '
        'n_iterations=3 restrict_to="coarse" in ["9", "3"]'
    )
    assert cytoplex.from_json(plan.to_json()).to_json() == plan.to_json()
    # A plan without it is written as before.
    bare = parts.leiden(seed=0).to_json()
    assert "restrict_to" not in bare
    # ``null`` is read, and accepted by the schema, as no restriction.
    steps = json.loads(bare)
    (step,) = [n["step"] for n in steps["nodes"] if n["step"]["method"] == "leiden"]
    step["restrict_to"] = None
    null = json.dumps(steps)
    assert cytoplex.validate_plan(null) == []
    assert cytoplex.from_json(null).to_json() == bare


@pytest.mark.parametrize(
    ("restrict_to", "problem"),
    [
        ("coarse", "it is not a column name and a list of its labels"),
        (("coarse",), "it is not a column name and a list of its labels"),
        ((["3"], "coarse"), "it is not a column name and a list of its labels"),
        (("coarse", "3"), "it is one str, not a list of them"),
        (("coarse", [3]), "an item is not a str"),
        (("coarse", []), "it names no group"),
        (("coarse", ["3", "3"]), "it names the group '3' twice"),
        (("n", ["3"]), "the column is Int64, not labels"),
    ],
)
def test_a_wrong_argument_is_refused_when_the_plan_is_built(
    parts: _cytoplex.Atlas, restrict_to: Any, problem: str
) -> None:
    for step in (parts.leiden, parts.louvain):
        with pytest.raises(PlanError) as raised:
            step(restrict_to=restrict_to, seed=0)
        assert raised.value.code == "CP-E215"
        assert "restrict_to" in str(raised.value)
        assert problem in str(raised.value)


def test_unknown_names_and_taken_labels_are_refused(parts: _cytoplex.Atlas) -> None:
    with pytest.raises(ResolutionError) as unknown:
        parts.leiden(restrict_to=("coarze", ["3"]), seed=0)
    assert unknown.value.code == "CP-E210"
    assert "coarse" in str(unknown.value)

    with pytest.raises(ResolutionError) as no_cell:
        parts.leiden(restrict_to=("coarse", ["3", "4"]), seed=0).collect()
    assert no_cell.value.code == "CP-E214"
    assert "'4'" in str(no_cell.value)
    assert "10" in str(no_cell.value)

    nobody = parts.filter(cell_column("n") < 0)
    with pytest.raises(PlanError) as no_label:
        nobody.leiden(restrict_to=("coarse", ["3"]), seed=0).collect()
    assert no_label.value.code == "CP-E215"
    assert "no cell reaching the step has a label" in str(no_label.value)

    restricted = parts.leiden(restrict_to=("coarse", ["3"]), seed=0)
    with pytest.raises(PlanError) as taken:
        restricted.leiden(restrict_to=("coarse", ["9"]), seed=0)
    assert taken.value.code == "CP-E220"
    assert "'leiden_R'" in str(taken.value)

    # scanpy would merge the new "3,0" with the cells that already have it.
    clash = parts.with_cells(coarse=cell_column("coarse").replace({"9": "3,0"}))
    with pytest.raises(CytoplexError) as merged:
        clash.leiden(restrict_to=("coarse", ["3"]), seed=0).collect()
    assert merged.value.code == "CP-E215"
    assert "'3,0' is already the label" in str(merged.value)


def test_n_iterations_limits_leiden(parts: _cytoplex.Atlas) -> None:
    default = parts.leiden(seed=0)
    assert default.to_json() == parts.leiden(seed=0, n_iterations=3).to_json()
    assert str(default).splitlines()[0].endswith("seed=0 n_iterations=3")
    assert cytoplex.validate_plan(default.to_json()) == []
    assert cytoplex.from_json(default.to_json()).to_json() == default.to_json()
    # Without a limit the plan is written as before 0.7.0, whose plans ran until no cell moved.
    unlimited = parts.leiden(seed=0, n_iterations=-1)
    assert "n_iterations" not in unlimited.to_json()
    assert cytoplex.from_json(unlimited.to_json()).to_json() == unlimited.to_json()
    many = parts.leiden(seed=0, n_iterations=10_000)
    assert _labels(many, "leiden").equals(_labels(unlimited, "leiden"))


@pytest.mark.parametrize("value", [0, -2, True, 2.0, "3", 2**70])
def test_a_wrong_n_iterations_is_refused(parts: _cytoplex.Atlas, value: Any) -> None:
    with pytest.raises(cytoplex.CytoplexError, match="n_iterations") as refused:
        parts.leiden(seed=0, n_iterations=value)
    assert "CP-E215" in str(refused.value)
    assert "-1 to repeat until no cell moves" in str(refused.value)
