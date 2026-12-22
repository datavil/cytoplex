"""Task 6.19: ``Atlas.aggregate``, cells aggregated by a cell column.

Done when:

- on pbmc3k, ``metacells(...).aggregate(by="metacells")`` gives per-group sums equal to
  scanpy's ``sc.get.aggregate(adata, by=..., func="sum")`` bit for bit (integer
  counts), and the centroid embedding is carried over;
- ``neighbors`` and ``leiden`` run on the result;
- ``estimate()`` and ``explain()`` show the new bound on the cell count.

Parity: scanpy's ``get.aggregate``; sums bit for bit, means within
``aggregate.mean`` (``tests/parity/tolerances.toml``).
"""

# pandas, anndata and scanpy ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUnknownParameterType=false, reportMissingParameterType=false

import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pytest
from cytoplex import _cytoplex, cell_column
from cytoplex.errors import PlanError, ResolutionError, StoreInputError
from metacells_baseline import pbmc3k_store
from numpy.typing import NDArray
from parity import tolerance

N_METACELLS = 52


def _dense(matrix: Any) -> NDArray[np.float64]:
    """``matrix`` (sparse or dense) as a dense float64 array."""
    if hasattr(matrix, "toarray"):
        matrix = matrix.toarray()
    return np.asarray(matrix, dtype=np.float64)


def _dtype(matrix: Any) -> np.dtype[Any]:
    """The dtype of a matrix AnnData holds (typed loosely by anndata)."""
    return matrix.dtype


@pytest.fixture(scope="module")
def pbmc3k(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """pbmc3k as a store, converted from its 10x matrix directory."""
    return pbmc3k_store(tmp_path_factory.mktemp("pbmc3k"))


def _metacells(store: Path) -> _cytoplex.Atlas:
    """pbmc3k normalised, log1p, a 20-component PCA and 52 metacells."""
    return (
        _cytoplex.scan(store)
        .with_default_layer("counts")
        .normalize_total(1e4, into="normalized")
        .log1p(layer="normalized", into="log1p")
        .pca(layer="log1p", into="X_pca", n_components=20, seed=0)
        .metacells(n_metacells=N_METACELLS, seed=0)
    )


@pytest.fixture(scope="module")
def grouped(pbmc3k: Path) -> Any:
    """The metacell plan's output as AnnData (counts as ``X``, labels, centroids)."""
    pytest.importorskip("anndata")
    return _metacells(pbmc3k).to_anndata()


def test_pbmc3k_sums_equal_scanpy_bit_for_bit(pbmc3k: Path, grouped: Any) -> None:
    sc = pytest.importorskip("scanpy")
    aggregated = _metacells(pbmc3k).aggregate(by="metacells", layer="counts")
    result = aggregated.to_anndata()
    reference = sc.get.aggregate(grouped, by="metacells", func="sum")
    assert result.obs_names.tolist() == reference.obs_names.tolist()
    assert result.n_obs <= N_METACELLS
    np.testing.assert_array_equal(_dense(result.X), reference.layers["sum"])
    assert _dtype(result.X) == np.float32
    np.testing.assert_array_equal(
        result.obs["n_cells"].to_numpy(), reference.obs["n_obs_aggregated"].to_numpy()
    )
    assert result.obs["n_cells"].sum() == grouped.n_obs
    assert result.var_names.tolist() == grouped.var_names.tolist()
    # The centroids are carried over: each group's row is its cells' (all equal).
    centroids = result.obsm["X_metacells_centroids"]
    labels = grouped.obs["metacells"].astype(str).to_numpy()
    first = [int(np.flatnonzero(labels == name)[0]) for name in result.obs_names]
    np.testing.assert_array_equal(
        centroids, grouped.obsm["X_metacells_centroids"][first]
    )


def test_pbmc3k_means_match_scanpy(pbmc3k: Path, grouped: Any) -> None:
    sc = pytest.importorskip("scanpy")
    result = (
        _metacells(pbmc3k)
        .aggregate(by="metacells", layer="counts", how="mean")
        .to_anndata()
    )
    reference = sc.get.aggregate(grouped, by="metacells", func="mean")
    assert _dtype(result.X) == np.float32
    np.testing.assert_allclose(
        _dense(result.X),
        reference.layers["mean"],
        rtol=tolerance("aggregate.mean"),
        atol=0,
    )


def test_neighbors_and_leiden_run_on_the_metacells(pbmc3k: Path) -> None:
    aggregated = _metacells(pbmc3k).aggregate(by="metacells", layer="counts")
    clustered = aggregated.neighbors(n_neighbors=10).leiden(seed=0)
    frame = clustered.cells.to_polars()
    assert frame.columns == ["cell_id", "metacells", "n_cells", "leiden"]
    assert 1 < frame["leiden"].n_unique() < frame.height
    # And on the summed counts, as on any atlas.
    pseudobulk = (
        aggregated.normalize_total(1e4, into="normalized")
        .log1p(layer="normalized", into="log1p")
        .pca(layer="log1p", into="pca", n_components=10, seed=0)
        .neighbors("pca", n_neighbors=5)
        .leiden(seed=0)
        .cells.to_polars()
    )
    assert pseudobulk.height == frame.height


def test_explain_and_estimate_show_the_bound(pbmc3k: Path) -> None:
    plan = _metacells(pbmc3k)
    aggregated = plan.aggregate(by="metacells", layer="counts")
    text = aggregated.explain()
    assert (
        'AGGREGATE by="metacells" "counts" how=sum keeps "metacells_centroids" '
        f"(<= {N_METACELLS} cells x 32738 features)"
    ) in text
    logical = aggregated.explain(format="json")["logical"]
    assert [node["name"] for node in logical][:2] == ["AGGREGATE", "METACELLS"]
    assert logical[0]["input"] == logical[1]["id"]
    # The estimate adds the input's run (its passes) to the aggregated plan's, priced
    # at the bound: 52 groups read fewer bytes than the same labels copied to another
    # column, bounded by the 2,700 cells only.
    estimate = aggregated.estimate()
    copied = (
        plan.with_cells(group=cell_column("metacells"))
        .aggregate(by="group", layer="counts")
        .explain()
    )
    assert "(<= 2700 cells x 32738 features)" in copied
    unbounded = (
        plan.with_cells(group=cell_column("metacells"))
        .aggregate(by="group", layer="counts")
        .estimate()
    )
    assert estimate["passes"] == unbounded["passes"] >= 2
    assert estimate["bytes_read"] < unbounded["bytes_read"]
    assert aggregated.cells.estimate()["n_rows"] is None


def test_the_result_is_the_same_on_any_thread_count(pbmc3k: Path) -> None:
    aggregated = _metacells(pbmc3k).aggregate(by="metacells", layer="log1p")
    one = aggregated.layer("log1p").to_scipy(threads=1)
    many = aggregated.layer("log1p").to_scipy(threads=os.cpu_count() or 1)
    assert one.dtype == np.float32
    np.testing.assert_array_equal(one.indptr, many.indptr)
    np.testing.assert_array_equal(one.indices, many.indices)
    np.testing.assert_array_equal(one.data.view(np.uint32), many.data.view(np.uint32))


def _small(path: Path) -> Path:
    """A 6-cell store converted from an ``.h5ad``: a categorical ``sample`` with
    categories ``b``, ``a`` (unused ``unused``) and a null, an ``Int32`` ``plate`` with
    a null, a float ``score``, a categorical ``empty`` with the category ``''`` and
    ``uint32`` counts."""
    anndata = pytest.importorskip("anndata")
    import pandas as pd
    from scipy.sparse import csr_matrix

    counts = np.array(
        [[1, 0, 2], [0, 0, 0], [0, 3, 0], [4, 0, 0], [1, 1, 1], [0, 2, 5]],
        dtype=np.uint32,
    )
    obs = pd.DataFrame(
        {
            "sample": pd.Categorical(
                ["a", "b", None, "a", "b", "b"], categories=["b", "a", "unused"]
            ),
            "plate": pd.array([10, -10, 2, 2, 10, None], dtype="Int32"),
            "score": np.arange(6, dtype=np.float64),
            "empty": pd.Categorical(["", "x", "x", "", "x", "x"]),
        },
        index=[f"c{index}" for index in range(6)],
    )
    adata = anndata.AnnData(
        csr_matrix(counts), obs=obs, var=pd.DataFrame(index=["G1", "G2", "G3"])
    )
    source = path / "small.h5ad"
    adata.write_h5ad(source)
    store = path / "small.cpx"
    import cytoplex

    cytoplex.convert(source, store, layout="folder")
    return store


@pytest.fixture
def small(tmp_path: Path) -> Path:
    return _small(tmp_path)


def _reference(store: Path, by: str, func: str = "sum") -> Any:
    sc = pytest.importorskip("scanpy")
    anndata = pytest.importorskip("anndata")
    adata = anndata.read_h5ad(store.parent / "small.h5ad")
    return sc.get.aggregate(adata, by=by, func=func)


@pytest.mark.parametrize(
    ("by", "names"), [("sample", ["b", "a"]), ("plate", ["-10", "2", "10"])]
)
def test_groups_follow_scanpys_order_without_nulls(
    small: Path, by: str, names: list[str]
) -> None:
    atlas = _cytoplex.scan(small).with_default_layer("counts").aggregate(by)
    frame = atlas.cells.to_polars()
    assert frame["cell_id"].to_list() == names
    reference = _reference(small, by)
    assert reference.obs_names.tolist() == names
    assert frame["n_cells"].to_list() == reference.obs["n_obs_aggregated"].tolist()
    result = atlas.to_anndata()
    assert _dtype(result.X) == np.uint32, "a sum keeps the layer's dtype"
    np.testing.assert_array_equal(_dense(result.X), reference.layers["sum"])
    # The column keeps its dtype (an Enum its categories, unused included).
    if by == "sample":
        assert frame.schema["sample"] == pl.Enum(["b", "a", "unused"])
    else:
        assert frame.schema["plate"] == pl.Int32


def test_means_of_uint32_counts_are_float32(small: Path) -> None:
    result = (
        _cytoplex.scan(small)
        .aggregate("sample", layer="counts", how="mean")
        .to_anndata()
    )
    assert _dtype(result.X) == np.float32
    reference = _reference(small, "sample", "mean")
    np.testing.assert_allclose(
        _dense(result.X), reference.layers["mean"], rtol=tolerance("aggregate.mean")
    )


def test_cells_after_a_filter_and_a_sink(small: Path, tmp_path: Path) -> None:
    target = tmp_path / "pseudobulk.cpx"
    (
        _cytoplex.scan(small)
        .with_default_layer("counts")
        .filter(cell_column("score") >= 1)
        .aggregate("sample")
        .filter(cell_column("n_cells") >= 2)
        .sink_zarr(target, layout="folder")
    )
    written = _cytoplex.scan(target)
    assert written.schema()["n_cells"] == 1
    frame = written.cells.to_polars()
    assert frame["cell_id"].to_list() == ["b"]
    assert frame["n_cells"].to_list() == [3]
    assert written.schema()["embeddings"] == []


def test_centroids_must_be_one_row_per_group(small: Path) -> None:
    rows = np.array([[1, 1], [2, 2], [9, 9], [1, 1], [2, 3], [2, 2]], dtype=np.float32)
    atlas = (
        _cytoplex.scan(small)
        .with_default_layer("counts")
        .with_embedding("plate_centroids", rows[:, :1])
        .with_embedding("sample_centroids", rows)
    )
    # Equal on every cell of a plate (10: c0, c4; 2: c2, c3; -10: c1): carried over.
    by_plate = atlas.aggregate("plate")
    assert [embedding["name"] for embedding in by_plate.schema()["embeddings"]] == [
        "plate_centroids"
    ]
    with pytest.raises(StoreInputError, match="CP-E128") as raised:
        by_plate.cells.to_polars()
    assert "group '2'" in str(raised.value)
    # Cell c4 has another row than the rest of sample b.
    with pytest.raises(StoreInputError, match="CP-E128") as raised:
        atlas.aggregate("sample").cells.to_polars()
    assert "group 'b'" in str(raised.value)
    assert "sample_centroids" in str(raised.value)
    plates = (
        atlas.with_embedding(
            "plate_centroids",
            np.array([[1], [3], [2], [2], [1], [5]], dtype=np.float32),
        )
        .aggregate("plate")
        .to_anndata()
    )
    np.testing.assert_array_equal(
        plates.obsm["X_plate_centroids"], np.array([[3], [2], [1]], dtype=np.float32)
    )


def test_errors_are_coded(small: Path) -> None:
    atlas = _cytoplex.scan(small).with_default_layer("counts")
    with pytest.raises(ResolutionError, match="CP-E210") as raised:
        atlas.aggregate("smaple")
    assert "sample" in str(raised.value)
    with pytest.raises(PlanError, match="CP-E215") as raised:
        atlas.aggregate("score")
    assert "Float64" in str(raised.value)
    with pytest.raises(PlanError, match="CP-E215"):
        atlas.aggregate("sample", how="median")  # pyright: ignore[reportArgumentType]
    with pytest.raises(StoreInputError, match="CP-E128") as raised:
        atlas.aggregate("empty").collect()
    assert "''" in str(raised.value)
    with pytest.raises(PlanError, match="CP-E219"):
        atlas.aggregate("plate").peek()


def test_plan_json_round_trips_and_runs(small: Path) -> None:
    atlas = (
        _cytoplex.scan(small)
        .with_default_layer("counts")
        .aggregate("plate")
        .filter(cell_column("n_cells") >= 2)
    )
    text = atlas.to_json()
    nodes = json.loads(text)["nodes"]
    assert [node["step"]["method"] for node in nodes] == [
        "scan",
        "with_default_layer",
        "aggregate",
        "filter_cells",
    ]
    again = _cytoplex.from_json(text)
    assert again.to_json() == text
    assert again.cells.to_polars().equals(atlas.cells.to_polars())
    assert str(again) == str(atlas)


def test_rank_genes_groups_runs_on_groups(pbmc3k: Path) -> None:
    clustered = (
        _metacells(pbmc3k)
        .aggregate(by="metacells", layer="counts")
        .normalize_total(1e4, into="normalized")
        .log1p(layer="normalized", into="log1p")
        .neighbors(n_neighbors=10)
        .leiden(seed=0)
    )
    frame = clustered.rank_genes_groups(
        "leiden", layer="log1p", method="t-test"
    ).collect()
    assert frame.height > 0


def test_feature_columns_computed_over_the_cells_are_dropped(small: Path) -> None:
    # Issue #5: a stored column computed from the cells the groups replace was read
    # with its old values, or made the next terminal fail.
    from cytoplex import feature_column, qc

    atlas = (
        _cytoplex.scan(small)
        .with_default_layer("counts")
        .with_features(
            n_detected=qc.cells_detected(), kept=feature_column("feature_id")
        )
        .collect()
        .with_default_layer("counts")
    )
    for before in (atlas, atlas.filter(qc.total_counts() > 1)):
        groups = before.aggregate("sample")
        expected = ["feature_id", "kept"]
        columns = groups.schema()["features"]["columns"]
        assert [column["name"] for column in columns] == expected
        assert groups.features.to_polars().columns == expected
        assert groups.collect().features.to_polars().columns == expected
        with pytest.raises(ResolutionError, match="CP-E210"):
            groups.resolve(feature_column("n_detected"))
        # Computed again after the step, it is over the groups.
        detected = groups.with_features(n_detected=qc.cells_detected())
        assert detected.collect().features.to_polars()["n_detected"].max() == 2


def test_feature_columns_the_plan_computes_from_the_cells_are_dropped(
    small: Path,
) -> None:
    # Issue #16: `with_features` columns of the same plan were kept with the cells'
    # values.
    from cytoplex import feature_column, qc

    groups = (
        _cytoplex.scan(small)
        .with_default_layer("counts")
        .with_features(n_detected=qc.cells_detected())
        .with_features(
            twice=feature_column("n_detected") * 2,
            named=feature_column("feature_id") != "G1",
        )
        .aggregate("sample")
    )
    assert groups.features.names() == ["feature_id", "named"]
    assert groups.collect().features.to_polars()["named"].to_list() == [
        False,
        True,
        True,
    ]
    again = groups.with_features(n_detected=qc.cells_detected())
    assert again.features.to_polars()["n_detected"].max() == 2


def test_highly_variable_genes_columns_are_dropped(tmp_path: Path) -> None:
    # Issue #16: the columns of highly_variable_genes() describe the cells the groups
    # replace; they were carried over with the cells' values.
    ad = pytest.importorskip("anndata")
    import cytoplex
    import pandas as pd
    import scipy.sparse as sp

    rng = np.random.default_rng(0)
    counts = rng.poisson(rng.gamma(1, 1, (1, 200)), (120, 200)).astype("float32")
    obs = pd.DataFrame(
        {"s": pd.Categorical(list("ab") * 60)}, index=[f"c{i}" for i in range(120)]
    )
    var = pd.DataFrame(index=[f"g{i}" for i in range(200)])
    ad.AnnData(sp.csr_matrix(counts), obs=obs, var=var).write_h5ad(tmp_path / "h.h5ad")
    cytoplex.convert(tmp_path / "h.h5ad", tmp_path / "h.cpx", layout="folder")
    lazy = (
        cytoplex.scan(tmp_path / "h.cpx")
        .with_default_layer("counts")
        .normalize_total()
        .log1p()
        .with_default_layer("log1p")
        .highly_variable_genes(n_top_genes=50)
    )
    for atlas in (lazy, lazy.collect()):
        groups = atlas.aggregate("s", layer="counts")
        assert groups.features.to_polars().columns == ["feature_id"]
        assert groups.collect().features.to_polars().columns == ["feature_id"]
    # Computed again on the groups, they stay through a second aggregate's input.
    again = lazy.aggregate("s", layer="counts").highly_variable_genes(n_top_genes=50)
    assert "highly_variable" in again.features.to_polars().columns


@pytest.fixture
def analysed(tmp_path: Path) -> Path:
    """Issue #16's data with columns of every origin, written and never collected: from
    ``highly_variable_genes``, one layer, two layers, loadings, metadata and a join."""
    ad = pytest.importorskip("anndata")
    import cytoplex
    import pandas as pd
    import polars as pl
    import scipy.sparse as sp
    from cytoplex import feature_column, feature_embedding, qc

    rng = np.random.default_rng(0)
    counts = rng.poisson(rng.gamma(1, 1, (1, 200)), (120, 200)).astype("float32")
    obs = pd.DataFrame(
        {"s": pd.Categorical(list("ab") * 60)}, index=[f"c{i}" for i in range(120)]
    )
    var = pd.DataFrame({"length": np.arange(200)}, index=[f"g{i}" for i in range(200)])
    ad.AnnData(sp.csr_matrix(counts), obs=obs, var=var).write_h5ad(tmp_path / "h.h5ad")
    cytoplex.convert(tmp_path / "h.h5ad", tmp_path / "h.cpx", layout="folder")
    joined = pl.DataFrame({"feature_id": ["g0", "g1"], "score": [1.0, 2.0]})
    (
        cytoplex.scan(tmp_path / "h.cpx")
        .with_default_layer("counts")
        .with_features(one_layer=qc.feature_mean_counts(layer="counts"))
        .normalize_total()
        .log1p()
        .with_features(
            two_layers=qc.feature_mean_counts(layer="counts")
            + qc.feature_mean_counts(layer="log1p"),
            long=feature_column("length") > 100,
        )
        .highly_variable_genes(layer="log1p", n_top_genes=50)
        .with_features(dispersed=feature_column("dispersions") > 0)
        .pca(layer="log1p", n_components=3, seed=0)
        .with_features(loading=feature_embedding("X_pca_loadings", 0))
        .join_features(joined, on="feature_id")
        .sink_zarr(tmp_path / "saved.cpx", layout="folder")
    )
    return tmp_path / "saved.cpx"


KEPT = ["feature_id", "length", "long", "score"]
MARKED = [
    "two_layers",
    "highly_variable",
    "means",
    "dispersions",
    "dispersions_norm",
    "dispersed",
    "loading",
]


def _feature_entries(store: Path) -> dict[str, dict[str, Any]]:
    """The feature columns of ``schema.json`` by name."""
    schema = json.loads((store / "schema.json").read_text())
    return {column["name"]: column for column in schema["features"]["columns"]}


def test_a_saved_store_marks_the_columns_computed_from_the_cells(
    analysed: Path, tmp_path: Path
) -> None:
    # Issue #16 through save and rescan, over any number of stores.
    import cytoplex

    cytoplex.scan(analysed).sink_zarr(tmp_path / "copy.cpx", layout="folder")
    cytoplex.concat([analysed], tmp_path / "joined.cpx", layout="folder")
    for store in (analysed, tmp_path / "copy.cpx", tmp_path / "joined.cpx"):
        entries = _feature_entries(store)
        marked = [name for name, entry in entries.items() if "from_cells" in entry]
        lineage = [name for name, entry in entries.items() if "lineage" in entry]
        if store.name == "joined.cpx":  # concat keeps no lineage
            assert (sorted(marked), lineage) == (sorted([*MARKED, "one_layer"]), [])
        else:
            assert (marked, lineage) == (MARKED, ["one_layer"])
        assert all(entries[name]["from_cells"] is True for name in marked)
        groups = cytoplex.scan(store).aggregate("s", layer="counts")
        assert groups.features.names() == KEPT
        assert groups.features.to_polars().columns == KEPT
        groups.sink_zarr(tmp_path / "groups.cpx", overwrite=True, layout="folder")
        written = _feature_entries(tmp_path / "groups.cpx")
        assert list(written) == KEPT
        assert not any("from_cells" in entry for entry in written.values())


def test_only_aggregate_reads_the_mark(analysed: Path) -> None:
    from cytoplex import cell_column, feature_column

    atlas = _cytoplex.scan(analysed)
    # `pca(features="auto")` still uses a stored `highly_variable` (issue #73).
    plan = atlas.pca(layer="log1p", into="again", n_components=3, seed=0)
    assert "features=feature_column('highly_variable')" in plan.explain()
    # A cell filter makes no marked column stale (no CP-E301).
    half = atlas.filter(cell_column("s") == "a")
    assert half.filter(feature_column("highly_variable")).count_features() == 50
    assert set(MARKED) <= set(half.collect().features.names())


def test_lineage_a_store_cannot_keep_becomes_the_mark(
    analysed: Path, tmp_path: Path
) -> None:
    # The layer a column came from is rewritten, so its lineage is not written.
    from cytoplex import qc

    atlas = _cytoplex.scan(analysed).with_default_layer("counts")
    (
        atlas.with_features(total=qc.feature_total_counts(layer="counts"))
        .normalize_total(into="counts")
        .sink_zarr(tmp_path / "rewritten.cpx", layout="folder")
    )
    entry = _feature_entries(tmp_path / "rewritten.cpx")["total"]
    assert entry == {"name": "total", "dtype": "Float64", "from_cells": True}
