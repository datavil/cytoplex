"""Issue #88: ``transfer_labels`` against scanpy's ``tl.ingest`` on a split pbmc3k.

Covers: the projected coordinates and the labels against ``ingest``, for a reference scanpy
made (imported), one cytoplex made, and scaled ones; the vote against an exact search in
scikit-learn on ``ingest``'s coordinates; ties, missing labels and categorical order on
stores small enough to work out by hand; features only one side has; filters before the
step, threads, memory limits, the plan JSON and stores read back; a reference that changed;
and every refusal.

Does not: cover the plan node alone (``crates/cytoplex-plan/tests/it/transfer_labels.rs``)
or the peak memory (``test_memory_limit.py``).
"""

import json
import shutil
import warnings
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import _cytoplex, cell_column
from cytoplex.qc import cells_detected, features_detected, total_counts

# pandas, scipy, anndata, scanpy and scikit-learn ship without complete types.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false
# pyright: reportMissingModuleSource=false
pytest.importorskip("scanpy")
pytest.importorskip("anndata")

import pandas as pd
import scanpy as sc
from anndata import AnnData
from fixtures.interop import to_anndata
from fixtures.registry import load_fixture
from parity import tolerance
from parity.side_by_side import assert_close
from scipy.sparse import csr_matrix
from sklearn.neighbors import NearestNeighbors

N_REFERENCE = 2000


@pytest.fixture(scope="module")
def split(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Any, Path]:
    """pbmc3k log-normalized by scanpy and split: 2,000 annotated reference cells with
    scanpy's PCA, neighbours and UMAP (``ingest`` needs all three), and 700 new cells; as
    AnnData and as the stores ``reference.cpx`` and ``new.cpx``."""
    adata: Any = to_anndata(load_fixture("pbmc3k"))
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    chosen = np.random.default_rng(0).permutation(adata.n_obs) < N_REFERENCE
    reference, new = adata[chosen].copy(), adata[~chosen].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc.pp.highly_variable_genes(reference)
        sc.pp.pca(reference, mask_var="highly_variable", svd_solver="arpack")
        sc.pp.neighbors(reference)
        sc.tl.umap(reference)
        sc.tl.leiden(reference, flavor="igraph", n_iterations=2)
    # Categories that are not in alphabetical order.
    clusters = reference.obs["leiden"].cat
    names = [f"T{name}" for name in reversed(clusters.categories)]
    reference.obs["kind"] = clusters.rename_categories(names)
    folder = tmp_path_factory.mktemp("label_transfer")
    for name, part in (("reference", reference), ("new", new)):
        part.write_h5ad(folder / f"{name}.h5ad")
        cytoplex.convert(folder / f"{name}.h5ad", folder / f"{name}.cpx", layer="log1p")
    return reference, new, folder


def _scan(store: Path) -> _cytoplex.Atlas:
    return cytoplex.scan(store).with_default_layer("log1p")


def _text(cells: pl.DataFrame, name: str) -> list[str | None]:
    return cells[name].cast(pl.String).to_list()


def _ingest(new: Any, reference: Any) -> Any:
    result = new.copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc.tl.ingest(result, reference, obs="kind", embedding_method="pca")
    return result


def _exact_vote(
    reference: Any, coordinates: Any, codes: Any, n_neighbors: int
) -> tuple[list[int], list[float]]:
    """The most frequent code of the nearest cells, and its share."""
    search = NearestNeighbors(n_neighbors=n_neighbors, algorithm="brute")
    search.fit(np.asarray(reference, dtype=np.float64))
    near = search.kneighbors(np.asarray(coordinates, np.float64), return_distance=False)
    votes = [np.bincount(codes[row]) for row in near]
    winners = [int(np.argmax(vote)) for vote in votes]
    return winners, [float(vote.max() / n_neighbors) for vote in votes]


def _compare(
    atlas: _cytoplex.Atlas, projected: Any, reference: Any, coordinates: Any
) -> None:
    """``atlas`` against ``ingest``'s result and an exact vote on its coordinates."""
    done = atlas.collect()
    ours = done.embedding("X_pca").to_numpy()
    theirs = projected.obsm["X_pca"]
    print("largest difference", np.abs(ours - theirs).max() / np.abs(theirs).max())
    largest = float(np.abs(theirs).max())
    assert_close(
        ours, theirs, absolute=tolerance("transfer_labels.coordinates") * largest
    )
    cells = done.cells.to_polars()
    kinds = reference.obs["kind"].cat
    codes = kinds.codes.to_numpy()
    winners, shares = _exact_vote(coordinates, theirs, codes, 15)
    assert _text(cells, "kind") == [kinds.categories[code] for code in winners]
    assert_close(cells["kind_confidence"], np.array(shares, dtype=np.float32))
    assert cells["kind"].dtype == pl.Enum(list(kinds.categories))
    same = np.mean(np.array(_text(cells, "kind")) == projected.obs["kind"].astype(str))
    print("labels equal to ingest's", same)
    assert same >= tolerance("transfer_labels.ingest_agreement")


def test_a_reference_scanpy_made(split: tuple[Any, Any, Path]) -> None:
    reference, new, folder = split
    atlas = _scan(folder / "new.cpx").transfer_labels(folder / "reference.cpx", "kind")
    _compare(atlas, _ingest(new, reference), reference, reference.obsm["X_pca"])


@pytest.mark.parametrize("scaling", [None, "centred", "not centred"])
def test_a_reference_cytoplex_made(
    split: tuple[Any, Any, Path], tmp_path: Path, scaling: str | None
) -> None:
    reference, new, folder = split
    plan = _scan(folder / "reference.cpx")
    if scaling:
        plan = plan.scale(max_value=5, zero_center=scaling == "centred")
    plan.pca(seed=0, n_components=20, into="X_pca").sink_zarr(tmp_path / "pca.cpx")
    # The labels' store was written in a later run, which scanned the one with the PCA.
    cytoplex.scan(tmp_path / "pca.cpx").with_cells(
        once=cell_column("cell_id").is_not_null()
    ).sink_zarr(tmp_path / "reference.cpx")

    stored = cytoplex.scan(tmp_path / "reference.cpx")
    coordinates = stored.embedding("X_pca").to_numpy()
    known, query = reference.copy(), new.copy()
    if scaling:
        x = known.X.toarray().astype(np.float64)
        mean, deviation = x.mean(axis=0), x.std(axis=0, ddof=1)
        deviation[deviation == 0] = 1
        for part in (known, query):
            values = part.X.toarray().astype(np.float64)
            values = (values - (mean if scaling == "centred" else 0)) / deviation
            part.X = np.clip(values, -5 if scaling == "centred" else None, 5)
    known.obsm["X_pca"] = coordinates
    known.varm["PCs"] = stored.embedding("X_pca_loadings").to_numpy().astype(np.float64)
    known.uns["pca"]["params"]["use_highly_variable"] = False
    known.uns["pca"]["params"]["mask_var"] = None
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc.pp.neighbors(known)
        sc.tl.umap(known)
    atlas = _scan(folder / "new.cpx").transfer_labels(
        tmp_path / "reference.cpx", "kind"
    )
    assert f"scaled={str(bool(scaling)).lower()}" in str(atlas)
    _compare(atlas, _ingest(query, known), known, coordinates)


def test_arguments_of_the_search(split: tuple[Any, Any, Path]) -> None:
    reference, _, folder = split
    atlas = _scan(folder / "new.cpx").transfer_labels(
        folder / "reference.cpx",
        "kind",
        n_neighbors=7,
        n_components=10,
        metric="cosine",
        into="type",
        embedding_into="X_reference",
    )
    done = atlas.collect()
    rows = done.embedding("X_reference").to_numpy()
    assert rows.shape[1] == reference.obsm["X_pca"].shape[1]

    def units(rows: Any) -> Any:
        rows = np.asarray(rows, dtype=np.float64)[:, :10]
        return rows / np.linalg.norm(rows, axis=1, keepdims=True)

    kinds = reference.obs["kind"].cat
    codes = kinds.codes.to_numpy()
    winners, shares = _exact_vote(units(reference.obsm["X_pca"]), units(rows), codes, 7)
    cells = done.cells.to_polars()
    assert _text(cells, "type") == [kinds.categories[code] for code in winners]
    assert_close(cells["type_confidence"], np.array(shares, dtype=np.float32))


def test_threads_limits_json_and_stores_give_the_same_bits(
    split: tuple[Any, Any, Path], tmp_path: Path
) -> None:
    folder = split[2]
    plan = _scan(folder / "new.cpx").filter(features_detected(layer="log1p") > 900)
    atlas = plan.transfer_labels(folder / "reference.cpx", "kind")
    cells = atlas.cells.to_polars(threads=1)
    rows = atlas.embedding("X_pca").to_numpy(threads=1)
    assert 0 < cells.height < 700
    assert cells.height == plan.count_cells()
    # The cells a filter keeps get what they get without it.
    every = _scan(folder / "new.cpx").transfer_labels(folder / "reference.cpx", "kind")
    all_cells = every.cells.to_polars()
    assert cells.equals(all_cells.join(cells.select("cell_id"), on="cell_id"))

    again = cytoplex.from_json(atlas.to_json())
    assert again.to_json() == atlas.to_json()
    needed = atlas.estimate()["peak_memory"]
    atlas.sink_zarr(tmp_path / "out.cpx", threads=3)
    runs: list[tuple[_cytoplex.Atlas, dict[str, Any]]] = [
        (atlas, {"threads": 8}),
        (atlas, {"threads": 2, "memory_limit": needed}),
        (again, {}),
        (cytoplex.scan(tmp_path / "out.cpx"), {}),
        (atlas.collect(), {}),
    ]
    for other, run in runs:
        assert other.cells.to_polars(**run).equals(cells)
        values = other.embedding("X_pca").to_numpy(**run)
        assert values.tobytes() == rows.tobytes()
    # Later steps read what it wrote.
    sure = atlas.filter(cell_column("kind_confidence") > 0.9)
    assert sure.count_cells() == int((cells["kind_confidence"] > 0.9).sum())
    atlas.sink_h5ad(tmp_path / "out.h5ad")
    adata: Any = sc.read_h5ad(tmp_path / "out.h5ad")
    assert list(adata.obs["kind"]) == _text(cells, "kind")
    assert list(adata.obs["kind"].cat.categories) == list(
        split[0].obs["kind"].cat.categories
    )


def test_features_only_one_side_has(
    split: tuple[Any, Any, Path], tmp_path: Path
) -> None:
    """New cells without some of the reference's genes: those count as their mean."""
    reference, new, folder = split
    used = np.asarray(reference.var["highly_variable"])
    dropped = np.zeros(new.n_vars, dtype=bool)
    dropped[np.flatnonzero(used)[::10]] = True
    kept = [str(name) for name in new.var_names[~dropped]]
    plan = _scan(folder / "new.cpx").select_features(kept)
    atlas = plan.transfer_labels(folder / "reference.cpx", "kind")
    n_used, n_missing = int(used.sum()), int(dropped.sum())
    assert f"features={n_used - n_missing}/{n_used}" in str(atlas)
    with pytest.warns(UserWarning, match=f"{n_missing} of the {n_used}") as caught:
        rows = atlas.embedding("X_pca").to_numpy()
    print(caught[0].message)
    means = np.asarray(reference.X.mean(axis=0)).ravel()
    x = new.X.toarray().astype(np.float64)
    x[:, dropped] = means[dropped]
    loadings = reference.varm["PCs"]
    expected = (x - means) @ loadings
    scale = tolerance("transfer_labels.coordinates") * np.abs(expected).max()
    assert_close(rows, expected, absolute=scale)
    # The other way: genes the reference does not know change nothing.
    few = _scan(folder / "reference.cpx").select_features(
        [str(name) for name in reference.var_names[used]]
    )
    few.sink_zarr(tmp_path / "few.cpx")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        same = _scan(folder / "new.cpx").transfer_labels(tmp_path / "few.cpx", "kind")
        rows = same.embedding("X_pca").to_numpy()
    assert_close(rows, (new.X - means) @ loadings, absolute=scale)

    half = _scan(folder / "new.cpx").select_features(kept[: len(kept) // 2])
    with pytest.raises(cytoplex.PlanError, match="CP-E224"):
        half.transfer_labels(folder / "reference.cpx", "kind")
    half.transfer_labels(folder / "reference.cpx", "kind", min_overlap=0.1)
    # A filter on the data: how many are left shows when the plan runs.
    rare = _scan(folder / "new.cpx").filter(cells_detected(layer="log1p") >= 100)
    late = rare.transfer_labels(folder / "reference.cpx", "kind")
    with pytest.raises(cytoplex.PlanError, match="CP-E224"):
        late.cells.to_polars()


# -- Small stores, worked out by hand. ----------------------------------------------------


def _small(
    path: Path,
    rows: list[list[float]],
    *,
    kinds: Any = None,
    names: str = "ABCD",
    pca: bool = False,
    layer: str = "log1p",
) -> Path:
    """A store of ``rows``; with ``pca``, one whose two components are the first two
    features, without centring."""
    x = np.array(rows, dtype=np.float32)
    obs = pd.DataFrame(index=[f"c{row}" for row in range(len(rows))])
    if kinds is not None:
        obs["kind"] = kinds
    var = pd.DataFrame(index=list(names[: x.shape[1]]))
    adata = AnnData(csr_matrix(x), obs=obs, var=var)
    if pca:
        adata.varm["PCs"] = np.eye(x.shape[1], 2)
        adata.obsm["X_pca"] = x[:, :2] - x[:, :2].mean(axis=0)
    adata.write_h5ad(path.with_suffix(".h5ad"))
    cytoplex.convert(path.with_suffix(".h5ad"), path, layer=layer)
    return path


# Three cells around (1.5, 1.5) and three around (9.5, 9.5).
_ROWS = [
    [1.5, 1.5, 3],
    [1.5, 2.5, 0],
    [2.5, 1.5, 0],
    [9.5, 9.5, 0],
    [9.5, 8.5, 1],
    [8.5, 9.5, 0],
]


def _transfer(new: Path, reference: Path, **args: Any) -> pl.DataFrame:
    return _scan(new).transfer_labels(reference, "kind", **args).cells.to_polars()


def test_ties_missing_labels_and_categorical_order(tmp_path: Path) -> None:
    new = _small(tmp_path / "new.cpx", [[1.5, 1.6, 0], [9.4, 9.5, 0]])
    order = ["z", "never", "b", "a"]
    kinds = pd.Categorical(["b", "a", "z", None, "a", None], categories=order)
    reference = _small(tmp_path / "reference.cpx", _ROWS, kinds=kinds, pca=True)

    cells = _transfer(new, reference, n_neighbors=1)
    # The nearest cell of the second has no label.
    assert _text(cells, "kind") == ["b", None]
    assert cells["kind_confidence"].to_list() == [1.0, 0.0]
    # One vote each: the first category in the reference's own order, never used ones kept.
    cells = _transfer(new, reference, n_neighbors=3)
    assert _text(cells, "kind") == ["z", "a"]
    assert cells["kind"].dtype == pl.Enum(order)
    assert_close(cells["kind_confidence"], np.array([1 / 3, 1 / 3], np.float32))
    # Every cell votes: a has two.
    cells = _transfer(new, reference, n_neighbors=6)
    assert _text(cells, "kind") == ["a", "a"]
    assert_close(cells["kind_confidence"], np.array([1 / 3, 1 / 3], np.float32))


def test_equally_near_cells_are_taken_in_the_reference_order(tmp_path: Path) -> None:
    new = _small(tmp_path / "new.cpx", [[2.5, 2.5, 0]])
    rows = [[2.5, 1.5, 0], [1.5, 2.5, 0], [3.5, 2.5, 0], [2.5, 3.5, 0], [9.5, 9, 0]]
    kinds = pd.Categorical(["y", "x", "x", "x", "x"])
    reference = _small(tmp_path / "reference.cpx", rows, kinds=kinds, pca=True)
    assert _text(_transfer(new, reference, n_neighbors=1), "kind") == ["y"]


def test_no_new_cells(tmp_path: Path) -> None:
    new = _small(tmp_path / "new.cpx", [[1.5, 1.5, 0]])
    reference = _small(tmp_path / "ref.cpx", _ROWS, kinds=list("aaabbb"), pca=True)
    plan = _scan(new).filter(total_counts(layer="log1p") > 99)
    atlas = plan.transfer_labels(reference, "kind", n_neighbors=2)
    assert atlas.cells.to_polars().shape == (0, 3)
    assert atlas.embedding("X_pca").to_numpy().shape == (0, 2)


def test_a_reference_that_changed_is_refused(tmp_path: Path) -> None:
    new = _small(tmp_path / "new.cpx", [[1.5, 1.5, 0]])
    reference = _small(tmp_path / "ref.cpx", _ROWS, kinds=list("aaabbb"), pca=True)
    atlas = _scan(new).transfer_labels(reference, "kind", n_neighbors=2)
    text = atlas.to_json()
    assert _text(atlas.cells.to_polars(), "kind") == ["a"]
    # A sink may not write over it, as over the store that was scanned.
    for sink in (
        lambda: atlas.sink_zarr(reference, overwrite=True),
        lambda: atlas.sink_h5ad(reference, overwrite=True),
    ):
        with pytest.raises(cytoplex.CytoplexError) as raised:
            sink()
        assert raised.value.code in ("CP-E118", "CP-E123")
    assert _text(cytoplex.scan(reference).cells.to_polars(), "kind") == list("aaabbb")

    reference.unlink()
    _small(reference, _ROWS, kinds=list("aaabbc"), pca=True)
    for plan in (atlas, cytoplex.from_json(text)):
        with pytest.raises(cytoplex.CytoplexError, match="CP-E127"):
            plan.cells.to_polars()
    # The same content written again: a plan's text runs, the plan in memory does not.
    reference.unlink()
    _small(reference, _ROWS, kinds=list("aaabbb"), pca=True)
    assert _text(cytoplex.from_json(text).cells.to_polars(), "kind") == ["a"]
    with pytest.raises(cytoplex.CytoplexError, match="CP-E127"):
        atlas.cells.to_polars()
    reference.unlink()
    with pytest.raises(cytoplex.CytoplexError):
        atlas.cells.to_polars()


def test_text_of_a_broken_plan_is_refused(tmp_path: Path) -> None:
    new = _small(tmp_path / "new.cpx", [[1.5, 1.5, 0]])
    reference = _small(tmp_path / "ref.cpx", _ROWS, kinds=list("aaabbb"), pca=True)
    text = _scan(new).transfer_labels(reference, "kind", n_neighbors=2).to_json()
    for change in ({"n_cells": 0}, {"features": ["A", "A"]}, {"categories": []}):
        content = json.loads(text)
        content["nodes"][-1]["step"]["reference"].update(change)
        with pytest.raises(cytoplex.CytoplexError):
            cytoplex.from_json(json.dumps(content))


def test_references_that_cannot_project_are_refused(
    split: tuple[Any, Any, Path], tmp_path: Path
) -> None:
    new = _small(tmp_path / "new.cpx", [[1.5, 1.5, 0], [2, 1, 0]])
    kinds = list("aaabbb")
    good = _small(tmp_path / "good.cpx", _ROWS, kinds=kinds, pca=True)
    atlas = _scan(new)

    def refused(match: str, code: str, reference: Path, **args: Any) -> None:
        label = args.pop("label", "kind")
        plan = args.pop("plan", atlas)
        with pytest.raises(cytoplex.CytoplexError, match=match) as raised:
            plan.transfer_labels(
                reference, label, **{"n_neighbors": 2, **args}
            ).cells.to_polars()
        assert raised.value.code == code, raised.value

    refused("no loadings", "CP-E225", _bare(tmp_path / "bare.cpx", kinds))
    refused("AnnData", "CP-E225", good.with_suffix(".h5ad"))
    refused("kin", "CP-E109", good, label="kin")
    refused("X_umap", "CP-E109", good, embedding="X_umap")
    refused("raw", "CP-E109", good, reference_layer="raw")
    refused("layer", "CP-E109", good, layer="raw")
    number = _small(tmp_path / "number.cpx", _ROWS, kinds=[1, 2, 3, 4, 5, 6], pca=True)
    refused("holds .* values", "CP-E215", number)
    empty = pd.Categorical([None] * 6, categories=["a"])
    none = _small(tmp_path / "none.cpx", _ROWS, kinds=empty, pca=True)
    refused("has a label", "CP-E225", none)
    refused("6 cells", "CP-E215", good, n_neighbors=7)
    refused("2 components", "CP-E215", good, n_components=3)
    refused("min_overlap", "CP-E215", good, min_overlap=1.5)
    refused("manhattan", "CP-E215", good, metric="manhattan")
    other = _small(tmp_path / "other.cpx", _ROWS, kinds=kinds, names="XYZ", pca=True)
    refused("0 of the 2", "CP-E224", other, min_overlap=0.0)

    # Names the plan already has.
    named = _small(tmp_path / "named.cpx", _ROWS, kinds=kinds, pca=True)
    refused("into='kind_2'", "CP-E220", good, plan=_scan(named))
    refused("embedding_into", "CP-E215", good, plan=_scan(named), into="kind")
    replaced = _scan(named).transfer_labels(
        good, "kind", n_neighbors=3, into="kind", embedding_into="X_pca"
    )
    assert _text(replaced.cells.to_polars(), "kind") == kinds

    # A layer scaled to the new cells themselves, and values that were.
    scaled = atlas.scale(into="scaled")
    refused("scale fitted", "CP-E215", good, plan=scaled, layer="scaled")
    refused("scale fitted", "CP-E215", good, plan=scaled)
    below = _small(tmp_path / "below.cpx", [[-1.0, 1.5, 0]])
    refused("holds the value -1", "CP-E215", good, plan=_scan(below))
    centred = [[a - 3, b - 3, c] for a, b, c in _ROWS]
    negative = _small(tmp_path / "negative.cpx", centred, kinds=kinds, pca=True)
    refused("negative", "CP-E225", negative)
    # Counts against normalized values.
    counts = _small(tmp_path / "counts.cpx", [[3, 1, 2]])
    refused("whole numbers", "CP-E225", good, plan=_scan(counts))

    # The PCA of other values, or of more cells than are left (scaled: other deviations).
    folder = split[2]
    real = _scan(folder / "new.cpx")
    raw = _scan(folder / "reference.cpx")
    halved = raw.normalize_total(100.0, into="log1p")
    halved.sink_zarr(tmp_path / "halved.cpx")
    refused(
        "does not give its embedding", "CP-E225", tmp_path / "halved.cpx", plan=real
    )
    fewer = raw.scale(max_value=5).pca(seed=0, n_components=5, into="X_pca")
    fewer = fewer.filter(features_detected(layer="log1p") > 900)
    fewer.sink_zarr(tmp_path / "fewer.cpx")
    refused("does not give its embedding", "CP-E225", tmp_path / "fewer.cpx", plan=real)
    # Normalized to another total.
    of_counts = real.normalize_total(5e3, into="log1p")
    refused("sums to", "CP-E225", folder / "reference.cpx", plan=of_counts)


def _bare(path: Path, kinds: list[str]) -> Path:
    """A reference with coordinates but no loadings."""
    x = np.array(_ROWS, dtype=np.float32)
    obs = pd.DataFrame({"kind": kinds}, index=[f"c{row}" for row in range(6)])
    adata = AnnData(csr_matrix(x), obs=obs, var=pd.DataFrame(index=list("ABC")))
    adata.obsm["X_pca"] = x[:, :2]
    adata.write_h5ad(path.with_suffix(".h5ad"))
    cytoplex.convert(path.with_suffix(".h5ad"), path, layer="log1p")
    return path


def test_which_layer_the_pca_read(tmp_path: Path) -> None:
    """A store that records its PCA's layer needs no name for it; an import with several
    layers does, unless one is named as the new cells' own."""
    new = _small(tmp_path / "new.cpx", [[1.5, 1.6, 0]], layer="mine")
    reference = _small(tmp_path / "ref.cpx", _ROWS, kinds=list("aaabbb"), pca=True)
    two = tmp_path / "two.cpx"
    copy = cytoplex.scan(reference).scale(layer="log1p", into="other")
    copy.sink_zarr(two)
    atlas = cytoplex.scan(new).with_default_layer("mine")
    with pytest.raises(cytoplex.PlanError, match="reference_layer") as raised:
        atlas.transfer_labels(two, "kind", n_neighbors=2)
    assert raised.value.code == "CP-E225"
    named = atlas.transfer_labels(two, "kind", n_neighbors=2, reference_layer="log1p")
    assert _text(named.cells.to_polars(), "kind") == ["a"]
    # Recorded by cytoplex's own pca.
    own = tmp_path / "own.cpx"
    plan = cytoplex.scan(two).pca(layer="log1p", into="X_own", n_components=2, seed=0)
    plan.sink_zarr(own)
    found = atlas.transfer_labels(own, "kind", embedding="X_own", n_neighbors=2)
    assert _text(found.cells.to_polars(), "kind") == ["a"]
    with pytest.raises(cytoplex.PlanError, match="was computed from 'log1p'") as raised:
        atlas.transfer_labels(
            own, "kind", embedding="X_own", reference_layer="other", n_neighbors=2
        )
    assert raised.value.code == "CP-E215"


@pytest.mark.parametrize("centred", [False, True])
def test_a_scale_and_its_pca_apart(tmp_path: Path, *, centred: bool) -> None:
    """The scaling is found when ``scale`` ran in an earlier ``collect()`` or an earlier
    store than ``pca``; it was taken for an unscaled reference."""
    new = _small(tmp_path / "new.cpx", [[1.5, 1.6, 0], [2, 9, 1]])
    first = _small(tmp_path / "first.cpx", _ROWS, kinds=list("aaabbb"))
    args: dict[str, Any] = {"layer": "scaled", "n_components": 2, "seed": 0}
    plan = _scan(first).scale(zero_center=centred)
    plan.sink_zarr(tmp_path / "scaled.cpx")
    apart = {
        "one": plan.pca(**args),
        "collected": plan.collect().pca(**args),
        "collected twice": plan.collect().pca(**args).collect(),
        "collected last": plan.pca(**args).collect(),
        "stores": cytoplex.scan(tmp_path / "scaled.cpx").pca(**args),
    }
    found: list[Any] = []
    for name, reference in apart.items():
        reference.sink_zarr(tmp_path / f"{name}.cpx")
        atlas = _scan(new).transfer_labels(
            tmp_path / f"{name}.cpx", "kind", n_neighbors=2
        )
        assert "scaled=true" in str(atlas), name
        found.append(atlas.embedding("X_pca").to_numpy())
        assert_close(found[-1], found[0], absolute=1e-5)
    # Without the store that says so, nobody knows that the layer was scaled.
    (tmp_path / "scaled.cpx").unlink()
    with pytest.raises(cytoplex.PlanError, match="reference_layer='scaled'") as raised:
        _scan(new).transfer_labels(tmp_path / "stores.cpx", "kind", n_neighbors=2)
    assert raised.value.code == "CP-E225"


def test_new_cells_scaled_in_an_earlier_run(tmp_path: Path) -> None:
    new = _small(tmp_path / "new.cpx", _ROWS)
    reference = _small(tmp_path / "ref.cpx", _ROWS, kinds=list("aaabbb"), pca=True)
    scaled = _scan(new).scale(zero_center=False)
    scaled.sink_zarr(tmp_path / "scaled.cpx")
    stored = cytoplex.scan(tmp_path / "scaled.cpx")
    for atlas in (scaled, scaled.collect(), stored, stored.collect()):
        with pytest.raises(cytoplex.PlanError, match="scale fitted") as raised:
            atlas.transfer_labels(reference, "kind", layer="scaled", n_neighbors=2)
        assert raised.value.code == "CP-E215"
        atlas.transfer_labels(reference, "kind", layer="log1p", n_neighbors=2)


def test_the_estimate_counts_the_neighbours(split: tuple[Any, Any, Path]) -> None:
    folder = split[2]

    def estimate(n_neighbors: int) -> int:
        atlas = _scan(folder / "new.cpx").transfer_labels(
            folder / "reference.cpx", "kind", n_neighbors=n_neighbors
        )
        return atlas.estimate()["peak_memory"]

    assert estimate(2000) - estimate(15) >= 700 * 4 * 1985


def test_an_earlier_store_that_is_gone(tmp_path: Path) -> None:
    """The scaling is recorded in the store its PCA was written to. A plan built while it was
    there runs without it; a new one is refused rather than projected without scaling."""
    new = _small(tmp_path / "new.cpx", [[1.5, 1.6, 0]])
    first = _small(tmp_path / "first.cpx", _ROWS, kinds=list("aaabbb"))
    plan = _scan(first).scale(zero_center=False).pca(n_components=2, seed=0)
    plan.sink_zarr(tmp_path / "pca.cpx")
    reference = tmp_path / "ref.cpx"
    cytoplex.scan(tmp_path / "pca.cpx").sink_zarr(reference)
    atlas = _scan(new).transfer_labels(reference, "kind", n_neighbors=2)
    expected = atlas.cells.to_polars()
    text = atlas.to_json()
    (tmp_path / "pca.cpx").unlink()
    assert cytoplex.from_json(text).cells.to_polars().equals(expected)
    with pytest.raises(cytoplex.PlanError, match="does not give its embedding"):
        _scan(new).transfer_labels(reference, "kind", n_neighbors=2).cells.to_polars()


def test_a_folder_store_and_a_path_as_text(tmp_path: Path) -> None:
    new = _small(tmp_path / "new.cpx", [[1.5, 1.6, 0]])
    reference = _small(tmp_path / "ref.cpx", _ROWS, kinds=list("aaabbb"), pca=True)
    folder = tmp_path / "folder.cpx"
    cytoplex.scan(reference).sink_zarr(folder, layout="folder")
    cells = _transfer(new, reference, n_neighbors=2)
    assert _transfer(new, str(folder), n_neighbors=2).equals(cells)  # type: ignore[arg-type]
    shutil.rmtree(folder)
