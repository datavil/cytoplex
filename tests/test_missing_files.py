"""Issue #68: a store that lost a file is refused, on every path.

Zarr reads a missing file as zeros, so the values came back wrong without an error.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import pytest
from cytoplex import Atlas, cell_column, cell_embedding, col, feature_column, qc

ad = pytest.importorskip("anndata")


@pytest.fixture
def broken(tmp_path: Path) -> Path:
    """A store of 40 cells and 8 features whose one shard of ``counts`` values is gone."""
    counts = np.random.default_rng(0).integers(0, 4, (40, 8)).astype(np.uint32)
    ad.AnnData(counts).write_h5ad(tmp_path / "in.h5ad")
    store = tmp_path / "broken.cpx"
    cytoplex.convert(tmp_path / "in.h5ad", store, layout="folder")
    total = cytoplex.scan(store).layer("counts").to_scipy().sum()
    assert total == counts.sum()
    (store / "layers/counts/data/c/0").unlink()
    return store


PATHS: dict[str, Callable[[Atlas, Path], Any]] = {
    "to_scipy": lambda atlas, _: atlas.layer("counts").to_scipy(),
    "to_anndata": lambda atlas, _: atlas.to_anndata(),
    "sink_zarr": lambda atlas, path: atlas.sink_zarr(path / "out.cpx", layout="folder"),
    "sink_h5ad": lambda atlas, path: atlas.sink_h5ad(path / "out.h5ad"),
    "qc": lambda atlas, _: atlas.with_cells(n=qc.total_counts()).cells.to_polars(),
    "feature": lambda atlas, _: atlas.with_cells(g=col("counts:1")).cells.to_polars(),
    "normalize": lambda atlas, _: (
        atlas.normalize_total().layer("normalized").to_scipy()
    ),
}


@pytest.mark.parametrize("path", PATHS)
def test_lost_values_are_refused(broken: Path, tmp_path: Path, path: str) -> None:
    atlas = cytoplex.scan(broken).with_default_layer("counts")
    with pytest.raises(cytoplex.CytoplexError, match="CP-E107.*layers/counts/data/c/0"):
        PATHS[path](atlas, tmp_path)
    assert not (tmp_path / "out.cpx").exists()
    assert not (tmp_path / "out.h5ad").exists()


def test_tables_without_the_layer_still_read(broken: Path) -> None:
    cells = cytoplex.scan(broken).filter(cell_column("cell_id") == "3").cells
    assert cells.to_polars().height == 1


# --- Embeddings, graphs and feature positions (the `empty_chunks` mark)
# ---------------------


@pytest.fixture
def analysed(tmp_path: Path) -> Path:
    """A store of 60 cells with a PCA, a graph, and one count per cell in ``single``."""
    rng = np.random.default_rng(0)
    adata = ad.AnnData(rng.standard_normal((60, 12)).astype(np.float32))
    adata.layers["single"] = np.eye(12, dtype=np.float32)[rng.integers(1, 12, 60)]
    adata.write_h5ad(tmp_path / "in.h5ad")
    cytoplex.convert(
        tmp_path / "in.h5ad", tmp_path / "in.cpx", layer="x", layout="folder"
    )
    store = tmp_path / "analysed.cpx"
    atlas = cytoplex.scan(tmp_path / "in.cpx").with_default_layer("x")
    atlas.pca(n_components=3, seed=0).neighbors(n_neighbors=5).sink_zarr(
        store, layout="folder"
    )
    return store


def _mark(store: Path, array: str) -> Any:
    metadata = json.loads((store / array / "zarr.json").read_text())
    return metadata["attributes"]["cytoplex"]["empty_chunks"]


def _forget_the_mark(store: Path, array: str) -> None:
    """Make ``array`` one of a store written before the mark."""
    path = store / array / "zarr.json"
    metadata = json.loads(path.read_text())
    del metadata["attributes"]["cytoplex"]["empty_chunks"]
    path.write_text(json.dumps(metadata))


LOST: dict[str, tuple[str, str, Callable[[Atlas], Any]]] = {
    "embeddings/X_pca": (
        "c/0/0",
        "CP-E126",
        lambda atlas: atlas.embedding("X_pca").to_numpy(),
    ),
    "graphs/distances/data": (
        "c/0",
        "CP-E126",
        lambda atlas: atlas.graph("distances").to_scipy(),
    ),
    "graphs/distances/indices": (
        "c/0",
        "CP-E126",
        lambda atlas: atlas.graph("distances").to_scipy(),
    ),
    "graphs/distances/indptr": (
        "c/0",
        "CP-E126",
        lambda atlas: atlas.graph("distances").to_scipy(),
    ),
    # One entry a row: positions read as 0 are valid, so only the mark gives them away.
    "layers/single/indices": (
        "c/0",
        "CP-E107",
        lambda atlas: atlas.layer("single").to_scipy(),
    ),
}


@pytest.mark.parametrize("array", LOST)
def test_a_lost_file_of_any_member_is_refused(analysed: Path, array: str) -> None:
    chunk, code, read = LOST[array]
    assert _mark(analysed, array) == []
    read(cytoplex.scan(analysed))
    (analysed / array / chunk).unlink()
    with pytest.raises(cytoplex.CytoplexError, match=f"{code}.*{array}/{chunk}"):
        read(cytoplex.scan(analysed))


def test_a_lost_embedding_is_refused_by_every_step(
    analysed: Path, tmp_path: Path
) -> None:
    (analysed / "embeddings/X_pca/c/0/0").unlink()
    atlas = cytoplex.scan(analysed)
    for run in (
        lambda: atlas.sink_zarr(tmp_path / "out.cpx", layout="folder"),
        lambda: atlas.sink_h5ad(tmp_path / "out.h5ad"),
        lambda: (
            atlas.neighbors("X_pca", into="again").graph("again_distances").to_scipy()
        ),
        lambda: atlas.filter(cell_embedding("X_pca", 0) > 0).cells.to_polars(),
    ):
        with pytest.raises(cytoplex.CytoplexError, match="CP-E126.*embeddings/X_pca"):
            run()


def test_zeros_left_out_on_purpose_still_read(tmp_path: Path) -> None:
    # The features outside pca's set have loadings of 0: feature blocks 1 and 2 of 4
    # (1,024 features each) are left out. Every entry of `first` is on feature 0.
    adata = ad.AnnData(np.zeros((30, 4000), np.float32))
    rng = np.random.default_rng(0)
    chosen = np.r_[0:20, 3990:4000]
    adata.X[:, chosen] = rng.standard_normal((30, 30))
    adata.var["chosen"] = np.isin(np.arange(4000), chosen)
    first = np.zeros((30, 4000), np.float32)
    first[:, 0] = 1
    adata.layers["first"] = first
    adata.write_h5ad(tmp_path / "in.h5ad")
    cytoplex.convert(
        tmp_path / "in.h5ad", tmp_path / "in.cpx", layer="x", layout="folder"
    )
    store = tmp_path / "out.cpx"
    plan = cytoplex.scan(tmp_path / "in.cpx")
    plan = plan.pca(
        layer="x", n_components=3, seed=0, features=feature_column("chosen")
    )
    plan = plan.with_embedding("X_zeros", np.zeros((30, 2), np.float32))
    plan.sink_zarr(store, layout="folder")
    stored = cytoplex.scan(store)
    assert _mark(store, "embeddings/X_pca_loadings") == [1, 2]
    loadings = stored.embedding("X_pca_loadings").to_numpy()
    np.testing.assert_array_equal(np.flatnonzero(loadings.any(axis=1)), chosen)
    assert _mark(store, "embeddings/X_zeros") == [0]
    assert not stored.embedding("X_zeros").to_numpy().any()
    assert _mark(store, "layers/first/indices") == [0]
    np.testing.assert_array_equal(stored.layer("first").to_scipy().toarray(), first)
    # A lost block beside them is still found.
    (store / "embeddings/X_pca_loadings/c/3/0").unlink()
    with pytest.raises(cytoplex.CytoplexError, match="X_pca_loadings/c/3/0"):
        stored.embedding("X_pca_loadings").to_numpy()


def test_a_store_without_the_mark_reads_as_before(analysed: Path) -> None:
    array = "embeddings/X_pca"
    before = cytoplex.scan(analysed).embedding("X_pca").to_numpy()
    _forget_the_mark(analysed, array)
    after = cytoplex.scan(analysed).embedding("X_pca").to_numpy()
    np.testing.assert_array_equal(before, after)
    (analysed / array / "c/0/0").unlink()
    assert not cytoplex.scan(analysed).embedding("X_pca").to_numpy().any()
