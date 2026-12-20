"""Issue #68: a store that lost a file of a layer's values is refused, on every path.

Zarr reads a missing file as zeros, so the values came back wrong without an error.
"""

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import pytest
from cytoplex import Atlas, cell_column, feature, qc

ad = pytest.importorskip("anndata")


@pytest.fixture
def broken(tmp_path: Path) -> Path:
    """A store of 40 cells and 8 genes whose one shard of ``counts`` values is gone."""
    counts = np.random.default_rng(0).integers(0, 4, (40, 8)).astype(np.uint32)
    ad.AnnData(counts).write_h5ad(tmp_path / "in.h5ad")
    store = tmp_path / "broken.cpx"
    cytoplex.convert(tmp_path / "in.h5ad", store)
    total = cytoplex.scan(store).layer("counts").to_scipy().sum()
    assert total == counts.sum()
    (store / "layers/counts/data/c/0").unlink()
    return store


PATHS: dict[str, Callable[[Atlas, Path], Any]] = {
    "to_scipy": lambda atlas, _: atlas.layer("counts").to_scipy(),
    "to_anndata": lambda atlas, _: atlas.to_anndata(),
    "sink_zarr": lambda atlas, path: atlas.sink_zarr(path / "out.cpx"),
    "sink_h5ad": lambda atlas, path: atlas.sink_h5ad(path / "out.h5ad"),
    "qc": lambda atlas, _: atlas.with_cells(n=qc.total_counts()).cells.to_polars(),
    "gene": lambda atlas, _: atlas.with_cells(g=feature("counts:1")).cells.to_polars(),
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
