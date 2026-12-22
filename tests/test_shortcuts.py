"""Shortcut properties of an atlas: ``cells.columns``, ``features.columns``, ``layers``,
``embeddings``, ``graphs`` and ``shape``, read from the plan's schema without reading
data or running a step."""

from pathlib import Path

import cytoplex
import pytest
from cytoplex import cell_column
from test_chain import _store  # pyright: ignore[reportPrivateUsage]
from test_handles import HANDLES


@pytest.fixture
def store(tmp_path: Path) -> Path:
    return _store(tmp_path)


def test_scanned_atlas(store: Path) -> None:
    atlas = cytoplex.scan(store)
    assert atlas.cells.columns == atlas.cells.names() == ["cell_id"]
    assert atlas.features.columns == ["feature_id", "symbol", "feature_type"]
    assert atlas.layers == ["counts"]
    assert atlas.embeddings == []
    assert atlas.graphs == []
    assert atlas.shape == (2, 3)


def test_steps_add_their_members(store: Path) -> None:
    atlas = (
        cytoplex.scan(store)
        .normalize_total(10.0, layer="counts")
        .log1p()
        .pca(n_components=1, seed=0)
        .with_cells(n_counts=cytoplex.qc.total_counts(layer="counts"))
    )
    assert atlas.layers == ["counts", "normalized", "log1p"]
    assert atlas.embeddings == ["X_pca", "X_pca_loadings"]
    assert atlas.cells.columns == ["cell_id", "n_counts"]
    assert atlas.shape == (2, 3)
    # Each property gives a new list.
    atlas.layers.append("other")
    assert atlas.layers == ["counts", "normalized", "log1p"]


def test_shape_after_a_filter_asks_to_count(store: Path) -> None:
    atlas = cytoplex.scan(store).filter(cell_column("cell_id") == "AAAC-1")
    with pytest.raises(cytoplex.PlanError) as raised:
        _ = atlas.shape
    assert raised.value.code == "CP-E221"
    assert str(raised.value).splitlines()[0] == (
        "CP-E221: shape reads no data, but this plan filters its cells, so only an "
        "upper bound of 2 cells is known before it runs"
    )
    assert "count_cells()" in raised.value.hint
    assert atlas.count_cells() == 1
    # A collected atlas knows its size.
    assert atlas.collect().shape == (1, 3)


def test_handle_properties_cannot_be_set(store: Path) -> None:
    table = cytoplex.scan(store).cells
    with pytest.raises(AttributeError):
        table.columns = ["x"]  # pyright: ignore[reportAttributeAccessIssue]
    assert HANDLES["Table"] is type(table)
