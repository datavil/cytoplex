"""An input with a column named like the ID column (issue 79): that column holds the IDs.

``to_anndata(var_names="symbol")`` writes such an object: the names are symbols, the IDs are
in ``var["feature_id"]``. Checked through ``from_anndata``, ``convert``, ``scan`` and ``concat``.
"""

# anndata and pandas ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import _cytoplex
from polars.testing import assert_frame_equal

anndata = pytest.importorskip("anndata")
import pandas as pd

IDS = ["ENSG01", "ENSG02", "ENSG03", "ENSG04"]
SYMBOLS = ["CD3E", "TBCE", "TBCE", None]


def _adata() -> Any:
    """2 cells x 4 features; one symbol is shared by two features, one is missing."""
    return anndata.AnnData(
        np.arange(8, dtype=np.float32).reshape(2, 4),
        obs=pd.DataFrame({"n": [3, 4]}, index=["AAAC-1", "AAAG-1"]),
        var=pd.DataFrame({"symbol": SYMBOLS}, index=IDS),
    )


def _file(adata: Any, folder: Path) -> Path:
    path = folder / "given.h5ad"
    adata.write_h5ad(path)
    return path


def _from_anndata(adata: Any, folder: Path) -> _cytoplex.Atlas:
    return cytoplex.from_anndata(adata, folder / "back.cpx")


def _convert(adata: Any, folder: Path) -> _cytoplex.Atlas:
    cytoplex.convert(_file(adata, folder), folder / "back.cpx")
    return cytoplex.scan(folder / "back.cpx")


def _scan(adata: Any, folder: Path) -> _cytoplex.Atlas:
    return cytoplex.scan(_file(adata, folder))


def _concat(adata: Any, folder: Path) -> _cytoplex.Atlas:
    cytoplex.concat([_file(adata, folder)], folder / "back.cpx")
    return cytoplex.scan(folder / "back.cpx")


OPENED: dict[str, Callable[[Any, Path], _cytoplex.Atlas]] = {
    "from_anndata": _from_anndata,
    "convert": _convert,
    "scan": _scan,
    "concat": _concat,
}


@pytest.mark.parametrize("how", OPENED)
def test_symbols_as_names_come_back(tmp_path: Path, how: str) -> None:
    atlas = cytoplex.from_anndata(_adata(), tmp_path / "a.cpx")
    given = atlas.with_default_layer("counts").to_anndata(var_names="symbol")
    assert list(given.var_names) == ["CD3E", "TBCE", "TBCE-1", "ENSG04"]
    back = OPENED[how](given, tmp_path)
    features = atlas.features.to_polars()
    assert_frame_equal(back.features.to_polars(), features)
    assert features["feature_id"].to_list() == IDS
    assert features["symbol"].to_list() == SYMBOLS
    # One column at a time, as a file or a store is read.
    for name in ("feature_id", "symbol"):
        read = back.features.lazy().select(name).collect()
        assert_frame_equal(read, features.select(name))
    assert back.pull("counts:ENSG02").to_list() == [1, 5]
    cells = back.cells.to_polars().select("cell_id", "n")
    assert_frame_equal(cells, atlas.cells.to_polars())


@pytest.mark.parametrize("how", OPENED)
def test_a_cell_id_column_holds_the_ids(tmp_path: Path, how: str) -> None:
    """A named index becomes a column; an unnamed one is left out."""
    adata = _adata()
    adata.obs.insert(1, "cell_id", ["first", "second"])
    unnamed = OPENED[how](adata, tmp_path)
    assert unnamed.cells.columns[:2] == ["cell_id", "n"]
    assert unnamed.cell_ids().to_list() == ["first", "second"]

    named_folder = tmp_path / "named"
    named_folder.mkdir()
    adata.obs.index.name = "barcode"
    named = OPENED[how](adata, named_folder)
    cells = named.cells.to_polars()
    assert cells.columns[:3] == ["cell_id", "barcode", "n"]
    assert cells["barcode"].to_list() == ["AAAC-1", "AAAG-1"]
    assert named.cells.lazy().select("n").collect().columns == ["n"]


def test_an_index_with_the_name_of_the_column_is_that_column(tmp_path: Path) -> None:
    adata = _adata()
    adata.var.index.name = "feature_id"
    adata.var["feature_id"] = IDS
    atlas = _convert(adata, tmp_path)
    assert atlas.features.columns == ["feature_id", "symbol"]
    assert atlas.feature_ids().to_list() == IDS


def test_repeated_ids_of_the_column_follow_on_duplicate_ids(tmp_path: Path) -> None:
    adata = _adata()
    adata.obs["cell_id"] = ["same", "same"]
    with pytest.raises(cytoplex.DuplicateIdError, match="same") as raised:
        cytoplex.from_anndata(adata, tmp_path / "a.cpx")
    assert raised.value.code == "CP-E101"
    atlas = cytoplex.from_anndata(adata, tmp_path / "a.cpx", on_duplicate_ids="suffix")
    assert atlas.cell_ids().to_list() == ["same", "same-1"]


def test_raw_is_compared_by_the_names(tmp_path: Path) -> None:
    """``raw`` made before the IDs moved to a column has none; its names decide."""
    adata = _adata()
    adata.raw = adata.copy()
    adata.var["feature_id"] = ["a", "b", "c", "d"]
    atlas = cytoplex.from_anndata(
        adata, tmp_path / "a.cpx", layer="x", raw_layer="counts"
    )
    assert atlas.feature_ids().to_list() == ["a", "b", "c", "d"]
    assert atlas.layers == ["counts", "x"]


def test_a_column_that_is_not_text_is_refused_by_name(tmp_path: Path) -> None:
    adata = _adata()
    adata.obs["cell_id"] = [1, 2]
    source = _file(adata, tmp_path)
    target = tmp_path / "a.cpx"
    for read, label in (
        (lambda: cytoplex.convert(source, target), f"{source}:/obs/cell_id"),
        (lambda: cytoplex.scan(source), f"{source}:/obs/cell_id"),
        (lambda: cytoplex.from_anndata(adata, target), "<AnnData>:/obs/cell_id"),
    ):
        with pytest.raises(cytoplex.InputFileError) as raised:
            read()
        assert raised.value.code == "CP-E121"
        message = str(raised.value)
        assert label in message and "rename the column" in message
        assert "cytoplex-anndata-" not in message
        assert not target.exists()


def test_errors_about_an_object_name_no_temporary_file(tmp_path: Path) -> None:
    adata = _adata()
    adata.X = np.full((2, 4), -1, np.int64)
    with pytest.raises(cytoplex.InputFileError, match="<AnnData>:/X") as raised:
        cytoplex.from_anndata(adata, tmp_path / "a.cpx")
    assert "cytoplex-anndata-" not in str(raised.value)


def test_a_table_without_such_a_column_keeps_its_index(tmp_path: Path) -> None:
    adata = _adata()
    adata.obs.index.name = "barcode"
    atlas = _convert(adata, tmp_path)
    assert_frame_equal(
        atlas.cells.to_polars(),
        pl.DataFrame({"cell_id": ["AAAC-1", "AAAG-1"], "n": [3, 4]}),
    )
