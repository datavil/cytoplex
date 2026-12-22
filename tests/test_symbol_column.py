"""Issue 32: ``symbol=`` names the feature column an import takes the gene symbols from."""

# pandas and anndata ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false

from collections.abc import Callable
from pathlib import Path

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import _cytoplex
from cytoplex.errors import CytoplexError
from polars.testing import assert_frame_equal
from scipy.sparse import csr_matrix

pytest.importorskip("anndata")

import anndata
import pandas as pd

FEATURES = ["ENSG00000198851", "ENSG00000156738", "ENSG00000197971"]
NAMES = ["CD3E", "MS4A1", "MBP"]


def _adata(**columns: object) -> anndata.AnnData:
    """Two cells with the counts 0 to 5 of ``FEATURES``, named as CELLxGENE does."""
    return anndata.AnnData(
        csr_matrix(np.arange(6, dtype=np.float32).reshape(2, 3)),
        obs=pd.DataFrame(index=["a", "b"]),
        var=pd.DataFrame(
            {"feature_name": NAMES, "length": [3, 1, 2], **columns}, index=FEATURES
        ),
    )


def _converted(source: Path, target: Path) -> _cytoplex.Atlas:
    cytoplex.convert(source, target, symbol="feature_name")
    return cytoplex.scan(target)


def _concatenated(source: Path, target: Path) -> _cytoplex.Atlas:
    cytoplex.concat([source], target, symbol="feature_name")
    return cytoplex.scan(target)


OPENED: dict[str, Callable[[Path, Path], _cytoplex.Atlas]] = {
    "scan": lambda source, _: cytoplex.scan(source, symbol="feature_name"),
    "convert": _converted,
    "from_anndata": lambda source, target: cytoplex.from_anndata(
        anndata.read_h5ad(source), target, symbol="feature_name"
    ),
    "concat": _concatenated,
}


@pytest.mark.parametrize("how", OPENED)
def test_features_are_found_by_the_named_column(tmp_path: Path, how: str) -> None:
    source = tmp_path / "a.h5ad"
    _adata().write_h5ad(source)
    atlas = OPENED[how](source, tmp_path / "a.cpx")
    pulled = atlas.pull_features(["MBP", "CD3E"], layer="counts", by="symbol")
    assert [column.to_list() for column in pulled.get_columns()[1:]] == [[2, 5], [0, 3]]
    features = atlas.features.to_polars()
    assert features["symbol"].to_list() == NAMES
    assert features["feature_name"].to_list() == NAMES
    # One column at a time, and neither of the two, as the file or store is read.
    for names in (["symbol"], ["feature_name"], ["symbol", "feature_name"], ["length"]):
        assert_frame_equal(
            atlas.features.lazy().select(names).collect(), features.select(names)
        )
    kept = atlas.filter(cytoplex.feature_column("symbol") != "MBP").features.to_polars()
    assert_frame_equal(kept, features.filter(pl.col("symbol") != "MBP"))


def test_a_scanned_file_is_its_converted_store(tmp_path: Path) -> None:
    source = tmp_path / "a.h5ad"
    _adata().write_h5ad(source)
    direct = cytoplex.scan(source, symbol="feature_name")
    stored = _converted(source, tmp_path / "a.cpx")
    assert direct.schema() == stored.schema()
    assert_frame_equal(direct.features.to_polars(), stored.features.to_polars())


def test_a_saved_plan_keeps_the_column(tmp_path: Path) -> None:
    source = tmp_path / "a.h5ad"
    _adata().write_h5ad(source)
    plan = cytoplex.scan(source, symbol="feature_name").log1p(layer="counts", into="x")
    text = plan.to_json()
    assert cytoplex.validate_plan(text) == []
    again = cytoplex.from_json(text)
    assert again.features.to_polars()["symbol"].to_list() == NAMES
    again.sink_zarr(tmp_path / "x.cpx")
    replayed = cytoplex.scan(tmp_path / "x.cpx").provenance()
    assert replayed.features.to_polars()["symbol"].to_list() == NAMES
    # Without the argument the plan has no new key, for cytoplex 0.2.0.
    assert '"symbol":' not in cytoplex.scan(source).to_json()


def test_a_column_that_cannot_be_the_symbols_is_refused(tmp_path: Path) -> None:
    plain, named = tmp_path / "plain.h5ad", tmp_path / "named.h5ad"
    _adata().write_h5ad(plain)
    _adata(symbol=["x", "y", "z"]).write_h5ad(named)
    target = tmp_path / "out.cpx"
    for source, symbol, problem in (
        (plain, "gene_name", "does not exist.*'feature_name'"),
        (plain, "symbol", "does not exist"),
        (plain, "length", "gene symbols are text"),
        (named, "feature_name", "already has a 'symbol' column"),
    ):
        for read in (
            lambda source=source, symbol=symbol: cytoplex.scan(source, symbol=symbol),
            lambda source=source, symbol=symbol: cytoplex.convert(
                source, target, symbol=symbol
            ),
            lambda source=source, symbol=symbol: cytoplex.concat(
                [source], target, symbol=symbol
            ),
        ):
            with pytest.raises(CytoplexError, match=problem) as raised:
                read()
            assert raised.value.code == "CP-E112"
            assert not target.exists()
    own = cytoplex.scan(named, symbol="symbol")
    assert own.features.to_polars()["symbol"].to_list() == ["x", "y", "z"]
