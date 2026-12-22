"""Issue 34: ``raw_layer=`` imports ``raw.X`` of an ``.h5ad`` file or AnnData as a layer."""

# scipy and anndata ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import json
from collections.abc import Callable
from pathlib import Path
from typing import cast

import cytoplex
import numpy as np
import pytest
from cytoplex import _cytoplex
from cytoplex.errors import CytoplexError
from scipy.sparse import csc_matrix, csr_matrix

pytest.importorskip("anndata")

import anndata
import pandas as pd

COUNTS = np.random.default_rng(34).poisson(0.6, (50, 7)).astype(np.float32)
FEATURES = [f"g{number}" for number in range(7)]


def _cells() -> pd.DataFrame:
    return pd.DataFrame(index=[f"c{number}" for number in range(50)])


def _adata(raw_features: list[str] | None = None) -> anndata.AnnData:
    """Normalized values in ``X``, and the counts of ``raw_features`` in ``raw``."""
    raw_features = FEATURES if raw_features is None else raw_features
    obs = _cells()
    adata = anndata.AnnData(
        csr_matrix(np.log1p(COUNTS)), obs=obs, var=pd.DataFrame(index=FEATURES)
    )
    adata.raw = anndata.AnnData(
        csr_matrix(COUNTS[:, [FEATURES.index(feature) for feature in raw_features]]),
        obs=obs,
        var=pd.DataFrame(index=raw_features),
    )
    return adata


def _converted(source: Path, target: Path) -> _cytoplex.Atlas:
    cytoplex.convert(source, target, layer="lognorm", raw_layer="counts")
    return cytoplex.scan(target)


OPENED: dict[str, Callable[[Path, Path], _cytoplex.Atlas]] = {
    "scan": lambda source, _: cytoplex.scan(
        source, layer="lognorm", raw_layer="counts"
    ),
    "convert": _converted,
    "from_anndata": lambda source, target: cytoplex.from_anndata(
        anndata.read_h5ad(source), target, layer="lognorm", raw_layer="counts"
    ),
}


@pytest.mark.parametrize("how", OPENED)
def test_raw_is_a_layer_beside_x(tmp_path: Path, how: str) -> None:
    source = tmp_path / "a.h5ad"
    _adata().write_h5ad(source)
    atlas = OPENED[how](source, tmp_path / "a.cpx")
    assert [layer["name"] for layer in atlas.schema()["layers"]] == [
        "counts",
        "lognorm",
    ]
    np.testing.assert_array_equal(atlas.layer("counts").to_scipy().toarray(), COUNTS)
    np.testing.assert_array_equal(
        atlas.layer("lognorm").to_scipy().toarray(), np.log1p(COUNTS)
    )


def test_from_anndata_takes_the_raw_rows_of_a_view(tmp_path: Path) -> None:
    adata = _adata()
    atlas = cytoplex.from_anndata(
        adata[10:30], tmp_path / "a.cpx", layer="lognorm", raw_layer="counts"
    )
    np.testing.assert_array_equal(
        atlas.layer("counts").to_scipy().toarray(), COUNTS[10:30]
    )
    assert adata.raw is not None


def test_a_saved_plan_keeps_the_raw_layer(tmp_path: Path) -> None:
    source = tmp_path / "a.h5ad"
    _adata().write_h5ad(source)
    plan = cytoplex.scan(source, layer="lognorm", raw_layer="counts")
    text = plan.log1p(layer="counts", into="again").to_json()
    assert cytoplex.validate_plan(text) == []
    again = cytoplex.from_json(text).layer("again").to_scipy().toarray()
    np.testing.assert_allclose(again, np.log1p(COUNTS), rtol=1e-6)
    # Without the argument raw is not read, and cytoplex 0.2.0 reads the plan.
    plain = cytoplex.scan(source)
    assert len(plain.schema()["layers"]) == 1
    assert "raw_layer" not in json.loads(plain.to_json())["nodes"][0]["step"]["h5ad"]


def test_repeated_features_are_suffixed_after_raw_is_matched(tmp_path: Path) -> None:
    adata = _adata()
    names = ["g0", "g0", *FEATURES[2:]]
    adata.var_names = names
    adata.raw = anndata.AnnData(
        csr_matrix(COUNTS), obs=_cells(), var=pd.DataFrame(index=names)
    )
    atlas = cytoplex.from_anndata(
        adata,
        tmp_path / "a.cpx",
        layer="lognorm",
        raw_layer="counts",
        on_duplicate_ids="suffix",
    )
    np.testing.assert_array_equal(atlas.layer("counts").to_scipy().toarray(), COUNTS)


def test_a_raw_stored_by_feature_is_converted_but_not_scanned(tmp_path: Path) -> None:
    adata = _adata()
    adata.raw = anndata.AnnData(
        csc_matrix(COUNTS), obs=_cells(), var=pd.DataFrame(index=FEATURES)
    )
    source = tmp_path / "a.h5ad"
    adata.write_h5ad(source)
    stored = _converted(source, tmp_path / "a.cpx")
    np.testing.assert_array_equal(stored.layer("counts").to_scipy().toarray(), COUNTS)
    with pytest.raises(CytoplexError, match="csc_matrix") as raised:
        cytoplex.scan(source, layer="lognorm", raw_layer="counts")
    assert raised.value.code == "CP-E120"
    assert len(cytoplex.scan(source).schema()["layers"]) == 1


def _refused(source: Path, target: Path, code: str, problem: str, layer: str) -> None:
    for read in (
        lambda: cytoplex.scan(source, layer=layer, raw_layer="counts"),
        lambda: cytoplex.convert(source, target, layer=layer, raw_layer="counts"),
    ):
        with pytest.raises(CytoplexError, match=problem) as raised:
            read()
        assert raised.value.code == code
        assert not target.exists()


def test_a_raw_that_cannot_be_a_layer_is_refused(tmp_path: Path) -> None:
    source, target = tmp_path / "a.h5ad", tmp_path / "a.cpx"
    _adata(FEATURES[:5]).write_h5ad(source)
    _refused(source, target, "CP-E120", "raw has 5 features and X has 7", "x")
    # What the error advises.
    wider = _adata(FEATURES[::-1])
    assert wider.raw is not None
    wider.layers["counts"] = cast(csr_matrix, wider.raw[:, wider.var_names].X)
    advised = cytoplex.from_anndata(wider, tmp_path / "advised.cpx", layer="lognorm")
    np.testing.assert_array_equal(advised.layer("counts").to_scipy().toarray(), COUNTS)
    _adata(FEATURES[::-1]).write_h5ad(source)
    _refused(source, target, "CP-E120", "in another order", "x")
    plain = _adata()
    del plain.raw
    plain.write_h5ad(source)
    _refused(source, target, "CP-E120", "no raw matrix", "x")
    _adata().write_h5ad(source)
    _refused(source, target, "CP-E103", "counts", "counts")


def test_a_10x_input_has_no_raw(tmp_path: Path) -> None:
    (tmp_path / "matrix.mtx").write_text(
        "%%MatrixMarket matrix coordinate integer general\n1 1 1\n1 1 5\n"
    )
    (tmp_path / "barcodes.tsv").write_text("AAAC-1\n")
    (tmp_path / "genes.tsv").write_text("ENSG01\tCD3E\n")
    with pytest.raises(CytoplexError, match="raw_layer") as raised:
        cytoplex.convert(tmp_path, tmp_path / "a.cpx", raw_layer="raw")
    assert raised.value.code == "CP-E120"
