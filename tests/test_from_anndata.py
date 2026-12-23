"""``cytoplex.from_anndata`` (issue 24): the store ``convert`` writes for the same object.

Checked: the store's files equal those of ``write_h5ad`` then ``convert``; the object is
unchanged; the coded errors; the temporary file is gone on success, error and Ctrl-C.
"""

# anndata, pandas and scipy ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportUnknownParameterType=false

import json
import signal
from pathlib import Path
from typing import Any, cast

import cytoplex
import numpy as np
import pytest
import scipy.sparse as sp
from cytoplex import _anndata

pytest.importorskip("anndata")

import anndata
import pandas as pd


@pytest.fixture
def temporary(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """The folder temporary files go to, empty at the start."""
    folder = tmp_path / "temporary"
    folder.mkdir()
    for name in ("TMPDIR", "TMP", "TEMP"):
        monkeypatch.setenv(name, str(folder))
    return folder


def _adata() -> anndata.AnnData:
    """6 cells x 4 features: string, categorical, masked and float columns, two matrices."""
    counts = np.random.default_rng(24).poisson(1.0, (6, 4)).astype(np.int64)
    obs = pd.DataFrame(
        {
            "label": ["T", "B", "T", "B", "T", "T"],
            "batch": pd.Categorical(["b", "a", "b", "a", "a", "b"], ["b", "a"]),
            "score": [0.5, np.nan, 1.5, 2.0, -1.0, 0.0],
            "n": pd.array([1, None, 3, 4, 5, 6], dtype="Int64"),
        },
        index=[f"C{cell}" for cell in range(6)],
    )
    var = pd.DataFrame({"symbol": ["A", "A", "B", "B"]}, index=["G0", "G1", "G2", "G3"])
    adata = anndata.AnnData(sp.csr_matrix(counts), obs=obs, var=var)
    adata.layers["scaled"] = counts.astype(np.float32) / 3
    adata.obsm["X_pca"] = np.ones((6, 2), np.float32)
    adata.uns["unwritable"] = object()
    return adata


def _dense(adata: anndata.AnnData) -> Any:
    """``X`` of an object that holds it as a CSR matrix, as an array."""
    return cast("Any", adata.X).toarray()


def _files(store: Path) -> dict[str, bytes]:
    """Every file of a store but ``provenance.json`` (times, the source's path)."""
    return {
        str(path.relative_to(store)): path.read_bytes()
        for path in store.rglob("*")
        if path.is_file() and path.name != "provenance.json"
    }


def _through_a_file(adata: anndata.AnnData, folder: Path) -> Path:
    """The store of ``write_h5ad`` then ``convert``, of a copy ``write_h5ad`` may change."""
    copy = adata.copy()
    copy.uns.clear()
    copy.write_h5ad(folder / "copy.h5ad")
    cytoplex.convert(folder / "copy.h5ad", folder / "expected.cpx")
    return folder / "expected.cpx"


@pytest.mark.parametrize("form", ["whole", "view", "csc", "dense", "no_x"])
def test_store_equals_convert_of_the_written_file(
    tmp_path: Path, temporary: Path, form: str
) -> None:
    adata = _adata()
    if form == "view":
        adata = adata[[4, 0, 1], [3, 1]]
    elif form == "csc":
        adata.X = sp.csc_matrix(_dense(adata))
    elif form == "dense":
        adata.X = _dense(adata)
    elif form == "no_x":
        adata.X = None
    atlas = cytoplex.from_anndata(adata, tmp_path / "atlas.cpx")
    assert isinstance(atlas, cytoplex.Atlas)
    assert atlas.to_json() == cytoplex.scan(tmp_path / "atlas.cpx").to_json()
    assert _files(tmp_path / "atlas.cpx") == _files(_through_a_file(adata, tmp_path))
    assert list(temporary.iterdir()) == []


def test_the_object_is_not_changed(tmp_path: Path) -> None:
    adata = _adata()
    view = adata[:4]
    cytoplex.from_anndata(adata, tmp_path / "atlas.cpx")
    cytoplex.from_anndata(view, tmp_path / "view.cpx")
    expected = _adata()
    # write_h5ad itself makes these string columns categorical.
    for table in ("obs", "var"):
        pd.testing.assert_frame_equal(getattr(adata, table), getattr(expected, table))
    np.testing.assert_array_equal(_dense(adata), _dense(expected))
    assert list(adata.obsm) == ["X_pca"] and list(adata.uns) == ["unwritable"]
    assert view.is_view


def test_a_backed_object_stays_open(tmp_path: Path) -> None:
    path = tmp_path / "source.h5ad"
    adata = _adata()
    adata.uns.clear()
    adata.write_h5ad(path)
    backed = anndata.read_h5ad(path, backed="r")
    cytoplex.from_anndata(backed, tmp_path / "atlas.cpx")
    assert backed.isbacked and Path(str(backed.filename)) == path
    backed.file.close()
    assert _files(tmp_path / "atlas.cpx") == _files(_through_a_file(adata, tmp_path))


def test_a_lazy_object_is_read(tmp_path: Path) -> None:
    pytest.importorskip("xarray")
    from anndata.experimental import read_lazy

    adata = _adata()
    adata.uns.clear()
    adata.write_h5ad(tmp_path / "source.h5ad")
    cytoplex.from_anndata(read_lazy(tmp_path / "source.h5ad"), tmp_path / "atlas.cpx")
    assert _files(tmp_path / "atlas.cpx") == _files(_through_a_file(adata, tmp_path))


def test_provenance_names_no_temporary_path(tmp_path: Path) -> None:
    cytoplex.from_anndata(_adata(), tmp_path / "atlas.cpx", layout="folder")
    provenance = json.loads((tmp_path / "atlas.cpx" / "provenance.json").read_text())
    assert provenance["source"]["kind"] == "h5ad"
    assert provenance["source"]["path"] == "<AnnData>"


def test_arguments_mean_what_they_do_in_convert(tmp_path: Path) -> None:
    adata = _adata()
    target = tmp_path / "atlas.cpx"
    adata.obs_names = ["C0", "C0", "C1", "C2", "C3", "C4"]
    atlas = cytoplex.from_anndata(
        adata, target, layer="umis", on_duplicate_ids="suffix"
    )
    assert [layer["name"] for layer in atlas.schema()["layers"]] == ["scaled", "umis"]
    assert atlas.cell_ids().to_list()[:2] == ["C0", "C0-1"]
    replaced = cytoplex.from_anndata(_adata()[:2], target, overwrite=True)
    assert replaced.count_cells() == 2


def test_errors_are_converts_and_leave_nothing(tmp_path: Path, temporary: Path) -> None:
    target = tmp_path / "atlas.cpx"
    duplicated = _adata()
    duplicated.var_names = ["G0", "G0", "G1", "G2"]
    negative = _adata()
    negative.X = sp.csr_matrix(-np.ones((6, 4), np.int64))
    complex_x = _adata()
    complex_x.X = np.ones((6, 4), np.complex64)
    for adata, code in [
        (duplicated, "CP-E101"),
        (negative, "CP-E121"),
        (complex_x, "CP-E120"),
    ]:
        with pytest.raises(cytoplex.CytoplexError) as raised:
            cytoplex.from_anndata(adata, target)
        assert raised.value.code == code
    with pytest.raises(cytoplex.StoreInputError) as clash:
        cytoplex.from_anndata(_adata(), target, layer="scaled")
    assert clash.value.code == "CP-E103"
    mixed = _adata()
    mixed.obs["mixed"] = [1, "a", 2.0, None, [], "b"]
    with pytest.raises(TypeError):  # anndata's own, unchanged
        cytoplex.from_anndata(mixed, target)
    assert not target.exists()
    assert list(temporary.iterdir()) == []


def test_bad_arguments_are_refused_before_anything_is_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def write(adata: object, path: str) -> None:
        raise AssertionError("the temporary file was written")

    monkeypatch.setattr(_anndata, "write", write)
    adata = _adata()
    with pytest.raises(cytoplex.ExpressionError, match=r"an anndata\.AnnData") as wrong:
        cytoplex.from_anndata("a.h5ad", tmp_path / "a.cpx")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    assert wrong.value.code == "CP-E205"
    with pytest.raises(cytoplex.StoreInputError) as policy:
        cytoplex.from_anndata(adata, tmp_path / "a.cpx", on_duplicate_ids="drop")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    assert policy.value.code == "CP-E104"
    (tmp_path / "file").write_text("kept")
    with pytest.raises(cytoplex.StoreInputError) as exists:
        cytoplex.from_anndata(adata, tmp_path / "file", overwrite=True)
    assert exists.value.code == "CP-E118"


def test_a_failed_write_is_coded(
    tmp_path: Path, temporary: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def write(adata: object, path: str) -> None:
        Path(path).write_bytes(b"part")
        raise OSError(28, "No space left on device")

    monkeypatch.setattr(_anndata, "write", write)
    with pytest.raises(cytoplex.StoreIOError, match="No space left") as raised:
        cytoplex.from_anndata(_adata(), tmp_path / "atlas.cpx")
    assert raised.value.code == "CP-E110"
    assert list(temporary.iterdir()) == []


def test_ctrl_c_deletes_the_temporary_file(
    tmp_path: Path, temporary: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    written: list[Path] = []
    original = _anndata.write

    def write(adata: anndata.AnnData, path: str) -> list[str]:
        left_out = original(adata, path)
        written.extend(temporary.rglob("*.h5ad"))
        signal.raise_signal(signal.SIGINT)
        return left_out

    monkeypatch.setattr(_anndata, "write", write)
    with pytest.raises(KeyboardInterrupt):
        cytoplex.from_anndata(_adata(), tmp_path / "atlas.cpx")
    assert len(written) == 1
    assert list(temporary.iterdir()) == []
    assert not (tmp_path / "atlas.cpx").exists()


def test_missing_anndata_says_so(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import sys

    adata = _adata()
    monkeypatch.setitem(sys.modules, "anndata", None)
    with pytest.raises(ModuleNotFoundError, match="anndata"):
        cytoplex.from_anndata(adata, tmp_path / "atlas.cpx")
