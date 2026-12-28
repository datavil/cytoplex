"""Issue 58: ``cytoplex.convert`` of the ``.h5mu`` files ``mudata`` writes.

Every part of the new store must hold what ``mudata`` reads from the same file: each modality what
``convert`` gives for its AnnData, the joint level the global ``obs``, ``obsm`` and ``obsp``. What
a store cannot hold is named in one warning, and files no store can be made of are refused and
leave nothing behind. ``crates/cytoplex-store/tests/it/import_h5mu.rs`` varies the encoding, and
covers files only a damaged or edited MuData would be.
"""

# anndata, h5py, mudata and scipy ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import json
import shutil
import warnings
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex.errors import (
    CytoplexError,
    DuplicateIdError,
    InputFileError,
    StoreInputError,
)
from polars.testing import assert_frame_equal
from scipy import sparse

anndata = pytest.importorskip("anndata")
h5py = pytest.importorskip("h5py")
pd = pytest.importorskip("pandas")
mudata = pytest.importorskip("mudata", minversion="0.4")

#: The modalities have other cells, in another order: ``c1`` to ``c5`` are shared.
RNA_CELLS = [f"c{number}" for number in (4, 0, 1, 5, 2, 3)]
PROTEIN_CELLS = [f"c{number}" for number in (7, 2, 3, 1, 6, 5, 4)]


def _links(rng: np.random.Generator, size: int) -> Any:
    weights = rng.random((size, size))
    return sparse.csr_matrix(np.where(weights < 0.4, weights, 0).astype(np.float32))


def _modality(cells: list[str], n_features: int, prefix: str) -> Any:
    rng = np.random.default_rng(n_features)
    size = len(cells)
    counts = rng.poisson(1.0, (size, n_features)).astype(np.float32)
    adata = anndata.AnnData(
        sparse.csr_matrix(counts),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(index=[f"{prefix}{number}" for number in range(n_features)]),
    )
    adata.obs["n_genes"] = (counts > 0).sum(axis=1)
    adata.obs["fraction"] = np.linspace(0, 1, size).astype(np.float32)
    adata.obs["passed"] = np.arange(size) % 2 == 0
    adata.obs["group"] = pd.Categorical([f"g{number % 3}" for number in range(size)])
    adata.var["gene_name"] = [
        f"{prefix.upper()}{number}" for number in range(n_features)
    ]
    adata.var["variable"] = np.arange(n_features) % 2 == 0
    adata.layers["lognorm"] = sparse.csr_matrix(np.log1p(counts))
    adata.obsm["X_pca"] = rng.normal(size=(size, 3)).astype(np.float32)
    adata.varm["PCs"] = rng.normal(size=(n_features, 3))
    adata.obsp["connectivities"] = _links(rng, size)
    adata.uns["note"] = "kept by nobody"
    return adata


def _mudata(**modalities: Any) -> Any:
    """A MuData of RNA and protein, or of ``modalities``, with joint data."""
    rng = np.random.default_rng(0)
    modalities = modalities or {
        "rna": _modality(RNA_CELLS, 9, "g"),
        "protein": _modality(PROTEIN_CELLS, 4, "p"),
    }
    mdata = mudata.MuData(modalities)
    mdata.obs["sample"] = [f"s{number % 2}" for number in range(mdata.n_obs)]
    mdata.obsm["X_joint"] = rng.normal(size=(mdata.n_obs, 4)).astype(np.float32)
    mdata.obsp["wnn"] = _links(rng, mdata.n_obs)
    return mdata


def _write(mdata: Any, folder: Path, name: str = "in.h5mu") -> Path:
    mdata.write_h5mu(folder / name)
    return folder / name


def _convert(mdata: Any, folder: Path, **options: Any) -> tuple[cytoplex.Atlas, str]:
    """The store ``convert`` makes of ``mdata``, and the text of its warning, if any."""
    source = _write(mdata, folder)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        cytoplex.convert(source, folder / "out.cpx", **options)
    texts = [str(warning.message) for warning in caught]
    assert len(texts) <= 1
    return cytoplex.scan(folder / "out.cpx"), "".join(texts)


def _refused(
    source: Path, error: type[CytoplexError], code: str, **options: Any
) -> str:
    target = source.parent / "refused.cpx"
    before = sorted(source.parent.iterdir())
    with pytest.raises(error, match=code) as caught:
        cytoplex.convert(source, target, **options)
    assert sorted(source.parent.iterdir()) == before
    return str(caught.value)


def _dense(value: Any) -> Any:
    return np.asarray(value.toarray() if hasattr(value, "toarray") else value)


def _assert_level(atlas: cytoplex.Atlas, expected: Any) -> None:
    """The cells, embeddings and graphs of ``atlas`` are those of ``expected``, an AnnData or a
    MuData."""
    assert atlas.cell_ids().to_list() == list(expected.obs_names)
    cells = atlas.cells.to_polars()
    assert cells.columns[1:] == list(expected.obs.columns)
    for name in expected.obs.columns:
        assert cells[name].to_list() == expected.obs[name].tolist(), name
    arrays = {
        name: value
        for name, value in expected.obsm.items()
        if not (
            _dense(value).dtype == bool
            and _dense(value).ndim < 3
            and name in ("rna", "protein")
        )
    }
    for name, value in arrays.items():
        found = atlas.embedding(name).to_numpy()
        assert found.dtype == value.dtype
        np.testing.assert_array_equal(found, value)
    for name, value in expected.obsp.items():
        np.testing.assert_array_equal(
            _dense(atlas.graph(name).to_scipy()), _dense(value)
        )


def _assert_modality(atlas: cytoplex.Atlas, expected: Any) -> None:
    _assert_level(atlas, expected)
    assert atlas.feature_ids().to_list() == list(expected.var_names)
    features = atlas.features.to_polars()
    for name in expected.var.columns:
        assert features[name].to_list() == expected.var[name].tolist(), name
    assert atlas.layers == ["counts", "lognorm"]
    back = atlas.with_default_layer("counts").to_anndata()
    np.testing.assert_array_equal(_dense(back.X), _dense(expected.X))
    np.testing.assert_array_equal(
        _dense(back.layers["lognorm"]), _dense(expected.layers["lognorm"])
    )


@pytest.mark.parametrize("layout", ["file", "folder"])
def test_every_part_is_what_mudata_reads(tmp_path: Path, layout: str) -> None:
    store, warning = _convert(_mudata(), tmp_path, layout=layout)
    assert warning == ""
    read = mudata.read_h5mu(tmp_path / "in.h5mu")
    assert store.modalities == ["rna", "protein"]
    assert store.shape == (8, 0)
    _assert_level(store, read)
    for name in store.modalities:
        _assert_modality(store.modality(name), read[name])
        # The same as converting the AnnData alone.
        read[name].write_h5ad(tmp_path / f"{name}.h5ad")
        cytoplex.convert(tmp_path / f"{name}.h5ad", tmp_path / f"{name}.cpx")
        alone = cytoplex.scan(tmp_path / f"{name}.cpx")
        assert_frame_equal(
            store.modality(name).cells.to_polars(), alone.cells.to_polars()
        )
        assert_frame_equal(
            store.modality(name).features.to_polars(), alone.features.to_polars()
        )
    source = store.metadata()["source"]
    assert source["kind"] == "h5mu"
    assert store.modality("protein").metadata()["source"]["member"] == "mod/protein"


def test_a_file_is_told_by_its_content(tmp_path: Path) -> None:
    """``mudata`` puts 512 bytes before the HDF5 part; other writers do not, and names mislead."""
    source = _write(_mudata(), tmp_path)
    plain = tmp_path / "plain.h5mu"
    # Such files list their modalities by name, and need not give their order.
    with h5py.File(source) as old, h5py.File(plain, "w") as new:
        assert old.userblock_size == 512
        for name in old:
            old.copy(name, new)
        new.attrs.update(old.attrs)
        del new["mod"].attrs["mod-order"]
        assert new.userblock_size == 0
    for number, name in enumerate(
        ("in.h5mu", "plain.h5mu", "renamed.h5", "renamed.h5ad")
    ):
        path = tmp_path / name
        if not path.exists():
            shutil.copy(source if number == 2 else plain, path)
        cytoplex.convert(path, tmp_path / "out.cpx", overwrite=True)
        assert sorted(cytoplex.scan(tmp_path / "out.cpx").modalities) == [
            "protein",
            "rna",
        ]


def test_copies_in_the_global_tables_are_no_joint_data(tmp_path: Path) -> None:
    """``pull_obs`` and ``pull_var`` copy the columns of the modalities, as ``mudata`` 0.2 always
    did: nothing of them is kept twice, and nothing is warned about."""
    mdata = _mudata()
    mdata.pull_obs()
    mdata.pull_var()
    assert "rna:n_genes" in mdata.obs
    store, warning = _convert(mdata, tmp_path)
    assert warning == ""
    assert store.cells.to_polars().columns == ["cell_id", "sample"]
    columns = ["cell_id", "n_genes", "fraction", "passed", "group"]
    assert store.modality("rna").cells.to_polars().columns == columns


def test_a_column_only_the_global_table_has_moves_to_its_modality(
    tmp_path: Path,
) -> None:
    mdata = _mudata()
    order = pd.CategoricalDtype(["low", "high"], ordered=True)
    in_protein = mdata.obs_names.isin(PROTEIN_CELLS)
    level = pd.Series(["high", "low"] * 4, index=mdata.obs_names)
    mdata.obs["protein:level"] = level.where(in_protein).astype(order)
    store, warning = _convert(mdata, tmp_path)
    assert warning == ""
    assert store.cells.to_polars().columns == ["cell_id", "sample"]
    protein = store.modality("protein").cells.to_polars()
    assert protein["level"].to_list() == level[PROTEIN_CELLS].tolist()
    assert protein["level"].dtype == pl.Enum(["low", "high"])

    # `other` is no modality: a column with an ordinary name no store can have.
    mdata.obs["other:level"] = 1
    source = _write(mdata, tmp_path, "other.h5mu")
    assert "other:level" in _refused(source, StoreInputError, "CP-E112")


def test_a_differing_copy_is_named_and_the_modalitys_column_stays(
    tmp_path: Path,
) -> None:
    mdata = _mudata()
    mdata.pull_obs()
    mdata.obs["rna:n_genes"] = mdata.obs["rna:n_genes"] + 1
    mdata.obs["rna:score"] = np.arange(8.0)
    store, warning = _convert(mdata, tmp_path)
    assert (
        "obs/rna:n_genes (it differs from column 'n_genes' of modality 'rna' in 6"
        in warning
    )
    assert "obs/rna:score of 2 cells (the column was moved to modality 'rna'" in warning
    rna = store.modality("rna").cells.to_polars()
    assert rna["n_genes"].to_list() == mdata["rna"].obs["n_genes"].tolist()
    assert rna["score"].to_list() == mdata.obs["rna:score"][RNA_CELLS].tolist()


def test_what_a_store_cannot_hold_is_named_once(tmp_path: Path) -> None:
    mdata = _mudata()
    mdata.uns["colors"] = np.array([1, 2])
    mdata.var["score"] = np.arange(13.0)
    mdata.varm["loadings"] = np.ones((13, 2))
    mdata.varp["links"] = sparse.csr_matrix(np.eye(13))
    mdata.obsm["table"] = pd.DataFrame({"a": np.arange(8)}, index=mdata.obs_names)
    mdata["rna"].varp["links"] = sparse.csr_matrix(np.eye(9))
    _, warning = _convert(mdata, tmp_path)
    for name in (
        "uns (",
        "colors",
        "var/score (",
        "varm/loadings (",
        "varp/links (",
        "obsm/table",
        "mod/rna/varp/links",
    ):
        assert name in warning, name
    assert "obsm/rna" not in warning
    assert "varm/rna" not in warning


@pytest.mark.parametrize("axis", [1, -1])
def test_modalities_that_do_not_share_their_cells_are_refused(
    tmp_path: Path, axis: int
) -> None:
    first = _modality(["c0", "c1", "c2"], 4, "g")
    second = first.copy() if axis == -1 else _modality(["d0", "d1"], 4, "g")
    source = _write(mudata.MuData({"one": first, "two": second}, axis=axis), tmp_path)
    message = _refused(source, InputFileError, "CP-E120")
    assert f"its axis is {axis}" in message
    assert "write_h5ad" in message


def test_one_modality_is_still_a_modality(tmp_path: Path) -> None:
    store, _ = _convert(_mudata(rna=_modality(RNA_CELLS, 9, "g")), tmp_path)
    assert store.modalities == ["rna"]
    assert store.modality("rna").shape == (6, 9)


@pytest.mark.parametrize(
    ("names", "code"), [(["a b", "c"], "CP-E102"), (["RNA", "rna"], "CP-E103")]
)
def test_names_a_store_cannot_use_are_refused(
    tmp_path: Path, names: list[str], code: str
) -> None:
    parts = {name: _modality(RNA_CELLS, 4, f"{name[0]}_") for name in names}
    _refused(_write(mudata.MuData(parts), tmp_path), StoreInputError, code)


@pytest.mark.filterwarnings("ignore::UserWarning")
def test_repeated_cells_are_refused_or_numbered(tmp_path: Path) -> None:
    rna = _modality(["a", "b", "a", "c"], 5, "g")
    protein = _modality(["c", "a", "a", "b"], 3, "p")
    mdata = mudata.MuData({"rna": rna, "protein": protein})
    source = _write(mdata, tmp_path)
    assert "a" in _refused(source, DuplicateIdError, "CP-E101")

    cytoplex.convert(source, tmp_path / "out.cpx", on_duplicate_ids="suffix")
    store = cytoplex.scan(tmp_path / "out.cpx")
    ids = store.cell_ids()
    assert ids.n_unique() == len(ids)
    with h5py.File(source) as file:
        maps = {name: file[f"obsmap/{name}"][()].ravel() for name in store.modalities}
    for name, positions in maps.items():
        modality = store.modality(name)
        expected = [""] * modality.shape[0]
        for cell, position in zip(ids, positions, strict=True):
            if position:
                expected[position - 1] = cell
        assert modality.cell_ids().to_list() == expected


def test_a_modality_without_x_has_its_other_layers(tmp_path: Path) -> None:
    """``mudata`` writes an ``X`` that is ``None`` as an array of encoding ``null``."""
    mdata = _mudata()
    expected = _dense(mdata["rna"].layers["lognorm"])
    mdata["rna"].X = None
    store, warning = _convert(mdata, tmp_path)
    assert warning == ""
    assert store.modality("rna").layers == ["lognorm"]
    assert store.modality("protein").layers == ["counts", "lognorm"]
    back = store.modality("rna").with_default_layer("lognorm").to_anndata()
    np.testing.assert_array_equal(_dense(back.X), expected)

    # The same modality as an `.h5ad` file, for `scan` too.
    alone = tmp_path / "alone.h5ad"
    with h5py.File(tmp_path / "in.h5mu") as file, h5py.File(alone, "w") as new:
        assert file["mod/rna/X"].attrs["encoding-type"] == "null"
        for name in file["mod/rna"]:
            file.copy(f"mod/rna/{name}", new)
        new.attrs.update(file["mod/rna"].attrs)
    cytoplex.convert(alone, tmp_path / "alone.cpx")
    for path in (alone, tmp_path / "alone.cpx"):
        assert cytoplex.scan(path).layers == ["lognorm"]


def test_the_options_hold_for_every_modality(tmp_path: Path) -> None:
    mdata = _mudata()
    mdata["rna"].raw = mdata["rna"].copy()
    store, _ = _convert(
        mdata, tmp_path, layer="main", raw_layer="raw", symbol="gene_name"
    )
    assert store.modality("rna").layers == ["lognorm", "main", "raw"]
    assert store.modality("protein").layers == ["lognorm", "main"]
    symbols = store.modality("protein").features.pull("symbol").to_list()
    assert symbols == ["P0", "P1", "P2", "P3"]

    source = tmp_path / "in.h5mu"
    kinds = {"rna": "Gene Expression"}
    assert "names its modalities" in _refused(
        source, InputFileError, "CP-E120", modalities=kinds
    )
    _refused(source, StoreInputError, "CP-E112", symbol="nowhere")
    with pytest.raises(StoreInputError, match="CP-E118"):
        cytoplex.convert(source, tmp_path / "out.cpx")


def test_only_convert_reads_a_mudata(tmp_path: Path) -> None:
    mdata = _mudata()
    source = _write(mdata, tmp_path)
    renamed = tmp_path / "renamed.h5ad"
    shutil.copy(source, renamed)
    for path in (source, renamed):
        with pytest.raises(InputFileError, match=r"CP-E120.*[\s\S]*cytoplex\.convert"):
            cytoplex.scan(path)
        with pytest.raises(InputFileError, match="CP-E120"):
            cytoplex.concat([path], tmp_path / "all.cpx")
    folder = tmp_path / "in.zarr"
    mdata.write_zarr(folder)
    assert "write_h5mu" in _refused(folder, InputFileError, "CP-E120")
    with pytest.raises(InputFileError, match="write_h5mu"):
        cytoplex.scan(folder)


def test_the_store_works_as_one_made_from_10x(tmp_path: Path) -> None:
    """Joint steps run on the imported embedding, and the store is an ordinary one."""
    store, _ = _convert(_mudata(), tmp_path)
    joint = store.neighbors("X_joint", n_neighbors=3).leiden(seed=0)
    joint.sink_zarr(tmp_path / "joint.cpx")
    saved = cytoplex.scan(tmp_path / "joint.cpx")
    assert "leiden" in saved.cells.to_polars().columns
    assert saved.modality("rna").count_features() == 9
    cytoplex.unpack(tmp_path / "out.cpx", tmp_path / "folder.cpx")
    text = (tmp_path / "folder.cpx" / "provenance.json").read_text()
    assert json.loads(text)["source"]["kind"] == "h5mu"


def test_the_guide_runs_as_written(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    page = Path(__file__).resolve().parents[1] / "docs" / "guide" / "modalities.md"
    section = page.read_text(encoding="utf-8").split(
        "\n## Make one from a MuData file\n"
    )[1]
    code = section.split("```python\n")[1].split("```")[0]
    _write(_mudata(), tmp_path, "cite.h5mu")
    monkeypatch.chdir(tmp_path)
    exec(code, {"cp": cytoplex})  # noqa: S102
    assert cytoplex.scan("cite.cpx").modalities == ["rna", "protein"]
