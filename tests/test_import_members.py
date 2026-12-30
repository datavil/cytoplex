"""Embeddings and graphs of AnnData input (issue 57).

Checks: ``obsm``, ``varm`` and ``obsp`` of an ``.h5ad`` file and a Zarr folder arrive in
``convert``, ``scan`` and ``from_anndata`` with the values anndata holds; what cytoplex exports
comes back equal; what an atlas cannot hold is named in one warning; damaged members are refused.
"""

import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import pytest
from cytoplex.errors import CytoplexError
from fixtures.make_anndata_rs import TARGET, content
from scipy import sparse

anndata = pytest.importorskip("anndata")
h5py = pytest.importorskip("h5py")
pd = pytest.importorskip("pandas")

# anndata, h5py and scipy ship without complete type information.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false

N_CELLS, N_FEATURES = 40, 9
Reader = Callable[[Any, Path], Any]


def _adata() -> Any:
    rng = np.random.default_rng(3)
    adata = anndata.AnnData(rng.poisson(1.0, (N_CELLS, N_FEATURES)).astype(np.float32))
    adata.obs["group"] = ["a", "b"] * (N_CELLS // 2)
    adata.obsm["X_pca"] = rng.normal(size=(N_CELLS, 5)).astype(np.float32)
    adata.obsm["X_umap"] = rng.normal(size=(N_CELLS, 2))
    adata.obsm["spatial"] = rng.integers(-9, 9000, (N_CELLS, 2))
    adata.obsm["mask"] = rng.random((N_CELLS, 1)) < 0.5
    adata.obsm["zeros"] = np.zeros((N_CELLS, 3), np.float32)
    adata.varm["PCs"] = rng.normal(size=(N_FEATURES, 5))
    weights = rng.random((N_CELLS, N_CELLS))
    links = np.where(weights < 0.2, weights, 0)
    adata.obsp["connectivities"] = sparse.csr_matrix(links.astype(np.float32))
    adata.obsp["distances"] = sparse.csr_matrix(links * 3)
    adata.obsp["by_column"] = sparse.csc_matrix(links * 5)
    adata.obsp["dense"] = links * 7
    adata.obsp["steps"] = sparse.csr_matrix((links * 50).astype(np.int64))
    adata.obsp["linked"] = sparse.csr_matrix(links > 0)
    return adata


def _converted(source: Path, target: Path) -> cytoplex.Atlas:
    cytoplex.convert(source, target)
    return cytoplex.scan(target)


def _h5ad(adata: Any, folder: Path) -> Any:
    adata.write_h5ad(folder / "in.h5ad", compression="gzip")
    return _converted(folder / "in.h5ad", folder / "out.cpx")


def _h5ad_scan(adata: Any, folder: Path) -> Any:
    adata.write_h5ad(folder / "in.h5ad")
    return cytoplex.scan(folder / "in.h5ad")


def _zarr(adata: Any, folder: Path) -> Any:
    adata.write_zarr(folder / "in.zarr")
    return _converted(folder / "in.zarr", folder / "out.cpx")


def _zarr_scan(adata: Any, folder: Path) -> Any:
    adata.write_zarr(folder / "in.zarr")
    return cytoplex.scan(folder / "in.zarr")


def _memory(adata: Any, folder: Path) -> Any:
    return cytoplex.from_anndata(adata, folder / "out.cpx")


readers = pytest.mark.parametrize(
    "read", [_h5ad, _h5ad_scan, _zarr, _zarr_scan, _memory]
)


def _dense(value: Any) -> Any:
    matrix: Any = value
    return matrix.toarray() if sparse.issparse(value) else np.asarray(value)


@readers
def test_values_and_dtypes(tmp_path: Path, read: Reader) -> None:
    adata = _adata()
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        atlas = read(adata, tmp_path)
    assert sorted(atlas.embeddings) == sorted([*adata.obsm, *adata.varm])
    assert sorted(atlas.graphs) == sorted(adata.obsp)
    out = atlas.to_anndata()
    keys = {"mask": "X_mask", "zeros": "X_zeros"}
    for ours, theirs, names in (
        (out.obsm, adata.obsm, keys),
        (out.varm, adata.varm, {}),
        (out.obsp, adata.obsp, {}),
    ):
        assert len(ours) == len(theirs)
        for name, value in theirs.items():
            got = ours[names.get(name, name)]
            np.testing.assert_array_equal(_dense(got), _dense(value).astype(got.dtype))
            expected = np.float32 if value.dtype == np.float32 else np.float64
            assert got.dtype == expected, name


@readers
def test_a_plan_uses_them(tmp_path: Path, read: Reader) -> None:
    adata = _adata()
    atlas = read(adata, tmp_path)
    kept = atlas.filter(cytoplex.col("group") == "a").to_anndata()
    rows = np.arange(0, N_CELLS, 2)
    np.testing.assert_array_equal(kept.obsm["X_umap"], adata.obsm["X_umap"][rows])
    np.testing.assert_array_equal(
        _dense(kept.obsp["distances"]), _dense(adata.obsp["distances"])[rows][:, rows]
    )


@pytest.mark.parametrize("suffix", ["h5ad", "zarr"])
def test_an_export_comes_back(tmp_path: Path, suffix: str) -> None:
    first = _h5ad(_adata(), tmp_path)
    first.sink_h5ad(tmp_path / "export.h5ad")
    source = tmp_path / "export.h5ad"
    if suffix == "zarr":
        source = tmp_path / "export.zarr"
        anndata.read_h5ad(tmp_path / "export.h5ad").write_zarr(source)
    for again in (cytoplex.scan(source), _converted(source, tmp_path / "again.cpx")):
        assert again.embeddings == first.embeddings
        assert again.graphs == first.graphs
        one, other = first.to_anndata(), again.to_anndata()
        for group in ("obsm", "varm", "obsp"):
            ours, theirs = getattr(one, group), getattr(other, group)
            assert list(ours) == list(theirs)
            for name in ours:
                np.testing.assert_array_equal(_dense(ours[name]), _dense(theirs[name]))
                assert ours[name].dtype == theirs[name].dtype


def test_a_file_of_anndata_rs(tmp_path: Path) -> None:
    expected = content()
    for atlas in (cytoplex.scan(TARGET), _converted(TARGET, tmp_path / "out.cpx")):
        out = atlas.to_anndata()
        np.testing.assert_array_equal(out.obsm["X_pca"], expected["X_pca"])
        np.testing.assert_array_equal(
            _dense(out.obsp["connectivities"]), _dense(expected["connectivities"])
        )


def test_unsorted_repeated_and_zero_edges(tmp_path: Path) -> None:
    adata = _adata()
    adata.write_h5ad(tmp_path / "in.h5ad")
    with h5py.File(tmp_path / "in.h5ad", "r+") as file:
        for name in ("connectivities", "by_column", "linked"):
            group = file[f"obsp/{name}"]
            true = group["data"].dtype.metadata or name == "linked"
            for part in ("indptr", "indices", "data"):
                del group[part]
            # The first line holds 3 (twice), 1 and a stored zero at 2.
            group["indptr"] = np.array([0] + [4] * N_CELLS)
            group["indices"] = np.array([3, 1, 3, 2])
            group["data"] = (
                np.array([True, True, True, False])
                if true
                else np.array([1.5, 4.0, 2.25, 0.0], np.float32)
            )
    for atlas in (
        cytoplex.scan(tmp_path / "in.h5ad"),
        _converted(tmp_path / "in.h5ad", tmp_path / "out.cpx"),
    ):
        obsp: Any = atlas.to_anndata().obsp
        row = obsp["connectivities"]
        assert row.indices.tolist() == [1, 2, 3]
        assert row.data.tolist() == [4.0, 0.0, 3.75]
        column = obsp["by_column"]
        assert column[[1, 2, 3], [0, 0, 0]].tolist() in (
            [4.0, 0.0, 3.75],
            [[4.0, 0.0, 3.75]],
        )
        assert column.nnz == 3
        assert obsp["linked"].data.tolist() == [1.0, 0.0, 1.0]


def _with_the_rest() -> Any:
    adata = _adata()
    adata.obsm["table"] = pd.DataFrame({"x": np.arange(N_CELLS)}, index=adata.obs_names)
    adata.obsm["sparse"] = sparse.random(N_CELLS, 4, 0.5, "csr", random_state=0)
    adata.obsm["my umap"] = np.ones((N_CELLS, 2))
    adata.obsm["half"] = np.ones((N_CELLS, 2), np.float16)
    adata.obsm["cube"] = np.ones((N_CELLS, 2, 2))
    adata.obsm["empty"] = np.ones((N_CELLS, 0))
    adata.obsm["text"] = np.full((N_CELLS, 2), "a").astype(object)
    adata.varm["x_PCA"] = np.ones((N_FEATURES, 2))
    adata.varp["corr"] = np.ones((N_FEATURES, N_FEATURES))
    return adata


@readers
def test_what_is_left_out_is_named(tmp_path: Path, read: Reader) -> None:
    with pytest.warns(UserWarning) as caught:
        atlas = read(_with_the_rest(), tmp_path)
    ours = [str(one.message) for one in caught if "not imported" in str(one.message)]
    assert len(ours) == 1
    for member in (
        *("obsm/table", "obsm/sparse", "obsm/my umap", "obsm/cube", "obsm/empty"),
        *("obsm/text", "obsm/half", "varm/x_PCA", "varp/corr"),
    ):
        assert f"{member} (" in ours[0]
    (at,) = {one.filename for one in caught if "not imported" in str(one.message)}
    assert at == __file__
    assert sorted(atlas.embeddings) == [
        "PCs",
        "X_pca",
        "X_umap",
        "mask",
        "spatial",
        "zeros",
    ]
    assert atlas.collect().shape == (N_CELLS, N_FEATURES)


def _obsm_keys(path: Path, group: str) -> list[str]:
    with h5py.File(path) as file:
        return sorted(file[group])


@readers
def test_tissue_coordinates_keep_their_name(tmp_path: Path, read: Reader) -> None:
    adata = anndata.AnnData(np.ones((3, 2), np.float32))
    adata.obsm["spatial"] = np.arange(6.0).reshape(3, 2)
    adata.obsm["pca"] = np.zeros((3, 2))
    atlas = read(adata, tmp_path)
    assert sorted(atlas.to_anndata().obsm) == ["X_pca", "spatial"]
    atlas.sink_h5ad(tmp_path / "sunk.h5ad")
    assert _obsm_keys(tmp_path / "sunk.h5ad", "obsm") == ["pca", "spatial"]


def test_tissue_coordinates_of_a_modality_keep_their_name(tmp_path: Path) -> None:
    adata = anndata.AnnData(np.ones((3, 2), np.float32))
    adata.obsm["spatial"] = np.arange(6.0).reshape(3, 2)
    rna = cytoplex.from_anndata(adata, tmp_path / "rna.cpx")
    protein = cytoplex.from_anndata(adata, tmp_path / "protein.cpx")
    cytoplex.sink_modalities(
        {"rna": rna, "protein": protein}, tmp_path / "joint.cpx", cells="shared"
    )
    joint = cytoplex.scan(tmp_path / "joint.cpx")
    assert list(joint.modality("rna").to_anndata().obsm) == ["spatial"]
    joint.sink_h5mu(tmp_path / "joint.h5mu")
    assert _obsm_keys(tmp_path / "joint.h5mu", "mod/rna/obsm") == ["spatial"]


@readers
def test_what_is_left_of_uns_spatial_is_named(tmp_path: Path, read: Reader) -> None:
    adata = _adata()
    adata.uns["spatial"] = {}
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        read(adata, tmp_path)
    adata.uns["spatial"] = {"slide": {"images": {"hires": np.zeros((2, 2, 7))}}}
    (tmp_path / "again").mkdir()
    with pytest.warns(
        UserWarning, match=r"not imported from .*uns/spatial/slide/images/hires \("
    ):
        read(adata, tmp_path / "again")


def _refused(source: Path, target: Path) -> str:
    messages: list[str] = []
    calls: list[Callable[[], object]] = [
        lambda: cytoplex.scan(source).to_anndata(),
        lambda: cytoplex.convert(source, target),
    ]
    for call in calls:
        with pytest.raises(CytoplexError) as raised:
            call()
        assert raised.value.code == "CP-E121"
        messages.append(str(raised.value))
    assert not target.exists()
    return messages[0]


def test_damaged_members_are_refused(tmp_path: Path) -> None:
    source, target = tmp_path / "in.h5ad", tmp_path / "out.cpx"
    adata = _adata()

    def damaged(member: str, change: Callable[[Any], None]) -> str:
        adata.write_h5ad(source)
        with h5py.File(source, "r+") as file:
            change(file[member])
        message = _refused(source, target)
        assert member in message
        return message

    def shorter(array: Any) -> None:
        group, name, attributes = array.parent, array.name, dict(array.attrs)
        values = array[:-1]
        del group[name]
        group[name] = values
        group[name].attrs.update(attributes)

    def outside(group: Any) -> None:
        group["indices"][0] = N_CELLS

    def without_indices(group: Any) -> None:
        del group["indices"]

    def backwards(group: Any) -> None:
        group["indptr"][1] = group["indptr"][-1] + 1

    def other_shape(group: Any) -> None:
        group.attrs["shape"] = [N_CELLS, N_CELLS + 1]

    assert "[39, 5]" in damaged("obsm/X_pca", shorter)
    assert "[8, 5]" in damaged("varm/PCs", shorter)
    assert "outside" in damaged("obsp/distances", outside)
    damaged("obsp/distances", without_indices)
    damaged("obsp/distances", backwards)
    damaged("obsp/by_column", outside)
    assert "[40, 41]" in damaged("obsp/distances", other_shape)


def test_concat_does_not_carry_them_over(tmp_path: Path) -> None:
    _adata().write_h5ad(tmp_path / "in.h5ad")
    cytoplex.concat([tmp_path / "in.h5ad"], tmp_path / "out.cpx")
    atlas = cytoplex.scan(tmp_path / "out.cpx")
    assert (atlas.embeddings, atlas.graphs) == ([], [])


def test_from_anndata_leaves_the_object_alone(tmp_path: Path) -> None:
    adata = _with_the_rest()
    adata.obsm["."] = np.ones((N_CELLS, 2))
    adata.obsp["pairs"] = sparse.csr_matrix(np.eye(N_CELLS))
    before = adata.copy()
    with pytest.warns(UserWarning, match="not imported from '<AnnData>'"):
        cytoplex.from_anndata(adata, tmp_path / "out.cpx")
    for group in ("obsm", "varm", "obsp", "varp"):
        assert list(getattr(adata, group)) == list(getattr(before, group))
    pd.testing.assert_frame_equal(adata.obsm["table"], before.obsm["table"])
