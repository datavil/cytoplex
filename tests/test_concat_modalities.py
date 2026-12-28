"""Issue 63: ``cytoplex.concat`` of stores with several modalities.

Each modality of the new store must be, file for file, what ``concat`` writes for that modality
alone, and its joint cells those of ``mudata.concat``. Tested too: cells that only some modalities
have, cell IDs in two samples, samples with other modalities, features that differ, and that
nothing is written when a call is refused. Damaged stores and thread counts are tested in
``crates/cytoplex-store/tests/it/concat_modalities.rs``, memory in ``tests/concat_memory.rs`` there.
"""

# anndata, mudata and scipy ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex.errors import CytoplexError
from polars.testing import assert_frame_equal
from scipy import sparse

anndata = pytest.importorskip("anndata")
pd = pytest.importorskip("pandas")
mudata = pytest.importorskip("mudata", minversion="0.4")

Join = Literal["inner", "outer"]
JOINS: tuple[Join, ...] = ("inner", "outer")
MODALITIES = ("rna", "protein")


def _modality(cells: list[str], features: list[str], seed: int) -> Any:
    counts = np.random.default_rng(seed).poisson(1.0, (len(cells), len(features)))
    adata = anndata.AnnData(
        sparse.csr_matrix(counts.astype(np.float32)),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(index=features),
    )
    adata.obs["n_counts"] = counts.sum(axis=1)
    adata.obs["phase"] = pd.Categorical([f"p{n % 3}" for n in range(len(cells))])
    adata.var["gene_name"] = [feature.upper() for feature in features]
    adata.obsm["X_pca"] = np.ones((len(cells), 2), dtype=np.float32)
    return adata


def _sample(
    prefix: str, donor: str, genes: list[str], proteins: list[str], seed: int
) -> Any:
    """A MuData: ``c0`` is in the RNA only, ``c9`` in the protein only, in other orders."""
    rna = [f"{prefix}{number}" for number in (4, 0, 1, 5, 2, 3)]
    protein = [f"{prefix}{number}" for number in (2, 9, 3, 1, 5, 4)]
    mdata = mudata.MuData(
        {
            "rna": _modality(rna, genes, seed),
            "protein": _modality(protein, proteins, seed + 1),
        }
    )
    mdata.obs["donor"] = pd.Categorical([donor] * mdata.n_obs)
    mdata.obs["age"] = np.arange(mdata.n_obs) + seed
    mdata.obsm["X_joint"] = np.ones((mdata.n_obs, 2), dtype=np.float32)
    mdata.obsp["wnn"] = sparse.eye(mdata.n_obs, format="csr", dtype=np.float32)
    return mdata


@pytest.fixture(scope="module")
def files(tmp_path_factory: pytest.TempPathFactory) -> list[Path]:
    """Two samples as ``.h5mu`` files, with some genes and proteins of their own."""
    folder = tmp_path_factory.mktemp("samples")
    a = _sample("a", "d10", ["g3", "g1", "g2", "g5"], ["p1", "p2", "p3"], 0)
    b = _sample("b", "d2", ["g2", "g4", "g3", "g1"], ["p2", "p1"], 10)
    b.obs["only_b"] = np.arange(b.n_obs)
    paths = [folder / "a.h5mu", folder / "b.h5mu"]
    a.write_h5mu(paths[0])
    b.write_h5mu(paths[1])
    return paths


@pytest.fixture(scope="module")
def stores(files: list[Path]) -> list[Path]:
    """``files`` as stores: one file, and one folder."""
    layouts: list[Literal["file", "folder"]] = ["file", "folder"]
    targets = [path.with_suffix(".cpx") for path in files]
    for path, target, layout in zip(files, targets, layouts, strict=True):
        cytoplex.convert(path, target, layout=layout)
    return targets


def _files(store: Path) -> dict[str, bytes]:
    """The files of a folder store but its records of the run."""
    return {
        path.relative_to(store).as_posix(): path.read_bytes()
        for path in store.rglob("*")
        if path.is_file() and path.name != "provenance.json"
    }


def _refused(call: Callable[[], object], code: str, target: Path) -> str:
    before = sorted(target.parent.iterdir())
    with pytest.raises(CytoplexError) as raised:
        call()
    assert raised.value.code == code, raised.value
    assert sorted(target.parent.iterdir()) == before
    return str(raised.value)


def _renamed(
    store: Path,
    target: Path,
    names: dict[str, str],
    change: Callable[[cytoplex.Atlas], cytoplex.Atlas] = lambda atlas: atlas,
) -> Path:
    """The modalities of ``store`` as a new one, in the order and by the new names of
    ``names``."""
    atlas = cytoplex.scan(store)
    atlases = {new: change(atlas.modality(name)) for name, new in names.items()}
    cytoplex.sink_modalities(atlases, target, cells="all")
    return target


@pytest.mark.parametrize("join", JOINS)
def test_each_modality_is_joined_as_alone(
    stores: list[Path], tmp_path: Path, join: Join
) -> None:
    target = tmp_path / "all.cpx"
    cytoplex.concat(stores, target, join=join, layout="folder")
    joined = cytoplex.scan(target)
    assert joined.modalities == list(MODALITIES)
    for name in MODALITIES:
        alone = tmp_path / f"{name}.cpx"
        paths = [store / "modalities" / name for store in stores]
        cytoplex.concat(paths, alone, keys=["a", "b"], join=join, layout="folder")
        found = _files(target / "modalities" / name)
        assert found == _files(alone)
        assert "layers/counts/zarr.json" in found
    # As one file.
    cytoplex.concat(stores, tmp_path / "one.cpx", join=join)
    one = cytoplex.scan(tmp_path / "one.cpx")
    assert_frame_equal(one.cells.to_polars(), joined.cells.to_polars())
    assert one.modality("rna").shape == joined.modality("rna").shape


@pytest.mark.parametrize("join", JOINS)
def test_the_result_is_that_of_mudata(
    files: list[Path], stores: list[Path], tmp_path: Path, join: Join
) -> None:
    samples = [mudata.read_h5mu(path) for path in files]
    # What mudata copies from the modalities into the global table is no column of its own.
    expected = mudata.concat(
        samples, join=join, merge="same", label="sample", keys=["a", "b"]
    )
    target = tmp_path / "all.cpx"
    cytoplex.concat(stores, target, join=join)
    joined = cytoplex.scan(target)

    cells = joined.cells.to_polars()
    order = [str(name) for sample in samples for name in sample.obs_names]
    assert cells["cell_id"].to_list() == order
    assert sorted(expected.obs_names) == sorted(order)
    own = ["donor", "age", *(["only_b"] if join == "outer" else []), "sample"]
    assert cells.columns == ["cell_id", *own]
    table = expected.obs.loc[order]
    for name in own:
        values = [
            None if pd.isna(value) else value for value in table[name].astype(object)
        ]
        assert cells[name].to_list() == values, name

    for name in MODALITIES:
        atlas, adata = joined.modality(name), expected[name]
        assert atlas.cell_ids().to_list() == list(adata.obs_names)
        assert atlas.feature_ids().to_list() == list(adata.var_names)
        found = atlas.with_default_layer("counts").to_anndata()
        assert (found.X != adata.X).nnz == 0
        for column in ("n_counts", "phase", "sample"):
            assert found.obs[column].tolist() == adata.obs[column].tolist()
        assert list(found.var.columns) == list(adata.var.columns)
        # deviations.md: embeddings and graphs are left out.
        assert atlas.embeddings == []
    assert (joined.embeddings, joined.graphs) == ([], [])


def test_a_cell_of_two_samples(tmp_path: Path, stores: list[Path]) -> None:
    """The joint level names the cells, so a cell has one ID in all modalities."""
    a, _ = stores
    target = tmp_path / "twice.cpx"

    def concat(second: Path, **options: Any) -> cytoplex.Atlas:
        cytoplex.concat([a, second], target, keys=["one", "two"], **options)
        return cytoplex.scan(target)

    assert "a4" in _refused(lambda: concat(a), "CP-E101", target)

    genes = cell_ids(a, "rna")
    second = tmp_path / "second.cpx"
    atlas = cytoplex.scan(a)
    cytoplex.sink_modalities(
        {
            "rna": atlas.modality("rna").take_cells(["a1"]),
            "protein": atlas.modality("protein").take_cells(["a9", "a1"]),
        },
        second,
        cells="all",
    )
    assert "a1" in _refused(lambda: concat(second), "CP-E101", target)
    twice = concat(second, on_duplicate_ids="suffix")
    assert sorted(twice.cell_ids().to_list()[-2:]) == ["a1-1", "a9-1"]
    assert cell_ids(target, "rna") == [*genes, "a1-1"]
    assert cell_ids(target, "protein")[-2:] == ["a9-1", "a1-1"]
    assert twice.modality("rna").cells.to_polars()["sample"].to_list() == [
        *["one"] * len(genes),
        "two",
    ]


def cell_ids(store: Path, modality: str) -> list[str]:
    return cytoplex.scan(store).modality(modality).cell_ids().to_list()


def test_an_id_in_other_modalities_of_two_samples(
    tmp_path: Path, stores: list[Path]
) -> None:
    """Here no modality alone repeats an ID; the two cells are still told apart."""
    atlas = cytoplex.scan(stores[0])
    paths = [tmp_path / "x.cpx", tmp_path / "y.cpx"]
    for path, rna, protein in ((paths[0], "a1", "a2"), (paths[1], "a3", "a1")):
        cytoplex.sink_modalities(
            {
                "rna": atlas.modality("rna").take_cells([rna]),
                "protein": atlas.modality("protein").take_cells([protein]),
            },
            path,
            cells="all",
        )
    target = tmp_path / "xy.cpx"
    text = _refused(lambda: cytoplex.concat(paths, target), "CP-E101", target)
    assert "a1" in text
    cytoplex.concat(paths, target, on_duplicate_ids="suffix")
    assert cell_ids(target, "rna") == ["a1", "a3"]
    assert cell_ids(target, "protein") == ["a2", "a1-1"]
    joined = cytoplex.scan(target).cells.to_polars()
    samples = dict(zip(joined["cell_id"], joined["sample"], strict=True))
    assert samples == {"a1": "x", "a2": "x", "a3": "y", "a1-1": "y"}


def test_samples_with_other_modalities_are_refused(
    tmp_path: Path, stores: list[Path]
) -> None:
    a, b = stores
    target = tmp_path / "all.cpx"
    for number, names in enumerate(
        (
            {"rna": "rna", "protein": "adt"},
            {"rna": "RNA", "protein": "protein"},
        )
    ):
        other = _renamed(b, tmp_path / f"other{number}.cpx", names)
        text = _refused(
            lambda other=other: cytoplex.concat([a, other], target), "CP-E104", target
        )
        assert "'rna', 'protein'" in text
        assert "', '".join(names.values()) in text
    # A sample with one matrix, a store or a file.
    plain = tmp_path / "plain.cpx"
    cytoplex.scan(b).modality("rna").sink_zarr(plain)
    for sources in ([a, plain], [plain, a]):
        text = _refused(
            lambda sources=sources: cytoplex.concat(sources, target), "CP-E131", target
        )
        assert "'rna', 'protein'" in text


def test_modalities_are_matched_by_name(tmp_path: Path, stores: list[Path]) -> None:
    a, b = stores
    swapped = _renamed(b, tmp_path / "b.cpx", {"protein": "protein", "rna": "rna"})
    cytoplex.concat([a, swapped], tmp_path / "all.cpx")
    joined = cytoplex.scan(tmp_path / "all.cpx")
    assert joined.modalities == ["rna", "protein"]
    assert joined.modality("rna").feature_ids().to_list() == ["g3", "g1", "g2"]
    assert joined.modality("protein").feature_ids().to_list() == ["p1", "p2"]


def test_an_error_names_the_modality(tmp_path: Path, stores: list[Path]) -> None:
    a, b = stores
    target = tmp_path / "all.cpx"

    def with_plate(plate: str | int) -> Callable[[cytoplex.Atlas], cytoplex.Atlas]:
        def change(atlas: cytoplex.Atlas) -> cytoplex.Atlas:
            if "p2" not in atlas.feature_ids().to_list():
                return atlas
            table = atlas.cells.to_polars().select("cell_id", plate=pl.lit(plate))
            return atlas.join_cells(table, on="cell_id")

        return change

    same = {"rna": "rna", "protein": "protein"}
    a = _renamed(a, tmp_path / "number.cpx", same, with_plate(3))
    other = _renamed(b, tmp_path / "text.cpx", same, with_plate("three"))
    text = _refused(lambda: cytoplex.concat([a, other], target), "CP-E112", target)
    assert "modality 'protein'" in text


def test_layers_that_differ_in_case_name_the_modality(
    tmp_path: Path, files: list[Path]
) -> None:
    paths = [tmp_path / "a.cpx", tmp_path / "b.cpx"]
    for source, path, layer in zip(files, paths, ("counts", "Counts"), strict=True):
        cytoplex.convert(source, path, layer=layer)
    target = tmp_path / "all.cpx"
    text = _refused(
        lambda: cytoplex.concat(paths, target, join="outer"), "CP-E103", target
    )
    assert "modality 'rna'" in text


@pytest.mark.skipif(sys.platform == "win32", reason="no limit on open files to set")
@pytest.mark.parametrize("part", ["", "/modalities/rna"])
def test_many_samples_need_few_open_files(
    tmp_path: Path, stores: list[Path], part: str
) -> None:
    """The layers of a sample are open only while it is written."""
    code = """
import resource, sys
import cytoplex
_, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (64, hard))
source, target = sys.argv[1:]
keys = [str(number) for number in range(80)]
cytoplex.concat([source] * 80, target, keys=keys, on_duplicate_ids="suffix")
"""
    target = tmp_path / "many.cpx"
    command = [sys.executable, "-c", code, f"{stores[0]}{part}", str(target)]
    done = subprocess.run(command, capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    cells = cytoplex.scan(f"{stores[0]}{part}").shape[0]
    assert cytoplex.scan(target).shape[0] == 80 * cells


def test_the_target_is_safe(tmp_path: Path, stores: list[Path]) -> None:
    a, b = stores
    target = tmp_path / "all.cpx"
    cytoplex.concat(stores, target)
    before = target.read_bytes()
    _refused(lambda: cytoplex.concat(stores, target), "CP-E118", target)
    for source in (a, b):
        _refused(
            lambda source=source: cytoplex.concat(stores, source, overwrite=True),
            "CP-E118",
            source,
        )
    assert target.read_bytes() == before
    cytoplex.concat([a], target, overwrite=True)
    alone = cytoplex.scan(target)
    assert alone.cell_ids().to_list() == cytoplex.scan(a).cell_ids().to_list()


def test_the_joined_store_goes_on(tmp_path: Path, stores: list[Path]) -> None:
    """From the samples to one graph of both modalities, and out as a MuData."""
    cytoplex.concat(stores, tmp_path / "all.cpx")
    joined = cytoplex.scan(tmp_path / "all.cpx")
    atlases = {name: joined.modality(name) for name in MODALITIES}
    clean = tmp_path / "clean.cpx"
    cytoplex.sink_modalities(atlases, clean, cells="shared")
    store = cytoplex.scan(clean)
    assert store.shape == (10, 0)
    assert store.cells.to_polars()["sample"].to_list() == ["a"] * 5 + ["b"] * 5
    joined.sink_h5mu(tmp_path / "all.h5mu")
    exported = mudata.read_h5mu(tmp_path / "all.h5mu")
    assert exported["rna"].shape == joined.modality("rna").shape
