"""Issue 59: ``Atlas.sink_h5mu`` writes a store with modalities as an ``.h5mu`` file.

Each modality must be, member by member, what ``sink_h5ad`` writes for it alone, and the whole
what ``mudata`` reads without a word and would write itself: the maps that link the parts are
compared with those ``mudata`` works out from the same data. A round trip through ``convert``
gives the same store. ``crates/cytoplex-store/tests/it/export_h5mu.rs`` covers the writer alone.
"""

# anndata, h5py, mudata and scipy ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import re
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import cell_column
from polars.testing import assert_frame_equal
from scipy import sparse

anndata = pytest.importorskip("anndata")
h5py = pytest.importorskip("h5py")
pd = pytest.importorskip("pandas")
mudata = pytest.importorskip("mudata", minversion="0.4")

#: Other cells in another order; ``shared é`` is in both. ``nobody`` is in no modality.
RNA_CELLS = ["c4", "shared é", "c1", "c5", "c2", "c3"]
PROTEIN_CELLS = ["c7", "c2", "c3", "c1", "c6", "shared é"]
JOINT_CELLS = ["c7", "c1", "nobody", "c2", "c3", "c4", "c5", "c6", "shared é"]


def _links(rng: np.random.Generator, size: int) -> Any:
    weights = rng.random((size, size))
    return sparse.csr_matrix(np.where(weights < 0.4, weights, 0).astype(np.float32))


def _columns(frame: Any, size: int) -> None:
    """Columns of every kind a table holds."""
    frame["score"] = np.linspace(0, 1, size).astype(np.float32)
    frame["wide"] = np.linspace(-1, 1, size)
    frame["passed"] = np.arange(size) % 2 == 0
    frame["count"] = np.arange(size, dtype=np.int64) - 2
    frame["maybe"] = pd.array(
        [None if number % 3 == 0 else number for number in range(size)], dtype="Int32"
    )
    frame["perhaps"] = pd.array(
        [None if number % 3 == 1 else number % 2 == 0 for number in range(size)],
        dtype="boolean",
    )
    frame["group"] = pd.Categorical(
        [None if number == 1 else f"g{number % 3} ü" for number in range(size)],
        categories=["g2 ü", "g0 ü", "unused", "g1 ü"],
        ordered=True,
    )


def _modality(cells: list[str], features: list[str]) -> Any:
    rng = np.random.default_rng(len(features))
    counts = rng.poisson(1.0, (len(cells), len(features))).astype(np.float32)
    adata = anndata.AnnData(
        sparse.csr_matrix(counts),
        obs=pd.DataFrame(index=cells),
        var=pd.DataFrame(index=features),
    )
    _columns(adata.obs, len(cells))
    _columns(adata.var, len(features))
    adata.layers["lognorm"] = sparse.csr_matrix(np.log1p(counts))
    adata.obsm["X_pca"] = rng.normal(size=(len(cells), 3)).astype(np.float32)
    adata.varm["PCs"] = rng.normal(size=(len(features), 3))
    adata.obsp["connectivities"] = _links(rng, len(cells))
    return adata


def _convert(source: Path, target: Path, **options: Any) -> cytoplex.Atlas:
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        cytoplex.convert(source, target, **options)
    return cytoplex.scan(target)


def _store(folder: Path, name: str = "in", **modalities: Any) -> cytoplex.Atlas:
    """A store of RNA and protein, or of ``modalities``, with joint data of every kind."""
    rng = np.random.default_rng(0)
    given = modalities or {
        "rna": _modality(RNA_CELLS, [f"g{number}" for number in range(9)]),
        "protein": _modality(PROTEIN_CELLS, ["CD3", "CD4 ß", "CD8", "IgG"]),
    }
    mdata = mudata.MuData(given)
    mdata.write_h5mu(folder / f"{name}.h5mu")
    if modalities:
        return _convert(folder / f"{name}.h5mu", folder / f"{name}.cpx")
    # mudata drops a cell that no modality has, so the joint level is written past it.
    size = len(JOINT_CELLS)
    obs = pd.DataFrame(index=JOINT_CELLS)
    _columns(obs, size)
    with h5py.File(folder / f"{name}.h5mu", "r+") as file:
        for member in ("obs", "obsm", "obsmap", "obsp"):
            del file[member]
        anndata.io.write_elem(file, "obs", obs)
        obsm = {"X_joint": rng.normal(size=(size, 4)).astype(np.float32)}
        anndata.io.write_elem(file, "obsm", obsm)
        anndata.io.write_elem(file, "obsp", {"wnn": _links(rng, size)})
    return _convert(folder / f"{name}.h5mu", folder / f"{name}.cpx")


@pytest.fixture(scope="module")
def cite(tmp_path_factory: pytest.TempPathFactory) -> Path:
    folder = tmp_path_factory.mktemp("cite")
    _store(folder)
    return folder / "in.cpx"


def _sink(atlas: cytoplex.Atlas, target: Path, **options: Any) -> str:
    """Write ``target``; the text of the warning, if there is one."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        atlas.sink_h5mu(target, **options)
    texts = [str(warning.message) for warning in caught]
    assert len(texts) <= 1
    assert all(warning.filename == __file__ for warning in caught)
    return "".join(texts)


def _read(path: Path) -> tuple[Any, list[str]]:
    """What ``mudata`` reads, and the warnings it gives."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        mdata = mudata.read_h5mu(path)
    # pandas and anndata warn about each other's options, whatever the file.
    ours = [w for w in caught if "infer_string" not in str(w.message)]
    return mdata, [str(warning.message) for warning in ours]


def _refused(call: Callable[[], object], code: str) -> str:
    with pytest.raises(cytoplex.CytoplexError) as raised:
        call()
    assert raised.value.code == code, raised.value
    return str(raised.value)


def _members(path: Path, group: str = "/") -> dict[str, Any]:
    """Every member below ``group``: its attributes, and a dataset's type and values."""
    found: dict[str, Any] = {}

    def plain(value: Any) -> Any:
        return value.tolist() if isinstance(value, np.ndarray) else value

    with h5py.File(path) as file:
        root = file[group]

        def add(name: str, item: Any) -> None:
            attributes = {key: plain(value) for key, value in item.attrs.items()}
            if isinstance(item, h5py.Dataset):
                values = item[()]
                stored = isinstance(values, np.ndarray) and values.dtype != object
                raw = values.tobytes() if stored else plain(values)
                found[name] = (attributes, str(item.dtype), item.shape, raw)
            else:
                found[name] = (attributes,)

        add("", root)
        root.visititems(add)
    return found


def _dense(value: Any) -> Any:
    return np.asarray(value.toarray() if hasattr(value, "toarray") else value)


def _assert_same_atlas(found: cytoplex.Atlas, expected: cytoplex.Atlas) -> None:
    assert found.cell_ids().to_list() == expected.cell_ids().to_list()
    assert found.feature_ids().to_list() == expected.feature_ids().to_list()
    assert_frame_equal(found.cells.to_polars(), expected.cells.to_polars())
    assert_frame_equal(found.features.to_polars(), expected.features.to_polars())
    schema, wanted = found.schema(), expected.schema()
    for part in ("cells", "features", "layers", "embeddings", "graphs"):
        assert schema[part] == wanted[part], part
    for entry in wanted["embeddings"]:
        np.testing.assert_array_equal(
            found.embedding(entry["name"]).to_numpy(),
            expected.embedding(entry["name"]).to_numpy(),
        )
    for entry in wanted["graphs"]:
        np.testing.assert_array_equal(
            _dense(found.graph(entry["name"]).to_scipy()),
            _dense(expected.graph(entry["name"]).to_scipy()),
        )
    for layer in expected.layers:
        np.testing.assert_array_equal(
            _dense(found.layer(layer).to_scipy()),
            _dense(expected.layer(layer).to_scipy()),
        )


def _assert_same_store(found: cytoplex.Atlas, expected: cytoplex.Atlas) -> None:
    assert found.modalities == expected.modalities
    _assert_same_atlas(found, expected)
    for name in expected.modalities:
        _assert_same_atlas(found.modality(name), expected.modality(name))


@pytest.mark.parametrize("layer", [None, "counts", {"rna": "lognorm"}])
def test_each_modality_is_what_sink_h5ad_writes(
    cite: Path, tmp_path: Path, layer: Any
) -> None:
    store = cytoplex.scan(cite)
    assert _sink(store, tmp_path / "out.h5mu", layer=layer) == ""
    for name in store.modalities:
        alone = store.modality(name)
        chosen = layer.get(name) if isinstance(layer, dict) else layer
        if chosen is not None:
            alone = alone.with_default_layer(chosen)
        alone.sink_h5ad(tmp_path / f"{name}.h5ad")
        found = _members(tmp_path / "out.h5mu", f"mod/{name}")
        assert found == _members(tmp_path / f"{name}.h5ad")
        assert ("X" in found) == (chosen is not None)


def test_mudata_reads_everything_without_a_word(cite: Path, tmp_path: Path) -> None:
    store = cytoplex.scan(cite)
    target = tmp_path / "out.h5mu"
    _sink(store, target, layer="counts")
    mdata, said = _read(target)
    assert said == []
    assert mdata.axis == 0
    assert list(mdata.mod) == ["rna", "protein"]

    # mudata leaves out the cell that no modality has; the file holds it.
    kept = [cell for cell in JOINT_CELLS if cell != "nobody"]
    places = [JOINT_CELLS.index(cell) for cell in kept]
    assert mdata.obs_names.tolist() == kept
    cells = store.cells.to_polars()
    assert list(mdata.obs.columns) == cells.columns[1:]
    for name in cells.columns[1:]:
        found = [None if pd.isna(value) else value for value in mdata.obs[name]]
        assert found == cells[name].gather(places).to_list(), name
    joint = store.embedding("X_joint").to_numpy()
    np.testing.assert_array_equal(mdata.obsm["X_joint"], joint[places])
    graph = _dense(store.graph("wnn").to_scipy())
    np.testing.assert_array_equal(
        _dense(mdata.obsp["wnn"]), graph[np.ix_(places, places)]
    )

    for name in store.modalities:
        atlas = store.modality(name).with_default_layer("counts")
        found, expected = mdata[name], atlas.to_anndata()
        pd.testing.assert_frame_equal(found.obs, expected.obs)
        pd.testing.assert_frame_equal(found.var, expected.var)
        np.testing.assert_array_equal(_dense(found.X), _dense(expected.X))
        for part in ("layers", "obsm", "varm", "obsp"):
            ours, theirs = getattr(found, part), getattr(expected, part)
            assert set(ours) == set(theirs)
            for key in theirs:
                np.testing.assert_array_equal(_dense(ours[key]), _dense(theirs[key]))
    assert mdata.var_names.tolist() == [
        feature
        for name in store.modalities
        for feature in store.modality(name).feature_ids()
    ]


def test_the_links_are_those_mudata_writes(cite: Path, tmp_path: Path) -> None:
    """From the same modalities ``mudata`` works out the same maps, in the same encoding."""
    everyone = [cell for cell in JOINT_CELLS if cell != "nobody"]
    store = cytoplex.scan(cite)
    _sink(store, tmp_path / "ours.h5mu")
    parts = {name: store.modality(name).to_anndata() for name in store.modalities}
    theirs = mudata.MuData(parts, obs=pd.DataFrame(index=everyone))
    theirs.write_h5mu(tmp_path / "theirs.h5mu")
    ours, wanted = (_members(tmp_path / f"{who}.h5mu") for who in ("ours", "theirs"))
    keep = [JOINT_CELLS.index(cell) for cell in everyone]
    for name in store.modalities:
        for part in ("varmap", "varm"):
            assert ours[f"{part}/{name}"] == wanted[f"{part}/{name}"]
        for part, kind in (("obsmap", np.uint32), ("obsm", np.bool_)):
            attributes, dtype, shape, raw = ours[f"{part}/{name}"]
            assert (attributes, dtype) == wanted[f"{part}/{name}"][:2]
            assert len(shape) == len(wanted[f"{part}/{name}"][2])
            values = np.frombuffer(raw, dtype=kind)
            assert not values[JOINT_CELLS.index("nobody")]
            theirs_raw = np.frombuffer(wanted[f"{part}/{name}"][3], dtype=kind)
            assert values[keep].tolist() == theirs_raw.tolist()
    for member in ("obsm", "varm", "obsp", "varp", "obsmap", "varmap", "uns", "mod"):
        assert ours[member] == wanted[member], member
    # The root has the same attributes, but for who wrote it.
    for attribute in ("axis", "encoding-type", "encoding-version"):
        assert ours[""][0][attribute] == wanted[""][0][attribute]
    assert ours[""][0].keys() == wanted[""][0].keys()
    header = (tmp_path / "ours.h5mu").read_bytes()[:512]
    assert header.startswith(b"MuData (format-version=0.1.0;creator=cytoplex;")
    assert header.endswith(b")" + b"\0" * (512 - len(header.rstrip(b"\0"))))


def test_a_round_trip_keeps_everything(cite: Path, tmp_path: Path) -> None:
    store = cytoplex.scan(cite)
    _sink(store, tmp_path / "one.h5mu", layer="lognorm")
    back = _convert(tmp_path / "one.h5mu", tmp_path / "back.cpx")
    # The name of the layer in X is found again, and read by default from then on.
    assert back.modality("rna").schema()["default_layer"] == "lognorm"
    _assert_same_store(back, store)
    _sink(back, tmp_path / "two.h5mu")
    assert _members(tmp_path / "two.h5mu") == _members(tmp_path / "one.h5mu")
    # And through mudata, which leaves out the cell in no modality.
    mdata, _ = _read(tmp_path / "one.h5mu")
    mdata.write_h5mu(tmp_path / "mudata.h5mu")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        cytoplex.convert(tmp_path / "mudata.h5mu", tmp_path / "mudata.cpx")
    again = cytoplex.scan(tmp_path / "mudata.cpx")
    assert again.cell_ids().to_list() == [c for c in JOINT_CELLS if c != "nobody"]
    for name in store.modalities:
        ours, theirs = again.modality(name), store.modality(name)
        assert_frame_equal(ours.cells.to_polars(), theirs.cells.to_polars())
        for layer in theirs.layers:
            np.testing.assert_array_equal(
                _dense(ours.layer(layer).to_scipy()),
                _dense(theirs.layer(layer).to_scipy()),
            )


def test_joint_results_are_saved(cite: Path, tmp_path: Path) -> None:
    store = cytoplex.scan(cite)
    joint = (
        store.with_cells(double=cell_column("score") * 2)
        .neighbors("X_joint", n_neighbors=3)
        .leiden(seed=0)
        .umap(seed=0)
    )
    collected = joint.collect()
    for number, atlas in enumerate(
        (joint, collected, cytoplex.from_json(joint.to_json()))
    ):
        target = tmp_path / f"{number}.h5mu"
        assert _sink(atlas, target) == ""
        back = _convert(target, tmp_path / f"{number}.cpx")
        _assert_same_atlas(back.modality("rna"), store.modality("rna"))
        assert_frame_equal(back.cells.to_polars(), collected.cells.to_polars())
        np.testing.assert_array_equal(
            back.embedding("X_umap").to_numpy(),
            collected.embedding("X_umap").to_numpy(),
        )
        for graph in ("wnn", "connectivities", "distances"):
            np.testing.assert_array_equal(
                _dense(back.graph(graph).to_scipy()),
                _dense(collected.graph(graph).to_scipy()),
            )
    assert "leiden" in _read(tmp_path / "0.h5mu")[0].obs


def test_shared_feature_names_are_reported_once(tmp_path: Path) -> None:
    features = ["CD3", "CD4", "a", "b", "c", "d", "e"]
    store = _store(
        tmp_path,
        rna=_modality(RNA_CELLS, ["g0", *features]),
        protein=_modality(PROTEIN_CELLS, ["CD4", "CD3", "P1"]),
        atac=_modality(RNA_CELLS, ["peak", *features[1:]]),
    )
    said = _sink(store, tmp_path / "out.h5mu", layer="counts")
    assert said.startswith("7 feature name(s) occur in more than one modality: ")
    assert "'CD3' (rna, protein), 'CD4' (rna, protein, atac), 'a' (rna, atac)" in said
    assert "and 2 more" in said
    assert "'P1'" not in said
    # The data are right nonetheless, and mudata says the same thing, not that the file is wrong.
    mdata, theirs = _read(tmp_path / "out.h5mu")
    assert len(theirs) == 1
    assert "var_names are not unique" in theirs[0]
    for name in store.modalities:
        assert mdata[name].var_names.tolist() == (
            store.modality(name).feature_ids().to_list()
        )
        mapped = np.asarray(mdata.varmap[name])
        of_modality = mdata.var_names[mapped > 0].tolist()
        assert of_modality == mdata[name].var_names[mapped[mapped > 0] - 1].tolist()
        assert (mapped > 0).sum() == mdata[name].n_vars
    _assert_same_store(_convert(tmp_path / "out.h5mu", tmp_path / "back.cpx"), store)


def test_a_store_with_one_modality(tmp_path: Path) -> None:
    store = _store(tmp_path, rna=_modality(RNA_CELLS, ["g0", "g1"]))
    assert store.modalities == ["rna"]
    _sink(store, tmp_path / "out.h5mu", layer="counts")
    mdata, said = _read(tmp_path / "out.h5mu")
    assert said == []
    assert list(mdata.mod) == ["rna"]
    _assert_same_store(_convert(tmp_path / "out.h5mu", tmp_path / "back.cpx"), store)


def test_an_empty_modality(tmp_path: Path) -> None:
    """Neither a modality without cells nor one without features stops the others."""
    store = _store(
        tmp_path,
        rna=_modality(RNA_CELLS, ["g0", "g1"]),
        none=_modality([], ["p0", "p1", "p2"]),
        bare=anndata.AnnData(obs=pd.DataFrame(index=["c1", "c9"])),
    )
    _sink(store, tmp_path / "out.h5mu")
    mdata, said = _read(tmp_path / "out.h5mu")
    assert said == []
    assert [mdata[name].shape for name in mdata.mod] == [(6, 2), (0, 3), (2, 0)]
    _assert_same_store(_convert(tmp_path / "out.h5mu", tmp_path / "back.cpx"), store)


def test_what_has_no_modalities_is_refused(cite: Path, tmp_path: Path) -> None:
    store = cytoplex.scan(cite)
    target = tmp_path / "out.h5mu"
    for atlas in (store.modality("rna"), store.modality("rna").collect()):
        text = _refused(lambda atlas=atlas: atlas.sink_h5mu(target), "CP-E135")
        assert "sink_h5ad" in text
    text = _refused(lambda: store.sink_h5ad(tmp_path / "out.h5ad"), "CP-E133")
    assert "sink_h5mu" in text
    assert list(tmp_path.iterdir()) == []


def test_steps_that_change_the_cells_are_refused(cite: Path, tmp_path: Path) -> None:
    store = cytoplex.scan(cite)
    cut = store.filter(cell_column("passed"))
    for atlas in (cut, cut.collect(), store.take_cells(["c1"]).collect().collect()):
        text = _refused(
            lambda atlas=atlas: atlas.sink_h5mu(tmp_path / "out.h5mu"), "CP-E134"
        )
        assert "changed its cells" in text
        assert "sink_modalities" in text
    assert list(tmp_path.iterdir()) == []


@pytest.mark.parametrize(
    ("options", "code", "part"),
    [
        ({"layer": "log1p"}, "CP-E109", "modalities"),
        ({"layer": {"rna": "log1p"}}, "CP-E109", "rna"),
        ({"layer": {"RNA": "counts"}}, "CP-E132", "'rna', 'protein'"),
        ({"layer": ["counts"]}, "CP-E215", "['counts']"),
        ({"layer": {"rna": 1}}, "CP-E215", "strings"),
        ({"threads": 0}, "CP-E215", "threads"),
        ({"progress": 1}, "CP-E215", "progress"),
        ({"memory_limit": "much"}, "CP-E215", "memory_limit"),
        ({"memory_limit": 1000}, "CP-E401", "at least"),
    ],
)
def test_bad_arguments_are_refused_before_anything_runs(
    cite: Path, tmp_path: Path, options: dict[str, Any], code: str, part: str
) -> None:
    store = cytoplex.scan(cite)
    text = _refused(lambda: store.sink_h5mu(tmp_path / "o.h5mu", **options), code)
    assert part in text
    assert list(tmp_path.iterdir()) == []


def test_names_the_file_cannot_hold_are_refused(cite: Path, tmp_path: Path) -> None:
    store = cytoplex.scan(cite)
    target = tmp_path / "out.h5mu"
    named = store.with_embedding("protein", store.embedding("X_joint").to_numpy())
    calls: list[int] = []
    for atlas, part in [
        (named, "joint embedding 'protein'"),
        (store.with_cells(**{"a/b": cell_column("score") * 2}), "'a/b'"),
    ]:
        text = _refused(
            lambda atlas=atlas: atlas.sink_h5mu(
                target, progress=lambda done, total: calls.append(done)
            ),
            "CP-E124",
        )
        assert part in text
    rna = store.modality("rna").with_cells(**{"a/b": cell_column("score") * 2})
    cytoplex.sink_modalities(
        {"rna": rna, "protein": store.modality("protein")},
        tmp_path / "slash.cpx",
        cells="all",
    )
    slash = cytoplex.scan(tmp_path / "slash.cpx")
    text = _refused(lambda: slash.sink_h5mu(target), "CP-E124")
    assert "column 'a/b' of modality 'rna'" in text
    assert calls == []
    assert [path.name for path in tmp_path.iterdir()] == ["slash.cpx"]


def test_no_target_is_lost(cite: Path, tmp_path: Path) -> None:
    store = cytoplex.scan(cite)
    target = tmp_path / "out.h5mu"
    target.write_text("mine")
    assert "exists" in _refused(lambda: store.sink_h5mu(target), "CP-E123")
    assert target.read_text() == "mine"
    _sink(store, target, overwrite=True)
    assert _read(target)[1] == []
    before = cite.read_bytes()
    folder = tmp_path / "folder.cpx"
    store.sink_zarr(folder, layout="folder")
    of_folder = cytoplex.scan(folder)
    (tmp_path / "directory").mkdir()
    for atlas, path in [
        (store, cite),
        (store.collect(), cite),
        (of_folder, folder),
        (of_folder, folder / "out.h5mu"),
        (of_folder, folder / "modalities" / "rna" / "out.h5mu"),
        (store, folder),
        (store, tmp_path / "directory"),
    ]:
        _refused(
            lambda atlas=atlas, path=path: atlas.sink_h5mu(path, overwrite=True),
            "CP-E123",
        )
    assert cite.read_bytes() == before
    assert cytoplex.scan(folder).modalities == ["rna", "protein"]


def test_a_run_that_stops_leaves_what_was_there(cite: Path, tmp_path: Path) -> None:
    store = cytoplex.scan(cite).neighbors("X_joint", n_neighbors=3).leiden(seed=0)
    target = tmp_path / "out.h5mu"
    target.write_text("mine")
    runs = [0]

    def count(done: int, total: int) -> None:
        runs[0] += done == total

    store.sink_h5mu(tmp_path / "count.h5mu", progress=count)
    (tmp_path / "count.h5mu").unlink()
    assert runs[0] >= 3
    for stop_at in range(1, runs[0] + 1):
        seen = [0]

        def stop(
            done: int, total: int, seen: list[int] = seen, stop_at: int = stop_at
        ) -> None:
            seen[0] += done == total
            if seen[0] == stop_at:
                raise ValueError("stopped")

        # The last report may come once the file is in its place, as for sink_h5ad.
        last = stop_at == runs[0]
        with pytest.raises(ValueError, match="stopped"):
            store.sink_h5mu(target, overwrite=True, progress=stop)
        assert [path.name for path in tmp_path.iterdir()] == ["out.h5mu"]
        assert last or target.read_text() == "mine"


def test_a_replaced_store_is_noticed(cite: Path, tmp_path: Path) -> None:
    path = tmp_path / "store.cpx"
    cytoplex.scan(cite).sink_zarr(path)
    store = cytoplex.scan(path)
    collected = store.collect()
    joint = store.with_cells(more=cell_column("score") + 1)
    joint.sink_zarr(tmp_path / "other.cpx")
    path.unlink()
    (tmp_path / "other.cpx").rename(path)
    for atlas in (store, collected):
        _refused(lambda atlas=atlas: atlas.sink_h5mu(tmp_path / "o.h5mu"), "CP-E127")
    assert [found.name for found in tmp_path.iterdir()] == ["store.cpx"]


def test_threads_and_the_limit_change_no_byte(cite: Path, tmp_path: Path) -> None:
    store = cytoplex.scan(cite).neighbors("X_joint", n_neighbors=3)
    with pytest.raises(cytoplex.MemoryLimitError) as raised:
        store.sink_h5mu(tmp_path / "0.h5mu", memory_limit=1000)
    found = re.search(r"at least (\d+) bytes", str(raised.value))
    assert found is not None
    files: list[bytes] = []
    for number, (threads, limit) in enumerate(
        [(1, None), (4, None), (1, int(found[1]))]
    ):
        if number < 2:
            target = tmp_path / f"{number}.h5mu"
            store.sink_h5mu(target, threads=threads, memory_limit=limit)
            files.append(target.read_bytes())
    # The least limit is that of the threads it was asked with.
    store.sink_h5mu(tmp_path / "2.h5mu", memory_limit=int(found[1]))
    files.append((tmp_path / "2.h5mu").read_bytes())
    assert files[0] == files[1] == files[2]


def test_a_modality_too_large_for_the_stream(tmp_path: Path) -> None:
    """More cells times features than int32 holds: written through a store, the same."""
    n_cells, n_features = 50_000, 45_000
    assert n_cells * n_features > 2**31
    rng = np.random.default_rng(3)
    places = rng.choice(n_cells * n_features, 4000, replace=False)
    counts = sparse.csr_matrix(
        (np.ones(4000, np.float32), np.divmod(places, n_features)),
        shape=(n_cells, n_features),
    )
    wide = anndata.AnnData(counts)
    store = _store(tmp_path, wide=wide, rna=_modality(["1", "2"], ["g0", "g1"]))
    _sink(store, tmp_path / "out.h5mu", layer="counts")
    names = {path.name for path in tmp_path.iterdir()}
    assert names == {"in.h5mu", "in.cpx", "out.h5mu"}
    for name in store.modalities:
        alone = store.modality(name).with_default_layer("counts")
        alone.sink_h5ad(tmp_path / f"{name}.h5ad")
        assert _members(tmp_path / "out.h5mu", f"mod/{name}") == _members(
            tmp_path / f"{name}.h5ad"
        )
    mdata, _ = _read(tmp_path / "out.h5mu")
    assert (mdata["wide"].X != counts).nnz == 0


def test_a_cell_table_of_ids_alone(tmp_path: Path) -> None:
    """The store ``sink_modalities`` makes of ordinary atlases has no joint data."""
    parts: dict[str, cytoplex.Atlas] = {}
    for name, cells in (("rna", RNA_CELLS), ("protein", PROTEIN_CELLS)):
        _modality(cells, [f"{name}{n}" for n in range(3)]).write_h5ad(
            tmp_path / f"{name}.h5ad"
        )
        parts[name] = cytoplex.scan(tmp_path / f"{name}.h5ad")
    cytoplex.sink_modalities(parts, tmp_path / "both.cpx", cells="shared")
    _sink(cytoplex.scan(tmp_path / "both.cpx"), tmp_path / "out.h5mu", layer="counts")
    mdata, said = _read(tmp_path / "out.h5mu")
    assert said == []
    assert mdata["rna"].obs_names.tolist() == mdata["protein"].obs_names.tolist()
    assert mdata.obs_names.tolist() == mdata["rna"].obs_names.tolist()
    assert set(pl.Series(mdata.obs_names)) == set(RNA_CELLS) & set(PROTEIN_CELLS)
