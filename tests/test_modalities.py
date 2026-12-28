"""Issues 53 and 54: Python on a store with several modalities (docs/format.md section 2.2).

``scan`` gives the joint level: the cells of all modalities with the columns, embeddings and
graphs they share. ``Atlas.modality(name)`` gives one modality, an ordinary atlas. What needs
a matrix at the joint level is refused with ``CP-E131``, what would write the joint level
without its modalities with ``CP-E133``, and saving it with other cells with ``CP-E134``. No sink replaces a modality or the store it is part
of. Everything is tested for both layouts, one file and a folder.

``convert(modalities=)`` is tested in ``test_convert_modalities.py``, ``sink_modalities`` and
``sink_zarr`` of the joint level in ``test_sink_modalities.py``, the Rust writer is tested in ``crates/cytoplex-store/tests/it/modalities.rs``, and the plans in
``crates/cytoplex-plan/tests/it/modalities.rs``.
"""

import json
import os
import re
import shutil
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Literal, NamedTuple

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import cell_column, col, feature_column
from numpy.typing import NDArray
from polars.testing import assert_frame_equal

N_CELLS = 60
CELLS = [f"cell{number}" for number in range(N_CELLS)]
Call = Callable[[], object]


class Cite(NamedTuple):
    """A store with two modalities and the ordinary stores it was put together from."""

    path: Path
    #: The joint level as an ordinary store, with the matrix of ``rna``.
    joint: Path
    rna: Path
    #: The protein store lacks the first five cells.
    protein: Path

    def plain(self, name: str) -> Path:
        return {"rna": self.rna, "protein": self.protein}[name]


def _convert(
    folder: Path, name: str, cells: list[str], features: list[str], kind: str
) -> Path:
    """The folder store ``name`` of random counts of ``cells`` by ``features``."""
    counts = np.random.default_rng(len(features)).poisson(
        2.0, (len(features), len(cells))
    )
    return _write_mtx(folder, name, cells, features, kind, counts)


def _write_mtx(
    folder: Path,
    name: str,
    cells: list[str],
    features: list[str],
    kind: str,
    counts: NDArray[np.int64],
) -> Path:
    source = folder / f"{name}_mtx"
    source.mkdir()
    rows, columns = counts.nonzero()
    lines = [
        "%%MatrixMarket matrix coordinate integer general",
        f"{len(features)} {len(cells)} {len(rows)}",
        *(
            f"{row + 1} {column + 1} {counts[row, column]}"
            for row, column in zip(rows, columns, strict=True)
        ),
    ]
    (source / "matrix.mtx").write_text("\n".join(lines) + "\n")
    (source / "barcodes.tsv").write_text("\n".join(cells) + "\n")
    (source / "features.tsv").write_text(
        "".join(f"{feature}\t{feature}_symbol\t{kind}\n" for feature in features)
    )
    target = folder / f"{name}.cpx"
    cytoplex.convert(source, target, layer="counts", layout="folder")
    return target


def _assemble(modalities: dict[str, Path], target: Path) -> Path:
    """The folder store ``target`` with the stores ``modalities`` and a joint level that has
    the embedding ``X_totalVI`` and the column ``donor``."""
    bare = target.with_suffix(".bare")
    atlases = {name: cytoplex.scan(store) for name, store in modalities.items()}
    cytoplex.sink_modalities(atlases, bare, cells="all")
    _with_joint_data(cytoplex.scan(bare)).sink_zarr(target, layout="folder")
    bare.unlink()
    return target


def _with_joint_data(atlas: cytoplex.Atlas) -> cytoplex.Atlas:
    noise = np.random.default_rng(0).normal(size=(N_CELLS, 3)).astype(np.float32)
    noise[N_CELLS // 2 :] += 8
    donors = pl.DataFrame({"cell_id": CELLS, "donor": ["a", "b"] * (N_CELLS // 2)})
    return atlas.with_embedding("X_totalVI", noise).join_cells(donors, on="cell_id")


@pytest.fixture(scope="module")
def parts(tmp_path_factory: pytest.TempPathFactory) -> Cite:
    """The folder store ``path`` and its parts, never written to by a test."""
    folder = tmp_path_factory.mktemp("parts")
    genes = [f"G{number}" for number in range(12)]
    proteins = [f"P{number}" for number in range(4)]
    rna = _convert(folder, "rna", CELLS, genes, "Gene Expression")
    protein = _convert(folder, "protein", CELLS[5:], proteins, "Antibody Capture")
    joint = folder / "joint.cpx"
    _with_joint_data(cytoplex.scan(rna)).sink_zarr(joint, layout="folder")
    path = _assemble({"rna": rna, "protein": protein}, folder / "cite.cpx")
    return Cite(path, joint, rna, protein)


@pytest.fixture(params=["file", "folder"])
def cite(request: pytest.FixtureRequest, parts: Cite, tmp_path: Path) -> Iterator[Cite]:
    """``parts`` with its own copy of the store with modalities, in each layout."""
    path = tmp_path / "cite.cpx"
    if request.param == "file":
        cytoplex.pack(parts.path, path)
    else:
        shutil.copytree(parts.path, path)
    yield parts._replace(path=path)


def _files(store: Path) -> dict[str, bytes]:
    if store.is_file():
        return {"": store.read_bytes()}
    return {
        path.relative_to(store).as_posix(): path.read_bytes()
        for path in store.rglob("*")
        if path.is_file()
    }


def _refused(call: Call, code: str) -> str:
    with pytest.raises(cytoplex.CytoplexError) as raised:
        call()
    assert raised.value.code == code, raised.value
    return str(raised.value)


def test_scan_gives_the_joint_level(cite: Cite) -> None:
    store = cytoplex.scan(cite.path)
    assert type(store) is cytoplex.Atlas
    assert store.modalities == ["rna", "protein"]
    assert store.shape == (N_CELLS, 0)
    assert (store.layers, store.embeddings) == ([], ["X_totalVI"])
    schema = store.schema()
    assert schema["modalities"] == [
        {"name": "rna", "same_cells": True},
        {"name": "protein", "same_cells": False},
    ]
    assert (schema["n_cells"], schema["n_features"]) == (N_CELLS, 0)

    joint = cytoplex.scan(cite.joint)
    assert_frame_equal(store.cells.to_polars(), joint.cells.to_polars())
    found, expected = (
        atlas.embedding("X_totalVI").to_numpy() for atlas in (store, joint)
    )
    assert np.array_equal(found, expected)
    assert store.features.to_polars().is_empty()
    assert store.feature_ids().to_list() == []
    assert store.cell_ids().to_list() == CELLS


def test_a_store_with_one_matrix_has_no_modalities(parts: Cite) -> None:
    plain = cytoplex.scan(parts.rna)
    assert plain.modalities == []
    assert plain.schema()["modalities"] == []
    text = _refused(lambda: plain.modality("rna"), "CP-E109")
    assert "no modality named 'rna'" in text


def test_the_display_lists_the_modalities(cite: Cite) -> None:
    store = cytoplex.scan(cite.path)
    text = repr(store)
    assert text.startswith(f"Atlas  {N_CELLS} cells × 2 modalities\n")
    lines = [" ".join(line.split()) for line in text.splitlines()]
    assert "│ ├─ rna the same cells" in lines
    assert "│ └─ protein cells of its own" in lines
    assert "features" not in text
    assert ">modalities</span>" in store._repr_html_()  # pyright: ignore[reportPrivateUsage]
    assert "modalities rna, protein" in store.explain()


@pytest.mark.parametrize("name", ["rna", "protein"])
def test_a_modality_is_an_ordinary_atlas(cite: Cite, name: str) -> None:
    """The same work gives the same result as on the store the modality was made from."""
    atlas = cytoplex.scan(cite.path).modality(name)
    plain = cytoplex.scan(cite.plain(name))
    assert type(atlas) is cytoplex.Atlas
    assert atlas.modalities == []
    assert atlas.shape == plain.shape
    assert atlas.schema() == plain.schema()
    found, expected = (each.layer("counts").to_scipy() for each in (atlas, plain))
    assert (found.toarray() == expected.toarray()).all()

    feature = atlas.feature_ids()[0]

    def analyzed(start: cytoplex.Atlas) -> cytoplex.Atlas:
        return (
            start.filter(cytoplex.qc.total_counts(layer="counts") > 3)
            .normalize_total(1e4, layer="counts")
            .log1p()
            .pca(n_components=2, seed=0)
            .neighbors(n_neighbors=5)
            .leiden(seed=0)
        )

    results = [
        analyzed(start).collect().select("leiden", feature) for start in (atlas, plain)
    ]
    assert_frame_equal(*results)
    # The path a plan names the modality by opens it as well.
    path = cite.path / "modalities" / name
    assert atlas.to_json() == cytoplex.scan(path).to_json()
    # explain() quotes the path, which doubles the backslashes of Windows.
    separator = os.sep.replace("\\", "\\\\")
    assert f"modalities{separator}{name}" in atlas.explain()


def test_each_modality_keeps_its_default_layer(parts: Cite, tmp_path: Path) -> None:
    logged = tmp_path / "logged.cpx"
    plan = cytoplex.scan(parts.rna).log1p(layer="counts")
    plan.sink_zarr(logged, layout="folder")
    stores = {"rna": logged, "protein": parts.protein}
    store = cytoplex.scan(_assemble(stores, tmp_path / "cite.cpx"))
    assert store.default_layer is None
    assert store.modality("rna").default_layer == "log1p"
    assert_frame_equal(store.modality("rna").select("G1"), plan.select("G1"))
    assert store.modality("protein").default_layer is None


def test_modality_refuses_what_it_cannot_give(cite: Cite) -> None:
    store = cytoplex.scan(cite.path)
    for name in ("RNA", "atac", "", "../rna", "rna/layers"):
        with pytest.raises(cytoplex.MissingMemberError) as raised:
            store.modality(name)
        assert raised.value.code == "CP-E132"
        assert f"'{cite.path}'; it has 'rna', 'protein'" in str(raised.value)
    # The steps would be lost.
    for atlas, step in [
        (store.filter(col("donor") == "a"), "filter_cells"),
        (store.neighbors("X_totalVI").leiden(seed=0), "neighbors, leiden"),
        (store.collect().neighbors("X_totalVI"), "neighbors"),
        (store.on(device="cpu"), "on"),
    ]:
        text = _refused(lambda atlas=atlas: atlas.modality("rna"), "CP-E215")
        assert f"has steps ({step})" in text
    # The modality would have cells that the atlas has not.
    filtered = store.filter(col("donor") == "a").collect()
    for atlas in (filtered, filtered.collect()):
        text = _refused(lambda atlas=atlas: atlas.modality("rna"), "CP-E215")
        assert "filter_cells changed the cells" in text


def test_a_modality_after_collect_is_that_of_the_scanned_store(cite: Cite) -> None:
    store = cytoplex.scan(cite.path)
    done = store.neighbors("X_totalVI").leiden(seed=0).collect()
    for atlas in (done, done.umap(seed=0).collect()):
        for name in ("rna", "protein"):
            found = atlas.modality(name)
            assert found.to_json() == store.modality(name).to_json()
            assert_frame_equal(
                found.cells.to_polars(), store.modality(name).cells.to_polars()
            )
        with pytest.raises(cytoplex.MissingMemberError, match="CP-E132"):
            atlas.modality("atac")


def _without_steps(atlas: cytoplex.Atlas) -> cytoplex.Atlas:
    return atlas


def _filtered(atlas: cytoplex.Atlas) -> cytoplex.Atlas:
    return atlas.filter(col("donor") == "a")


def _collected(atlas: cytoplex.Atlas) -> cytoplex.Atlas:
    return atlas.collect().filter(col("donor") == "a").collect()


STATES = pytest.mark.parametrize("state", [_without_steps, _filtered, _collected])


@STATES
def test_what_needs_a_matrix_lists_the_modalities(
    cite: Cite, state: Callable[[cytoplex.Atlas], cytoplex.Atlas]
) -> None:
    atlas = state(cytoplex.scan(cite.path))
    calls: list[Call] = [
        lambda: atlas.layer("counts"),
        lambda: atlas.with_default_layer("counts"),
        lambda: atlas.normalize_total(1e4),
        lambda: atlas.normalize_total(1e4, layer="counts"),
        lambda: atlas.log1p(),
        lambda: atlas.log1p(layer="counts"),
        lambda: atlas.scale(),
        lambda: atlas.tfidf(layer="counts"),
        lambda: atlas.normalize_clr(layer="counts"),
        lambda: atlas.normalize_dsb(
            pl.DataFrame({"feature_id": ["a"], "mean": [1.0], "std": [1.0]}),
            layer="counts",
        ),
        lambda: atlas.dsb_background(None, layer="counts"),
        lambda: atlas.highly_variable_genes(n_top_genes=2),
        lambda: atlas.pca(n_components=2, seed=0),
        lambda: atlas.lsi(n_components=2, seed=0),
        lambda: atlas.normalize_pearson_residuals(layer="counts"),
        lambda: atlas.regress_out(["donor"]),
        lambda: atlas.downsample_counts(10, layer="counts", seed=0),
        lambda: atlas.scrublet(layer="counts", seed=0),
        lambda: atlas.aggregate("donor", layer="counts"),
        lambda: atlas.rank_genes_groups("donor"),
        lambda: atlas.score_genes(["G1"], into="score", seed=0),
        lambda: atlas.ambient_profile(layer="counts"),
        lambda: atlas.transfer_labels(cite.joint, "donor"),
        lambda: atlas.select_features(["G1"]),
        lambda: atlas.select_features(["G1_symbol"], by="symbol"),
        lambda: atlas.select(gene=col("G1", layer="counts")),
        lambda: atlas.filter(cytoplex.qc.total_counts(layer="counts") > 1),
        lambda: atlas.with_cells(n=cytoplex.qc.features_detected(layer="counts")),
        lambda: atlas.pull(col("G1", layer="counts")),
        lambda: atlas.pull_features(["cell1"], layer="counts"),
    ]
    for number, call in enumerate(calls):
        text = _refused(call, "CP-E131")
        assert "'rna', 'protein'" in text, number
        # Never the temporary store of `collect()`.
        assert str(cite.path) in text, number
        assert "modality('rna')" in text, number


def test_a_gene_name_at_the_joint_level_says_where_genes_are(cite: Cite) -> None:
    store = cytoplex.scan(cite.path)
    calls: list[Call] = [
        lambda: store.select("G1"),
        lambda: store.filter(col("G1") > 0),
        lambda: store.filter(cell_column("n_counts") > 0),
        lambda: store.filter(feature_column("symbol") == "G1"),
    ]
    for call in calls:
        assert "'rna', 'protein'" in _refused(call, "CP-E210")


def test_joint_work_needs_no_matrix(cite: Cite) -> None:
    """Every result is that of the same work on an ordinary store with the same cells."""

    def clustered(start: cytoplex.Atlas) -> cytoplex.Atlas:
        return (
            start.filter(col("donor").is_in(["a", "b"]))
            .neighbors("X_totalVI", n_neighbors=5)
            .leiden(seed=0)
            .umap(seed=0)
        )

    plan = clustered(cytoplex.scan(cite.path))
    plain = clustered(cytoplex.scan(cite.joint))
    done = plan.collect()
    assert_frame_equal(plan.cells.to_polars(), plain.cells.to_polars())
    assert_frame_equal(done.cells.to_polars(), plain.cells.to_polars())
    assert done.cells.to_polars()["leiden"].n_unique() > 1
    assert done.modalities == ["rna", "protein"]
    assert "2 modalities" in repr(done)
    found, expected = (
        atlas.embedding("X_umap").to_numpy() for atlas in (done, plain.collect())
    )
    assert np.array_equal(found, expected)
    assert_frame_equal(done.select("donor", "leiden"), plain.select("donor", "leiden"))
    sampled = (atlas.sample(n=7, seed=1).cells.to_polars() for atlas in (done, plain))
    assert_frame_equal(*sampled)
    chosen = cytoplex.scan(cite.path).take_cells(["cell9", "cell2"])
    assert chosen.collect().cell_ids().to_list() == ["cell2", "cell9"]


def test_joint_labels_move_to_a_modality(cite: Cite) -> None:
    """The way to use a joint clustering on the genes."""
    store = cytoplex.scan(cite.path)
    joint = store.neighbors("X_totalVI", n_neighbors=5).leiden(seed=0).cells.to_polars()
    protein = store.modality("protein").join_cells(
        joint.select("cell_id", "leiden"), on="cell_id"
    )
    labels = protein.select("leiden")
    assert labels.height == N_CELLS - 5
    expected = labels.select("cell_id").join(
        joint.select("cell_id", "leiden"), on="cell_id", how="left"
    )
    assert_frame_equal(labels, expected)


@STATES
def test_nothing_writes_the_joint_level_without_its_modalities(
    cite: Cite, tmp_path: Path, state: Callable[[cytoplex.Atlas], cytoplex.Atlas]
) -> None:
    atlas = state(cytoplex.scan(cite.path))
    before = _files(cite.path)
    # As it is, from its plan JSON, and collected once more.
    for number, each in enumerate(
        (atlas, cytoplex.from_json(atlas.to_json()), atlas.collect())
    ):
        assert each.modalities == ["rna", "protein"]
        text = _refused(
            lambda each=each: each.sink_h5ad(tmp_path / "out.h5ad"), "CP-E133"
        )
        assert "'rna', 'protein'" in text
        assert str(cite.path) in text
        for layout in ("file", "folder"):
            target = tmp_path / f"{layout}{number}.cpx"

            def sink(
                path: Path = target,
                each: cytoplex.Atlas = each,
                layout: Literal["file", "folder"] = layout,
            ) -> None:
                each.sink_zarr(path, overwrite=True, layout=layout)

            if state is _without_steps:
                _refused(lambda sink=sink: sink(cite.path), "CP-E118")
                sink()
                assert cytoplex.scan(target).modalities == ["rna", "protein"]
                continue
            text = _refused(sink, "CP-E134")
            assert "'rna', 'protein'" in text
            assert str(cite.path) in text
            assert "sink_modalities" in text
            assert not target.exists()
    assert not (tmp_path / "out.h5ad").exists()
    assert _files(cite.path) == before


def test_to_anndata_refuses_the_joint_level(cite: Cite) -> None:
    pytest.importorskip("anndata")
    store = cytoplex.scan(cite.path)
    _refused(store.to_anndata, "CP-E133")
    adata = store.modality("protein").with_default_layer("counts").to_anndata()
    assert adata.shape == (N_CELLS - 5, 4)


@STATES
@pytest.mark.parametrize("method", ["sink_zarr", "sink_h5ad"])
def test_a_plan_json_ending_in_a_sink_keeps_the_modalities_too(
    cite: Cite,
    tmp_path: Path,
    state: Callable[[cytoplex.Atlas], cytoplex.Atlas],
    method: str,
) -> None:
    target = tmp_path / "out"
    plan = json.loads(state(cytoplex.scan(cite.path)).to_json())
    last = len(plan["nodes"]) - 1
    sink = {"method": method, "path": str(target)}
    plan["nodes"].append({"id": last + 1, "input": last, "step": sink})
    loaded = cytoplex.from_json(json.dumps(plan))
    execute = loaded._execute  # pyright: ignore[reportPrivateUsage]
    if method == "sink_zarr" and state is _without_steps:
        execute()
        assert cytoplex.scan(target).modalities == ["rna", "protein"]
        return
    text = _refused(execute, "CP-E133" if method == "sink_h5ad" else "CP-E134")
    assert method in text
    assert not target.exists()


def test_plan_json_round_trips(cite: Cite) -> None:
    store = cytoplex.scan(cite.path)
    rna = store.modality("rna").log1p(layer="counts")
    joint = store.neighbors("X_totalVI", n_neighbors=5).leiden(seed=0)
    for plan in (store, joint, rna):
        text = plan.to_json()
        loaded = cytoplex.from_json(text)
        assert loaded.to_json() == text
        assert loaded.modalities == plan.modalities
        assert_frame_equal(loaded.cells.to_polars(), plan.cells.to_polars())
    assert_frame_equal(cytoplex.from_json(rna.to_json()).select("G1"), rna.select("G1"))
    # The scan names the modality by its path, in one file as in a folder.
    source = json.loads(rna.to_json())["nodes"][0]["step"]["source"]
    assert Path(source) == cite.path / "modalities" / "rna"


@pytest.mark.parametrize("layout", ["file", "folder"])
def test_a_store_written_from_a_modality_records_it(
    cite: Cite, tmp_path: Path, layout: str
) -> None:
    target = tmp_path / "rna_log.cpx"
    plan = cytoplex.scan(cite.path).modality("rna").log1p(layer="counts")
    plan.sink_zarr(target, layout="file" if layout == "file" else "folder")
    written = cytoplex.scan(target)
    assert written.modalities == []
    assert_frame_equal(written.select("G1"), plan.select("G1"))
    replayed = written.provenance()
    source = json.loads(replayed.to_json())["nodes"][0]["step"]["source"]
    assert Path(source) == cite.path / "modalities" / "rna"
    assert_frame_equal(replayed.select("G1"), plan.select("G1"))


def test_a_changed_store_is_noticed(cite: Cite, parts: Cite, tmp_path: Path) -> None:
    """A plan on a modality belongs to the whole store it was scanned from."""
    store = cytoplex.scan(cite.path)
    rna = store.modality("rna")
    other = _assemble(
        {"rna": parts.protein, "protein": parts.rna}, tmp_path / "other.cpx"
    )
    if cite.path.is_file():
        cite.path.unlink()
        cytoplex.pack(other, cite.path)
    else:
        shutil.rmtree(cite.path)
        shutil.move(other, cite.path)
    _refused(lambda: rna.log1p(layer="counts").select("G1"), "CP-E127")
    _refused(lambda: store.cells.to_polars(), "CP-E127")
    _refused(lambda: store.modality("rna"), "CP-E127")


def test_a_plan_saved_before_the_store_changed_is_refused(
    cite: Cite, tmp_path: Path
) -> None:
    store = tmp_path / "plain.cpx"
    shutil.copytree(cite.rna, store)
    text = cytoplex.scan(store).to_json()
    shutil.rmtree(store)
    shutil.move(cite.path, store)
    _refused(lambda: cytoplex.from_json(text).cells.to_polars(), "CP-E127")


def test_no_sink_replaces_a_modality_or_its_store(cite: Cite, tmp_path: Path) -> None:
    before = _files(cite.path)
    rna = cytoplex.scan(cite.path).modality("rna")
    plain = cytoplex.scan(cite.rna)
    collected = rna.collect()
    aggregated = rna.aggregate("cell_id", layer="counts")
    protein = cite.path / "modalities" / "protein"
    link = tmp_path / "link.cpx"
    link.symlink_to(cite.path)
    cases: list[tuple[cytoplex.Atlas, Path]] = [
        # The store holds what the plan reads, also under another name and when the plan
        # reads a copy of it by now.
        (rna, cite.path),
        (rna, link),
        (rna, cite.path / "modalities" / "rna"),
        (rna, cite.path / "out.cpx"),
        (collected, cite.path),
        (collected.collect(), cite.path),
        (aggregated, cite.path),
        (cytoplex.from_json(rna.to_json()), cite.path),
        (cytoplex.scan(link).modality("rna"), cite.path),
        # A modality is only written with its whole store.
        (rna, protein),
        (plain, protein),
        (plain, cite.path / "modalities" / "atac"),
    ]
    for number, (atlas, target) in enumerate(cases):
        for layout in ("file", "folder"):
            _refused(
                lambda atlas=atlas, target=target, layout=layout: atlas.sink_zarr(
                    target, overwrite=True, layout=layout
                ),
                "CP-E118",
            )
            assert _files(cite.path) == before, number
    for target in (cite.path, link, cite.path / "modalities" / "rna.h5ad"):
        for atlas in (rna, collected):
            _refused(
                lambda atlas=atlas, target=target: atlas.with_default_layer(
                    "counts"
                ).sink_h5ad(target, overwrite=True),
                "CP-E123",
            )
    _refused(
        lambda: cytoplex.concat(
            [cite.path / "modalities" / "rna", cite.rna],
            cite.path,
            keys=["one", "two"],
            overwrite=True,
        ),
        "CP-E118",
    )
    assert _files(cite.path) == before
    # A plan on another store may still replace it when asked.
    plain.sink_zarr(cite.path, overwrite=True)
    assert cytoplex.scan(cite.path).modalities == []


def test_pack_and_concat_keep_out_of_the_store_of_a_modality(
    cite: Cite, tmp_path: Path
) -> None:
    before = _files(cite.path)
    rna = cite.path / "modalities" / "rna"
    for target in (cite.path / "inside.cpx", cite.path, cite.path / "modalities"):
        calls: list[Call] = [
            lambda target=target: cytoplex.concat(
                [rna, cite.protein], target, keys=["one", "two"], overwrite=True
            ),
        ]
        if cite.path.is_dir():
            calls.append(
                lambda target=target: cytoplex.pack(rna, target, overwrite=True)
            )
        for call in calls:
            _refused(call, "CP-E118")
            assert _files(cite.path) == before


def test_a_linked_modality_is_part_of_its_store(parts: Cite, tmp_path: Path) -> None:
    path = tmp_path / "cite.cpx"
    shutil.copytree(parts.path, path)
    elsewhere = tmp_path / "elsewhere"
    shutil.move(path / "modalities" / "rna", elsewhere)
    (path / "modalities" / "rna").symlink_to(elsewhere)
    before = _files(path)
    rna = cytoplex.scan(path).modality("rna")
    for target in (path, elsewhere):
        _refused(lambda target=target: rna.sink_zarr(target, overwrite=True), "CP-E118")
    assert _files(path) == before


def test_a_reference_is_a_modality_not_the_joint_level(cite: Cite) -> None:
    query = cytoplex.scan(cite.rna)
    text = _refused(
        lambda: query.transfer_labels(cite.path, "donor", layer="counts"), "CP-E131"
    )
    assert "'rna', 'protein'" in text


def test_what_needs_an_ordinary_store_still_refuses_the_joint_level(
    cite: Cite, tmp_path: Path
) -> None:
    target = tmp_path / "out.cpx"
    text = _refused(lambda: cytoplex.concat([cite.path, cite.rna], target), "CP-E131")
    assert "'rna', 'protein'" in text
    assert not target.exists()


def test_two_modalities_concatenate_like_stores(cite: Cite, tmp_path: Path) -> None:
    """`concat` takes the path of a modality, in one file too."""
    target = tmp_path / "both.cpx"
    rna = cite.path / "modalities" / "rna"
    cytoplex.concat(
        [rna, cite.rna], target, keys=["one", "two"], on_duplicate_ids="suffix"
    )
    assert cytoplex.scan(target).shape == (2 * N_CELLS, 12)


def _raw_proteins(cite: Cite, target: Path) -> None:
    """A store whose modality ``protein`` is a raw matrix: the droplets of ``cite`` and 200 empty
    ones of about 40 counts."""
    folder = target.absolute().parent / "raw"
    folder.mkdir()
    proteins = cytoplex.scan(cite.protein).features.to_polars()["feature_id"].to_list()
    droplets = [f"empty{index}" for index in range(200)]
    counts = np.random.default_rng(1).poisson(10.0, (4, 200))
    empty = _write_mtx(folder, "empty", droplets, proteins, "Antibody Capture", counts)
    cytoplex.concat([cite.protein, empty], folder / "all.cpx")
    raw = cytoplex.scan(folder / "all.cpx")
    atlases = {"rna": cytoplex.scan(cite.rna), "protein": raw}
    cytoplex.sink_modalities(atlases, target, cells="all")


def _two_samples(cite: Cite) -> None:
    """The stores ``s1.cpx``, which is ``cite``, and ``s2.cpx`` with other cells."""
    folder = cite.path.parent / "second"
    folder.mkdir()
    atlases = {"rna": cytoplex.scan(cite.rna), "protein": cytoplex.scan(cite.protein)}
    cytoplex.sink_modalities(atlases, "s1.cpx", cells="all")
    cells = [f"other{number}" for number in range(20)]
    for name, features in (("rna", 12), ("protein", 4)):
        letter = {"rna": "G", "protein": "P"}[name]
        ids = [f"{letter}{number}" for number in range(features)]
        store = _convert(folder, name, cells, ids, "any")
        atlases[name] = cytoplex.scan(store)
    cytoplex.sink_modalities(atlases, "s2.cpx", cells="shared")


def test_the_guide_runs_as_written(cite: Cite, monkeypatch: pytest.MonkeyPatch) -> None:
    # The two sections on 10x files are tested in test_convert_modalities.py, the one on MuData
    # files in test_convert_h5mu.py.
    page = Path(__file__).resolve().parents[1] / "docs" / "guide" / "modalities.md"
    sections = page.read_text(encoding="utf-8").split("\n## ")
    others = ("Make one from a", "Split an atlas loaded as one matrix")
    text = "".join(each for each in sections if not each.startswith(others))
    snippets = re.findall(r"^```python\n(.*?)^```", text, re.DOTALL | re.MULTILINE)
    assert len(snippets) == 12
    monkeypatch.chdir(cite.path.parent)
    _two_samples(cite)
    _raw_proteins(cite, Path("raw.cpx"))
    names: dict[str, object] = {}
    for snippet in snippets:
        exec(compile(snippet, str(page), "exec"), names)  # noqa: S102
    assert cytoplex.scan("rna.cpx").shape == (N_CELLS, 12)
    assert cytoplex.scan("protein.cpx").layers == ["clr", "counts"]
    normalized = cytoplex.scan("protein_dsb.cpx")
    assert (normalized.shape, normalized.layers) == (
        (N_CELLS - 5, 4),
        ["counts", "dsb"],
    )
    samples = cytoplex.scan("samples.cpx")
    assert samples.modality("rna").shape == (N_CELLS + 20, 12)
    assert samples.modality("protein").shape == (N_CELLS - 5 + 20, 4)
    assert cytoplex.scan("joint.cpx").modalities == ["rna", "protein"]
    weighted = cytoplex.scan("weighted.cpx")
    assert weighted.modalities == ["rna", "protein"]
    assert "shared_neighbors" in weighted.graphs
    assert Path("clean.h5mu").read_bytes().startswith(b"MuData")
    clean = cytoplex.scan("clean.cpx")
    assert 0 < clean.shape[0] < N_CELLS
    assert clean.embeddings == ["X_totalVI"]
