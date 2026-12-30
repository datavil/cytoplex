"""Issue #2: a ``memory_limit`` bounds what a call adds to the process's memory.

Done when: the memory a terminal adds in a fresh process (its peak resident memory during
the call minus the resident memory when the call began) stays at or below any limit the
terminal accepts, and a limit that cannot hold raises ``CP-E401`` before anything is read.

Each case runs this file as a script in a process of its own: it imports what the terminal
needs, notes its resident memory, calls the terminal with the limit and reports its peak
and a digest of what it got. A busy machine does not raise that peak, which depends only
on what the process itself touched. The peak is read on Linux (``VmHWM``) and macOS
(``ru_maxrss``); elsewhere those tests skip.

The limits are found, not written down: each terminal says in ``CP-E401`` what it needs at
least, and the case gives it that plus room for blocks of a few hundred cells. The store's
first cells are three times as full as the others, so a limit sized for the mean block
would not hold.

Does not: cover the Rust executor without Python, or every store shape
(``crates/cytoplex-exec/tests/memory_limit.rs``), the model's numbers
(``crates/cytoplex-plan/tests/it/estimate.rs``), or groups only a run can count.
"""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import Atlas
from fixtures.celltypist_models import model_bytes

# pandas, scipy and anndata ship without complete type information; strict pyright
# sees their members as unknown.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false
anndata = pytest.importorskip("anndata")
pandas = pytest.importorskip("pandas")
scipy_sparse = pytest.importorskip("scipy.sparse")

N_CELLS = 40_000
N_FEATURES = 2_000
# The first cell block (4096 cells) is three times as full as the others.
N_FULL = 4_096
# Room on top of the least a terminal needs: for blocks of some hundred cells, so that a
# case takes seconds (at the least, every block is 64 cells).
ROOM = 60_000_000

TERMINALS = [
    "sink_zarr",
    "sink_h5ad",
    "collect",
    "to_anndata",
    "to_scipy",
    "to_batches",
    "to_shuffled_batches",
    "to_dense",
    "to_numpy",
    "graph",
    "to_polars",
    "pull",
    "count_cells",
    "aggregate",
    "residual_genes",
    "residual_pca",
    "tfidf_lsi",
    "clr",
    "dsb",
    "gene_scores",
    "transferred_labels",
    "sample_downsample",
    "cell_types",
    "ambient",
    "velocity",
]
# The most a whole layer may add when read, in sizes of the matrix returned. Unsorted rows
# are read and sorted in the matrix itself (1.0). Beside it are the ``float64`` values of
# one part, 8 MiB or 0.11, and what the process adds for any file, 0.05 to 0.1 ("h5ad").
# That is 1.2; the allocator may keep the freed values of some parts, and 1.8 has room for
# five (measured 1.31 to 1.36). Holding the matrix twice, 2.0 and more, fails, as did rows
# copied out of the importer's builder, 2.0 to 2.2.
LAYER_PEAK = {"store": 2.0, "h5ad": 1.5, "unsorted": 1.8, "zarr": 2.2}
# A sink of a store as it is, its embedding and graph included: nothing but the writer.
COPIES = ["copy_zarr", "copy_h5ad", "copy_h5mu"]


def _plan(store: Path) -> Atlas:
    """``normalize_total`` then ``log1p``, as most workflows begin."""
    return (
        cytoplex.scan(str(store))
        .with_default_layer("counts")
        .normalize_total(1e4, into="normalized")
        .log1p(layer="normalized", into="log1p")
    )


def _digest(*parts: Any) -> str:
    digest = hashlib.sha256()
    for part in parts:
        digest.update(np.ascontiguousarray(part).tobytes())
    return digest.hexdigest()


def _files_digest(root: Path) -> str:
    """Every file under `root` but the provenance, which says when the run was."""
    digest = hashlib.sha256()
    files = sorted(path for path in root.rglob("*") if path.is_file())
    assert len(files) > 10
    for path in files:
        if path.name != "provenance.json":
            digest.update(str(path.relative_to(root)).encode())
            digest.update(path.read_bytes())
    return digest.hexdigest()


def _anndata_digest(adata: Any) -> str:
    # A member named None is `X`, in anndata releases that list it.
    names = sorted(name for name in adata.layers if name is not None)
    matrices = [adata.layers[name] for name in names]
    if adata.X is not None:
        matrices.append(adata.X)
    assert matrices
    arrays = [
        array
        for matrix in matrices
        for array in (matrix.indptr, matrix.indices, matrix.data)
    ]
    return _digest(*arrays, adata.obs_names.to_numpy().astype("S"))


def _call(
    store: Path, terminal: str, target: Path, **run: Any
) -> Callable[[], Callable[[], str]]:
    """The call of `terminal`, which returns how to digest what it gave."""
    # A store with modalities has no layer to plan on.
    joint = terminal == "copy_h5mu"
    plan = cytoplex.scan(str(store)) if joint else _plan(store)

    def sink_zarr() -> Callable[[], str]:
        plan.sink_zarr(target, **run, layout="folder")
        return lambda: _files_digest(target)

    def sink_h5ad() -> Callable[[], str]:
        plan.sink_h5ad(target, **run)
        return lambda: _anndata_digest(anndata.read_h5ad(target))

    def collect() -> Callable[[], str]:
        atlas = plan.collect(**run)
        matrix = atlas.layer("log1p")
        return lambda: _digest(matrix.to_scipy().data, matrix.to_scipy().indices)

    def to_anndata() -> Callable[[], str]:
        adata = plan.to_anndata(**run)
        return lambda: _anndata_digest(adata)

    def to_scipy() -> Callable[[], str]:
        matrix = plan.layer("log1p").to_scipy(**run)
        return lambda: _digest(matrix.indptr, matrix.indices, matrix.data)

    def to_batches() -> Callable[[], str]:
        digest = hashlib.sha256()
        for batch in plan.layer("log1p").to_batches(n_cells=1_000, **run):
            for array in (batch.indptr, batch.indices, batch.data):
                digest.update(array.tobytes())
        return digest.hexdigest

    def stored_batches(n_cells: int = 100) -> Callable[[], str]:
        digest = hashlib.sha256()
        for batch in (
            cytoplex.scan(str(store)).layer("counts").to_batches(n_cells=n_cells, **run)
        ):
            digest.update(batch.data.tobytes())
        return digest.hexdigest

    def wide_batches() -> Callable[[], str]:
        return stored_batches(5_000)

    def to_shuffled_batches() -> Callable[[], str]:
        digest = hashlib.sha256()
        for batch, rows in plan.layer("log1p").to_shuffled_batches(
            n_cells=1_000, seed=0, mix_blocks=4, **run
        ):
            for array in (batch.indptr, batch.indices, batch.data, rows):
                digest.update(array.tobytes())
        return digest.hexdigest

    def to_dense() -> Callable[[], str]:
        array = plan.layer("log1p").to_dense(max_bytes=10**9, **run)
        return lambda: _digest(array)

    def to_numpy() -> Callable[[], str]:
        atlas = plan.pca(layer="log1p", into="X_pca", n_components=10, seed=0)
        array = atlas.embedding("X_pca").to_numpy(**run)
        return lambda: _digest(array)

    def wide_pca() -> Callable[[], str]:
        atlas = cytoplex.scan(str(store)).with_default_layer("counts")
        atlas = atlas.pca(features=None, into="X_pca", seed=0)
        array = atlas.embedding("X_pca").to_numpy(**run)
        return lambda: _digest(array)

    def residual_genes() -> Callable[[], str]:
        atlas = cytoplex.scan(str(store)).highly_variable_genes(
            layer="counts", flavor="pearson_residuals", n_top_genes=300
        )
        frame = atlas.features.to_polars(**run)
        return lambda: _digest(frame["residual_variances"].to_numpy())

    def residual_pca() -> Callable[[], str]:
        atlas = cytoplex.scan(str(store)).normalize_pearson_residuals(layer="counts")
        atlas = atlas.pca(n_components=10, seed=0)
        array = atlas.embedding("X_pca").to_numpy(**run)
        return lambda: _digest(array)

    def tfidf_lsi() -> Callable[[], str]:
        atlas = cytoplex.scan(str(store)).tfidf(layer="counts")
        array = atlas.lsi(n_components=10, seed=0).embedding("X_lsi").to_numpy(**run)
        return lambda: _digest(array)

    def clr() -> Callable[[], str]:
        atlas = cytoplex.scan(str(store)).normalize_clr(layer="counts")
        atlas = atlas.normalize_clr(layer="counts", into="other", per="feature")
        frame = atlas.with_cells(
            cell=cytoplex.qc.total_counts(layer="clr"),
            feature=cytoplex.qc.total_counts(layer="other"),
        ).select("cell", "feature", **run)
        return lambda: _digest(frame.drop("cell_id").to_numpy())

    def dsb() -> Callable[[], str]:
        # Few features, as proteins are: the layer is dense.
        ids = plan.features.to_polars()["feature_id"].to_list()[:150]
        atlas = cytoplex.scan(str(store)).select_features(ids)
        background = pl.DataFrame({"feature_id": ids}).with_columns(mean=2.4, std=0.3)
        atlas = atlas.normalize_dsb(
            background, isotype_controls=ids[:2], layer="counts"
        )
        frame = atlas.with_cells(
            total=cytoplex.qc.total_counts(layer="dsb"),
        ).select("total", **run)
        return lambda: _digest(frame.drop("cell_id").to_numpy())

    def gene_scores() -> Callable[[], str]:
        ids = plan.features.to_polars()["feature_id"].to_list()
        network = pl.DataFrame({"source": ["a"] * 40, "target": ids[:40]})
        atlas = plan.score_genes(ids[:20], n_bins=5, seed=0).score_gene_sets(network)
        atlas = atlas.score_gene_sets(network, method="aucell")
        scores = atlas.select("score", "ulm_a", "aucell_a", **run)
        return lambda: _digest(scores.drop("cell_id").to_numpy())

    def sample_downsample() -> Callable[[], str]:
        atlas = cytoplex.scan(str(store)).sample(1_000, by="group", seed=0)
        atlas = atlas.downsample_counts(total_counts=10**7, seed=0, layer="counts")
        frame = atlas.with_cells(
            total=cytoplex.qc.total_counts(layer="downsampled")
        ).cells.to_polars(**run)
        return lambda: _digest(frame["total"].to_numpy())

    def cell_types() -> Callable[[], str]:
        ids = plan.features.to_polars()["feature_id"].to_list()
        rng = np.random.default_rng(0)
        path = store.parent / "model.pkl"
        names = [f"type {index}" for index in range(30)]
        weights = rng.normal(size=(30, len(ids)))
        path.write_bytes(model_bytes(names, ids, weights, np.zeros(30)))
        atlas = plan.annotate_cell_types(path, clusters="group", scores="decision")
        scores = atlas.select("majority_voting", "conf_score", *names, **run)
        labels = scores["majority_voting"].cast(pl.String).to_list()
        numbers = scores.drop("cell_id", "majority_voting").to_numpy()
        return lambda: _digest(np.array(labels), numbers)

    def transferred_labels() -> Callable[[], str]:
        # Scaled, so the reference's layer is read once through.
        atlas = plan.transfer_labels(
            store.parent / "reference.cpx", "group", into="type"
        )
        frame = atlas.select("type", "type_confidence", **run)
        labels = frame["type"].cast(pl.String).to_list()
        return lambda: _digest(np.array(labels), frame["type_confidence"].to_numpy())

    def ambient() -> Callable[[], str]:
        ids = plan.features.to_polars()["feature_id"]
        profile = pl.DataFrame({"feature_id": ids, "counts": range(1, len(ids) + 1)})
        atlas = cytoplex.scan(store).remove_ambient(
            profile, clusters="group", contamination=0.1, layer="counts"
        )
        matrix = atlas.layer("corrected").to_scipy(**run)
        return lambda: _digest(matrix.data)

    def velocity() -> Callable[[], str]:
        # On all features the moments are dense; the graph of one group keeps it short.
        atlas = plan.normalize_total(layer="counts", into="spliced")
        atlas = atlas.normalize_total(1e3, layer="counts", into="unspliced")
        atlas = atlas.pca(layer="log1p", into="X_pca", n_components=5, seed=0)
        atlas = atlas.filter(cytoplex.cell_column("group") == "g0")
        atlas = atlas.neighbors("X_pca", n_neighbors=5).velocity_moments().velocity()
        total = cytoplex.qc.total_counts(layer="velocity")
        frame = atlas.with_cells(total=total).cells.to_polars(**run)
        return lambda: _digest(frame["total"].to_numpy())

    def graph() -> Callable[[], str]:
        atlas = plan.pca(layer="log1p", into="X_pca", n_components=5, seed=0)
        atlas = atlas.filter(cytoplex.cell_column("group") == "g0")
        matrix = (
            atlas.neighbors("X_pca", n_neighbors=5)
            .graph("connectivities")
            .to_scipy(**run)
        )
        return lambda: _digest(matrix.indptr, matrix.indices, matrix.data)

    def to_polars() -> Callable[[], str]:
        total = cytoplex.qc.total_counts(layer="log1p")
        frame = plan.with_cells(total=total).cells.to_polars(**run)
        return lambda: _digest(frame["total"].to_numpy())

    def genes() -> Callable[[], str]:
        atlas = cytoplex.scan(str(store)).highly_variable_genes(
            layer="counts", flavor="seurat_v3", n_top_genes=2_000
        )
        frame = atlas.features.to_polars(**run)
        return lambda: _digest(frame["variances_norm"].to_numpy())

    def pull() -> Callable[[], str]:
        series = plan.pull("log1p:G7", **run)
        return lambda: _digest(series.to_numpy())

    def count_cells() -> Callable[[], str]:
        counted = cytoplex.qc.total_counts(layer="counts") > 5_000
        count = plan.filter(counted).count_cells(**run)
        return lambda: _digest(np.array([count]))

    def aggregate() -> Callable[[], str]:
        groups = cytoplex.scan(str(store)).aggregate("group", layer="counts")
        matrix = groups.log1p(into="log1p").layer("log1p").to_scipy(**run)
        return lambda: _digest(matrix.indptr, matrix.indices, matrix.data)

    def copy_zarr() -> Callable[[], str]:
        cytoplex.scan(str(store)).sink_zarr(target, **run, layout="folder")
        return lambda: _files_digest(target)

    def copy_h5ad() -> Callable[[], str]:
        cytoplex.scan(str(store)).sink_h5ad(target, **run)
        return lambda: _anndata_digest(anndata.read_h5ad(target))

    def copy_h5mu() -> Callable[[], str]:
        plan.sink_h5mu(target, **run)
        return lambda: _digest(np.fromfile(target, np.uint8))

    def stored_layer() -> Callable[[], str]:
        matrix = cytoplex.scan(str(store)).layer("counts").to_scipy(**run)
        return lambda: _digest(matrix.indptr, matrix.indices, matrix.data)

    calls = [
        stored_layer,
        sink_zarr,
        sink_h5ad,
        collect,
        to_anndata,
        to_scipy,
        to_batches,
        stored_batches,
        wide_batches,
        to_shuffled_batches,
        to_dense,
        to_numpy,
        wide_pca,
        residual_genes,
        residual_pca,
        tfidf_lsi,
        clr,
        dsb,
        gene_scores,
        sample_downsample,
        cell_types,
        transferred_labels,
        ambient,
        velocity,
        graph,
        to_polars,
        genes,
        pull,
        count_cells,
        aggregate,
        copy_zarr,
        copy_h5ad,
        copy_h5mu,
    ]
    return next(call for call in calls if call.__name__ == terminal)


def _needed(store: Path, terminal: str, target: Path, **run: Any) -> int:
    """The least limit `terminal` says it accepts."""
    with pytest.raises(cytoplex.MemoryLimitError) as raised:
        _call(store, terminal, target, memory_limit=1, **run)()
    assert raised.value.code == "CP-E401"
    assert raised.value.fields["limit_bytes"] == 1
    needed = raised.value.fields["required_bytes"]
    assert isinstance(needed, int)
    return needed


def _write(
    target: Path,
    n_cells: int,
    n_full: int,
    n_features: int = N_FEATURES,
    *,
    growing: bool = False,
) -> None:
    """`n_cells` cells of 200 entries, the first `n_full` of 600, as a store, or, if
    `growing`, of 700 in the first cells up to 2,800 in the last, as a store and the file it
    is converted from."""
    generator = np.random.default_rng(2)
    blocks = []
    step = 250 if growing else N_FULL
    for first in range(0, n_cells, step):
        rows = min(step, n_cells - first)
        per_cell = 600 if first < n_full else 200
        if growing:
            per_cell = 700 + 2_100 * first // n_cells
        stripe = n_features // per_cell
        indices = (
            generator.integers(0, stripe, size=(rows, per_cell))
            + np.arange(per_cell) * stripe
        )
        data = generator.integers(1, 50, size=rows * per_cell).astype(np.float32)
        indptr = np.arange(rows + 1) * per_cell
        blocks.append(
            scipy_sparse.csr_matrix(
                (data, indices.ravel().astype(np.int32), indptr), (rows, n_features)
            )
        )
    cells = pandas.DataFrame(
        {"group": pandas.Categorical([f"g{cell % 20}" for cell in range(n_cells)])},
        index=[f"c{cell}" for cell in range(n_cells)],
    )
    features = pandas.DataFrame(index=[f"G{feature}" for feature in range(n_features)])
    source = target.with_suffix(".source.h5ad")
    adata = anndata.AnnData(
        scipy_sparse.vstack(blocks, format="csr"), obs=cells, var=features
    )
    adata.write_h5ad(source)
    cytoplex.convert(source, target, layer="counts", layout="folder")
    if not growing:
        source.unlink()


@pytest.fixture(scope="module")
def store(tmp_path_factory: pytest.TempPathFactory) -> Path:
    target = tmp_path_factory.mktemp("memory_limit") / "skewed.cpx"
    _write(target, N_CELLS, N_FULL)
    some = cytoplex.scan(str(target)).sample(5_000, seed=0)
    some = some.normalize_total(1e4, layer="counts").log1p()
    some = some.scale(zero_center=False).pca(n_components=20, seed=0)
    some.sink_zarr(target.parent / "reference.cpx")
    return target


@pytest.fixture(scope="module")
def full_store(store: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`store` with an embedding of 50 components, its loadings and two graphs."""
    target = tmp_path_factory.mktemp("memory_limit") / "members.cpx"
    atlas = cytoplex.scan(str(store)).with_default_layer("counts")
    atlas = atlas.pca(layer="counts", into="X_pca", n_components=50, seed=0)
    atlas.neighbors("X_pca", n_neighbors=15).sink_zarr(target, layout="folder")
    schema = json.loads((target / "schema.json").read_text())
    assert (len(schema["embeddings"]), len(schema["graphs"])) == (2, 2)
    return target


@pytest.fixture(scope="module")
def joint_store(full_store: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    """`full_store` twice, and two of its cells, as modalities with the same features."""
    target = tmp_path_factory.mktemp("memory_limit") / "joint.cpx"
    atlas = cytoplex.scan(str(full_store))
    again = atlas.with_cells(late=cytoplex.cell_column("group") == "g1")
    parts = {"rna": atlas, "again": again, "few": atlas.take_cells(["c7", "c3"])}
    cytoplex.sink_modalities(parts, target, cells="all")
    return target


def _without_entries(store: Path, target: Path) -> Path:
    """A copy of `store` whose matrix chunks are gone: a run that reads them fails."""
    shutil.copytree(store, target)
    for array in ("indices", "data", "indptr"):
        shutil.rmtree(target / "layers" / "counts" / array / "c")
    return target


def _in_fresh_process(
    store: Path, terminal: str, target: Path, limit: int, runs: int
) -> dict[str, Any]:
    child = subprocess.run(
        [
            sys.executable,
            __file__,
            str(store),
            terminal,
            str(target),
            str(limit),
            str(runs),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert child.returncode == 0, child.stderr
    return json.loads(child.stdout.splitlines()[-1])


needs_peak = pytest.mark.skipif(
    sys.platform not in ("linux", "darwin"),
    reason="the peak of a process is read on Linux and macOS",
)


@needs_peak
@pytest.mark.parametrize("terminal", TERMINALS)
def test_a_terminal_adds_at_most_its_limit(
    store: Path, tmp_path: Path, terminal: str
) -> None:
    limit = _needed(store, terminal, tmp_path / "never", threads=4) + ROOM
    report = _in_fresh_process(store, terminal, tmp_path / "limited", limit, 1)
    (run,) = report["runs"]
    added = run["peak"] - run["start"]
    print(f"{terminal}: limit {limit}, added {added}")
    assert 0 < added <= limit, report
    # The same bits as without a limit, on another number of threads (R11).
    expected = _call(store, terminal, tmp_path / "unlimited", threads=3)()()
    assert run["digest"] == expected


@needs_peak
def test_pca_over_many_features_runs_in_what_it_takes(tmp_path: Path) -> None:
    """Issue #69: PCA's basis was priced at 1,800 columns where a run keeps 360, so
    this plan was refused below 677 MB."""
    store = tmp_path / "wide.cpx"
    _write(store, 10_000, 0, n_features=20_000)
    limit = 500_000_000
    report = _in_fresh_process(store, "wide_pca", tmp_path / "limited", limit, 1)
    (run,) = report["runs"]
    added = run["peak"] - run["start"]
    print(f"wide_pca: limit {limit}, added {added}")
    assert 0 < added <= limit, report
    # The same bits as without a limit, on another number of threads (R11).
    expected = _call(store, "wide_pca", tmp_path / "unlimited", threads=3)()()
    assert run["digest"] == expected


@pytest.fixture(scope="module")
def growing(tmp_path_factory: pytest.TempPathFactory) -> Path:
    target = tmp_path_factory.mktemp("memory_limit") / "growing.cpx"
    _write(target, 40_000, 0, n_features=20_000, growing=True)
    return target


@needs_peak
@pytest.mark.parametrize(
    ("terminal", "limit"),
    [
        ("to_polars", 700_000_000),
        ("genes", 255_000_000),
        ("copy_zarr", 450_000_000),
    ],
)
def test_cell_blocks_that_grow_stay_within_the_limit(
    growing: Path, tmp_path: Path, terminal: str, limit: int
) -> None:
    """Issue #69: each read's vectors had the size of their cell block, so here none that
    was freed served a later read, and macOS kept them all: 1,056 MB for `to_polars`. The
    buffers blocks are joined into did the same, up to 313 MB for `genes`, and so did the rows a
    store's writer gathers, 630 MB for `copy_zarr`."""
    digests = set[str]()
    for source in (growing, growing.with_suffix(".source.h5ad")):
        report = _in_fresh_process(
            source, terminal, tmp_path / source.suffix[1:], limit, 1
        )
        (run,) = report["runs"]
        added = run["peak"] - run["start"]
        print(f"{terminal} {source.suffix}: limit {limit}, added {added}")
        assert 0 < added <= limit, report
        digests.add(run["digest"])
    assert len(digests) == 1


@needs_peak
@pytest.mark.parametrize("spare", [0, 200_000_000])
def test_the_stages_of_an_aggregate_share_the_limit(
    growing: Path, tmp_path: Path, spare: int
) -> None:
    """Issue #69: the temporary store's run left its freed memory behind, which was not counted
    beside the sums that followed: up to 614 MB for an accepted limit of 430."""
    for source in (growing, growing.with_suffix(".source.h5ad")):
        limit = _needed(source, "aggregate", tmp_path / "never", threads=4) + spare
        report = _in_fresh_process(source, "aggregate", tmp_path / "never", limit, 1)
        (run,) = report["runs"]
        added = run["peak"] - run["start"]
        print(f"aggregate {source.suffix}: limit {limit}, added {added}")
        assert 0 < added <= limit, report


def test_staged_runs_refuse_with_what_the_whole_call_needs(tmp_path: Path) -> None:
    """Each stage's refusal names the call's limit and need, at any depth of stages."""
    pandas = pytest.importorskip("pandas")
    adata = anndata.AnnData(
        scipy_sparse.random(
            1_000, 500, 0.1, format="csr", dtype=np.float32, random_state=0
        ),
        obs=pandas.DataFrame(
            {
                name: pandas.Categorical([f"{name}{cell % n}" for cell in range(1_000)])
                for name, n in (("sample", 6), ("arm", 2))
            },
            index=[f"c{cell}" for cell in range(1_000)],
        ),
    )
    adata.write_h5ad(tmp_path / "small.h5ad")
    store = tmp_path / "small.cpx"
    cytoplex.convert(tmp_path / "small.h5ad", store, layer="counts")
    once = cytoplex.scan(str(store)).aggregate(["sample", "arm"], layer="counts")
    twice = once.aggregate("arm", layer="counts")
    needs = list[int]()
    for index, atlas in enumerate((once, twice)):
        needed = _refused(atlas)
        with pytest.raises(cytoplex.MemoryLimitError) as raised:
            atlas.collect(memory_limit=needed - 1, threads=4)
        assert raised.value.fields == {
            "required_bytes": needed,
            "limit_bytes": needed - 1,
        }
        target = tmp_path / f"{index}.cpx"
        atlas.sink_zarr(target, memory_limit=needed, threads=4)
        assert needed <= atlas.estimate(threads=4)["peak_memory"]
        needs.append(needed)
    assert needs[0] < needs[1]


@needs_peak
@pytest.mark.parametrize("terminal", COPIES)
def test_a_copy_of_a_full_store_adds_at_most_its_limit(
    request: pytest.FixtureRequest, tmp_path: Path, terminal: str
) -> None:
    """Stored embeddings and graphs count, with hardly any room for blocks to spare; of
    several modalities, those of one at a time."""
    name = "joint_store" if terminal == "copy_h5mu" else "full_store"
    full_store: Path = request.getfixturevalue(name)
    limit = _needed(full_store, terminal, tmp_path / "never", threads=4) + 5_000_000
    report = _in_fresh_process(full_store, terminal, tmp_path / "limited", limit, 1)
    (run,) = report["runs"]
    added = run["peak"] - run["start"]
    print(f"{terminal}: limit {limit}, added {added}")
    assert 0 < added <= limit, report
    expected = _call(full_store, terminal, tmp_path / "unlimited", threads=3)()()
    assert run["digest"] == expected


@needs_peak
@pytest.mark.parametrize("terminal", ["sink_zarr", "to_scipy"])
def test_a_second_run_accepts_the_same_limit(
    store: Path, tmp_path: Path, terminal: str
) -> None:
    """Freed memory the first run left with the allocator refuses nothing."""
    limit = _needed(store, terminal, tmp_path / "never", threads=4) + ROOM
    report = _in_fresh_process(store, terminal, tmp_path / "limited", limit, 3)
    assert len({run["digest"] for run in report["runs"]}) == 1
    before = 0
    for run in report["runs"]:
        # A peak below an earlier one is not seen; one above it is this run's.
        assert run["peak"] <= max(before, run["start"] + limit), report
        before = run["peak"]


@pytest.mark.parametrize("terminal", TERMINALS)
def test_a_limit_that_cannot_hold_is_refused_before_reading(
    store: Path, tmp_path: Path, terminal: str
) -> None:
    emptied = _without_entries(store, tmp_path / "emptied.cpx")
    shutil.copy(store.parent / "reference.cpx", tmp_path)
    target = tmp_path / "never"
    needed = _needed(emptied, terminal, target, threads=4)
    with pytest.raises(cytoplex.MemoryLimitError) as raised:
        _call(emptied, terminal, target, memory_limit=needed - 1, threads=4)()
    assert raised.value.fields["required_bytes"] == needed
    # What the message asks for is accepted: the run starts, and misses the entries.
    with pytest.raises(cytoplex.CytoplexError) as failed:
        _call(emptied, terminal, target, memory_limit=needed, threads=4)()
    assert failed.value.code != "CP-E401"
    assert not target.exists()


@needs_peak
def test_batches_of_dense_blocks_stay_within_the_least_limit(
    growing: Path, tmp_path: Path
) -> None:
    """macOS's allocator keeps parts of each block it frees, which was not counted: over
    cell blocks of up to 2,800 entries per cell, batches added a quarter more than the least
    limit they accepted."""
    limit = _needed(growing, "stored_batches", tmp_path / "never")
    report = _in_fresh_process(growing, "stored_batches", tmp_path / "never", limit, 1)
    (run,) = report["runs"]
    added = run["peak"] - run["start"]
    print(f"stored_batches: limit {limit}, added {added}")
    assert 0 < added <= limit, report


@needs_peak
def test_batches_over_several_blocks_do_not_add_up(
    growing: Path, tmp_path: Path
) -> None:
    """The arrays such batches were joined in grew anew for each, and macOS kept pieces of
    them, more with every batch: 932 MB for a limit of 777."""
    store = tmp_path / "long.cpx"
    cytoplex.concat(
        [growing] * 3, store, keys=["a", "b", "c"], on_duplicate_ids="suffix"
    )
    limit = _needed(store, "wide_batches", tmp_path / "never")
    report = _in_fresh_process(store, "wide_batches", tmp_path / "never", limit, 1)
    (run,) = report["runs"]
    added = run["peak"] - run["start"]
    print(f"wide_batches: limit {limit}, added {added}")
    assert 0 < added <= limit, report


def test_batches_count_one_at_a_time(store: Path) -> None:
    """``to_batches`` needs room for a batch, not for the matrix (issue #22)."""
    matrix = _plan(store).layer("log1p")

    def needed(call: Callable[..., object]) -> int:
        with pytest.raises(cytoplex.MemoryLimitError) as raised:
            call(memory_limit=1, threads=1)
        needed = raised.value.fields["required_bytes"]
        assert isinstance(needed, int)
        return needed

    small = needed(partial(matrix.to_batches, n_cells=100))
    large = needed(partial(matrix.to_batches, n_cells=10_000))
    assert small < large < needed(matrix.to_scipy)


def test_a_result_counts(store: Path) -> None:
    """A terminal needs room for what it returns, beside its run."""
    plan = _plan(store)
    layer = 8 * int(plan.layer("log1p").schema()["nnz"])

    def needed(call: Callable[..., object]) -> int:
        with pytest.raises(cytoplex.MemoryLimitError) as raised:
            call(memory_limit=1)
        return raised.value.fields["required_bytes"]  # pyright: ignore[reportReturnType]

    counted = needed(
        plan.filter(cytoplex.qc.total_counts(layer="log1p") > 1).count_cells
    )
    assert needed(plan.layer("log1p").to_scipy) > counted + 2 * layer
    dense = N_CELLS * N_FEATURES * 4
    to_dense = needed(partial(plan.layer("log1p").to_dense, max_bytes=dense))
    assert to_dense == needed(plan.layer("log1p").to_scipy) + dense
    assert needed(plan.to_anndata) > 3 * layer
    # A stored layer is read, not run: only the result counts.
    stored = cytoplex.scan(str(store)).layer("counts").to_scipy
    assert 2 * layer < needed(stored) < needed(plan.layer("log1p").to_scipy)


@needs_peak
@pytest.mark.parametrize("kind", LAYER_PEAK)
def test_reading_a_layer_whole_does_not_hold_it_twice(
    store: Path, tmp_path: Path, kind: str
) -> None:
    """The entries are decoded a part at a time, straight to their place (issue #72);
    decoding all of them first took 2.6 times the matrix, and 2.0 for a file. Rows of a
    file that have to be sorted are sorted in the matrix, and converted a part at a time."""
    source = store
    if kind != "store":
        source = tmp_path / ("source.zarr" if kind == "zarr" else "source.h5ad")
        plan = cytoplex.scan(str(store)).with_default_layer("counts")
        adata: Any = plan.to_anndata()
        matrix: Any = adata.X
        if kind == "unsorted":
            # Every row the other way round.
            starts, ends = matrix.indptr[:-1], matrix.indptr[1:]
            order = np.repeat(starts + ends - 1, ends - starts) - np.arange(matrix.nnz)
            values = matrix.data[order].astype(np.float64)
            adata.X = scipy_sparse.csr_matrix(
                (values, matrix.indices[order], matrix.indptr), matrix.shape
            )
        if kind == "zarr":
            pytest.importorskip("zarr")
            adata.write_zarr(source)
        else:
            adata.write_h5ad(source)
    schema = cytoplex.scan(str(source)).layer("counts").schema()
    size = 8 * schema["nnz"] + 4 * (N_CELLS + 1)
    limit = _needed(source, "stored_layer", tmp_path / "never")
    report = _in_fresh_process(source, "stored_layer", tmp_path / "unused", limit, 1)
    (run,) = report["runs"]
    added = run["peak"] - run["start"]
    print(f"{kind}: matrix {size}, added {added}, {added / size:.2f}")
    assert 0 < added <= min(limit, LAYER_PEAK[kind] * size), report


def test_estimate_agrees_with_what_is_refused(tmp_path: Path) -> None:
    """``collect`` accepts ``estimate()``'s ``peak_memory``, writer and tables included."""
    even = tmp_path / "even.cpx"
    _write(even, 10_000, 0)
    emptied = _without_entries(even, tmp_path / "emptied.cpx")
    plan = _plan(emptied)
    plans = [
        plan,
        plan.highly_variable_genes(n_top_genes=100, layer="log1p"),
        plan.pca(layer="log1p", into="X_pca", n_components=10, seed=0),
    ]
    for one in plans:
        estimate = one.estimate(threads=4)
        # The entries are gone: an accepted limit fails on them, not on memory.
        with pytest.raises(cytoplex.CytoplexError) as raised:
            one.collect(memory_limit=estimate["peak_memory"], threads=4)
        assert raised.value.code != "CP-E401"
        needed = _refused(one)
        assert needed <= estimate["peak_memory"]
        with pytest.raises(cytoplex.MemoryLimitError):
            one.collect(memory_limit=needed - 1, threads=4)
        assert estimate["result_memory"] > 0


def _refused(plan: Atlas) -> int:
    with pytest.raises(cytoplex.MemoryLimitError) as raised:
        plan.collect(memory_limit=1, threads=4)
    needed = raised.value.fields["required_bytes"]
    assert isinstance(needed, int)
    return needed


def _resident() -> int:
    """This process's resident memory, in bytes."""
    if sys.platform == "linux":
        return _status("VmRSS")
    text = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(os.getpid())],
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    return int(text) * 1024


def _peak() -> int:
    """This process's peak resident memory so far, in bytes."""
    if sys.platform == "linux":
        # Not `ru_maxrss`, which starts at the parent's.
        return _status("VmHWM")
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss


def _status(name: str) -> int:
    lines = Path("/proc/self/status").read_text().splitlines()
    line = next(line for line in lines if line.startswith(f"{name}:"))
    return int(line.split()[1]) * 1024


def _child(store: str, terminal: str, target: str, limit: str, runs: str) -> None:
    """Run `terminal` `runs` times under `limit` and print what each added."""
    import polars

    assert polars
    reports = []
    for run in range(int(runs)):
        call = _call(
            Path(store),
            terminal,
            Path(f"{target}-{run}"),
            memory_limit=int(limit),
            threads=4,
        )
        start = _resident()
        digest = call()
        reports.append({"start": start, "peak": _peak(), "digest": digest()})
        del digest
    print(json.dumps({"runs": reports}))


if __name__ == "__main__":
    _child(*sys.argv[1:])
