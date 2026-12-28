"""Issue #77, part 2: awkward inputs through import, the pipeline and export.

Each input goes one way (:func:`_through`): converted, and scanned as the ``.h5ad`` it is;
quality control, ``normalize_total``, ``log1p`` and ``scale`` compared with scanpy; every
other step either works, with the same bits on 1 thread and on 3, or raises a coded
error; and what ``sink_h5ad``, ``to_anndata`` and ``sink_zarr`` write holds the matrix, the
names and the columns.
"""

# scanpy, anndata, pandas and scipy ship without complete type information; strict
# pyright cannot see their types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import Atlas, cell_column, col, qc
from polars.testing import assert_frame_equal

pytest.importorskip("scanpy")

import pandas as pd
from anndata import AnnData, read_h5ad
from parity.matrices import paired
from parity.side_by_side import SideBySide, to_dense
from property_settings import attempt
from scipy.sparse import csc_matrix, csr_matrix

CELL_BLOCK, FEATURE_BLOCK = 4096, 1024
#: Entries of a layer in one inner chunk and in one shard (docs/format.md section 4.4).
CHUNK, SHARD = 65_536, 1_048_576
MAXIMUM, SMALLEST_NORMAL = float(np.finfo(np.float32).max), 2.0**-126


def _table(prefix: str, n: int) -> pd.DataFrame:
    return pd.DataFrame(index=[f"{prefix}{row}" for row in range(n)])


def _adata(matrix: Any, **obs: Any) -> AnnData:
    """``matrix`` with a feature column ``chosen`` and the cell columns ``obs``."""
    cells, features = _table("c", matrix.shape[0]), _table("f", matrix.shape[1])
    features["chosen"] = np.arange(len(features)) % 2 == 0
    cells["side"] = [("even", "odd")[row % 2] for row in range(len(cells))]
    for name, values in obs.items():
        cells[name] = values
    return AnnData(matrix, obs=cells, var=features)


def _same(first: Any, second: Any) -> None:
    """Equal bits: a frame, or a dense or CSR matrix."""
    if isinstance(first, pl.DataFrame):
        assert_frame_equal(first, second, check_exact=True)
        return
    if not isinstance(first, np.ndarray):
        _same(first.indptr, second.indptr)
        _same(first.indices, second.indices)
        first, second = first.data, second.data
    assert first.shape == second.shape
    assert first.dtype == second.dtype
    assert first.tobytes() == second.tobytes()


def _other_steps(atlas: Atlas) -> dict[str, Callable[[int], Any]]:
    """The steps not compared here, each a call that takes a number of threads."""
    log = atlas.normalize_total(1e4, into="n").log1p(layer="n", into="log")

    def features(flavor: Literal["seurat", "cell_ranger", "seurat_v3"]) -> Atlas:
        layer = "counts" if flavor == "seurat_v3" else "log"
        return log.highly_variable_genes(layer=layer, flavor=flavor, n_top_genes=2)

    def graph() -> Atlas:
        return log.pca(layer="log", n_components=1, seed=0).neighbors(n_neighbors=2)

    def markers(method: Literal["t-test", "wilcoxon"]) -> pl.LazyFrame:
        return log.rank_genes_groups("side", method=method)

    return {
        "seurat": lambda n: features("seurat").features.to_polars(threads=n),
        "cell_ranger": lambda n: features("cell_ranger").features.to_polars(threads=n),
        "seurat_v3": lambda n: features("seurat_v3").features.to_polars(threads=n),
        "pca": lambda n: graph().embedding("X_pca").to_numpy(threads=n),
        "neighbors": lambda n: graph().graph("connectivities").to_scipy(threads=n),
        "leiden": lambda n: graph().leiden(seed=0).cells.to_polars(threads=n),
        "umap": lambda n: (
            graph().umap(seed=0, n_epochs=3).embedding("X_umap").to_numpy(threads=n)
        ),
        "scrublet": lambda n: log.scrublet(seed=0).cells.to_polars(threads=n),
        "t-test": lambda _: markers("t-test").collect(),
        "wilcoxon": lambda _: markers("wilcoxon").collect(),
        "aggregate": lambda n: (
            atlas.aggregate("cell_id").layer("counts").to_scipy(threads=n)
        ),
    }


def _through(adata: AnnData, folder: Path) -> tuple[SideBySide, set[str]]:
    """Run ``adata`` through everything (the module docstring); returns both sides and
    the names of the steps that gave a result."""
    both = SideBySide(adata, paired(adata, folder))
    both.check_matrix()
    start = both.atlas
    scanned = cytoplex.scan(folder / "input.h5ad", layer="counts")
    _same(scanned.layer("counts").to_scipy(), start.layer("counts").to_scipy())
    if min(adata.shape) > 0:
        both.check_quality_control("chosen", top=(1,))
        if not np.isfinite(both.matrix()).all():
            _refused(lambda: start.normalize_total().collect(), "normalize_total")
            _refused(lambda: start.log1p().collect(), "log1p")
        else:
            both.normalize_total(None)
            if both.matrix().min() <= -1:
                layer = both.layer
                _refused(lambda: both.atlas.log1p(layer=layer).collect(), "log1p")
            else:
                both.log1p()
                if adata.n_obs > 1:
                    both.scale()
    answered: set[str] = set()
    for name, run in _other_steps(start).items():
        single = attempt(lambda run=run: run(1))
        if single is None:
            continue
        answered.add(name)
        _same(single, run(3))
    _check_exports(adata, start, folder)
    return both, answered


def _refused(run: Callable[[], object], function: str) -> None:
    """A result with ``NaN`` or an infinity is refused (issue #95)."""
    with pytest.raises(cytoplex.PlanError, match="it holds the value") as raised:
        run()
    assert raised.value.code == "CP-E215"
    assert raised.value.fields["function"] == function


def _check_exports(adata: AnnData, atlas: Atlas, folder: Path) -> None:
    """The three ways out hold the matrix, the IDs in order and the cell columns."""
    atlas.sink_h5ad(folder / "out.h5ad")
    atlas.sink_zarr(folder / "out.cpx")
    stored = cytoplex.scan(folder / "out.cpx")
    exported: tuple[Any, ...] = (read_h5ad(folder / "out.h5ad"), atlas.to_anndata())
    matrix = to_dense(adata.X).astype(np.float32)
    for back in exported:
        assert back.obs_names.tolist() == adata.obs_names.tolist()
        assert back.var_names.tolist() == adata.var_names.tolist()
        held = back.X if back.X is not None else back.layers["counts"]
        np.testing.assert_array_equal(to_dense(held).astype(np.float32), matrix)
        for name in adata.obs.columns:
            missing = adata.obs[name].isna().to_numpy()
            assert (back.obs[name].isna().to_numpy() == missing).all(), name
            values = back.obs[name][~missing].tolist()
            assert values == adata.obs[name][~missing].tolist(), name
    _same(stored.layer("counts").to_scipy(), atlas.layer("counts").to_scipy())
    _same(stored.cells.to_polars(), atlas.cells.to_polars())
    _same(stored.features.to_polars(), atlas.features.to_polars())


# Shapes -------------------------------------------------------------------------------


def _cross(n_cells: int, n_features: int) -> Any:
    """Zeros but for one dense row and one dense column."""
    matrix = np.zeros((n_cells, n_features), np.float32)
    matrix[n_cells // 2] = np.arange(1, n_features + 1)
    matrix[:, n_features // 3] = np.arange(1, n_cells + 1)
    return csr_matrix(matrix)


SHAPES: dict[str, Any] = {
    "no cells": np.zeros((0, 3), np.float32),
    "no features": np.zeros((3, 0), np.float32),
    "nothing": np.zeros((0, 0), np.float32),
    "one cell": np.array([[1, 0, 2]], np.float32),
    "one feature": np.array([[1], [0], [2], [2]], np.float32),
    "one value": np.array([[5]], np.float32),
    "all zero": np.zeros((5, 4), np.float32),
    "one count": np.eye(6, 5, k=-3, dtype=np.float32) * np.eye(6)[3][:, None],
    "one full row and column": _cross(50, 40),
}


@pytest.mark.parametrize("name", SHAPES)
def test_shapes(tmp_path: Path, name: str) -> None:
    matrix = csr_matrix(SHAPES[name].astype(np.float32))
    _, answered = _through(_adata(matrix), tmp_path)
    if name == "one full row and column":
        assert answered >= {"seurat", "pca", "neighbors", "leiden", "umap", "t-test"}


# Blocks, chunks and shards ------------------------------------------------------------


def _check_edges(matrix: Any, folder: Path) -> None:
    """Reads and writes that start, end or cut at a block edge."""
    n_cells, n_features = matrix.shape
    atlas = paired(_adata(matrix), folder)
    _same(atlas.layer("counts").to_scipy(), matrix)
    cells = [row for row in (0, 4094, 4095, 4096, 4097, 8191, 8192) if row < n_cells]
    features = [row for row in (0, 1022, 1023, 1024, 2047, 2048) if row < n_features]
    cells, features = sorted({*cells, n_cells - 1}), sorted({*features, n_features - 1})
    picked = atlas.take_cells([f"c{row}" for row in cells])
    picked = picked.select_features([f"f{row}" for row in reversed(features)])
    _same(picked.layer("counts").to_scipy(), _sorted(matrix[cells][:, features[::-1]]))
    column = matrix[:, [features[-1]]].toarray()[:, 0]
    assert atlas.pull(f"counts:f{features[-1]}").to_list() == column.tolist()
    # Without its first cell and feature every block of the written store starts one on.
    rest = atlas.filter(cell_column("cell_id") != "c0")
    rest = rest.select_features([f"f{row}" for row in range(1, n_features)])
    rest.sink_zarr(folder / "rest.cpx")
    moved = cytoplex.scan(folder / "rest.cpx").layer("counts").to_scipy()
    _same(moved, _sorted(matrix[1:, 1:]))
    totals = atlas.with_cells(t=qc.total_counts()).cells.to_polars()["t"]
    assert (
        totals.to_list() == np.asarray(matrix.astype("f8").sum(axis=1)).ravel().tolist()
    )
    _check_exports(_adata(matrix), atlas, folder)


def _sorted(matrix: Any) -> Any:
    """Canonical CSR with the index type of cytoplex's results."""
    matrix = csr_matrix(matrix)
    matrix.sum_duplicates()
    return csr_matrix(
        (matrix.data, matrix.indices.astype("i4"), matrix.indptr.astype("i4")),
        shape=matrix.shape,
    )


@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize(
    ("n_cells", "n_features"),
    [(CELL_BLOCK, 6), (6, FEATURE_BLOCK), (2 * CELL_BLOCK, 2 * FEATURE_BLOCK)],
)
def test_block_edges(
    tmp_path: Path, n_cells: int, n_features: int, offset: int
) -> None:
    n_cells += offset if n_cells > 6 else 0
    n_features += offset if n_features > 6 else 0
    rng = np.random.default_rng(n_cells + n_features)
    n = 20_000
    rows, columns = rng.integers(0, n_cells, n), rng.integers(0, n_features, n)
    matrix = csr_matrix((np.ones(n, "f4"), (rows, columns)), (n_cells, n_features))
    matrix[-1, -1] = 7
    _check_edges(_sorted(matrix), tmp_path)


@pytest.mark.parametrize("offset", [-1, 0, 1])
@pytest.mark.parametrize("entries", [CHUNK, SHARD])
def test_chunk_and_shard_edges(tmp_path: Path, entries: int, offset: int) -> None:
    width = 256 if entries == CHUNK else 1024
    counts = np.zeros((entries // width + 1, width), np.uint32)
    counts.flat[: entries + offset] = np.arange(1, entries + offset + 1)
    matrix = _sorted(counts)
    assert matrix.nnz == entries + offset
    matrix.data = matrix.data.astype(np.float32)
    _check_edges(matrix, tmp_path)


# Values -------------------------------------------------------------------------------


VALUES: dict[str, list[list[float]]] = {
    "large counts": [[2**24, 1, 0], [2**31, 5, 1], [0, 2, 2], [9, 0, 2**24 + 2]],
    "tiny": [
        [SMALLEST_NORMAL, 0, 1e-30],
        [1, SMALLEST_NORMAL, 0],
        [0, 3e-38, 1],
        [2, 1e-20, 1e-20],
    ],
    "denormal": [[1e-45, 0, 3e-42], [1e-40, 1, 0], [0, 1e-45, 2], [1, 1, 1e-41]],
    "negative": [[1, 3, 0], [-0.25, 1, 0], [0, 3, -0.5], [4, 1, 1]],
    "missing": [[1, np.nan, 0], [2, 1, 0], [0, 3, 1], [4, 1, 1]],
    "infinite": [[1, np.inf, 0], [2, 1, 0], [0, 3, 1], [4, 1, 1]],
}


@pytest.mark.parametrize("name", VALUES)
def test_values(tmp_path: Path, name: str) -> None:
    _through(_adata(csr_matrix(np.array(VALUES[name], np.float32))), tmp_path)


@pytest.mark.parametrize(
    ("dtype", "value", "accepted"),
    [
        ("uint8", 2**8 - 1, True),
        ("int8", 2**7 - 1, True),
        ("uint16", 2**16 - 1, True),
        ("int32", 2**31 - 1, True),
        ("uint32", 2**32 - 1, True),
        ("int64", 2**32 - 1, True),
        ("int64", 2**32, False),
        ("int64", 2**63 - 1, False),
        ("uint64", 2**64 - 1, False),
        ("int8", -1, False),
        ("int64", -(2**63), False),
        ("float64", MAXIMUM, True),
        ("float64", 1e39, False),
        ("float64", -1e39, False),
    ],
)
def test_integers_and_floats_at_their_limits(
    tmp_path: Path, dtype: str, value: float, accepted: bool
) -> None:
    """A value a layer cannot hold is refused by name, never wrapped or made infinite."""
    adata = _adata(csr_matrix(np.array([[0, 1], [value, 0]], dtype)))
    if accepted:
        stored = paired(adata, tmp_path).layer("counts").to_scipy()
        assert stored.toarray().tolist() == [[0, 1], [value, 0]]
        return
    with pytest.raises(cytoplex.InputFileError, match="cell 1, feature 0") as raised:
        paired(adata, tmp_path)
    assert raised.value.code == "CP-E121"
    assert not (tmp_path / "input.cpx").exists()


# Input layouts ------------------------------------------------------------------------


@pytest.mark.parametrize("index", ["int32", "int64"])
@pytest.mark.parametrize("form", ["csr", "csc"])
@pytest.mark.parametrize("dtype", ["float32", "int64"])
def test_unsorted_repeated_and_zero_entries(
    tmp_path: Path, form: str, index: str, dtype: str
) -> None:
    """What scipy makes of the arrays (``sum_duplicates``) is what is stored."""
    rng = np.random.default_rng(7)
    shape, n = (40, 30), 900
    rows = np.sort(rng.integers(0, shape[0], n))
    empty = np.zeros(shape, dtype)
    matrix: Any = csr_matrix(empty)
    matrix.data = rng.integers(0, 4, n).astype(dtype)
    matrix.indices = rng.integers(0, shape[1], n).astype(index)
    matrix.indptr = np.searchsorted(rows, np.arange(shape[0] + 1)).astype(index)
    if form == "csc":
        turned: Any = csc_matrix(empty.T)
        turned.data, turned.indices = matrix.data, matrix.indices
        turned.indptr, matrix = matrix.indptr, turned
    assert not matrix.has_canonical_format
    assert (matrix.data == 0).any()
    expected = matrix.toarray()
    source = tmp_path / "in.h5ad"
    _adata(matrix).write_h5ad(source)
    cytoplex.convert(source, tmp_path / "in.cpx")
    atlases = [cytoplex.scan(tmp_path / "in.cpx")]
    if form == "csr":
        atlases.append(cytoplex.scan(source, layer="counts"))
    for atlas in atlases:
        stored = atlas.layer("counts").to_scipy()
        assert stored.has_canonical_format
        assert stored.nnz == np.count_nonzero(expected)
        np.testing.assert_array_equal(stored.toarray(), expected)


# Groups -------------------------------------------------------------------------------


def _grouped(labels: Any, n_features: int = 5) -> AnnData:
    rng = np.random.default_rng(11)
    counts = rng.poisson(1.0, (len(labels), n_features)).astype(np.float32)
    return _adata(csr_matrix(counts), group=labels)


@pytest.mark.parametrize("method", ["t-test", "wilcoxon"])
@pytest.mark.parametrize(
    "labels",
    [
        [["a", "b", None][row % 3] for row in range(90)],
        [f"g{row % 60}" for row in range(240)],
        [["", "a:b", "a/b", "é ", "NaN", "null"][row % 6] for row in range(120)],
    ],
    ids=["missing labels", "many levels", "odd labels"],
)
def test_groups(
    tmp_path: Path, labels: list[str | None], method: Literal["t-test", "wilcoxon"]
) -> None:
    """Counts of few values: nearly every rank is a tie."""
    adata = _grouped(pd.Categorical(labels))
    both = SideBySide(adata, paired(adata, tmp_path))
    both.rank_genes_groups("group", method, tie_correct=method == "wilcoxon")
    if "" in labels:
        # A group becomes a cell, and a cell ID is never empty.
        with pytest.raises(cytoplex.CytoplexError, match="CP-E128"):
            both.atlas.aggregate("group").cells.to_polars()
        both.keep_named()
    both.aggregate(["group"], "sum")
    _check_exports(adata, paired(adata, tmp_path / "again"), tmp_path)


def test_thousands_of_groups(tmp_path: Path) -> None:
    labels = np.array([f"g{row}" for row in np.random.default_rng(3).permutation(9000)])
    labels[5000:] = labels[:4000]
    adata = _grouped(labels)
    atlas = paired(adata, tmp_path).aggregate("group")
    names = atlas.cell_ids().to_list()
    assert sorted(names) == np.unique(labels).tolist()
    row_of = {name: row for row, name in enumerate(names)}
    position = [row_of[label] for label in labels.tolist()]
    expected = np.zeros((5000, 5))
    np.add.at(expected, position, to_dense(adata.X))
    np.testing.assert_array_equal(atlas.layer("counts").to_scipy().toarray(), expected)


def test_categories_without_cells(tmp_path: Path) -> None:
    """They are no group in a result, and keep their place in the column."""
    labels = pd.Categorical(["b", "a"] * 30, categories=["z", "b", "a", "q"])
    atlas = paired(_grouped(labels), tmp_path)
    ranked = atlas.rank_genes_groups("group", layer="counts").collect()
    assert ranked["group"].unique(maintain_order=True).to_list() == ["b", "a"]
    assert atlas.aggregate("group").cell_ids().to_list() == ["b", "a"]
    back: Any = atlas.to_anndata()
    assert back.obs["group"].cat.categories.tolist() == ["z", "b", "a", "q"]


def test_a_group_of_one_cell(tmp_path: Path) -> None:
    """No test has a variance for it (scanpy raises too), but it still has a sum."""
    atlas = paired(_grouped(["one", *["rest"] * 30]), tmp_path)
    for method in ("t-test", "wilcoxon"):
        with pytest.raises(cytoplex.PlanError, match="'one' have only one cell") as one:
            atlas.rank_genes_groups("group", method=method, layer="counts").collect()
        assert one.value.code == "CP-E215"
    assert atlas.aggregate("group").cells.to_polars()["n_cells"].to_list() == [1, 30]


# Names --------------------------------------------------------------------------------


NAMES = [
    "é",
    "e\u0301",  # the same letter to a reader, another name
    "基因",
    "\U0001f9ec x",
    "a b",
    " lead",
    "trail ",
    "a:b",
    "counts:é",
    "a/b",
    "x" * 5000,
    "tab\tq",
    "new\nline",
    '"q"',
    "\\",
    "NaN",
    "null",
    "True",
    "1",
    "1.0",
    "..",
    "total",
    "\u202eright to left",
    "\x01",
]


@pytest.fixture(scope="module")
def named(tmp_path_factory: pytest.TempPathFactory) -> tuple[Atlas, Any]:
    """``NAMES`` on both axes, a column named as two features, a symbol given twice."""
    n = len(NAMES)
    values = np.arange(n * n, dtype=np.float32).reshape(n, n) % 7
    cells = pd.DataFrame({"total": np.arange(n), "é": pd.Categorical(NAMES)}, NAMES)
    symbols = ["S", "S", *(f"s{row}" for row in range(2, n))]
    features = pd.DataFrame({"symbol": symbols}, NAMES)
    adata = AnnData(csr_matrix(values), obs=cells, var=features)
    return paired(adata, tmp_path_factory.mktemp("names")), values


def test_odd_names_go_through(named: tuple[Atlas, Any], tmp_path: Path) -> None:
    atlas, values = named
    assert atlas.cell_ids().to_list() == atlas.feature_ids().to_list() == NAMES
    assert atlas.cells.to_polars()["é"].to_list() == NAMES
    back: Any = atlas.to_anndata()
    assert back.obs_names.tolist() == back.var_names.tolist() == NAMES
    assert back.obs["é"].tolist() == NAMES
    atlas.sink_zarr(tmp_path / "out.cpx")
    stored = cytoplex.scan(tmp_path / "out.cpx")
    assert stored.feature_ids().to_list() == NAMES
    np.testing.assert_array_equal(stored.layer("counts").to_scipy().toarray(), values)


@pytest.mark.parametrize("position", range(len(NAMES)), ids=lambda row: f"name{row}")
def test_every_odd_name_is_found(named: tuple[Atlas, Any], position: int) -> None:
    atlas, values = named
    name, column = NAMES[position], values[:, position].tolist()
    assert atlas.pull(f"counts:{name}").to_list() == column
    plan = atlas.with_cells(v=col(name, layer="counts"))
    assert plan.cells.to_polars()["v"].to_list() == column
    assert cytoplex.from_json(plan.to_json()).cells.to_polars()["v"].to_list() == column
    one = atlas.select_features([name]).take_cells([name]).layer("counts").to_scipy()
    assert one.toarray().tolist() == [[values[position, position]]]
    same = atlas.filter(cell_column("é") == name).cell_ids().to_list()
    assert same == [name]
    if name in ("total", "é"):  # a column and a feature
        with pytest.raises(cytoplex.CytoplexError, match="CP-E201"):
            atlas.pull(name)
        assert len(atlas.pull(f"meta:{name}")) == len(NAMES)


def test_a_repeated_symbol_names_its_features(named: tuple[Atlas, Any]) -> None:
    atlas, _ = named
    with pytest.raises(cytoplex.CytoplexError, match="CP-E204") as raised:
        atlas.with_cells(v=col("S", by="symbol"))
    assert "'é', 'e\u0301'" in str(raised.value)
