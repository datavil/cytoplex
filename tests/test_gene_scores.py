"""Gene set scores against scanpy's ``tl.score_genes`` and decoupler's ``mt.ulm`` and
``mt.aucell`` (issue #37, plan task 6.26).

What it does: compare ``score_genes`` and ``score_gene_sets`` with the references on pbmc3k
and on the matrices of :mod:`parity.matrices` (with empty cells and genes, negative values,
dense), over their arguments and seeds; check that thread counts and the way the data is
filtered or stored change nothing, and what cytoplex does where the references drop cells,
stop or warn.

The tests of numpy's generators are in ``cytoplex-exec``'s ``numpy_random.rs``.
"""

# scanpy, pandas, scipy and decoupler ship without complete type information; strict
# pyright cannot see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import warnings
from pathlib import Path
from typing import Any, Literal

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import _cytoplex
from cytoplex.qc import cells_detected

pytest.importorskip("scanpy")
dc = pytest.importorskip("decoupler")

import pandas as pd
import scanpy as sc
from anndata import AnnData
from fixtures.interop import to_anndata
from fixtures.registry import load_fixture
from numpy.typing import NDArray
from parity import tolerance
from parity.matrices import MatrixName, make_matrix, paired
from parity.side_by_side import assert_close, to_dense
from scipy.sparse import csr_matrix

MATRICES: tuple[MatrixName, ...] = ("sparse", "dense", "batches", "wide", "integers")


def _network(
    names: list[str], n_sets: int, sizes: tuple[int, int], seed: int
) -> pl.DataFrame:
    """Sets of random targets with weights of both signs, a few of them not in the data."""
    rng = np.random.default_rng(seed)
    rows: list[tuple[str, str, float]] = []
    for index in range(n_sets):
        size = min(int(rng.integers(*sizes)), len(names))
        targets = [
            *rng.choice(names, size, replace=False),
            f"absent-{index}",
        ]
        weights = rng.choice([-1.0, 0.5, 1.0, 2.25], len(targets))
        rows += [
            (f"set {index:03}", str(target), float(weight))
            for target, weight in zip(targets, weights, strict=True)
        ]
    order = rng.permutation(len(rows))
    return pl.DataFrame(
        [rows[row] for row in order],
        schema=["source", "target", "weight"],
        orient="row",
    )


def _decoupler(
    method: Literal["ulm", "aucell"], adata: AnnData, network: pl.DataFrame, **args: Any
) -> pl.DataFrame:
    """decoupler's scores by cell; it computes in ``float64`` and drops empty cells."""
    frame = adata.to_df().astype("float64")
    result = getattr(dc.mt, method)(frame, network.to_pandas(), **args)
    scores = result[0] if isinstance(result, tuple) else result
    return pl.from_pandas(scores.rename_axis("cell_id").reset_index())


def _assert_scores(
    atlas: _cytoplex.Atlas,
    method: Literal["ulm", "aucell"],
    expected: pl.DataFrame,
    *,
    relative: float,
    absolute: float = 0.0,
) -> None:
    """The columns of ``atlas`` are ``expected``; cells decoupler dropped are null."""
    cells = atlas.cells.to_polars()
    sets = expected.columns[1:]
    names = [f"{method}_{name}" for name in sets]
    assert [name for name in cells.columns if name.startswith(method)] == names
    kept = cells["cell_id"].is_in(expected["cell_id"].to_list())
    assert cells.filter(kept)["cell_id"].to_list() == (
        expected["cell_id"].cast(pl.String).to_list()
    )
    dropped = cells.filter(~kept).select(names)
    assert dropped.null_count().sum_horizontal().item() == dropped.height * len(names)
    assert_close(
        cells.filter(kept).select(names).to_numpy(),
        expected.select(sets).to_numpy(),
        relative=relative,
        absolute=absolute,
    )


def _cells_with(adata: AnnData) -> NDArray[np.int64]:
    """The cells each gene has a value in."""
    return (to_dense(adata.X) != 0).sum(axis=0)


def _scan(store: Path) -> _cytoplex.Atlas:
    return cytoplex.scan(store).with_default_layer("log1p")


@pytest.fixture(scope="module")
def pbmc(tmp_path_factory: pytest.TempPathFactory) -> tuple[AnnData, Path]:
    """pbmc3k with its genes seen in 3 cells, log-normalised by scanpy, and the store."""
    adata = to_anndata(load_fixture("pbmc3k"))
    # Its features by symbol, as scanpy users have them.
    symbols = [str(symbol) for symbol in pd.DataFrame(adata.var)["symbol"]]
    adata.var = pd.DataFrame(index=symbols)
    adata.var_names_make_unique()
    adata.var_names.name = None
    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    folder = tmp_path_factory.mktemp("gene_scores")
    adata.write_h5ad(folder / "pbmc.h5ad")
    cytoplex.convert(folder / "pbmc.h5ad", folder / "pbmc.cpx", layer="log1p")
    return adata, folder / "pbmc.cpx"


def _scanpy_score(adata: AnnData, genes: list[str], **args: Any) -> NDArray[np.float64]:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc.tl.score_genes(adata, genes, score_name="reference", **args)
    return adata.obs["reference"].to_numpy(dtype=np.float64)


@pytest.mark.parametrize(
    ("n_genes", "seed", "args"),
    [
        (43, 0, {}),
        (3, 7, {"ctrl_as_ref": False}),
        (200, 1, {"ctrl_size": 5, "n_bins": 10}),
        (20, 2**32 - 1, {"ctrl_size": 2000}),
        (20, 3, {"gene_pool": 4000, "ctrl_as_ref": False}),
    ],
)
def test_score_genes_equals_scanpy(
    pbmc: tuple[AnnData, Path], n_genes: int, seed: int, args: dict[str, Any]
) -> None:
    adata, store = pbmc
    rng = np.random.default_rng(seed)
    # Expressed genes, in an order of their own.
    detected = _cells_with(adata)
    names = adata.var_names.to_numpy()
    genes = [str(name) for name in rng.choice(names[detected > 100], n_genes, False)]
    if "gene_pool" in args:
        others = [str(name) for name in rng.permutation(names) if name not in genes]
        args = {**args, "gene_pool": others[: args["gene_pool"]] + genes}
    expected = _scanpy_score(adata, genes, random_state=seed, **args)
    scored = _scan(store).score_genes(genes, seed=seed, **args)
    assert_close(
        scored.pull("score").to_numpy(),
        expected,
        relative=0.0,
        absolute=tolerance("score_genes.values"),
    )


@pytest.mark.parametrize("name", MATRICES)
def test_score_genes_equals_scanpy_on_every_matrix(
    name: MatrixName, tmp_path: Path
) -> None:
    adata = make_matrix(name)
    adata.X = csr_matrix(to_dense(adata.X))
    genes = [str(gene) for gene in adata.var_names[::7]]
    atlas = paired(adata, tmp_path / "input")
    args: dict[str, Any] = {"n_bins": 6, "ctrl_size": 4}
    scored = atlas.score_genes(genes, layer="counts", seed=5, **args)
    assert_close(
        scored.pull("score").to_numpy(),
        _scanpy_score(adata, genes, random_state=5, **args),
        relative=0.0,
        absolute=tolerance("score_genes.values"),
    )


def test_ulm_equals_decoupler_on_pbmc3k(pbmc: tuple[AnnData, Path]) -> None:
    adata, store = pbmc
    network = _network([str(name) for name in adata.var_names], 60, (3, 400), 1)
    atlas = _scan(store).score_gene_sets(network)
    expected = _decoupler("ulm", adata, network)
    assert expected.width > 50
    _assert_scores(
        atlas,
        "ulm",
        expected,
        relative=tolerance("score_gene_sets.ulm"),
        absolute=tolerance("score_gene_sets.ulm_near_zero"),
    )


@pytest.mark.parametrize("n_up", [None, 50, 13_000])
def test_aucell_equals_decoupler_on_pbmc3k(
    pbmc: tuple[AnnData, Path], n_up: int | None
) -> None:
    """Bit for bit: the areas are whole numbers, and ties are ranked in the same order."""
    adata, store = pbmc
    some = adata[::9].copy()
    # The genes no cell of these has are left out on both sides.
    network = _network([str(name) for name in adata.var_names], 40, (3, 900), 2)
    atlas = _scan(store).take_cells([str(name) for name in some.obs_names])
    n_up = n_up and min(n_up, int((to_dense(some.X) != 0).any(axis=0).sum()))
    scored = atlas.score_gene_sets(network, method="aucell", n_up=n_up)
    expected = _decoupler("aucell", some, network, n_up=n_up)
    _assert_scores(scored, "aucell", expected, relative=0.0)


@pytest.mark.parametrize("method", ["ulm", "aucell"])
@pytest.mark.parametrize("name", MATRICES)
@pytest.mark.parametrize("centred", [False, True])
def test_sets_equal_decoupler_on_every_matrix(
    name: MatrixName, method: Literal["ulm", "aucell"], centred: bool, tmp_path: Path
) -> None:
    """With empty cells and genes; centred, with values on both sides of 0."""
    adata = make_matrix(name)
    dense = to_dense(adata.X)
    if centred:
        # Whole numbers, exact in float32 on both sides; the empty stay empty.
        dense = np.where(dense == 0, 0, dense - np.ceil(dense.mean()))
    dense = dense.astype(np.float32)
    adata = AnnData(
        csr_matrix(dense), obs=pd.DataFrame(adata.obs), var=pd.DataFrame(adata.var)
    )
    network = _network([str(gene) for gene in adata.var_names], 12, (2, 30), 3)
    atlas = paired(adata, tmp_path / "input").score_gene_sets(
        network, layer="counts", method=method, min_targets=2
    )
    present = {str(name) for name in adata.var_names[(dense != 0).any(axis=0)]}
    short = {
        str(source)
        for (source,), rows in network.group_by("source")
        if len(present & set(rows["target"])) < 2
    }
    expected = _decoupler(method, adata, network, tmin=2)
    if short:
        # cytoplex keeps a column of nulls for a set only the data leaves too short.
        cells = atlas.cells.to_polars()
        columns = [f"{method}_{source}" for source in short]
        columns = [column for column in columns if column in cells.columns]
        assert cells.select(pl.col(columns).is_null().all()).row(0) == (True,) * len(
            columns
        )
        expected = expected.select(pl.exclude(list(short)))
        atlas = paired(adata, tmp_path / "again").score_gene_sets(
            network.filter(~pl.col("source").is_in(list(short))),
            layer="counts",
            method=method,
            min_targets=2,
        )
    is_ulm = method == "ulm"
    _assert_scores(
        atlas,
        method,
        expected,
        relative=tolerance("score_gene_sets.ulm") if is_ulm else 0.0,
        absolute=tolerance("score_gene_sets.ulm_near_zero") if is_ulm else 0.0,
    )


def test_a_network_without_weights_and_symbols(tmp_path: Path) -> None:
    """Weights default to 1, and symbols name features."""
    adata = make_matrix("sparse")
    symbols = [f"S{index}" for index in range(adata.n_vars)]
    adata.var["symbol"] = symbols
    ids = [str(name) for name in adata.var_names]
    atlas = paired(adata, tmp_path / "input")
    pairs = _network(ids, 5, (5, 20), 4).select("source", "target")
    by_symbol = pairs.with_columns(
        pl.col("target").replace(dict(zip(ids, symbols, strict=True)))
    )
    expected = _decoupler("ulm", adata, pairs)
    for scored in (
        atlas.score_gene_sets(pairs, layer="counts"),
        atlas.score_gene_sets(by_symbol, by="symbol", layer="counts"),
    ):
        _assert_scores(
            scored,
            "ulm",
            expected,
            relative=tolerance("score_gene_sets.ulm"),
            absolute=tolerance("score_gene_sets.ulm_near_zero"),
        )
    one = atlas.score_genes(ids[:5], layer="counts", n_bins=4, seed=0)
    other = atlas.score_genes(
        symbols[:5], by="symbol", layer="counts", n_bins=4, seed=0
    )
    assert one.pull("score").equals(other.pull("score"))


def test_scores_are_the_same_on_any_threads_and_after_a_filter(
    pbmc: tuple[AnnData, Path], tmp_path: Path
) -> None:
    """A filter in the plan gives the scores of the data filtered before; a sink keeps
    them; the plan's own JSON gives them again."""
    adata, store = pbmc
    names = [str(name) for name in adata.var_names]
    network = _network(names, 20, (5, 100), 5)
    keep = _cells_with(adata) >= 30

    def scored(atlas: _cytoplex.Atlas) -> _cytoplex.Atlas:
        return (
            atlas.score_gene_sets(network)
            .score_gene_sets(network, method="aucell")
            .score_genes(names[100:140], seed=0)
        )

    atlas = scored(_scan(store).filter(cells_detected() >= 30))
    expected = atlas.cells.to_polars(threads=1)
    assert atlas.cells.to_polars(threads=8).equals(expected)
    assert cytoplex.from_json(atlas.to_json()).cells.to_polars().equals(expected)
    small = adata[:, keep].copy()
    small.write_h5ad(tmp_path / "small.h5ad")
    cytoplex.convert(tmp_path / "small.h5ad", tmp_path / "small.cpx", layer="log1p")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # genes of the list that are gone
        again = scored(_scan(tmp_path / "small.cpx")).cells.to_polars()
    # A set left too short is null after a filter in the plan, and absent here.
    for column in expected.columns:
        if column in again.columns:
            assert again[column].equals(expected[column]), column
        else:
            assert expected[column].null_count() == expected.height, column
    atlas.sink_zarr(tmp_path / "out.cpx")
    stored = cytoplex.scan(tmp_path / "out.cpx").cells.to_polars()
    assert stored.equals(expected)


def test_scores_feed_later_steps(pbmc: tuple[AnnData, Path]) -> None:
    adata, store = pbmc
    genes = ["CD79A", "MS4A1", "CD79B"]
    atlas = _scan(store).score_genes(genes, into="b_cell", seed=0)
    high = atlas.filter(cytoplex.cell_column("b_cell") > 1)
    expected = _scanpy_score(adata, genes, random_state=0)
    assert high.count_cells() == int((expected > 1).sum())
    # Written again under the same name, the later one wins.
    twice = atlas.score_genes(["NKG7", "GNLY"], into="b_cell", seed=0)
    assert twice.cells.to_polars().columns == atlas.cells.to_polars().columns
    expected = _scanpy_score(adata, ["NKG7", "GNLY"], random_state=0)
    np.testing.assert_allclose(
        twice.pull("b_cell").to_numpy(), expected, atol=tolerance("score_genes.values")
    )


def test_missing_genes_are_ignored_with_a_warning(pbmc: tuple[AnnData, Path]) -> None:
    atlas = _scan(pbmc[1])
    with pytest.warns(UserWarning, match="ignores 2 genes .*'nope', 'none'"):
        scored = atlas.score_genes(["nope", "CD79A", "none"], seed=0)
    alone = atlas.score_genes(["CD79A"], seed=0)
    assert scored.pull("score").equals(alone.pull("score"))


def _refusals(atlas: _cytoplex.Atlas) -> list[tuple[str, Any]]:
    """What each message says, and the call."""
    pairs = pl.DataFrame({"source": ["a"] * 3, "target": ["CD79A", "MS4A1", "NKG7"]})
    genes, sets = atlas.score_genes, atlas.score_gene_sets
    one = ["CD79A"]
    return [
        ("none of the genes", lambda: genes(["nope"], seed=0)),
        ("none of the genes", lambda: genes([], seed=0)),
        ("ctrl_size", lambda: genes(one, ctrl_size=0, seed=0)),
        ("n_bins", lambda: genes(one, n_bins=1, seed=0)),
        ("32 bits", lambda: genes(one, seed=2**32)),
        ("is not in it", lambda: genes(one, gene_pool=["MS4A1"], seed=0)),
        ("into", lambda: genes(one, into="cell_id", seed=0)),
        ("n_bins", lambda: genes(one, n_bins=10**6, seed=0).pull("score")),
        ("", lambda: genes(one, gene_pool=one, n_bins=2, seed=0).pull("score")),
        ("no set has 5 or more", lambda: sets(pairs)),
        ("min_targets", lambda: sets(pairs, min_targets=0)),
        ("source", lambda: sets(pairs.drop("source"), min_targets=1)),
        ("target", lambda: sets(pairs.with_columns(target=pl.lit(1)))),
        ("weight", lambda: sets(pairs.with_columns(weight=pl.lit("1")))),
        ("NaN", lambda: sets(pairs.with_columns(weight=pl.lit(float("nan"))))),
        ("null", lambda: sets(pairs.with_columns(weight=pl.lit(None, pl.Float64)))),
        ("more than once", lambda: sets(pl.concat([pairs, pairs]))),
        (
            "without .:",
            lambda: sets(pairs.with_columns(source=pl.lit("a:b")), min_targets=1),
        ),
        ("n_up", lambda: sets(pairs, method="aucell", n_up=1, min_targets=1)),
        (
            "n_up",
            lambda: sets(pairs, method="aucell", n_up=10**6, min_targets=1).pull(
                "aucell_a"
            ),
        ),
    ]


@pytest.mark.parametrize("case", range(20))
def test_what_cannot_be_scored_is_refused(
    pbmc: tuple[AnnData, Path], case: int
) -> None:
    refusals = _refusals(_scan(pbmc[1]))
    assert len(refusals) == 20
    message, call = refusals[case]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(cytoplex.PlanError, match=message) as raised:
            call()
    print(raised.value)
    assert raised.value.code == "CP-E215"


@pytest.mark.parametrize("name", ["score_genes", "score_gene_sets", "with_cells"])
def test_a_nul_in_a_column_name_is_refused(
    pbmc: tuple[AnnData, Path], name: str
) -> None:
    """Polars aborts the process on such a name."""
    atlas = _scan(pbmc[1])
    pairs = pl.DataFrame({"source": ["a\0b"], "target": ["CD79A"]})
    calls = {
        "score_genes": lambda: atlas.score_genes(["CD79A"], into="a\0b", seed=0),
        "score_gene_sets": lambda: atlas.score_gene_sets(pairs, min_targets=1),
        "with_cells": lambda: atlas.with_cells(**{"a\0b": cells}),
    }
    cells = cytoplex.cell_column("cell_id").is_not_null()
    with pytest.raises(cytoplex.PlanError, match="NUL") as raised:
        calls[name]()
    assert raised.value.code == "CP-E215"


def test_other_refusals(pbmc: tuple[AnnData, Path], tmp_path: Path) -> None:
    atlas = _scan(pbmc[1])
    pairs = pl.DataFrame({"source": ["a"], "target": ["CD79A"]})
    with pytest.raises(cytoplex.ExpressionError):
        atlas.score_gene_sets(pairs.lazy())  # pyright: ignore[reportArgumentType]
    with pytest.raises(cytoplex.PlanError):
        atlas.score_gene_sets(pairs, method="mlm", min_targets=1)  # pyright: ignore[reportArgumentType]
    # Not a finite value: both references stop or skip, cytoplex names it.
    adata = AnnData(csr_matrix(np.array([[1, np.inf], [2, 1]], dtype=np.float32)))
    adata.var_names = ["g0", "g1"]
    broken = paired(adata, tmp_path / "broken")
    with pytest.raises(cytoplex.PlanError, match="inf"):
        broken.score_genes(["g0"], layer="counts", n_bins=2, seed=0).pull("score")


def test_symbols_of_several_features(tmp_path: Path) -> None:
    adata = make_matrix("sparse")
    adata.var["symbol"] = ["twice", "twice"] + [f"S{i}" for i in range(2, adata.n_vars)]
    atlas = paired(adata, tmp_path / "input").with_default_layer("counts")
    with pytest.raises(cytoplex.ResolutionError) as raised:
        atlas.score_genes(["twice"], by="symbol", seed=0)
    assert raised.value.code == "CP-E204"
    pairs = pl.DataFrame({"source": ["a"] * 2, "target": ["twice", "S5"]})
    with pytest.raises(cytoplex.PlanError, match="symbols of several features"):
        atlas.score_gene_sets(pairs, by="symbol", min_targets=1)
    # With one of the two gone, the symbol names the other.
    kept = atlas.select_features([str(name) for name in adata.var_names[1:]])
    assert (
        "ulm_a"
        in kept.score_gene_sets(pairs, by="symbol", min_targets=1)
        .cells.to_polars()
        .columns
    )


def test_without_cells(pbmc: tuple[AnnData, Path]) -> None:
    empty = _scan(pbmc[1]).filter(cytoplex.qc.total_counts() < 0)
    pairs = pl.DataFrame({"source": ["a"], "target": ["CD79A"]})
    scored = empty.score_genes(["CD79A"], seed=0)
    scored = scored.score_gene_sets(pairs, min_targets=1)
    scored = scored.score_gene_sets(pairs, method="aucell", min_targets=1)
    cells = scored.cells.to_polars()
    assert cells.height == 0
    assert cells.schema["ulm_a"] == pl.Float64
