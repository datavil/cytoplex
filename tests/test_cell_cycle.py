"""Cell cycle scores against scanpy's ``tl.score_genes_cell_cycle`` (issue #83).

What it does: compare the two scores and the phase of ``score_genes_cell_cycle`` with scanpy's
on pbmc3k, with the gene lists scanpy's tutorial uses, and on the matrices of
:mod:`parity.matrices`; check that they are those of two ``score_genes`` steps, that thread
counts, the plan's JSON and a store keep them, and what is refused.

The draws of the reference genes are tested in ``test_gene_scores.py``.
"""

# scanpy and pandas ship without complete type information; strict pyright cannot see their
# types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import warnings
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest

pytest.importorskip("scanpy")

import scanpy as sc
from anndata import AnnData
from fixtures.interop import to_anndata
from fixtures.registry import load_fixture
from parity import tolerance
from parity.matrices import MatrixName, make_matrix, paired
from parity.side_by_side import assert_close, to_dense
from scipy.sparse import csr_matrix

# The genes of Tirosh et al. 2016, as in scanpy's tutorial.
S_GENES = [
    "MCM5",
    "PCNA",
    "TYMS",
    "FEN1",
    "MCM2",
    "MCM4",
    "RRM1",
    "UNG",
    "GINS2",
    "MCM6",
    "CDCA7",
    "DTL",
    "PRIM1",
    "UHRF1",
    "MLF1IP",
    "HELLS",
    "RFC2",
    "RPA2",
    "NASP",
    "RAD51AP1",
    "GMNN",
    "WDR76",
    "SLBP",
    "CCNE2",
    "UBR7",
    "POLD3",
    "MSH2",
    "ATAD2",
    "RAD51",
    "RRM2",
    "CDC45",
    "CDC6",
    "EXO1",
    "TIPIN",
    "DSCC1",
    "BLM",
    "CASP8AP2",
    "USP1",
    "CLSPN",
    "POLA1",
    "CHAF1B",
    "BRIP1",
    "E2F8",
]
G2M_GENES = [
    "HMGB2",
    "CDK1",
    "NUSAP1",
    "UBE2C",
    "BIRC5",
    "TPX2",
    "TOP2A",
    "NDC80",
    "CKS2",
    "NUF2",
    "CKS1B",
    "MKI67",
    "TMPO",
    "CENPF",
    "TACC3",
    "FAM64A",
    "SMC4",
    "CCNB2",
    "CKAP2L",
    "CKAP2",
    "AURKB",
    "BUB1",
    "KIF11",
    "ANP32E",
    "TUBB4B",
    "GTSE1",
    "KIF20B",
    "HJURP",
    "CDCA3",
    "HN1",
    "CDC20",
    "TTK",
    "CDC25C",
    "KIF2C",
    "RANGAP1",
    "NCAPD2",
    "DLGAP5",
    "CDCA2",
    "CDCA8",
    "ECT2",
    "KIF23",
    "HMMR",
    "AURKA",
    "PSRC1",
    "ANLN",
    "LBR",
    "CKAP5",
    "CENPE",
    "CTCF",
    "NEK2",
    "G2E3",
    "GAS2L3",
    "CBX5",
    "CENPA",
]

MATRICES: tuple[MatrixName, ...] = ("sparse", "dense", "batches", "wide", "integers")
COLUMNS = ["S_score", "G2M_score", "phase"]


@pytest.fixture(scope="module")
def pbmc(tmp_path_factory: pytest.TempPathFactory) -> tuple[AnnData, Path]:
    """pbmc3k by gene symbol, log-normalised by scanpy, and the store."""
    adata = to_anndata(load_fixture("pbmc3k"))
    adata.var_names = [str(symbol) for symbol in adata.var["symbol"]]
    adata.var_names_make_unique()
    adata.var = adata.var[[]]
    sc.pp.filter_genes(adata, min_cells=3)
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    folder = tmp_path_factory.mktemp("cell_cycle")
    adata.write_h5ad(folder / "pbmc.h5ad")
    cytoplex.convert(folder / "pbmc.h5ad", folder / "pbmc.cpx", layer="log1p")
    return adata, folder / "pbmc.cpx"


def _scan(store: Path) -> cytoplex.Atlas:
    return cytoplex.scan(store).with_default_layer("log1p")


def _assert_scanpys(
    atlas: cytoplex.Atlas, adata: AnnData, s: list[str], g2m: list[str], **args: Any
) -> None:
    """The three columns of ``atlas`` are those scanpy gives."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sc.tl.score_genes_cell_cycle(adata, s_genes=s, g2m_genes=g2m, **args)
    ours = atlas.cells.to_polars()
    for name in COLUMNS[:2]:
        assert_close(
            ours[name].to_numpy(),
            adata.obs[name].to_numpy(dtype=np.float64),
            relative=0.0,
            absolute=tolerance("score_genes_cell_cycle.scores"),
        )
    assert ours["phase"].dtype == pl.Enum(["G1", "S", "G2M"])
    assert ours["phase"].to_list() == adata.obs["phase"].to_list()


@pytest.mark.parametrize(
    ("seed", "args"),
    [
        (0, {}),
        (7, {"ctrl_as_ref": False, "n_bins": 10}),
        (2**32 - 1, {"gene_pool": 3000}),
    ],
)
def test_pbmc3k_is_scanpys(
    pbmc: tuple[AnnData, Path], seed: int, args: dict[str, Any]
) -> None:
    adata, store = pbmc
    names = [str(name) for name in adata.var_names]
    s, g2m = S_GENES, G2M_GENES
    if "gene_pool" in args:
        # scanpy takes no gene outside the pool.
        s, g2m = ([gene for gene in genes if gene in names] for genes in (s, g2m))
        args = {**args, "gene_pool": [*names[: args["gene_pool"]], *s, *g2m]}
        args["gene_pool"] = list(dict.fromkeys(args["gene_pool"]))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atlas = _scan(store).score_genes_cell_cycle(
            s_genes=s, g2m_genes=g2m, seed=seed, **args
        )
    _assert_scanpys(atlas, adata, s, g2m, random_state=seed, **args)
    assert atlas.pull("phase").n_unique() == 3


@pytest.mark.parametrize("name", MATRICES)
def test_every_matrix_is_scanpys(name: MatrixName, tmp_path: Path) -> None:
    adata = make_matrix(name)
    adata.X = csr_matrix(to_dense(adata.X))
    genes = [str(gene) for gene in adata.var_names]
    s, g2m = genes[::7], genes[3::9]
    atlas = paired(adata, tmp_path / "input").score_genes_cell_cycle(
        s_genes=s, g2m_genes=g2m, layer="counts", n_bins=6, seed=5
    )
    _assert_scanpys(atlas, adata, s, g2m, random_state=5, n_bins=6)


def test_absent_genes_count_in_the_length_of_a_list(
    pbmc: tuple[AnnData, Path],
) -> None:
    """The shorter list sets how many reference genes are drawn, absent genes included."""
    adata, store = pbmc
    s, g2m = [*S_GENES[:6], "nope", "none"], G2M_GENES[:12]
    with pytest.warns(UserWarning, match="score_genes_cell_cycle ignores 2 genes"):
        atlas = _scan(store).score_genes_cell_cycle(s_genes=s, g2m_genes=g2m, seed=1)
    assert "ctrl_size=8" in str(atlas)
    _assert_scanpys(atlas, adata, s, g2m, random_state=1)


def test_it_is_two_gene_scores_on_any_threads_and_stored(
    pbmc: tuple[AnnData, Path], tmp_path: Path
) -> None:
    store = _scan(pbmc[1]).filter(cytoplex.qc.cells_detected() >= 30)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        atlas = store.score_genes_cell_cycle(
            s_genes=S_GENES, g2m_genes=G2M_GENES, seed=0, into=("s", "g2m", "stage")
        )
        size = min(len(S_GENES), len(G2M_GENES))
        apart = store.score_genes(S_GENES, into="s", ctrl_size=size, seed=0)
        apart = apart.score_genes(G2M_GENES, into="g2m", ctrl_size=size, seed=0)
    expected = atlas.cells.to_polars(threads=1)
    assert expected.columns[-3:] == ["s", "g2m", "stage"]
    assert expected.drop("stage").equals(apart.cells.to_polars())
    assert atlas.cells.to_polars(threads=8).equals(expected)
    assert cytoplex.from_json(atlas.to_json()).cells.to_polars().equals(expected)
    atlas.sink_zarr(tmp_path / "out.cpx")
    assert cytoplex.scan(tmp_path / "out.cpx").cells.to_polars().equals(expected)
    dividing = atlas.filter(cytoplex.cell_column("stage") != "G1")
    assert dividing.count_cells() == int((expected["stage"] != "G1").sum())
    assert atlas.pull("stage").equals(expected["stage"])
    assert atlas.to_anndata().obs["stage"].to_list() == expected["stage"].to_list()


def test_symbols_and_no_cells(tmp_path: Path) -> None:
    adata = make_matrix("sparse")
    ids = [str(name) for name in adata.var_names]
    adata.var["symbol"] = [f"S{index}" for index in range(adata.n_vars)]
    atlas = paired(adata, tmp_path / "input").with_default_layer("counts")
    by_id = atlas.score_genes_cell_cycle(
        s_genes=ids[:4], g2m_genes=ids[4:9], n_bins=3, seed=0
    )
    by_symbol = atlas.score_genes_cell_cycle(
        s_genes=["S0", "S1", "S2", "S3"],
        g2m_genes=["S4", "S5", "S6", "S7", "S8"],
        by="symbol",
        n_bins=3,
        seed=0,
    )
    assert by_id.cells.to_polars().equals(by_symbol.cells.to_polars())
    empty = atlas.filter(cytoplex.qc.total_counts() < 0).score_genes_cell_cycle(
        s_genes=ids[:4], g2m_genes=ids[4:9], n_bins=3, seed=0
    )
    cells = empty.cells.to_polars()
    assert (cells.height, cells.columns[-3:]) == (0, COLUMNS)


@pytest.mark.parametrize(
    ("message", "args"),
    [
        ("s_genes", {"s_genes": []}),
        ("g2m_genes", {"g2m_genes": ["nope"]}),
        ("of g2m_genes is not in it", {"gene_pool": ["PCNA", "TYMS"]}),
        ("n_bins", {"n_bins": 1}),
        ("32 bits", {"seed": 2**32}),
        ("two columns", {"into": ("a", "b", "a")}),
        ("into", {"into": ("a", "b", "cell_id")}),
    ],
)
def test_what_is_refused(
    pbmc: tuple[AnnData, Path], message: str, args: dict[str, Any]
) -> None:
    given: dict[str, Any] = {"s_genes": ["PCNA"], "g2m_genes": ["CDK1"], "seed": 0}
    with pytest.raises(cytoplex.PlanError, match=message) as raised:
        _scan(pbmc[1]).score_genes_cell_cycle(**{**given, **args})
    assert raised.value.code == "CP-E215"
    assert "score_genes_cell_cycle" in str(raised.value)
