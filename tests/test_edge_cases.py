"""Every analysis on small awkward data (issue #95, section 3).

What it does: run each step of :data:`STEPS` on each data set of :data:`CASES`, and each
step of :data:`EMBEDDING_STEPS` on each embedding of :data:`EMBEDDINGS`, on 1 and on 8
threads, which must give the same bits. A result is finite and without nulls unless
:data:`EXPECTED` or :data:`EXPECTED_EMBEDDINGS` says otherwise: a coded error that names the
problem, or the columns that hold a null or ``NaN`` (as in scanpy, or as ``deviations.md``
says). Then: the values against scanpy wherever it has an answer, the same cells in one block
of a store and spread over three, and the faults these cases found.

What it does not: layers with ``NaN`` or infinite values (``test_finite_values.py``), the
import and export of awkward data (``test_stress_inputs.py``), or larger random matrices
against scanpy (``test_stress_scanpy.py``).
"""

# anndata, pandas and scipy ship without complete type information; strict pyright would
# otherwise report every value that comes from them.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from functools import cached_property
from pathlib import Path
from typing import Any, Literal

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import Atlas, col, qc
from numpy.typing import NDArray
from polars.testing import assert_frame_equal
from scipy.sparse import csr_matrix

pytest.importorskip("scanpy")

import pandas as pd
from anndata import AnnData
from fixtures.celltypist_models import model_bytes
from parity.edge_references import LOGGED_REFERENCES, REFERENCES, logged
from parity.matrices import paired
from parity.side_by_side import SideBySide, to_dense

N_CELLS, N_FEATURES = 24, 12
Values = NDArray[np.float32]


# Data -----------------------------------------------------------------------------------


def _counts(n_cells: int = N_CELLS) -> Values:
    """Counts of ``N_FEATURES`` features; every second cell has more of the first four."""
    rng = np.random.default_rng(0)
    level = 2 * rng.gamma(2.0, 1.0, N_FEATURES)
    values = rng.poisson(level, (n_cells, N_FEATURES)).astype(np.float32)
    values[::2, :4] += 4
    return values


def _adata(
    values: Values,
    *,
    group: Sequence[str | None] | None = None,
    cells: Sequence[str] | None = None,
    features: Sequence[str] | None = None,
    embedding: Values | None = None,
) -> AnnData:
    """``values`` with groups, batches, replicates, a number and an embedding."""
    n_cells, n_features = values.shape
    rows = range(n_cells)
    names = list(cells or [f"c{row}" for row in rows])
    obs = pd.DataFrame(index=pd.Index(names, dtype=object))
    groups = ["ab"[row % 2] for row in rows] if group is None else list(group)
    obs["group"] = pd.Categorical(
        groups, categories=sorted({*filter(None, groups)} or {"a"})
    )
    obs["batch"] = pd.Categorical(["xy"[row // 2 % 2] for row in rows])
    obs["replicate"] = pd.Categorical([f"r{row // 2 % 4}" for row in rows])
    obs["number"] = np.arange(n_cells, dtype=np.float64) % 7
    names = list(features or [f"f{column}" for column in range(n_features)])
    var = pd.DataFrame(index=pd.Index(names, dtype=object))
    adata = AnnData(csr_matrix(values), obs=obs, var=var)
    adata.obsm["X_pca"] = _points(n_cells) if embedding is None else embedding
    adata.obsm["other"] = _points(n_cells)[::-1]
    return adata


def _points(n_cells: int = N_CELLS) -> Values:
    """An embedding with every second cell somewhere else."""
    points = np.random.default_rng(5).normal(size=(n_cells, 4)).astype(np.float32)
    points[::2] += 3
    return points


def _with(*changes: tuple[Any, float]) -> Values:
    """The counts with a value put at each place."""
    values = _counts()
    for at, value in changes:
        values[at] = value
    return values


_ODD = ["é", "e\u0301", "基因", "\U0001f9ec x", "a b", " lead", "a:b", "a/b", '"q"']
CASES: dict[str, Callable[[], AnnData]] = {
    "ordinary": lambda: _adata(_counts()),
    "no cells": lambda: _adata(_counts(0)),
    "one cell": lambda: _adata(_counts(1)),
    "two cells": lambda: _adata(_counts(2)),
    "three cells": lambda: _adata(_counts(3)),
    "no features": lambda: _adata(_counts()[:, :0]),
    "one feature": lambda: _adata(_counts()[:, :1]),
    "no counts": lambda: _adata(np.zeros_like(_counts())),
    "a cell without counts": lambda: _adata(_with((3, 0))),
    "a feature without counts": lambda: _adata(_with(((slice(None), 3), 0))),
    "a constant feature": lambda: _adata(_with(((slice(None), 3), 5))),
    "one value everywhere": lambda: _adata(np.full_like(_counts(), 3)),
    "the same cell": lambda: _adata(np.repeat(_counts(1), N_CELLS, 0)),
    "cells in pairs": lambda: _adata(np.repeat(_counts(N_CELLS // 2), 2, 0)),
    "a negative value": lambda: _adata(_with(((3, 2), -3))),
    "a small negative value": lambda: _adata(_with(((3, 2), -0.5))),
    "fractions": lambda: _adata(_counts() * 0.37),
    "a large count": lambda: _adata(_with(((3, 2), 3e9))),
    "above float32 together": lambda: _adata(
        _with(((3, 2), 3e38), ((3, 4), 3e38), ((4, 2), 3e38))
    ),
    "a tiny value": lambda: _adata(_with(((3, 2), 1e-40))),
    "a group of one cell": lambda: _adata(_counts(), group=["a", *"b" * 11, *"c" * 12]),
    "one group": lambda: _adata(_counts(), group=["a"] * N_CELLS),
    "missing labels": lambda: _adata(
        _counts(), group=[("a", "b", None)[row % 3] for row in range(N_CELLS)]
    ),
    "no labels": lambda: _adata(_counts(), group=[None] * N_CELLS),
    "odd names": lambda: _adata(
        _counts(),
        group=[("é", "基因")[row % 2] for row in range(N_CELLS)],
        cells=[f"細胞 {row}é" for row in range(N_CELLS)],
        features=[*_ODD, "NaN", "1", "null"],
    ),
}


class Data:
    """One data set as an atlas, with what the steps take beside it."""

    def __init__(self, adata: AnnData, folder: Path) -> None:
        self.adata = adata
        self.folder = folder
        self.names: list[str] = [str(name) for name in adata.var_names]
        self.counts = paired(adata, folder)

    @cached_property
    def log(self) -> Atlas:
        """With the layer ``log``: ``log1p`` of 10,000 counts per cell."""
        atlas = self.counts.normalize_total(1e4, layer="counts", into="n")
        return atlas.log1p(layer="n", into="log")

    @cached_property
    def own_pca(self) -> Atlas:
        """With the embedding ``own``: two components of ``log``."""
        return self.log.pca(layer="log", n_components=2, seed=0, into="own")

    @cached_property
    def graph(self) -> Atlas:
        """With the graphs of the given embedding."""
        return self.counts.neighbors("X_pca", n_neighbors=3)

    @cached_property
    def weighted(self) -> Atlas:
        """With the joint graph of the given embedding and the ordinary one, reversed."""
        pair = {"rna": "X_pca", "protein": "other"}
        return self.counts.weighted_neighbors(pair, n_neighbors=3, n_candidates=10)

    @cached_property
    def network(self) -> pl.DataFrame:
        """Two sets, the first four features and the next four."""
        sets = {"first": self.names[:4], "second": self.names[4:8]}
        rows = [(name, target) for name, targets in sets.items() for target in targets]
        return pl.DataFrame(
            rows or [("first", "none")], ["source", "target"], orient="row"
        )

    @cached_property
    def model(self) -> Path:
        """A CellTypist model of two types over the first features."""
        features = self.names[:3] or ["none"]
        weights = [1.0, -2.0, 0.5][: len(features)]
        path = self.folder / "model.pkl"
        path.write_bytes(model_bytes(["A", "B"], features, [weights], [0.1]))
        return path

    @cached_property
    def reference(self) -> Path:
        """An annotated store of the ordinary data with its PCA."""
        ordinary = Data(CASES["ordinary"](), self.folder / "ordinary")
        path = self.folder / "reference.cpx"
        ordinary.log.pca(layer="log", n_components=2, seed=0, into="R").sink_zarr(path)
        return path

    def table(self, **columns: Any) -> pl.DataFrame:
        """``columns`` beside the names of the features."""
        names = pl.Series("feature_id", self.names, dtype=pl.String)
        return pl.DataFrame({"feature_id": names, **columns})

    def background(self) -> pl.DataFrame:
        """What ``dsb_background`` could give: every feature varies."""
        n = len(self.names)
        mean = pl.Series([2.4] * n, dtype=pl.Float64)
        std = pl.Series([0.2] * n, dtype=pl.Float64)
        return self.table(
            mean=mean, std=std, n_droplets=pl.Series([50] * n, dtype=pl.UInt64)
        )

    def profile(self) -> pl.DataFrame:
        """What ``ambient_profile`` could give."""
        return self.table(
            counts=pl.Series(
                [1.0 + row for row in range(len(self.names))], dtype=pl.Float64
            )
        )


# Steps ----------------------------------------------------------------------------------

Step = Callable[[Data, int], Any]


def _cells(atlas: Atlas, threads: int) -> pl.DataFrame:
    """The cell columns a step added."""
    given = ["group", "batch", "replicate", "number", "keep"]
    return atlas.cells.to_polars(threads=threads).drop(given, strict=False)


def _features(atlas: Atlas, threads: int) -> pl.DataFrame:
    return atlas.features.to_polars(threads=threads)


def _layer(make: Callable[[Data], Atlas], name: str = "out") -> Step:
    return lambda data, threads: make(data).layer(name).to_scipy(threads=threads)


def _embedding(make: Callable[[Data], Atlas], name: str) -> Step:
    return lambda data, threads: make(data).embedding(name).to_numpy(threads=threads)


def _hvg(
    flavor: Literal["seurat", "cell_ranger", "seurat_v3", "pearson_residuals"],
    n_top_genes: int | None = 3,
    batch_key: str | None = None,
) -> Step:
    layer = "log" if flavor in ("seurat", "cell_ranger") else "counts"
    return lambda data, threads: _features(
        data.log.highly_variable_genes(
            layer=layer, flavor=flavor, n_top_genes=n_top_genes, batch_key=batch_key
        ),
        threads,
    )


def _markers(method: Literal["wilcoxon", "t-test"] = "wilcoxon", **more: Any) -> Step:
    options: dict[str, Any] = {"layer": "log", **more}
    return lambda data, threads: data.log.rank_genes_groups(
        "group", method=method, threads=threads, **options
    ).collect()


def _some(names: list[str], start: int, stop: int) -> list[str]:
    return names[start:stop] or ["none"]


def _moments(data: Data) -> Atlas:
    """The counts and their double as the two layers of a velocity."""
    atlas = data.graph.normalize_total(layer="counts", into="spliced")
    atlas = atlas.normalize_total(layer="counts", into="unspliced", target_sum=10.0)
    return atlas.velocity_moments()


#: The steps that read a layer or the cells' table.
STEPS: dict[str, Step] = {
    "qc of cells": lambda data, threads: _cells(
        data.counts.with_cells(
            total=qc.total_counts(),
            detected=qc.features_detected(),
            top=qc.percent_counts_in_top_features(2),
        ),
        threads,
    ),
    "qc of features": lambda data, threads: _features(
        data.counts.with_features(
            total=qc.feature_total_counts(),
            detected=qc.cells_detected(),
            mean=qc.feature_mean_counts(),
            dropout=qc.percent_dropout(),
        ),
        threads,
    ),
    "is_outlier": lambda data, threads: _cells(
        data.counts.with_cells(
            alone=qc.is_outlier(qc.total_counts(), 3),
            grouped=qc.is_outlier(qc.total_counts(), 3, by="group"),
        ),
        threads,
    ),
    "normalize_total": _layer(lambda data: data.counts.normalize_total(into="out")),
    "log1p": _layer(lambda data: data.counts.log1p(into="out")),
    "scale": _layer(lambda data: data.counts.scale(into="out")),
    "scale, not centred": _layer(
        lambda data: data.counts.scale(into="out", zero_center=False, max_value=3)
    ),
    "hvg": _hvg("seurat", None),
    "hvg, batches": _hvg("seurat", batch_key="group"),
    "hvg, cell_ranger": _hvg("cell_ranger"),
    "hvg, seurat_v3": _hvg("seurat_v3"),
    "hvg, pearson": _hvg("pearson_residuals"),
    "pearson residuals": _layer(
        lambda data: data.counts.normalize_pearson_residuals(into="out")
    ),
    "regress_out": _layer(lambda data: data.counts.regress_out("number", into="out")),
    "regress_out, groups": _layer(
        lambda data: data.counts.regress_out("group", into="out")
    ),
    "downsample, per cell": _layer(
        lambda data: data.counts.downsample_counts(10, seed=0, into="out")
    ),
    "downsample, in all": _layer(
        lambda data: data.counts.downsample_counts(total_counts=50, seed=0, into="out")
    ),
    "tfidf": _layer(lambda data: data.counts.tfidf(into="out")),
    "clr": _layer(lambda data: data.counts.normalize_clr(into="out")),
    "clr, per feature": _layer(
        lambda data: data.counts.normalize_clr(into="out", per="feature")
    ),
    "dsb": _layer(
        lambda data: data.counts.normalize_dsb(data.background(), into="out")
    ),
    "dsb_background": lambda data, threads: data.counts.dsb_background(
        None, min_counts=1, threads=threads
    ),
    "ambient_profile": lambda data, threads: data.counts.ambient_profile(
        threads=threads
    ),
    "remove_ambient": _layer(
        lambda data: data.counts.remove_ambient(
            data.profile(), clusters="group", contamination=0.1, into="out"
        )
    ),
    "lsi": _embedding(lambda data: data.counts.lsi(n_components=2, seed=0), "X_lsi"),
    "pca": _embedding(lambda data: data.own_pca, "own"),
    "pca, default size": _embedding(
        lambda data: data.log.pca(layer="log", seed=0, into="all"), "all"
    ),
    "pca to umap and leiden": lambda data, threads: _cells(
        data.own_pca.neighbors("own", n_neighbors=3)
        .umap(seed=0, n_epochs=5)
        .leiden(seed=0)
        .with_cells(x=cytoplex.cell_embedding("X_umap", 0)),
        threads,
    ),
    "scrublet": lambda data, threads: _cells(
        data.counts.scrublet(seed=0, n_prin_comps=2), threads
    ),
    "score_genes": lambda data, threads: _cells(
        data.log.score_genes(
            _some(data.names, 0, 2), layer="log", ctrl_size=2, n_bins=3, seed=0
        ),
        threads,
    ),
    "cell cycle": lambda data, threads: _cells(
        data.log.score_genes_cell_cycle(
            s_genes=_some(data.names, 0, 2),
            g2m_genes=_some(data.names, 2, 4),
            layer="log",
            n_bins=3,
            seed=0,
        ),
        threads,
    ),
    "ulm": lambda data, threads: _cells(
        data.log.score_gene_sets(data.network, layer="log", min_targets=1), threads
    ),
    "aucell": lambda data, threads: _cells(
        data.log.score_gene_sets(
            data.network, layer="log", method="aucell", min_targets=1, n_up=5, seed=0
        ),
        threads,
    ),
    "cell types": lambda data, threads: _cells(
        data.log.annotate_cell_types(data.model, layer="log"), threads
    ),
    "cell types, votes": lambda data, threads: _cells(
        data.log.annotate_cell_types(data.model, layer="log", clusters="group"), threads
    ),
    "transfer_labels": lambda data, threads: _cells(
        data.log.transfer_labels(
            data.reference, "group", layer="log", embedding="R", n_neighbors=3, into="t"
        ),
        threads,
    ),
    "aggregate": _layer(lambda data: data.counts.aggregate("group"), "counts"),
    "aggregate, mean": _layer(
        lambda data: data.counts.aggregate("group", how="mean"), "counts"
    ),
    "wilcoxon": _markers(),
    "wilcoxon of counts": _markers(layer="counts", pts=True),
    "t-test": _markers("t-test", mean_in_log_space=True),
    "deseq2": lambda data, threads: (
        data.counts.aggregate(["group", "replicate"])
        .differential_expression(
            "group",
            test="a",
            reference="b",
            filter_by_expression=False,
            threads=threads,
        )
        .collect()
    ),
    "sample": lambda data, threads: _cells(data.counts.sample(n=5, seed=0), threads),
    "sample, groups": lambda data, threads: _cells(
        data.counts.sample(n=5, by="group", seed=0), threads
    ),
    "over_representation": lambda data, threads: cytoplex.over_representation(
        _markers()(data, threads),
        data.network,
        selected=pl.col("log_fold_change") > 0,
        groupby="group",
        min_targets=1,
    ),
    "gsea": lambda data, threads: cytoplex.gsea(
        _markers()(data, threads),
        data.network,
        groupby="group",
        n_permutations=100,
        seed=0,
        min_targets=1,
        threads=threads,
    ),
}

#: The steps that read an embedding or its graph.
EMBEDDING_STEPS: dict[str, Step] = {
    "neighbors": lambda data, threads: data.graph.graph("connectivities").to_scipy(
        threads=threads
    ),
    "neighbors, cosine": lambda data, threads: (
        data.counts.neighbors("X_pca", n_neighbors=3, metric="cosine")
        .graph("distances")
        .to_scipy(threads=threads)
    ),
    "neighbors, approximate": lambda data, threads: (
        data.counts.neighbors("X_pca", n_neighbors=3, search="approximate", seed=0)
        .graph("distances")
        .to_scipy(threads=threads)
    ),
    "neighbors, default": lambda data, threads: (
        data.counts.neighbors("X_pca").graph("distances").to_scipy(threads=threads)
    ),
    "leiden": lambda data, threads: _cells(data.graph.leiden(seed=0), threads),
    "louvain": lambda data, threads: _cells(data.graph.louvain(seed=0), threads),
    "leiden of a group": lambda data, threads: _cells(
        data.graph.leiden(seed=0, restrict_to=("group", ["a"])), threads
    ),
    "umap": _embedding(lambda data: data.graph.umap(seed=0, n_epochs=20), "X_umap"),
    "tsne": _embedding(
        lambda data: data.counts.tsne("X_pca", perplexity=2, n_epochs=250, seed=0),
        "X_tsne",
    ),
    "diffmap": _embedding(
        lambda data: data.graph.diffmap(n_components=3, seed=0), "X_diffmap"
    ),
    "dpt": lambda data, threads: _cells(
        data.graph.diffmap(n_components=3, seed=0).dpt("c0", n_components=3), threads
    ),
    "moments": _layer(lambda data: _moments(data), "Mu"),
    "velocity": _layer(lambda data: _moments(data).velocity(), "velocity"),
    "velocity, features": lambda data, threads: _features(
        _moments(data).velocity(), threads
    ),
    "paga": lambda data, threads: data.graph.paga(
        "group", graph="connectivities", threads=threads
    ).collect(),
    "weighted_neighbors": lambda data, threads: data.weighted.graph(
        "distances"
    ).to_scipy(threads=threads),
    "weighted_neighbors, shared": lambda data, threads: data.weighted.graph(
        "shared_neighbors"
    ).to_scipy(threads=threads),
    "weighted_neighbors, weights": lambda data, threads: _cells(data.weighted, threads),
    "weighted_neighbors, umap": _embedding(
        lambda data: data.weighted.umap(seed=0, n_epochs=20), "X_umap"
    ),
    "metacells": lambda data, threads: _cells(
        data.counts.metacells("X_pca", n_metacells=3, seed=0), threads
    ),
    "harmony": _embedding(
        lambda data: data.counts.harmony_integrate(
            "group", "X_pca", n_clusters=2, seed=0
        ),
        "X_pca_harmony",
    ),
}
EMBEDDINGS: dict[str, Callable[[], AnnData]] = {
    "ordinary": lambda: _adata(_counts()),
    **{
        name: CASES[name]
        for name in ("no cells", "one cell", "two cells", "three cells")
    },
    **{
        name: CASES[name]
        for name in ("a group of one cell", "one group", "missing labels", "no labels")
    },
    "one point": lambda: _adata(_counts(), embedding=np.ones_like(_points())),
    "the origin": lambda: _adata(_counts(), embedding=np.zeros_like(_points())),
    "points in pairs": lambda: _adata(
        _counts(), embedding=np.repeat(_points(N_CELLS // 2), 2, 0)
    ),
    "a point at the origin": lambda: _adata(
        _counts(), embedding=np.r_[np.zeros((1, 4), np.float32), _points()[1:]]
    ),
    "far from the origin": lambda: _adata(_counts(), embedding=_points() + 1e7),
    "huge": lambda: _adata(_counts(), embedding=_points() * np.float32(1e37)),
    "tiny": lambda: _adata(_counts(), embedding=_points() * np.float32(1e-30)),
    "a NaN": lambda: _adata(
        _counts(), embedding=np.where(_points() == _points()[1, 1], np.nan, _points())
    ),
}


# Results --------------------------------------------------------------------------------


def _numbers(result: Any) -> NDArray[Any]:
    return np.asarray(result.data if hasattr(result, "tocsr") else result)


def _run(step: Step, data: Data, threads: int) -> Any:
    """The result, or the coded error as text; anything else raised fails the test."""
    try:
        return step(data, threads)
    except cytoplex.CytoplexError as error:
        assert error.hint, error.code
        return str(error).split("\n")[0]


def _missing(result: Any) -> str:
    """What is not a finite number: the columns with one, or ``"values"``."""
    if not isinstance(result, pl.DataFrame):
        return "" if np.isfinite(_numbers(result)).all() else "values"
    return ", ".join(
        column.name
        for column in result
        if column.null_count()
        or (column.dtype.is_float() and not column.is_finite().all())
    )


def _assert_same(first: Any, second: Any, *, relative: float = 0.0) -> None:
    """Equal bits, or float values within ``relative``."""
    if isinstance(first, str):
        assert first == second
    elif isinstance(first, pl.DataFrame):
        assert_frame_equal(
            first, second, check_exact=not relative, rel_tol=relative, abs_tol=relative
        )
    elif hasattr(first, "tocsr"):
        np.testing.assert_array_equal(first.indptr, second.indptr)
        np.testing.assert_array_equal(first.indices, second.indices)
        _assert_same(first.data, second.data, relative=relative)
    elif relative:
        np.testing.assert_allclose(first, second, relative, relative)
    else:
        assert (first.dtype, first.shape) == (second.dtype, second.shape)
        assert first.tobytes() == second.tobytes()


# What is expected ------------------------------------------------------------------------

#: The steps of one data set that share an outcome, by that outcome: the columns that hold a
#: null or NaN, or the code of an error and a part of its message. ``""`` is a finite result.
Outcomes = dict[str, tuple[str, ...]]

MARKERS = ("wilcoxon", "wilcoxon of counts", "t-test", "over_representation", "gsea")
PCA = ("pca", "pca to umap and leiden")
DOWNSAMPLE = ("downsample, per cell", "downsample, in all")
WHOLE = ("hvg, seurat_v3", "hvg, pearson", "pearson residuals", "remove_ambient")
COUNTS = ("tfidf", "clr", "clr, per feature", "dsb", "dsb_background")
LOG = (
    *("hvg", "hvg, batches", "hvg, cell_ranger", *PCA, "pca, default size"),
    *("score_genes", "cell cycle", "ulm", "aucell", "cell types", "cell types, votes"),
    *("transfer_labels", "wilcoxon", "t-test", "over_representation", "gsea"),
)
GRAPH = (
    *("neighbors", "neighbors, cosine", "neighbors, approximate", "leiden", "louvain"),
    *("leiden of a group", "umap", "diffmap", "dpt", "paga"),
    *("moments", "velocity", "velocity, features"),
)

NO_DISPERSION = "dispersions, dispersions_norm"
FITTED = "log2_fold_change, log2_fold_change_se, statistic, p_value, adjusted_p_value"
ULM, AUCELL = "ulm_first, ulm_second", "aucell_first, aucell_second"
EQUAL_BINS = "CP-E215: two of them are equal"
SPAN = "CP-E215: too few or too few distinct means for span"
NO_DROPLETS = "CP-E215: fewer than 2 droplets are empty"
NO_AMBIENT = "CP-E215: no droplet has at least one count"
NO_COMPONENTS = "CP-E215: the plan has at most {} cells or features"
NO_DOUBLETS = "CP-E215: Scrublet needs at least 2"
NO_SET = "CP-E215: no set has 1 or more targets"
NO_GENES = "CP-E215: none of the genes is a feature of the plan"
ONE_CELL = "CP-E215: have only one cell, too few for a test"
NOT_WHOLE = "CP-E129: the counts must be whole non-negative numbers"
NOT_ACCEPTED = "CP-E214: differential_expression(..., {}) is not accepted"
FEW_CELLS = "CP-E215: {} cells reach neighbors"

#: What every data set gives unless it says otherwise. scanpy gives NaN where ``cell_ranger``
#: has a bin without spread, and ranks only the features it chooses.
USUAL: Outcomes = {
    "dispersions_norm": ("hvg, cell_ranger",),
    "highly_variable_rank": ("hvg, seurat_v3", "hvg, pearson"),
}


def _not_whole(value: str) -> Outcomes:
    """A layer with a value that is not a count."""
    return {f"CP-E215: the layer holds {value}": (*WHOLE, *DOWNSAMPLE)}


def _negative(value: str, normalized: str) -> Outcomes:
    """A layer with a negative ``value``, which is ``normalized`` in 10,000 counts."""
    return {
        f"CP-E215: it holds the value {normalized}, which has no log1p": LOG,
        f"CP-E215: the layer holds {value}": (
            *WHOLE,
            *DOWNSAMPLE,
            *COUNTS,
            "ambient_profile",
        ),
    }


EXPECTED: dict[str, Outcomes] = {
    "no cells": {
        "mean, dropout": ("qc of features",),
        "CP-E215: no cell reaches highly_variable_genes": (
            *(
                "hvg",
                "hvg, batches",
                "hvg, cell_ranger",
                "hvg, seurat_v3",
                "hvg, pearson",
            ),
        ),
        NO_DROPLETS: ("dsb_background",),
        NO_AMBIENT: ("ambient_profile",),
        NO_COMPONENTS.format(0): ("lsi", *PCA, "pca, default size"),
        "CP-E215: no cell has a group": MARKERS,
        NOT_ACCEPTED.format("test='a'"): ("deseq2",),
    },
    "one cell": {
        NO_DISPERSION: ("hvg", "hvg, batches"),
        EQUAL_BINS: ("hvg, cell_ranger",),
        "highly_variable_rank, variances_norm": ("hvg, seurat_v3",),
        NO_DROPLETS: ("dsb_background",),
        NO_COMPONENTS.format(1): ("lsi", *PCA),
        "CP-E215: 1 cell reaches pca": ("pca, default size",),
        NO_DOUBLETS: ("scrublet",),
        ONE_CELL: MARKERS,
        NOT_ACCEPTED.format("reference='b'"): ("deseq2",),
    },
    "two cells": {
        NO_DISPERSION: ("hvg", "hvg, batches"),
        EQUAL_BINS: ("hvg, cell_ranger",),
        SPAN: ("hvg, seurat_v3",),
        FEW_CELLS.format(2): ("pca to umap and leiden",),
        NO_DOUBLETS: ("scrublet",),
        ONE_CELL: MARKERS,
        "CP-E129: leave no replicate to estimate a dispersion": ("deseq2",),
    },
    "three cells": {
        "dispersions_norm": ("hvg", "hvg, batches", "hvg, cell_ranger"),
        ONE_CELL: MARKERS,
    },
    "no features": {
        "": ("hvg, cell_ranger", "hvg, seurat_v3", "hvg, pearson"),
        "top": ("qc of cells",),
        NO_DROPLETS: ("dsb_background",),
        NO_AMBIENT: ("ambient_profile",),
        NO_COMPONENTS.format(0): ("lsi", *PCA, "pca, default size"),
        NO_DOUBLETS: ("scrublet",),
        NO_GENES: ("score_genes", "cell cycle"),
        NO_SET: ("ulm", "aucell", "over_representation", "gsea"),
        "CP-E215: none of its 1 genes is a feature": (
            "cell types",
            "cell types, votes",
        ),
        "CP-E224: the atlas has 0 of the 12 features": ("transfer_labels",),
        "CP-E129: filter_by_expression keeps none of the 0 features": ("deseq2",),
    },
    "one feature": {
        "": ("hvg, pearson",),
        NO_DISPERSION: ("hvg", "hvg, batches"),
        EQUAL_BINS: ("hvg, cell_ranger",),
        SPAN: ("hvg, seurat_v3",),
        "CP-E215: only 1 reach the step": ("dsb",),
        NO_COMPONENTS.format(1): ("lsi", *PCA),
        NO_DOUBLETS: ("scrublet",),
        "CP-E215: 1 genes cannot fill that many bins": ("score_genes",),
        NO_GENES: ("cell cycle",),
        "ulm_first": ("ulm",),
        "CP-E215: only 1 features have a value": ("aucell",),
        "CP-E224: the atlas has 1 of the 12 features": ("transfer_labels",),
        NO_SET: ("gsea",),
    },
    "no counts": {
        "top": ("qc of cells",),
        NO_DISPERSION: ("hvg",),
        EQUAL_BINS: ("hvg, cell_ranger",),
        NO_DROPLETS: ("dsb_background",),
        NO_AMBIENT: ("ambient_profile",),
        NO_DOUBLETS: ("scrublet",),
        ULM: ("ulm",),
        AUCELL: ("aucell",),
        "CP-E129: every feature has a zero count in some sample": ("deseq2",),
        "normalized_score": ("gsea",),
    },
    "a cell without counts": {
        "top": ("qc of cells",),
        "doublet_score, predicted_doublet": ("scrublet",),
        ULM: ("ulm",),
        AUCELL: ("aucell",),
    },
    "a feature without counts": {NO_DISPERSION: ("hvg",), FITTED: ("deseq2",)},
    "one value everywhere": {
        NO_DISPERSION: ("hvg", "hvg, batches"),
        EQUAL_BINS: ("hvg, cell_ranger",),
        "CP-E215: no feature of the batch passes": ("scrublet",),
        ULM: ("ulm",),
        "normalized_score": ("gsea",),
    },
    "the same cell": {
        NO_DISPERSION: ("hvg", "hvg, batches"),
        EQUAL_BINS: ("hvg, cell_ranger",),
        "CP-E215: 24 scored cells and 1 highly variable genes": ("scrublet",),
        FITTED: ("deseq2",),
        "normalized_score": ("gsea",),
    },
    "cells in pairs": {"normalized_score": ("gsea",)},
    "a negative value": {
        "CP-E215: it holds the value -3, which has no log1p": ("log1p",),
        "CP-E215: median total it holds the value -6.1363635": ("scrublet",),
        **_negative("-3", "-1363.6364"),
    },
    "a small negative value": {
        NOT_WHOLE: ("deseq2",),
        **_negative("-0.5", "-204.08163"),
    },
    "fractions": {NOT_WHOLE: ("deseq2",), **_not_whole("4.44")},
    "a large count": {
        "log_fold_change": ("wilcoxon of counts",),
        "p_value, adjusted_p_value": ("deseq2",),
    },
    "above float32 together": {
        SPAN: ("hvg, seurat_v3",),
        "CP-E215: which is not a count": DOWNSAMPLE,
        "CP-E215: the coordinates of cell 3 are above the largest float32": ("lsi",),
        "CP-E215: add up to more than float32 can scale": (
            "normalize_total",
            "scrublet",
            *LOG,
        ),
        "log_fold_change": ("wilcoxon of counts",),
        "p_value, adjusted_p_value": ("deseq2",),
    },
    "a tiny value": _not_whole("0.000000000000000000000000000000000000000099999"),
    "a group of one cell": {ONE_CELL: MARKERS},
    "one group": {
        "log_fold_change": ("wilcoxon", "t-test"),
        "log_fold_change, fraction_in_reference": ("wilcoxon of counts",),
        NOT_ACCEPTED.format("reference='b'"): ("deseq2",),
        NO_SET: ("over_representation",),
        "normalized_score": ("gsea",),
    },
    "missing labels": {
        "grouped": ("is_outlier",),
        "CP-E215: cell 'c2' has no batch": ("hvg, batches",),
        "CP-E215: cell 'c2' has no category": ("regress_out, groups",),
        "CP-E215: cell 'c2' has no cluster": ("remove_ambient", "cell types, votes"),
        "CP-E215: cell 'c2' has no group": ("sample, groups",),
    },
    "no labels": {
        "grouped": ("is_outlier",),
        "CP-E215: cell 'c0' has no batch": ("hvg, batches",),
        "CP-E215: cell 'c0' has no category": ("regress_out, groups",),
        "CP-E215: cell 'c0' has no cluster": ("remove_ambient", "cell types, votes"),
        "CP-E215: cell 'c0' has no group": ("sample, groups",),
        "CP-E215: no cell has a group": MARKERS,
        NOT_ACCEPTED.format("test='a'"): ("deseq2",),
    },
    "odd names": {
        "CP-E224: the atlas has 0 of the 12 features": ("transfer_labels",),
        NOT_ACCEPTED.format("test='a'"): ("deseq2",),
    },
}

#: The pseudotime of a cell that no path of the graph reaches is infinite, as in scanpy.
UNREACHED: Outcomes = {"dpt_pseudotime": ("dpt",)}


WEIGHTED = (
    *("weighted_neighbors", "weighted_neighbors, shared"),
    *("weighted_neighbors, weights", "weighted_neighbors, umap"),
)


def _few_cells(n_cells: int) -> Outcomes:
    """An embedding of fewer cells than any step here can use."""
    return {
        FEW_CELLS.format(n_cells): (*GRAPH, "neighbors, default"),
        f"CP-E215: {n_cells} cells reach the step": WEIGHTED,
        f"CP-E215: perplexity=2) is invalid: {n_cells} cells": ("tsne",),
        f"CP-E215: the plan has {n_cells} cells, fewer than": ("metacells",),
    }


NO_START = "CP-E215: each cluster starts at a cell"
EXPECTED_EMBEDDINGS: dict[str, Outcomes] = {
    "no cells": {**_few_cells(0), NO_START: ("harmony",)},
    "one cell": {**_few_cells(1), NO_START: ("harmony",)},
    "two cells": _few_cells(2),
    "three cells": {
        FEW_CELLS.format(3): ("neighbors, default",),
        "CP-E215: 3 cells reach the step": WEIGHTED,
        "CP-E215: n_components=3) is invalid: 3 cells": ("diffmap", "dpt"),
    },
    "missing labels": {
        "leiden_R": ("leiden of a group",),
        "CP-E215: cell 'c2' has no batch": ("harmony",),
    },
    "no labels": {
        "CP-E215: no cell reaching the step has a label": ("leiden of a group",),
        "CP-E215: no cell has a label in it": ("paga",),
        "CP-E215: cell 'c0' has no batch": ("harmony",),
    },
    "one point": {"": ("dpt",)},
    "the origin": {"": ("dpt",)},
    "a NaN": {
        "CP-E215: row 1, component 1 is not finite": (*GRAPH, "neighbors, default"),
        "CP-E215: row 1, component 1 is NaN": ("tsne", *WEIGHTED),
        "CP-E215: needs finite coordinates": ("metacells",),
        "CP-E215: cell 1 has a value that is not finite": ("harmony",),
    },
}


def _by_step(*outcomes: Outcomes) -> dict[str, str]:
    """The outcome of each step named; a later table wins."""
    return {
        step: text
        for table in outcomes
        for text, steps in table.items()
        for step in steps
    }


# Tests ----------------------------------------------------------------------------------


def _check(data: Data, steps: dict[str, Step], expected: dict[str, str]) -> None:
    """Every step gives what is expected, with the same bits on 1 and on 8 threads."""
    assert set(expected) <= set(steps)
    for name, step in steps.items():
        one = _run(step, data, 1)
        _assert_same(one, _run(step, data, 8))
        text = expected.get(name, "")
        if not isinstance(one, str):
            assert _missing(one) == text, name
            continue
        code, _, part = text.partition(": ")
        assert code and one.startswith(code), (name, one)
        assert part and part in one, (name, one)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("case", CASES)
def test_step_on_awkward_data(case: str, tmp_path: Path) -> None:
    expected = _by_step(USUAL, EXPECTED.get(case, {}))
    _check(Data(CASES[case](), tmp_path), STEPS, expected)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("case", EMBEDDINGS)
def test_step_on_an_awkward_embedding(case: str, tmp_path: Path) -> None:
    expected = _by_step(UNREACHED, EXPECTED_EMBEDDINGS.get(case, {}))
    _check(Data(EMBEDDINGS[case](), tmp_path), EMBEDDING_STEPS, expected)


#: The data compared with the reference tools, and the steps left out because the reference
#: fails there, or because its answer is the NaN or noise deviations.md names.
REFERENCE_CASES: dict[str, tuple[str, ...]] = {
    "ordinary": (),
    # scanpy: IndexError. regress_out: a constant feature is its own fit (deviations.md).
    "one cell": ("hvg, batches", "regress_out"),
    # scanpy: IndexError; its PCA needs more cells than components.
    "two cells": ("hvg, batches", "pca"),
    "one feature": ("hvg, batches",),
    # scanpy: "Cannot cut empty array"; ARPACK starts at a zero vector.
    "no counts": ("hvg, batches", "pca"),
    # scanpy: every residual variance is NaN because of the one cell.
    "a cell without counts": ("hvg, pearson",),
    "a feature without counts": (),
    "a constant feature": (),
    "one value everywhere": ("hvg, batches", "pca"),
    # The coordinates are rounding noise of cells that do not differ.
    "the same cell": ("hvg, batches", "pca"),
    "cells in pairs": (),
    "a negative value": (),
    "fractions": (),
    # Compared after normalize_total, which refuses the data (deviations.md).
    "above float32 together": ("log1p",),
    # scanpy: IndexError, as the batch of one cell has no dispersion.
    "a group of one cell": ("hvg, batches",),
}


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize("case", REFERENCE_CASES)
def test_awkward_data_against_the_reference(case: str, tmp_path: Path) -> None:
    adata = CASES[case]()
    atlas = paired(adata, tmp_path)
    expected = _by_step(USUAL, EXPECTED.get(case, {}))
    counts = SideBySide(adata, atlas)
    log: SideBySide | None = None
    for name, compare in {**REFERENCES, **LOGGED_REFERENCES}.items():
        if expected.get(name, "").startswith("CP-") or name in REFERENCE_CASES[case]:
            continue
        try:
            if name in LOGGED_REFERENCES:
                log = log or logged(counts)
            compare((log if name in LOGGED_REFERENCES and log else counts).copy())
        except Exception as error:
            error.add_note(f"step {name!r}")
            raise


#: Their draws are seeded by a cell's position in the store, so another store draws others.
SEEDED_BY_POSITION = (*DOWNSAMPLE, "sample", "sample, groups")


def _spread(adata: AnnData) -> AnnData:
    """The cells of ``adata``, which ``keep`` marks, over the three blocks of a larger store."""
    n_cells = 9000
    edges = [0, 4095, 4096, 8191, 8192, n_cells - 1]
    between = np.random.default_rng(1).choice(
        np.arange(10, 4000), adata.n_obs - len(edges), replace=False
    )
    at = np.sort(np.r_[edges, between])
    rows = np.zeros(n_cells, np.intp)
    rows[at] = np.arange(adata.n_obs)
    keep = np.isin(np.arange(n_cells), at)
    names = [
        str(adata.obs_names[row]) if kept else f"other {position}"
        for position, (row, kept) in enumerate(zip(rows, keep, strict=True))
    ]
    assert isinstance(adata.obs, pd.DataFrame)
    assert isinstance(adata.var, pd.DataFrame)
    values = np.where(
        keep[:, None], to_dense(adata.X)[rows].astype(np.float32), np.float32(1)
    )
    obs = adata.obs.iloc[rows].set_axis(pd.Index(names, dtype=object)).assign(keep=keep)
    obsm: dict[str, Any] = {
        name: np.where(keep[:, None], np.asarray(adata.obsm[name])[rows], np.float32(9))
        for name in ("X_pca", "other")
    }
    return AnnData(csr_matrix(values), obs=obs, var=adata.var, obsm=obsm)


@pytest.mark.filterwarnings("ignore")
@pytest.mark.parametrize(
    "case", ["ordinary", "a cell without counts", "cells in pairs", "missing labels"]
)
def test_one_block_against_three(case: str, tmp_path: Path) -> None:
    one = Data(CASES[case](), tmp_path / "one")
    three = Data(_spread(one.adata), tmp_path / "three")
    three.counts = three.counts.filter(col("keep"))
    for name, step in {**STEPS, **EMBEDDING_STEPS}.items():
        if name in SEEDED_BY_POSITION:
            continue
        # The sums of these steps are added block by block, so their last bits may differ.
        summed = ("hvg, pearson", "velocity, features")
        relative = 1e-12 if name in summed else 0.0
        first, second = _run(step, one, 1), _run(step, three, 8)
        if isinstance(first, str) and isinstance(second, str):
            # Which of several faulty cells is named depends on the block that ends first.
            first, second = (
                re.sub(r"cell 'c\d+'", "a cell", e) for e in (first, second)
            )
        try:
            _assert_same(first, second, relative=relative)
        except AssertionError as error:
            error.add_note(f"step {name!r}")
            raise


# The faults these cases found -----------------------------------------------------------


@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("step", ["ambient_profile", "dsb_background"])
def test_a_droplet_with_a_value_that_is_not_finite_is_refused(
    step: str, value: float, tmp_path: Path
) -> None:
    """Its total is in no range of counts, so the droplet was left out without a word."""
    data = Data(_adata(_with(((3, 2), value))), tmp_path)
    with pytest.raises(cytoplex.PlanError, match="CP-E215") as raised:
        STEPS[step](data, 1)
    assert "layer='counts'" in str(raised.value)


@pytest.mark.parametrize("step", ["ambient_profile", "dsb_background"])
@pytest.mark.parametrize("value", [-1, -500])
def test_a_droplet_with_a_negative_value_is_refused(
    step: str, value: float, tmp_path: Path
) -> None:
    """A sum hides a small one, and with a large one the droplet's total is in no range."""
    data = Data(_adata(_with(((3, 2), value))), tmp_path)
    with pytest.raises(cytoplex.PlanError, match=f"the layer holds {value}"):
        STEPS[step](data, 1)


@pytest.mark.parametrize("target_sum", [1e4, None])
def test_a_cell_whose_total_is_above_float32_is_refused(
    target_sum: float | None, tmp_path: Path
) -> None:
    """scanpy divides by an infinite total, which makes the cell all zeros."""
    data = Data(CASES["above float32 together"](), tmp_path)
    plan = data.counts.normalize_total(target_sum=target_sum)
    with pytest.raises(cytoplex.PlanError, match="more than float32 can scale"):
        plan.collect()


@pytest.mark.parametrize("step", ["pca", "lsi"])
def test_coordinates_above_float32_are_refused(step: str, tmp_path: Path) -> None:
    """Finite values that add up to more than a float32 holds gave infinite coordinates."""
    data = Data(CASES["above float32 together"](), tmp_path)
    plan = (
        data.counts.pca(layer="counts", n_components=2, seed=0, into="out")
        if step == "pca"
        else data.counts.lsi(n_components=2, seed=0, into="out")
    )
    with pytest.raises(cytoplex.PlanError, match="above the largest float32"):
        plan.embedding("out").to_numpy()


def test_scrublet_refuses_a_value_without_log1p(tmp_path: Path) -> None:
    """scanpy raises too; the cells were scored with the NaN."""
    data = Data(CASES["a negative value"](), tmp_path)
    with pytest.raises(cytoplex.PlanError, match="which has no log1p"):
        data.counts.scrublet(seed=0, n_prin_comps=2).cells.to_polars()
