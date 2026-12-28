"""The timed calls of the step benchmarks (issue #78), and the process that runs one.

What it does: holds, for each step of :data:`STEPS`, one function per arm (cytoplex and the
tools it is compared with). An arm starts from files on disk and does the whole job, so
reading the input counts for every tool. ``python step_tasks.py REQUEST.json`` runs one arm
once in this process: the step on the small warm-up data (compiles numba's functions and
does every lazy import), then the timed call, then, off the clock, a description of what it
returned or wrote that :func:`differences` compares with another arm's.

What it does not: repeat, interleave or report (``steps.py`` does).

What is compared exactly is described by digests, so a matrix of any size costs a few
bytes; what may differ in the last digits is kept as arrays and compared within the parity
tolerances of ``tests/parity/tolerances.toml``.
"""

# anndata, scanpy, pydeseq2 and scipy ship without complete type information (as in tests/).
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import gc
import hashlib
import json
import os
import subprocess
import sys
import time
import warnings
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

TESTS = Path(__file__).resolve().parents[2] / "tests"

N_COMPONENTS = 10
# Leading components compared by their span: the later ones have nearly equal variances.
N_LEADING = 5
CELLS_PER_METACELL = 200
# With fewer centres than this the result hangs on which cells the seed starts from.
LEAST_METACELLS = 40
# e-means and k-means find other groups: cytoplex's mean squared distance may be this much
# above scikit-learn's. The means over 12 seeds are within 0.2%, single seeds within 1%.
METACELL_MARGIN = 0.02


@dataclass
class Output:
    """What an arm computed, described for the comparison.

    Parameters
    ----------
    exact : dict[str, str]
        Digests that must be equal.
    close : dict[str, NDArray[np.float64]]
        Arrays compared as ``Step.tolerances`` says for their name.
    """

    exact: dict[str, str] = field(default_factory=dict[str, str])
    close: dict[str, NDArray[np.float64]] = field(
        default_factory=dict[str, NDArray[np.float64]]
    )


@dataclass(frozen=True)
class Call:
    """One run of an arm.

    Parameters
    ----------
    paths : Mapping[str, str]
        The input files by form (``shapes.ShapeData.path``).
    target : Path
        Where an arm that writes puts its output; nothing is there.
    threads : int
        Threads of the run.
    memory_limit : int or None
        Given to the arms of a step that takes one.
    """

    paths: Mapping[str, str]
    target: Path
    threads: int
    memory_limit: int | None = None

    @property
    def run(self) -> dict[str, Any]:
        """The keyword arguments of a cytoplex terminal."""
        limit = {} if self.memory_limit is None else {"memory_limit": self.memory_limit}
        return {"threads": self.threads, **limit}


Arm = Callable[[Call], Callable[[], Output]]


@dataclass(frozen=True)
class Step:
    """One benchmarked step.

    Parameters
    ----------
    label : str
        Its name in the table.
    forms : tuple[str, ...]
        The input files it needs.
    arms : Mapping[str, Arm]
        By name: ``cytoplex`` first, then the reference its result is compared with,
        then others.
    tolerances : Mapping[str, tuple[str, float]]
        How each array of ``Output.close`` is compared: ``relative``, ``statistic``
        (relative to the larger of the value and 1), ``absolute``, ``angle`` (largest
        principal angle between the columns' spans) or ``not_above`` (one-sided).
    memory_limit : bool
        Whether cytoplex's call takes a ``memory_limit``.
    most_entries : int or None
        Not run on a larger matrix.
    note : str
        What the table's reader must know about the comparison.
    """

    label: str
    forms: tuple[str, ...]
    arms: Mapping[str, Arm]
    tolerances: Mapping[str, tuple[str, float]] = field(
        default_factory=dict[str, tuple[str, float]]
    )
    memory_limit: bool = False
    most_entries: int | None = None
    note: str = ""


def parity(name: str) -> float:
    """The parity tests' tolerance ``name`` (``tests/parity/tolerances.toml``)."""
    if str(TESTS) not in sys.path:
        sys.path.insert(0, str(TESTS))
    from parity import tolerance

    return tolerance(name)


# --- Describing results -------------------------------------------------------------------


def _digest(*arrays: Any) -> str:
    digest = hashlib.sha256()
    for array in arrays:
        digest.update(np.ascontiguousarray(array).data)
    return digest.hexdigest()


def text_digest(values: Any) -> str:
    """The digest of a sequence of names or labels."""
    return hashlib.sha256(
        "\0".join(str(value) for value in values).encode()
    ).hexdigest()


def matrix_digest(matrix: Any) -> str:
    """The digest of a matrix's shape and nonzero values, however it is stored.

    Parameters
    ----------
    matrix : array or sparse matrix
        Left as it is.

    Returns
    -------
    str
        Equal for equal ``float32`` values: the CSR form with sorted indices, without
        stored zeros.
    """
    from scipy import sparse

    rows: Any = sparse.csr_matrix(matrix)
    if not rows.has_sorted_indices or bool((rows.data == 0).any()):
        rows = rows.copy()
        rows.sum_duplicates()
        rows.eliminate_zeros()
    return _digest(
        np.array(rows.shape, dtype=np.int64),
        rows.indptr.astype(np.int64),
        rows.indices.astype(np.int64),
        rows.data.astype(np.float32),
    )


def _anndata_output(adata: Any, *columns: str, feature_ids: Any = None) -> Output:
    """The matrix, the IDs, the cell columns ``columns`` and the embedding, if any."""
    exact = {
        "matrix": matrix_digest(adata.X),
        "cells": text_digest(adata.obs_names),
        "features": text_digest(
            adata.var_names if feature_ids is None else feature_ids
        ),
    }
    for column in columns:
        exact[column] = text_digest(adata.obs[column])
    if "X_latent" in adata.obsm:
        exact["embedding"] = _digest(np.asarray(adata.obsm["X_latent"], np.float32))
    return Output(exact)


def _atlas_output(path: Path, *columns: str) -> Output:
    """As :func:`_anndata_output`, of a cytoplex store."""
    import cytoplex

    atlas = cytoplex.scan(path)
    cells = atlas.cells.to_polars()
    exact = {
        "matrix": matrix_digest(atlas.layer("counts").to_scipy()),
        "cells": text_digest(cells["cell_id"]),
        "features": text_digest(atlas.features.to_polars()["feature_id"]),
    }
    for column in columns:
        exact[column] = text_digest(cells[column])
    if "X_latent" in atlas.embeddings:
        exact["embedding"] = _digest(atlas.embedding("X_latent").to_numpy())
    return Output(exact)


def _read(call: Call, form: str = "h5ad") -> Any:
    import anndata

    return anndata.read_h5ad(call.paths[form])


def _backed(call: Call) -> Any:
    """The file with its matrix left on disk."""
    import anndata

    return anndata.read_h5ad(call.paths["h5ad"], backed="r")


def _scan(call: Call, form: str = "store") -> Any:
    import cytoplex

    return cytoplex.scan(call.paths[form]).with_default_layer("counts")


# --- Import and export --------------------------------------------------------------------

CELL_COLUMNS = ("cluster", "sample", "condition")


def _convert(form: str, *columns: str) -> Arm:
    def arm(call: Call) -> Callable[[], Output]:
        import cytoplex

        cytoplex.convert(call.paths[form], call.target, layer="counts")
        return lambda: _atlas_output(call.target, *columns)

    return arm


def _write_zarr(adata: Any, target: Path) -> None:
    with warnings.catch_warnings():
        # That Zarr v2 is written, until anndata's next release.
        warnings.simplefilter("ignore")
        adata.write_zarr(target)


def _convert_h5ad_anndata(call: Call) -> Callable[[], Output]:
    import anndata

    _write_zarr(_read(call), call.target)
    return lambda: _anndata_output(anndata.read_zarr(call.target), *CELL_COLUMNS)


def _convert_10x_h5_scanpy(call: Call) -> Callable[[], Output]:
    import anndata
    import scanpy

    with warnings.catch_warnings():
        # The symbols become the names; they are unique here, scanpy does not look.
        warnings.simplefilter("ignore")
        adata = scanpy.read_10x_h5(call.paths["10x_h5"], gex_only=False)
    _write_zarr(adata, call.target)

    def output() -> Output:
        written = anndata.read_zarr(call.target)
        return _anndata_output(written, feature_ids=written.var["gene_ids"])

    return output


def _convert_10x_mtx_scanpy(call: Call) -> Callable[[], Output]:
    import anndata
    import scanpy

    adata = scanpy.read_10x_mtx(
        call.paths["10x_mtx"], var_names="gene_ids", gex_only=False
    )
    _write_zarr(adata, call.target)
    return lambda: _anndata_output(anndata.read_zarr(call.target))


def _to_anndata(call: Call) -> Callable[[], Output]:
    adata = _scan(call).to_anndata(**call.run)
    return lambda: _anndata_output(adata, *CELL_COLUMNS)


def _read_anndata(call: Call) -> Callable[[], Output]:
    adata = _read(call)
    return lambda: _anndata_output(adata, *CELL_COLUMNS)


def _sink_h5ad(call: Call) -> Callable[[], Output]:
    import anndata

    _scan(call).sink_h5ad(call.target, **call.run)
    return lambda: _anndata_output(anndata.read_h5ad(call.target), *CELL_COLUMNS)


def _write_h5ad(call: Call) -> Callable[[], Output]:
    import anndata

    _read(call).write_h5ad(call.target)
    return lambda: _anndata_output(anndata.read_h5ad(call.target), *CELL_COLUMNS)


# --- A workflow straight from a file ------------------------------------------------------


def _workflow(form: str) -> Arm:
    """Library size, log, variable genes and a PCA, collected."""

    def arm(call: Call) -> Callable[[], Output]:
        from cytoplex import feature_column

        atlas = (
            _scan(call, form)
            .normalize_total(1e4, into="normalized")
            .log1p(layer="normalized", into="log1p")
            .highly_variable_genes(layer="log1p", n_top_genes=_n_top(call))
            .filter(feature_column("highly_variable"))
            .pca(layer="log1p", into="X_pca", n_components=N_COMPONENTS, seed=0)
            .collect(**call.run)
        )

        def output() -> Output:
            embedding = atlas.embedding("X_pca")
            return _workflow_output(
                embedding.to_numpy(), atlas.features.to_polars()["feature_id"]
            )

        return output

    return arm


def _n_top(call: Call) -> int:
    """2,000 variable genes, or a fifth of the features where they are few."""
    facts = json.loads((Path(call.paths["h5ad"]).parent / "facts.json").read_text())
    return min(2_000, facts["n_features"] // 5)


def _workflow_output(embedding: Any, features: Any) -> Output:
    points = np.asarray(embedding, dtype=np.float64)
    return Output(
        {"variable genes": text_digest(features)},
        {
            "variance": points.var(axis=0, ddof=1),
            "embedding": points[:, :N_LEADING],
        },
    )


def _workflow_scanpy(call: Call) -> Callable[[], Output]:
    import scanpy

    adata = _read(call)
    scanpy.pp.normalize_total(adata, target_sum=1e4)
    scanpy.pp.log1p(adata)
    scanpy.pp.highly_variable_genes(adata, n_top_genes=_n_top(call))
    adata = adata[:, adata.var["highly_variable"]].copy()
    scanpy.pp.pca(adata, n_comps=N_COMPONENTS, random_state=0)
    return lambda: _workflow_output(adata.obsm["X_pca"], adata.var_names)


# --- Small reads --------------------------------------------------------------------------


def _some(call: Call, axis: str, count: int) -> list[str]:
    """``count`` IDs spread evenly over the axis, in its order."""
    facts = json.loads((Path(call.paths["h5ad"]).parent / "facts.json").read_text())
    places = np.linspace(0, facts[f"n_{axis}"] - 1, count + 2).astype(int)[1:-1]
    name = "cell{}" if axis == "cells" else "ENSG{:08d}"
    return [name.format(place) for place in places]


def _matrix_output(matrix: Any) -> Callable[[], Output]:
    return lambda: Output({"matrix": matrix_digest(matrix)})


def _read_features(call: Call) -> Callable[[], Output]:
    atlas = _scan(call).select_features(_some(call, "features", 5))
    return _matrix_output(atlas.layer("counts").to_scipy(**call.run))


def _read_cells(call: Call) -> Callable[[], Output]:
    atlas = _scan(call).take_cells(_some(call, "cells", 5))
    return _matrix_output(atlas.layer("counts").to_scipy(**call.run))


def _read_cluster(call: Call) -> Callable[[], Output]:
    from cytoplex import cell_column

    atlas = _scan(call).filter(cell_column("cluster") == "c3")
    return _matrix_output(atlas.layer("counts").to_scipy(**call.run))


Opener = Callable[[Call], Any]


def _features_of(open_file: Opener) -> Arm:
    def arm(call: Call) -> Callable[[], Output]:
        view = open_file(call)[:, _some(call, "features", 5)]
        return _matrix_output(view.to_memory().X)

    return arm


def _cells_of(open_file: Opener) -> Arm:
    def arm(call: Call) -> Callable[[], Output]:
        return _matrix_output(open_file(call)[_some(call, "cells", 5)].to_memory().X)

    return arm


def _cluster_of(open_file: Opener) -> Arm:
    def arm(call: Call) -> Callable[[], Output]:
        adata = open_file(call)
        return _matrix_output(adata[adata.obs["cluster"] == "c3"].to_memory().X)

    return arm


def _plot_output(cluster: Any, *values: Any) -> Output:
    return Output(
        {
            "cluster": text_digest(cluster),
            "values": _digest(*(np.asarray(value, np.float32) for value in values)),
        }
    )


def _select(call: Call) -> Callable[[], Output]:
    genes = _some(call, "features", 2)
    frame = _scan(call).select("cluster", *genes, **call.run)
    return lambda: _plot_output(
        frame["cluster"], *(frame[gene].to_numpy() for gene in genes)
    )


def _obs_df(open_file: Opener) -> Arm:
    def arm(call: Call) -> Callable[[], Output]:
        import scanpy

        genes = _some(call, "features", 2)
        frame = scanpy.get.obs_df(open_file(call), keys=["cluster", *genes])
        return lambda: _plot_output(
            frame["cluster"], *(frame[gene].to_numpy() for gene in genes)
        )

    return arm


# --- Groups -------------------------------------------------------------------------------


def _aggregate(call: Call) -> Callable[[], Output]:
    atlas = _scan(call).aggregate("cluster", layer="counts")
    return _matrix_output(atlas.layer("counts").to_scipy(**call.run))


def _aggregate_scanpy(call: Call) -> Callable[[], Output]:
    import scanpy

    groups = scanpy.get.aggregate(_read(call), by="cluster", func="sum")
    return _matrix_output(groups.layers["sum"])


def _rank(method: Any) -> Arm:
    def arm(call: Call) -> Callable[[], Output]:
        frame = (
            _scan(call)
            .normalize_total(1e4, into="normalized")
            .log1p(layer="normalized", into="log1p")
            .rank_genes_groups(
                "cluster",
                method=method,
                layer="log1p",
                # scanpy 1's defaults, which `_rank_scanpy` runs.
                tie_correct=False,
                mean_in_log_space=True,
                threads=call.threads,
            )
            .collect()
        )
        return lambda: _rank_output(
            frame["group"],
            frame["feature_id"],
            frame["statistic"],
            frame["log_fold_change"],
            frame["p_value"],
            frame["adjusted_p_value"],
        )

    return arm


def _rank_scanpy(method: Any) -> Arm:
    def arm(call: Call) -> Callable[[], Output]:
        import scanpy

        adata = _read(call)
        scanpy.pp.normalize_total(adata, target_sum=1e4)
        scanpy.pp.log1p(adata)
        scanpy.tl.rank_genes_groups(adata, "cluster", method=method)
        frame = scanpy.get.rank_genes_groups_df(adata, group=None)
        return lambda: _rank_output(
            frame["group"],
            frame["names"],
            frame["scores"],
            frame["logfoldchanges"],
            frame["pvals"],
            frame["pvals_adj"],
        )

    return arm


def _rank_output(group: Any, feature: Any, *columns: Any) -> Output:
    """The rows by group and feature: ties are ranked in another order."""
    groups, features = np.asarray(group, str), np.asarray(feature, str)
    order = np.lexsort((features, groups))
    statistic, fold, p_value, adjusted = (
        np.asarray(column, dtype=np.float64)[order] for column in columns
    )
    return Output(
        {"rows": text_digest([*groups[order], *features[order]])},
        {
            "statistic": statistic,
            "log fold change": fold,
            "log p-value": _log(p_value),
            "log adjusted p-value": _log(adjusted),
        },
    )


def _log(p_value: NDArray[np.float64]) -> NDArray[np.float64]:
    """Natural logarithms, of 0 that of the least normal number: a p-value of a large
    statistic magnifies the statistic's last digit, its logarithm does not."""
    return np.log(np.maximum(p_value, np.finfo(np.float64).tiny))


def _deseq2(call: Call) -> Callable[[], Output]:
    frame = (
        _scan(call)
        .aggregate(["sample", "condition"], layer="counts")
        .differential_expression(
            "condition", test="stim", reference="ctrl", threads=call.threads
        )
        .collect()
    )
    return lambda: _deseq2_output(
        frame["feature_id"],
        frame["base_mean"],
        frame["log2_fold_change"],
        frame["statistic"],
        frame["p_value"],
        frame["adjusted_p_value"],
    )


def _pydeseq2(call: Call) -> Callable[[], Output]:
    import decoupler
    import pandas as pd
    import scanpy
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.default_inference import DefaultInference
    from pydeseq2.ds import DeseqStats

    bulk: Any = scanpy.get.aggregate(
        _read(call), by=["sample", "condition"], func="sum"
    )
    bulk.X = bulk.layers["sum"]
    bulk.obs = bulk.obs.astype(str).astype("category")
    keep = decoupler.pp.filter_by_expr(bulk, group="condition", inplace=False)
    bulk = bulk[:, keep].copy()
    values: Any = bulk.X
    dense = values.toarray() if hasattr(values, "toarray") else np.asarray(values)
    counts = pd.DataFrame(
        dense.astype(np.int64), index=bulk.obs_names, columns=bulk.var_names
    )
    inference = DefaultInference(n_cpus=call.threads)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dds = DeseqDataSet(
            counts=counts,
            metadata=bulk.obs,
            design="~condition",
            inference=inference,
            quiet=True,
        )
        dds.deseq2()
        stats = DeseqStats(
            dds, contrast=["condition", "stim", "ctrl"], inference=inference, quiet=True
        )
        # It prints the table whatever `quiet` says.
        with open(os.devnull, "w") as devnull:
            stdout, sys.stdout = sys.stdout, devnull
            try:
                stats.summary()
            finally:
                sys.stdout = stdout
    frame = stats.results_df
    return lambda: _deseq2_output(
        frame.index,
        frame["baseMean"],
        frame["log2FoldChange"],
        frame["stat"],
        frame["pvalue"],
        frame["padj"],
    )


def _deseq2_output(features: Any, *columns: Any) -> Output:
    base_mean, fold, statistic, p_value, adjusted = (
        # A null is a NaN on the other side.
        np.array([np.nan if value is None else value for value in column], np.float64)
        for column in columns
    )
    return Output(
        {"features": text_digest(features)},
        {
            "base mean": base_mean,
            "log2 fold change": fold,
            "statistic": statistic,
            "p-value": p_value,
            "adjusted p-value": adjusted,
        },
    )


# --- Several files, metacells -------------------------------------------------------------

HALVES = ("first_half", "second_half")


def _concat(call: Call) -> Callable[[], Output]:
    import cytoplex

    sources = [call.paths[half] for half in HALVES]
    cytoplex.concat(sources, call.target, label="batch", keys=["a", "b"])
    return lambda: _atlas_output(call.target, "batch", *CELL_COLUMNS)


def _concat_anndata(call: Call) -> Callable[[], Output]:
    import anndata

    parts = [_read(call, half) for half in HALVES]
    joined = anndata.concat(parts, label="batch", keys=["a", "b"], merge="same")
    _write_zarr(joined, call.target)
    return lambda: _anndata_output(
        anndata.read_zarr(call.target), "batch", *CELL_COLUMNS
    )


def _concat_on_disk(call: Call) -> Callable[[], Output]:
    import anndata

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        anndata.experimental.concat_on_disk(
            [call.paths[half] for half in HALVES],
            call.target,
            label="batch",
            keys=["a", "b"],
            merge="same",
        )
    return lambda: _anndata_output(
        anndata.read_h5ad(call.target), "batch", *CELL_COLUMNS
    )


def _metacells(call: Call) -> Callable[[], Output]:
    atlas = _scan(call)
    n_metacells = _n_metacells(_n_cells(call))
    labels = atlas.metacells("X_latent", n_metacells=n_metacells, seed=0).pull(
        "metacells", **call.run
    )
    return lambda: _metacell_output(call, labels.to_numpy().astype(np.int64))


def _k_means(call: Call) -> Callable[[], Output]:
    import sklearn.cluster

    k_means: Any = sklearn.cluster.KMeans
    points = np.asarray(_backed(call).obsm["X_latent"])
    model = k_means(
        _n_metacells(len(points)),
        init="random",
        n_init=1,
        max_iter=25,
        tol=0.0,
        algorithm="lloyd",
        random_state=0,
    ).fit(points)
    return lambda: _metacell_output(call, np.asarray(model.labels_, dtype=np.int64))


def _n_metacells(n_cells: int) -> int:
    return max(LEAST_METACELLS, n_cells // CELLS_PER_METACELL)


def _n_cells(call: Call) -> int:
    facts = json.loads((Path(call.paths["h5ad"]).parent / "facts.json").read_text())
    return int(facts["n_cells"])


def _metacell_output(call: Call, labels: NDArray[np.int64]) -> Output:
    """The mean squared distance of a cell to the mean of its group."""
    points = np.asarray(_backed(call).obsm["X_latent"], dtype=np.float64)
    sums = np.zeros((labels.max() + 1, points.shape[1]))
    np.add.at(sums, labels, points)
    means = sums / np.maximum(np.bincount(labels), 1)[:, None]
    distance = ((points - means[labels]) ** 2).sum(axis=1).mean()
    return Output({}, {"mean squared distance": np.array([distance])})


# --- The table of steps -------------------------------------------------------------------


def _ranked() -> dict[str, tuple[str, float]]:
    limit = parity("rank_genes.values")
    # Both sides rank their own log1p here, and scanpy's is up to 1 float32 ulp off.
    logarithm = 10 * limit
    return {
        "statistic": ("statistic", logarithm),
        "log fold change": ("statistic", logarithm),
        "log p-value": ("statistic", logarithm),
        "log adjusted p-value": ("statistic", logarithm),
    }


def steps() -> dict[str, Step]:
    """Every benchmarked step by name, in table order.

    Returns
    -------
    dict[str, Step]
        A new dict.
    """
    tests = parity("deseq2.tests")
    zarr = "anndata: `write_zarr` (compressed), as cytoplex's store is"
    in_memory = "scanpy reads the whole file first; `backed` leaves the matrix on disk"
    return {
        "convert_h5ad": Step(
            "convert from `.h5ad`",
            ("h5ad",),
            {
                "cytoplex": _convert("h5ad", *CELL_COLUMNS),
                "scanpy": _convert_h5ad_anndata,
            },
            note=zarr,
        ),
        "convert_10x_h5": Step(
            "convert from 10x `.h5`",
            ("h5ad", "10x_h5"),
            {"cytoplex": _convert("10x_h5"), "scanpy": _convert_10x_h5_scanpy},
            note=zarr,
        ),
        "convert_10x_mtx": Step(
            "convert from a 10x folder",
            ("h5ad", "10x_mtx"),
            {"cytoplex": _convert("10x_mtx"), "scanpy": _convert_10x_mtx_scanpy},
            # The text file of more takes minutes to make and to read.
            most_entries=50_000_000,
            note=zarr,
        ),
        "to_anndata": Step(
            "`to_anndata`",
            ("h5ad", "store"),
            {"cytoplex": _to_anndata, "scanpy": _read_anndata},
            memory_limit=True,
            note="anndata: `read_h5ad` of the uncompressed file",
        ),
        "sink_h5ad": Step(
            "`sink_h5ad`",
            ("h5ad", "store"),
            {"cytoplex": _sink_h5ad, "scanpy": _write_h5ad},
            memory_limit=True,
            note="anndata: `read_h5ad`, then `write_h5ad`",
        ),
        "scan_h5ad": Step(
            "normalize to PCA from `.h5ad`",
            ("h5ad", "store"),
            {
                "cytoplex": _workflow("h5ad"),
                "scanpy": _workflow_scanpy,
                "cytoplex_store": _workflow("store"),
            },
            {
                "variance": ("relative", parity("pca.variance")),
                "embedding": ("angle", parity("pca.leading_angle")),
            },
            memory_limit=True,
            note="`cytoplex_store`: the same plan on the converted store",
        ),
        "read_features": Step(
            "5 features of every cell",
            ("h5ad", "store"),
            {
                "cytoplex": _read_features,
                "scanpy": _features_of(_read),
                "backed": _features_of(_backed),
            },
            memory_limit=True,
            note=in_memory,
        ),
        "read_cells": Step(
            "every feature of 5 cells",
            ("h5ad", "store"),
            {
                "cytoplex": _read_cells,
                "scanpy": _cells_of(_read),
                "backed": _cells_of(_backed),
            },
            memory_limit=True,
            note=in_memory,
        ),
        "read_cluster": Step(
            "the cells of one cluster",
            ("h5ad", "store"),
            {
                "cytoplex": _read_cluster,
                "scanpy": _cluster_of(_read),
                "backed": _cluster_of(_backed),
            },
            memory_limit=True,
            note=in_memory,
        ),
        "select": Step(
            "`select` for a plot",
            ("h5ad", "store"),
            {"cytoplex": _select, "scanpy": _obs_df(_read), "backed": _obs_df(_backed)},
            memory_limit=True,
            note=in_memory,
        ),
        "aggregate": Step(
            "`aggregate` by cluster",
            ("h5ad", "store"),
            {"cytoplex": _aggregate, "scanpy": _aggregate_scanpy},
            memory_limit=True,
        ),
        "rank_t_test": Step(
            "`rank_genes_groups`, t-test",
            ("h5ad", "store"),
            {"cytoplex": _rank("t-test"), "scanpy": _rank_scanpy("t-test")},
            _ranked(),
        ),
        "rank_wilcoxon": Step(
            "`rank_genes_groups`, Wilcoxon",
            ("h5ad", "store"),
            {"cytoplex": _rank("wilcoxon"), "scanpy": _rank_scanpy("wilcoxon")},
            _ranked(),
        ),
        "deseq2": Step(
            "DESeq2 on pseudobulk",
            ("h5ad", "store"),
            {"cytoplex": _deseq2, "scanpy": _pydeseq2},
            {
                "base mean": ("relative", parity("deseq2.base_mean")),
                "log2 fold change": ("absolute", parity("deseq2.log2_fold_change")),
                "statistic": ("relative", tests),
                "p-value": ("relative", tests),
                "adjusted p-value": ("relative", tests),
            },
            note="scanpy's `aggregate`, decoupler's `filter_by_expr`, PyDESeq2, whose worker "
            "processes (2 threads and more) are not in its CPU time and memory",
        ),
        "concat": Step(
            "`concat` of two files",
            ("h5ad", *HALVES),
            {
                "cytoplex": _concat,
                "scanpy": _concat_anndata,
                "on_disk": _concat_on_disk,
            },
            note="`on_disk`: anndata's `concat_on_disk`, which writes no compression",
        ),
        "metacells": Step(
            "metacells",
            ("h5ad", "store"),
            {"cytoplex": _metacells, "scanpy": _k_means},
            {"mean squared distance": ("not_above", METACELL_MARGIN)},
            memory_limit=True,
            note="scikit-learn's k-means: other groups, compared by how tight they are",
        ),
    }


# --- Comparing ----------------------------------------------------------------------------


def largest_angle(left: NDArray[np.float64], right: NDArray[np.float64]) -> float:
    """The largest principal angle, in radians, between the spans of two sets of columns."""
    bases = [np.linalg.qr(points - points.mean(axis=0))[0] for points in (left, right)]
    # From the sine: the cosine of a small angle rounds to 1.
    rest = bases[1] - bases[0] @ (bases[0].T @ bases[1])
    return float(np.arcsin(min(1.0, float(np.linalg.norm(rest, 2)))))


def _worst(kind: str, ours: NDArray[np.float64], theirs: NDArray[np.float64]) -> float:
    """How far ``ours`` is from ``theirs``, in the unit ``kind`` compares."""
    if kind == "angle":
        return largest_angle(ours, theirs)
    if not np.array_equal(np.isnan(ours), np.isnan(theirs)):
        return float("inf")
    ours, theirs = ours[~np.isnan(ours)], theirs[~np.isnan(theirs)]
    if not ours.size:
        return 0.0
    if kind == "not_above":
        return float((ours / theirs - 1).max())
    # Equal infinities are no difference.
    apart = np.where(ours == theirs, 0.0, np.abs(ours - theirs))
    if kind == "absolute":
        return float(apart.max())
    size = np.abs(theirs)
    if kind == "statistic":
        size = np.maximum(size, 1.0)
    elif kind != "relative":
        raise ValueError(f"unknown comparison {kind!r}")
    scaled = np.where(apart == 0, 0.0, apart / np.where(size == 0, np.nan, size))
    return float(np.where(np.isnan(scaled), np.inf, scaled).max())


def differences(step: Step, ours: Output, theirs: Output) -> list[str]:
    """What the two results differ in, beyond the step's tolerances.

    Parameters
    ----------
    step : Step
        Says how each array is compared.
    ours, theirs : Output
        Two arms' results; ``theirs`` is the reference.

    Returns
    -------
    list[str]
        One line per difference; empty if the results agree. A new list.
    """
    found: list[str] = []
    if not (ours.exact or ours.close):
        found.append("nothing to compare")
    for name in sorted(ours.exact.keys() ^ theirs.exact.keys()):
        found.append(f"{name}: only one side has it")
    for name in ours.exact.keys() & theirs.exact.keys():
        if ours.exact[name] != theirs.exact[name]:
            found.append(f"{name}: not equal")
    if ours.close.keys() != step.tolerances.keys() or (
        theirs.close.keys() != step.tolerances.keys()
    ):
        found.append("the values compared are not those of the step")
        return found
    for name, (kind, limit) in step.tolerances.items():
        left, right = ours.close[name], theirs.close[name]
        if left.shape != right.shape:
            found.append(f"{name}: shape {left.shape} against {right.shape}")
            continue
        worst = _worst(kind, left, right)
        if not worst <= limit:
            found.append(f"{name}: {kind} difference {worst:.3g}, {limit:.3g} allowed")
    return sorted(found)


# --- One run in this process --------------------------------------------------------------


def peak_bytes() -> int:
    """The most resident memory this process had so far."""
    if sys.platform == "linux":
        # Not `ru_maxrss`, which starts at the parent's: the suite's own peak, once larger
        # than a step's, was reported as the step's.
        lines = Path("/proc/self/status").read_text().splitlines()
        return 1024 * next(int(x.split()[1]) for x in lines if x.startswith("VmHWM:"))
    # Not on Windows, where the tests import this file.
    import resource

    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss  # bytes on macOS


def resident_bytes() -> int:
    """The resident memory of this process now."""
    shown = subprocess.run(
        ["ps", "-o", "rss=", "-p", str(os.getpid())],
        capture_output=True,
        text=True,
        check=True,
    )
    return int(shown.stdout) * 1024


def _cap_threads(threads: int) -> None:
    """Cap scanpy's pools; the environment variables are set by the parent process."""
    import scanpy
    from threadpoolctl import threadpool_limits

    scanpy.settings.n_jobs = threads
    threadpool_limits(threads)


def run(request: Mapping[str, Any]) -> dict[str, Any]:
    """Warm up, run the call of ``request`` and describe it.

    Parameters
    ----------
    request : Mapping[str, Any]
        ``step``, ``arm``, ``paths``, ``warm_paths``, ``target``, ``threads``,
        ``memory_limit`` and ``arrays`` (where the compared arrays go).

    Returns
    -------
    dict[str, Any]
        ``seconds``, ``cpu_seconds``, ``peak_mb`` (the whole process), ``added_mb`` (over
        what it held before the call) and ``exact``; or ``needs_bytes`` if the memory
        limit was refused.
    """
    import cytoplex

    step = steps()[request["step"]]
    arm = step.arms[request["arm"]]
    target = Path(request["target"])
    threads = int(request["threads"])
    if not request["arm"].startswith("cytoplex"):
        _cap_threads(threads)
    warm = Call(request["warm_paths"], target.with_name(f"warm-{target.name}"), threads)
    arm(warm)()
    call = Call(request["paths"], target, threads, request["memory_limit"])
    gc.collect()
    before = resident_bytes()
    cpu = time.process_time()
    start = time.perf_counter()
    try:
        output = arm(call)
    except cytoplex.MemoryLimitError as error:
        return {"needs_bytes": error.fields["required_bytes"]}
    seconds = time.perf_counter() - start
    cpu = time.process_time() - cpu
    peak = peak_bytes()
    described = output()
    np.savez(request["arrays"], **described.close)  # pyright: ignore[reportArgumentType]
    return {
        "seconds": seconds,
        "cpu_seconds": cpu,
        "peak_mb": peak / 1e6,
        "added_mb": max(0, peak - before) / 1e6,
        "exact": described.exact,
    }


if __name__ == "__main__":
    print(json.dumps(run(json.loads(Path(sys.argv[1]).read_text()))))
