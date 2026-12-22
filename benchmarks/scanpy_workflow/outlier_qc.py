"""Task 6.22: MAD outlier QC, cytoplex against scanpy plus the sc-best-practices function.

One run of one side, timed from start to the per-cell table in memory: the QC metrics
(total counts, features detected, percent in the MT- features and in the top 20 features) and
four outlier flags as the sc-best-practices book computes them (log1p total counts,
log1p features detected and top-20 percent at 5 MADs, MT percent at 3 MADs). The cytoplex
side scans a store and runs one plan; the scanpy side reads an ``.h5ad`` (or a 10x
folder), runs ``calculate_qc_metrics`` and the book's ``is_outlier``. Not part of the
full check; time it with ``interleave.py`` (which also records CPU time and peak RSS). It
prints its own wall and CPU seconds without the imports.

    uv run python outlier_qc.py cytoplex store.cpx [--threads 1]
    uv run python outlier_qc.py scanpy counts.h5ad [--threads 1]
"""

# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np
from numpy.typing import NDArray


def run_cytoplex(store: Path, threads: int | None) -> int:
    """Cytoplex's plan; returns the number of cells any flag marks."""
    import cytoplex as cp
    from cytoplex import feature_column, qc

    mito = feature_column("symbol").str.starts_with("MT-")
    cells = (
        cp.scan(store)
        .with_default_layer("counts")
        .with_cells(
            total_counts=qc.total_counts(),
            n_genes_by_counts=qc.features_detected(),
            pct_counts_mt=qc.percent_counts_in(mito),
            pct_counts_in_top_20_genes=qc.percent_counts_in_top_features(20),
            outlier=qc.is_outlier(qc.total_counts().log1p(), 5)
            | qc.is_outlier(qc.features_detected().log1p(), 5)
            | qc.is_outlier(qc.percent_counts_in_top_features(20), 5),
            mt_outlier=qc.is_outlier(qc.percent_counts_in(mito), 3),
        )
        .cells.to_polars(threads=threads)
    )
    flagged = cells["outlier"].fill_null(False) | cells["mt_outlier"].fill_null(False)
    return int(flagged.sum())


def is_outlier(values: NDArray[np.float64], nmads: float) -> NDArray[np.bool_]:
    """The sc-best-practices book's ``is_outlier`` on one metric."""
    from scipy.stats import median_abs_deviation

    median = np.median(values)
    mad = median_abs_deviation(values)
    return (values < median - nmads * mad) | (median + nmads * mad < values)


def run_scanpy(path: Path) -> int:
    """scanpy's metrics and the book's flags; returns the number of flagged cells."""
    import scanpy as sc

    adata = sc.read_10x_mtx(path) if path.is_dir() else sc.read_h5ad(path)
    symbols = (
        adata.var["symbol"] if "symbol" in adata.var else adata.var_names.to_series()
    )
    adata.var["mt"] = symbols.astype(str).str.startswith("MT-").to_numpy()
    sc.pp.calculate_qc_metrics(
        adata, qc_vars=["mt"], percent_top=[20], log1p=True, inplace=True
    )
    obs = adata.obs
    outlier = (
        is_outlier(obs["log1p_total_counts"].to_numpy(), 5)
        | is_outlier(obs["log1p_n_genes_by_counts"].to_numpy(), 5)
        | is_outlier(obs["pct_counts_in_top_20_genes"].to_numpy(), 5)
    )
    mt_outlier = is_outlier(obs["pct_counts_mt"].to_numpy(), 3)
    return int((outlier | mt_outlier).sum())


def main() -> None:
    """Run one side once and print its wall and CPU seconds and flagged cells as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("tool", choices=["cytoplex", "scanpy"])
    parser.add_argument("input", type=Path)
    parser.add_argument("--threads", type=int, default=None)
    arguments = parser.parse_args()
    # The imports stay off the clock (scanpy's takes about 2 s; interleave.py's wall
    # time, the whole process, includes it).
    modules = (
        ["cytoplex"] if arguments.tool == "cytoplex" else ["scanpy", "scipy.stats"]
    )
    for module in modules:
        importlib.import_module(module)
    start = time.perf_counter()
    cpu_start = time.process_time()
    if arguments.tool == "cytoplex":
        flagged = run_cytoplex(arguments.input, arguments.threads)
    else:
        from threadpoolctl import threadpool_limits

        with threadpool_limits(arguments.threads):
            flagged = run_scanpy(arguments.input)
    seconds = time.perf_counter() - start
    cpu_seconds = time.process_time() - cpu_start
    print(
        json.dumps(
            {
                "tool": arguments.tool,
                "seconds": seconds,
                "cpu_seconds": cpu_seconds,
                "flagged": flagged,
            }
        )
    )


if __name__ == "__main__":
    main()
