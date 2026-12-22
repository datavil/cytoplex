"""Pseudobulk differential expression: cytoplex's ``differential_expression`` against
PyDESeq2 (task 6.20, performance.md "Pseudobulk differential expression").

Three modes, each one process so ``interleave.py`` can time it and read its peak RSS:

- ``make DIR N_PER_CONDITION N_FEATURES SEED``: a pseudobulk count matrix (samples x features,
  negative-binomial counts with a parametric dispersion trend, 10% of features changed),
  written as ``DIR/bulk.h5ad`` and converted to ``DIR/bulk.cpx``;
- ``cytoplex DIR THREADS``: ``scan(...).differential_expression("condition", ...)``
  collected (edgeR's ``filterByExpr`` then the DESeq2 fit and Wald test);
- ``pydeseq2 DIR THREADS``: decoupler's ``filter_by_expr`` then PyDESeq2's
  ``DeseqDataSet(...).deseq2()`` and ``DeseqStats(...).summary()`` with
  ``n_cpus=THREADS``.

Usage::

    uv run python pseudobulk_de.py make /Volumes/ZKT7/.../de 10 20000 0
    uv run python interleave.py --repeats 3 --out de.json \\
        --arm pydeseq2='.venv/bin/python pseudobulk_de.py pydeseq2 DIR 1' \\
        --arm cytoplex='.venv/bin/python pseudobulk_de.py cytoplex DIR 1'
"""

# pandas, decoupler and pydeseq2 ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import sys
import warnings
from pathlib import Path


def make(directory: Path, n_per_condition: int, n_features: int, seed: int) -> None:
    import anndata
    import cytoplex
    import numpy as np
    import pandas as pd

    rng = np.random.default_rng(seed)
    n_samples = 2 * n_per_condition
    means = np.exp(rng.normal(3.0, 2.0, n_features))
    dispersions = 0.05 + 2.0 / means
    log_fold = np.zeros(n_features)
    changed = rng.choice(n_features, n_features // 10, replace=False)
    log_fold[changed] = rng.normal(0.0, 1.0, changed.size)
    condition = np.array(["ctrl"] * n_per_condition + ["stim"] * n_per_condition)
    size_factors = np.exp(rng.normal(0.0, 0.3, n_samples))
    mu = size_factors[:, None] * means[None, :]
    mu[condition == "stim"] *= np.exp(log_fold)
    shape = 1.0 / dispersions
    counts = rng.poisson(rng.gamma(shape, mu / shape)).astype(np.float32)
    obs = pd.DataFrame(
        {"condition": pd.Categorical(condition)},
        index=[f"s{index:03d}" for index in range(n_samples)],
    )
    var = pd.DataFrame(index=[f"g{index}" for index in range(n_features)])
    directory.mkdir(parents=True, exist_ok=True)
    anndata.AnnData(counts, obs=obs, var=var).write_h5ad(directory / "bulk.h5ad")
    cytoplex.convert(directory / "bulk.h5ad", directory / "bulk.cpx")


def run_cytoplex(directory: Path, threads: int) -> None:
    import cytoplex

    frame = (
        cytoplex.scan(directory / "bulk.cpx")
        .differential_expression(
            "condition", test="stim", reference="ctrl", layer="counts", threads=threads
        )
        .collect()
    )
    print(frame.height, "features tested")


def run_pydeseq2(directory: Path, threads: int) -> None:
    import anndata
    import decoupler
    from pydeseq2.dds import DeseqDataSet
    from pydeseq2.default_inference import DefaultInference
    from pydeseq2.ds import DeseqStats

    bulk = anndata.read_h5ad(directory / "bulk.h5ad")
    keep = decoupler.pp.filter_by_expr(bulk, group="condition", inplace=False)
    assert keep is not None
    bulk = bulk[:, list(keep)].copy()
    inference = DefaultInference(n_cpus=threads)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        dds = DeseqDataSet(
            adata=bulk, design="~condition", inference=inference, quiet=True
        )
        dds.deseq2()
        stats = DeseqStats(
            dds, contrast=["condition", "stim", "ctrl"], inference=inference, quiet=True
        )
        stats.summary()
    print(stats.results_df.shape[0], "features tested")


def main() -> None:
    mode, directory, *rest = sys.argv[1:]
    if mode == "make":
        make(Path(directory), int(rest[0]), int(rest[1]), int(rest[2]))
    elif mode == "cytoplex":
        run_cytoplex(Path(directory), int(rest[0]))
    elif mode == "pydeseq2":
        run_pydeseq2(Path(directory), int(rest[0]))
    else:
        raise SystemExit(f"unknown mode {mode!r}")


if __name__ == "__main__":
    main()
