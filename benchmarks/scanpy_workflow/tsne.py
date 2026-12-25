"""Issue #43: cytoplex's ``tsne`` against scanpy's and openTSNE's, one arm per process.

Run ``harmony.py prepare`` and ``diffusion.py prepare`` first: they write pbmc3k
(``graph_2700.cpx``), the PCA of two tutorial samples (``cells_17041.cpx`` with
``pca_17041.npy``) and 100,000 simulated cells along a tree (``simulated.h5ad``), all of
50 dimensions. Each arm loads one, lays it out with its defaults (perplexity 30, two
dimensions) and prints the seconds of the layout alone. ``--load-only`` stops before it:
its peak memory is what the arm holds without the step. ``--save`` keeps the layout for
``quality``, which prints the trustworthiness (5 neighbours, against the PCA) of 5,000
cells of each. Under ``interleave.py``:

    uv run python interleave.py --repeats 3 \\
        --arm cytoplex='uv run python tsne.py run cytoplex DIR --cells 17041 --threads 12' \\
        --arm scanpy='uv run python tsne.py run scanpy DIR --cells 17041 --threads 12'

openTSNE is not a dependency of cytoplex: its arm needs it on ``PYTHONPATH``.
"""

# scanpy, anndata, scikit-learn and openTSNE ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import argparse
import importlib
import sys
import time
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np


def atlas_of(directory: Path, cells: int) -> Any:
    """The atlas of ``cells`` cells, with its 50 components as ``X_pca``."""
    if cells == 100_000:
        return cytoplex.scan(directory / "simulated.h5ad")
    if cells == 2_700:
        return cytoplex.scan(directory / "graph_2700.cpx")
    atlas = cytoplex.scan(directory / f"cells_{cells}.cpx")
    return atlas.with_embedding("X_pca", np.load(directory / f"pca_{cells}.npy"))


def run(arm: str, options: argparse.Namespace) -> None:
    atlas = atlas_of(options.directory, options.cells)
    threads: int = options.threads
    if arm == "cytoplex":
        plan = atlas.tsne(seed=0)
        if options.load_only:
            return
        start = time.perf_counter()
        layout = plan.embedding("X_tsne").to_numpy(threads=threads)
    else:
        values = atlas.embedding("X_pca").to_numpy()
        if arm == "scanpy":
            import anndata
            import scanpy

            sc: Any = scanpy
            adata = anndata.AnnData(np.zeros((len(values), 1), dtype=np.float32))
            adata.obsm["X_pca"] = values
            if options.load_only:
                return
            start = time.perf_counter()
            sc.tl.tsne(adata, use_rep="X_pca", n_jobs=threads, random_state=0)
            layout = adata.obsm["X_tsne"]
        else:
            opentsne: Any = importlib.import_module("openTSNE")
            if options.load_only:
                return
            start = time.perf_counter()
            layout = opentsne.TSNE(n_jobs=threads, random_state=0).fit(values)
    seconds = time.perf_counter() - start
    print(f"{arm} {seconds:.3f} s, {layout.shape}", file=sys.stderr)
    if options.save:
        name = f"tsne_{arm}_{options.cells}.npy"
        np.save(options.directory / name, np.asarray(layout))


def quality(directory: Path, cells: int) -> None:
    from sklearn.neighbors import NearestNeighbors

    values = atlas_of(directory, cells).embedding("X_pca").to_numpy()
    sample = np.random.default_rng(0).choice(cells, min(cells, 5_000), replace=False)
    k = 5
    for path in sorted(directory.glob(f"tsne_*_{cells}.npy")):
        layout = np.load(path)
        search: Any = NearestNeighbors(n_neighbors=k + 1).fit(layout)
        near = search.kneighbors(layout[sample], return_distance=False)
        penalty = 0
        for cell, neighbours in zip(sample, near, strict=True):
            squared = ((values - values[cell]) ** 2).sum(axis=1)
            others = [other for other in neighbours if other != cell][:k]
            for other in others:
                rank = int((squared < squared[other]).sum())
                penalty += max(rank - k, 0)
        trust = 1 - 2 * penalty / (len(sample) * k * (2 * cells - 3 * k - 1))
        print(f"{path.stem}: trustworthiness {trust:.4f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="tsne against scanpy and openTSNE")
    commands = parser.add_subparsers(dest="command", required=True)
    running = commands.add_parser("run")
    running.add_argument("arm", choices=["cytoplex", "scanpy", "openTSNE"])
    running.add_argument("directory", type=Path)
    running.add_argument("--cells", type=int, required=True)
    running.add_argument("--threads", type=int, required=True)
    running.add_argument("--load-only", action="store_true")
    running.add_argument("--save", action="store_true")
    measuring = commands.add_parser("quality")
    measuring.add_argument("directory", type=Path)
    measuring.add_argument("--cells", type=int, required=True)
    options = parser.parse_args()
    if options.command == "run":
        run(options.arm, options)
    else:
        quality(options.directory, options.cells)


if __name__ == "__main__":
    main()
