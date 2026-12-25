"""Issue #41: cytoplex's ``diffmap`` and ``dpt`` against scanpy's, one arm per process.

``prepare`` builds the neighbour graphs once, with cytoplex: pbmc3k (2,700 cells), the PCA
of two tutorial samples ``harmony.py prepare`` writes (17,041 cells) and 100,000 simulated
cells along a tree of seven branches in 50 dimensions. (Not ``harmony.py``'s tiled PCA: the
neighbours of a cell are its own copies there, so the graph is a set of long chains whose
eigenvectors no solver finds in reasonable time.)
Each is a store with the graph, ``graph_N.cpx``, and the same graph for scanpy,
``graph_N.npz``. ``run`` loads one and computes 15 components and the pseudotime from
cell 0; it prints the seconds of the two steps alone. ``--load-only`` stops before them:
its peak memory is what the arm holds without the steps. Both under ``interleave.py``:

    uv run python harmony.py prepare DIR
    uv run python diffusion.py prepare DIR
    uv run python interleave.py --repeats 3 \\
        --arm cytoplex='uv run python diffusion.py run cytoplex DIR --cells 100000 --threads 12' \\
        --arm scanpy='uv run python diffusion.py run scanpy DIR --cells 100000 --threads 12'
"""

# scanpy, anndata and scipy ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

SAMPLES = 17_041
SIMULATED = 100_000


def simulate(n: int) -> Any:
    """``n`` cells along a binary tree of seven branches in 50 dimensions, with noise."""
    draws = np.random.default_rng(0)
    steps = draws.normal(size=(7, 50))
    steps *= 10 / np.linalg.norm(steps, axis=1, keepdims=True)
    starts = np.zeros((7, 50))
    for branch in range(1, 7):
        parent = (branch - 1) // 2
        starts[branch] = starts[parent] + steps[parent]
    branch = draws.integers(0, 7, n)
    along = draws.uniform(size=(n, 1))
    cells = starts[branch] + along * steps[branch]
    scale = 1.5 * 0.9 ** np.arange(50)
    return (cells + draws.normal(size=(n, 50)) * scale).astype(np.float32)


def prepare(directory: Path) -> None:
    """Write ``graph_N.cpx`` and ``graph_N.npz`` at the three sizes."""
    import anndata
    import cytoplex
    import scipy.sparse

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
    from fixtures.interop import to_anndata
    from fixtures.registry import load_fixture

    directory.mkdir(parents=True, exist_ok=True)
    source = directory / "pbmc3k.h5ad"
    to_anndata(load_fixture("pbmc3k")).write_h5ad(source)
    small = (
        cytoplex.scan(source)
        .with_default_layer("counts")
        .normalize_total(1e4)
        .log1p()
        .pca(n_components=50, seed=0)
        .neighbors(n_neighbors=15)
    )
    samples = (
        cytoplex.scan(directory / f"cells_{SAMPLES}.cpx")
        .with_embedding("X_pca", np.load(directory / f"pca_{SAMPLES}.npy"))
        .neighbors("X_pca", n_neighbors=15)
    )
    simulated = anndata.AnnData(np.ones((SIMULATED, 1), dtype=np.float32))
    simulated.obsm["X_pca"] = simulate(SIMULATED)
    simulated.obs_names = [f"cell{index}" for index in range(SIMULATED)]
    simulated.write_h5ad(directory / "simulated.h5ad")
    tree = cytoplex.scan(directory / "simulated.h5ad").neighbors(
        "X_pca", n_neighbors=15
    )
    for atlas in (small, samples, tree):
        held = atlas.collect()
        graph: Any = held.graph("connectivities").to_scipy()
        n = graph.shape[0]
        held.sink_zarr(directory / f"graph_{n}.cpx")
        scipy.sparse.save_npz(directory / f"graph_{n}.npz", graph.tocsr())
        print(f"{n} cells, {graph.nnz} edges written")


def run(arm: str, directory: Path, cells: int, threads: int, load_only: bool) -> None:
    if arm == "cytoplex":
        import cytoplex

        atlas = cytoplex.scan(directory / f"graph_{cells}.cpx")
        root = atlas.cells.to_polars()["cell_id"][0]
        if load_only:
            return
        start = time.perf_counter()
        found = (
            atlas.diffmap(seed=0)
            .dpt(root)
            .cells.pull("dpt_pseudotime", threads=threads)
            .to_numpy()
        )
    else:
        import anndata
        import scanpy
        import scipy.sparse
        import threadpoolctl

        sc: Any = scanpy
        graph: Any = scipy.sparse.load_npz(directory / f"graph_{cells}.npz")
        adata = anndata.AnnData(np.zeros((cells, 1), dtype=np.float32))
        adata.obsp["connectivities"] = adata.obsp["distances"] = graph
        adata.uns["neighbors"] = {
            "connectivities_key": "connectivities",
            "distances_key": "distances",
            "params": {"n_neighbors": 15, "method": "umap"},
        }
        adata.uns["iroot"] = 0
        if load_only:
            return
        start = time.perf_counter()
        with threadpoolctl.threadpool_limits(threads):
            sc.tl.diffmap(adata)
            sc.tl.dpt(adata)
        found = adata.obs["dpt_pseudotime"].to_numpy()
    seconds = time.perf_counter() - start
    finite = found[np.isfinite(found)]
    print(
        f"{arm} {seconds:.3f} s, {len(finite)} finite, mean {finite.mean():.6f}",
        file=sys.stderr,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="diffmap and dpt against scanpy")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("prepare").add_argument("directory", type=Path)
    running = commands.add_parser("run")
    running.add_argument("arm", choices=["cytoplex", "scanpy"])
    running.add_argument("directory", type=Path)
    running.add_argument("--cells", type=int, required=True)
    running.add_argument("--threads", type=int, required=True)
    running.add_argument("--load-only", action="store_true")
    options = parser.parse_args()
    if options.command == "prepare":
        prepare(options.directory)
    else:
        run(
            options.arm,
            options.directory,
            options.cells,
            options.threads,
            options.load_only,
        )


if __name__ == "__main__":
    main()
