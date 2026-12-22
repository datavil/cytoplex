"""Task 6.21: cytoplex's ``harmony_integrate`` against harmonypy, one arm per process.

``prepare`` builds the inputs once: the 50-component PCA of the two tutorial samples
(``s1d1``, ``s1d3``: 17,041 cells after ``tests/test_harmony.py``'s steps, a real donor
batch effect) and that PCA tiled six times with a little noise (102,246 cells, the
same batches), each as ``pca_N.npy`` plus a cytoplex store ``cells_N.cpx`` of the same
cells whose cell column ``batch`` names each cell's sample. ``run`` loads one of them
and corrects it once, cytoplex (``with_embedding`` then ``harmony_integrate``, seed 0) or
harmonypy (``run_harmony``, ``random_state=0``, ``ncores`` = threads), both with
harmonypy's defaults; cytoplex holds the imported PCA (``collect``) before correcting it.
``--load-only`` stops before the correction, so a correction's cost is its arm minus
that one. Time it under ``interleave.py``:

    uv run python harmony.py prepare DIR
    uv run python interleave.py --repeats 5 --out harmony.json \\
        --arm cytoplex='uv run python harmony.py run cytoplex DIR --cells 102246 --threads 10' \\
        --arm harmonypy='uv run python harmony.py run harmonypy DIR --cells 102246 --threads 10'
"""

# harmonypy ships without type information.
# pyright: reportMissingTypeStubs=false

import argparse
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

TILES = 6


def prepare(directory: Path) -> None:
    """Write ``pca_N.npy`` and ``cells_N.cpx`` at the two sizes."""
    import anndata
    import cytoplex
    import scipy.sparse
    from cytoplex import cell_column, feature_column, qc

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tests"))
    from fixtures.tutorial_samples import fetch_tutorial_samples

    directory.mkdir(parents=True, exist_ok=True)
    paths = fetch_tutorial_samples()
    store = directory / "samples.cpx"
    if not store.exists():
        cytoplex.concat(
            [paths["s1d1"], paths["s1d3"]],
            store,
            keys=["s1d1", "s1d3"],
            on_duplicate_ids="suffix",
        )
    held = (
        cytoplex.scan(store)
        .filter(feature_column("feature_type") == "Gene Expression")
        .with_default_layer("counts")
        .with_cells(n_features=qc.features_detected())
        .filter(cell_column("n_features") >= 100)
        .filter(qc.cells_detected() >= 3)
        .normalize_total()
        .log1p()
        .with_default_layer("log1p")
        .highly_variable_genes(n_top_genes=2000, batch_key="sample")
        .pca(n_components=50, seed=0, features=feature_column("highly_variable"))
        .collect()
    )
    pca = held.embedding("X_pca").to_numpy()
    batch = held.cells.to_polars().get_column("sample").cast(str).to_numpy()
    noise = np.random.default_rng(0)
    scale = 0.01 * pca.std(axis=0)
    for tiles in (1, TILES):
        values = np.concatenate(
            [pca] + [pca + noise.normal(0, scale, pca.shape) for _ in range(tiles - 1)]
        ).astype(np.float32)
        labels = np.tile(batch, tiles)
        n = len(values)
        np.save(directory / f"pca_{n}.npy", values)
        frame = anndata.AnnData(
            X=scipy.sparse.csr_matrix((n, 1), dtype=np.float32),
            obs={"batch": labels},
        )
        frame.obs_names = [f"cell{i}" for i in range(n)]
        h5ad = directory / f"cells_{n}.h5ad"
        frame.write_h5ad(h5ad)
        cytoplex.convert(h5ad, directory / f"cells_{n}.cpx")
        h5ad.unlink()
        print(f"{n} cells written")


def run(arm: str, directory: Path, cells: int, threads: int, load_only: bool) -> None:
    values = np.load(directory / f"pca_{cells}.npy")
    start = time.perf_counter()
    if arm == "cytoplex":
        import cytoplex

        # Held first: pulling an imported embedding through a plan costs far more
        # than the correction (performance.md "Harmony"), and is not Harmony's.
        atlas = (
            cytoplex.scan(directory / f"cells_{cells}.cpx")
            .with_embedding("X_pca", values)
            .collect(threads=threads)
        )
        if load_only:
            return
        found = (
            atlas.harmony_integrate("batch", seed=0)
            .embedding("X_pca_harmony")
            .to_numpy(threads=threads)
        )
    else:
        import cytoplex
        import harmonypy

        labels = (
            cytoplex.scan(directory / f"cells_{cells}.cpx")
            .cells.to_polars()
            .get_column("batch")
            .cast(str)
            .to_numpy()
        )
        if load_only:
            return
        harmony: Any = harmonypy
        found = np.asarray(
            harmony.run_harmony(
                values,
                {"batch": labels},
                "batch",
                random_state=0,
                verbose=False,
                ncores=threads,
            ).Z_corr
        )
    print(f"{arm} {found.shape} {time.perf_counter() - start:.3f} s", file=sys.stderr)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="cytoplex's harmony_integrate against harmonypy"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    prepared = commands.add_parser("prepare")
    prepared.add_argument("directory", type=Path)
    running = commands.add_parser("run")
    running.add_argument("arm", choices=["cytoplex", "harmonypy"])
    running.add_argument("directory", type=Path)
    running.add_argument("--cells", type=int, required=True)
    running.add_argument("--threads", type=int, required=True)
    running.add_argument("--load-only", action="store_true")
    arguments = parser.parse_args()
    if arguments.command == "prepare":
        prepare(arguments.directory)
    else:
        run(
            arguments.arm,
            arguments.directory,
            arguments.cells,
            arguments.threads,
            arguments.load_only,
        )


if __name__ == "__main__":
    main()
