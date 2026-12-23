"""The data shapes of the step benchmarks (issue #78): made from a seed, cached, removable.

What it does: describes each shape (:data:`SHAPES`), writes it as an ``.h5ad`` file one
block of cells at a time, with the other forms the steps read (a cytoplex store, a 10x
``.h5`` file, a 10x matrix folder, two halves for ``concat``), and deletes them. A file is
written under another name and renamed, so an interrupted run leaves nothing that looks
cached; the free disk space is checked before anything is written.

What it does not: time or compare anything (``steps.py`` and ``step_tasks.py`` do).

The counts are drawn a cell at a time from its group's profile (a multinomial: each draw
picks a feature), so any size has the same number of entries per cell and one block needs
no other. Every shape has 8 clusters, 8 samples (4 of condition ``ctrl``, 4 of ``stim``, a
tenth of the features changed), the symbols of 13 mitochondrial genes, and a 20-column
embedding ``X_latent`` for the metacells.
"""

# anndata, pandas, h5py and scipy ship without complete type information (as in tests/).
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from __future__ import annotations

import hashlib
import json
import os
import shutil
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from functools import cache
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

# Part of the cache key: raise it when the same Shape would give other values.
VERSION = 1

BLOCK_CELLS = 5_000
N_CLUSTERS = 8
N_SAMPLES = 8
N_LATENT = 20
GIGABYTE = 10**9
# No generated file may be larger than this (checked for every shape by the tests).
MAX_INPUT_BYTES = 4 * GIGABYTE


@dataclass(frozen=True)
class Shape:
    """One synthetic data set.

    Parameters
    ----------
    what : str
        One line for the table.
    n_cells, n_features : int
        Its size.
    draws : int
        Counts per cell in the median cell; several draws of one feature are one entry.
    cell_spread : float
        Sigma of the log-normal counts per cell: 0.3 is even, 1.2 gives a few cells most
        of the counts.
    feature_spread : float
        Sigma of the log-normal feature means: larger, and fewer features hold most counts.
    order : str
        ``"shuffled"``, or ``"sorted"`` for the same cells grouped by cluster.
    scale : bool
        Part of the series of sizes, measured at every thread count; the others are
        measured at the most threads only.
    opt_in : bool
        Not in ``--all``, and deleted after the run.
    seed : int
        Seeds every draw.
    """

    what: str
    n_cells: int
    n_features: int
    draws: int
    cell_spread: float = 0.3
    feature_spread: float = 1.2
    order: str = "shuffled"
    scale: bool = False
    opt_in: bool = False
    seed: int = 0

    @property
    def most_entries(self) -> int:
        """About the most entries the matrix can have (no draw repeated)."""
        mean = self.draws * float(np.exp(self.cell_spread**2 / 2))
        return int(self.n_cells * min(mean, self.n_features))

    @property
    def h5ad_bytes(self) -> int:
        """About the most the uncompressed ``.h5ad`` takes: 8 bytes an entry, the rows,
        the embedding and the tables."""
        per_cell = 8 + 4 * N_LATENT + 60
        return self.most_entries * 8 + self.n_cells * per_cell + self.n_features * 100


SHAPES: dict[str, Shape] = {
    "cells-10k": Shape("10,000 cells", 10_000, 20_000, 400, scale=True),
    "cells-100k": Shape("100,000 cells", 100_000, 20_000, 400, scale=True),
    "cells-1m": Shape(
        "1,000,000 cells", 1_000_000, 20_000, 400, scale=True, opt_in=True
    ),
    "skewed": Shape(
        "a few cells and features hold most counts",
        20_000,
        20_000,
        1_000,
        cell_spread=1.2,
        feature_spread=2.5,
    ),
    "sparse": Shape("very sparse", 50_000, 30_000, 30),
    "dense": Shape("nearly dense", 10_000, 2_000, 12_000, feature_spread=0.5),
    "panel": Shape("many cells, few features", 200_000, 300, 120, feature_spread=1.0),
    "peaks": Shape(
        "few cells, very many features", 3_000, 200_000, 6_000, feature_spread=1.0
    ),
    "sorted": Shape("cells sorted by cluster", 60_000, 5_000, 300, order="sorted"),
    "shuffled": Shape("the same cells shuffled", 60_000, 5_000, 300),
}


# Every process runs its step on this first, so compiling and importing are not timed.
WARM_UP = Shape("warm-up", 600, 500, 120)


def smoke_shape(shape: Shape) -> Shape:
    """``shape`` with its density and skew, small enough for the smoke run.

    Parameters
    ----------
    shape : Shape
        Any of :data:`SHAPES`.

    Returns
    -------
    Shape
        At most 1,200 cells and 1,500 features. A new shape.
    """
    n_features = min(shape.n_features, 1_500)
    draws = max(20, shape.draws * n_features // shape.n_features)
    return replace(
        shape, n_cells=min(shape.n_cells, 1_200), n_features=n_features, draws=draws
    )


@cache
def _tables(shape: Shape) -> tuple[NDArray[np.int64], NDArray[np.int64]]:
    """The cluster and sample number of every cell, in the order of the file."""
    generator = np.random.default_rng([shape.seed, 1])
    cluster = generator.integers(0, N_CLUSTERS, shape.n_cells)
    sample = generator.integers(0, N_SAMPLES, shape.n_cells)
    order = _order(shape, cluster)
    return cluster[order], sample[order]


def _order(shape: Shape, cluster: NDArray[np.int64]) -> NDArray[np.int64]:
    """Which cell of the shuffled matrix each cell of the file is."""
    if shape.order == "sorted":
        return np.argsort(cluster, kind="stable")
    return np.arange(shape.n_cells)


@cache
def _profiles(shape: Shape) -> list[NDArray[np.float64]]:
    """The cumulative share of the features in each (cluster, sample), in that order."""
    generator = np.random.default_rng([shape.seed, 2])
    n_features = shape.n_features
    base = generator.lognormal(0.0, shape.feature_spread, n_features)
    cluster_fold = generator.lognormal(0.0, 0.5, (N_CLUSTERS, n_features))
    # What differs between samples of one condition: DESeq2's dispersion.
    sample_fold = generator.gamma(10.0, 0.1, (N_SAMPLES, n_features))
    changed = generator.choice(n_features, n_features // 10, replace=False)
    fold = np.ones(n_features)
    fold[changed] = np.exp(generator.normal(0.0, 1.0, changed.size))
    profiles: list[NDArray[np.float64]] = []
    for cluster in range(N_CLUSTERS):
        for sample in range(N_SAMPLES):
            mean = base * cluster_fold[cluster] * sample_fold[sample]
            if sample >= N_SAMPLES // 2:
                mean = mean * fold
            total = np.cumsum(mean)
            profiles.append(total / total[-1])
    return profiles


def blocks(shape: Shape) -> Iterator[Any]:
    """Yield the counts, :data:`BLOCK_CELLS` cells at a time, as float32 CSR matrices.

    Parameters
    ----------
    shape : Shape
        What to draw.

    Yields
    ------
    scipy.sparse.csr_matrix
        The next cells of the file, with sorted indices and no zeros.
    """
    from scipy import sparse

    cluster_shuffled = np.random.default_rng([shape.seed, 1]).integers(
        0, N_CLUSTERS, shape.n_cells
    )
    cells_of_file = _order(shape, cluster_shuffled)
    cluster, sample = _tables(shape)
    profiles = _profiles(shape)
    size = np.random.default_rng([shape.seed, 3]).lognormal(
        0.0, shape.cell_spread, shape.n_cells
    )
    draws = np.maximum(1, np.rint(shape.draws * size)).astype(np.int64)
    # A cell of a skewed shape may ask for more than a feature can hold in float32.
    draws = np.minimum(draws, 200 * shape.draws)
    for start in range(0, shape.n_cells, BLOCK_CELLS):
        stop = min(start + BLOCK_CELLS, shape.n_cells)
        keys: list[NDArray[np.int64]] = []
        for row, cell in enumerate(cells_of_file[start:stop]):
            # Seeded by the cell, so the sorted file holds the shuffled one's cells.
            generator = np.random.default_rng([shape.seed, 4, int(cell)])
            group = cluster[start + row] * N_SAMPLES + sample[start + row]
            picked = np.searchsorted(
                profiles[group], generator.random(draws[cell]), side="right"
            )
            keys.append(picked + row * shape.n_features)
        entries, counts = np.unique(np.concatenate(keys), return_counts=True)
        rows, indices = np.divmod(entries, shape.n_features)
        indptr = np.zeros(stop - start + 1, dtype=np.int64)
        np.cumsum(np.bincount(rows, minlength=stop - start), out=indptr[1:])
        yield sparse.csr_matrix(
            (counts.astype(np.float32), indices.astype(np.int32), indptr),
            (stop - start, shape.n_features),
        )


def _frames(shape: Shape) -> tuple[Any, Any, NDArray[np.float32]]:
    """``obs``, ``var`` and the embedding of the whole shape."""
    import pandas as pd

    cluster, sample = _tables(shape)
    samples = [f"s{number}" for number in range(N_SAMPLES)]
    conditions = np.where(sample >= N_SAMPLES // 2, "stim", "ctrl")
    cells = pd.DataFrame(
        {
            "cluster": pd.Categorical.from_codes(
                cluster.tolist(), [f"c{number}" for number in range(N_CLUSTERS)]
            ),
            "sample": pd.Categorical.from_codes(sample.tolist(), samples),
            "condition": pd.Categorical(conditions, categories=["ctrl", "stim"]),
        },
        index=[f"cell{number}" for number in range(shape.n_cells)],
    )
    features = pd.DataFrame(
        {
            "symbol": [
                f"MT-G{number}" if number < 13 else f"GENE{number}"
                for number in range(shape.n_features)
            ]
        },
        index=[f"ENSG{number:08d}" for number in range(shape.n_features)],
    )
    generator = np.random.default_rng([shape.seed, 5])
    centres = generator.normal(0.0, 4.0, (N_CLUSTERS, N_LATENT))
    latent = centres[cluster] + generator.normal(0.0, 1.0, (shape.n_cells, N_LATENT))
    return cells, features, latent.astype(np.float32)


class _MatrixWriter:
    """Appends blocks of rows to the ``data``/``indices``/``indptr`` of an HDF5 group."""

    def __init__(self, group: Any, dtype: Any, **options: Any) -> None:
        shape = {"shape": (0,), "maxshape": (None,), "chunks": (1 << 18,), **options}
        self.group = group
        self.data = group.create_dataset("data", dtype=dtype, **shape)
        self.indices = group.create_dataset("indices", dtype=np.int32, **shape)
        self.ends = [np.zeros(1, dtype=np.int64)]
        self.nnz = 0

    def append(self, block: Any) -> None:
        """Add the rows of ``block``."""
        end = self.nnz + block.nnz
        self.data.resize((end,))
        self.indices.resize((end,))
        self.data[self.nnz :] = block.data
        self.indices[self.nnz :] = block.indices
        self.ends.append(block.indptr[1:].astype(np.int64) + self.nnz)
        self.nnz = end

    def finish(self) -> int:
        """Write ``indptr``; the number of entries."""
        ends = np.concatenate(self.ends)
        # As anndata writes them: SciPy's kernels refuse int64 ends beside int32 indices.
        kind = np.int32 if self.nnz < 2**31 else np.int64
        self.group.create_dataset("indptr", data=ends.astype(kind))
        return self.nnz


def _write_h5ad(
    shape: Shape, path: Path, matrices: Iterator[Any], cells: slice | None = None
) -> dict[str, Any]:
    """Write ``matrices`` as an uncompressed ``.h5ad``: the whole shape, or its rows
    ``cells`` without the embedding, which ``cytoplex.concat`` does not carry over."""
    import h5py
    from anndata.io import write_elem

    obs, var, latent = _frames(shape)
    embeddings = {"X_latent": latent} if cells is None else {}
    obs = obs if cells is None else obs.iloc[cells]
    digest = hashlib.sha256()
    with h5py.File(path, "w") as file:
        file.attrs["encoding-type"] = "anndata"
        file.attrs["encoding-version"] = "0.1.0"
        write_elem(file, "obs", obs)
        write_elem(file, "var", var)
        write_elem(file, "obsm", embeddings)
        for name in ("varm", "obsp", "varp", "layers", "uns"):
            write_elem(file, name, {})
        group = file.create_group("X")
        group.attrs["encoding-type"] = "csr_matrix"
        group.attrs["encoding-version"] = "0.1.0"
        group.attrs["shape"] = (len(obs), shape.n_features)
        writer = _MatrixWriter(group, np.float32)
        for block in matrices:
            writer.append(block)
            for array in (block.indptr.astype(np.int64), block.indices, block.data):
                digest.update(array.tobytes())
        nnz = writer.finish()
    return {
        "n_cells": len(obs),
        "n_features": shape.n_features,
        "nnz": nnz,
        "sha256": digest.hexdigest(),
    }


def _stored_rows(h5ad: Path, start: int, stop: int) -> Iterator[Any]:
    """The rows ``start..stop`` of a file :func:`_write_h5ad` wrote, in blocks."""
    import h5py
    from scipy import sparse

    with h5py.File(h5ad) as file:
        group: Any = file["X"]
        n_columns = int(group.attrs["shape"][1])
        indptr = group["indptr"][start : stop + 1]
        for first in range(0, stop - start, BLOCK_CELLS):
            ends = indptr[first : first + BLOCK_CELLS + 1]
            entries = slice(int(ends[0]), int(ends[-1]))
            yield sparse.csr_matrix(
                (group["data"][entries], group["indices"][entries], ends - ends[0]),
                (len(ends) - 1, n_columns),
            )


def _write_store(h5ad: Path, path: Path) -> None:
    import cytoplex

    cytoplex.convert(h5ad, path, layer="counts")


def _write_10x_h5(shape: Shape, h5ad: Path, path: Path) -> None:
    """The counts as Cell Ranger v3 writes them: gzip level 4, integer counts."""
    import h5py

    options = {"compression": "gzip", "compression_opts": 4}
    obs, var, _ = _frames(shape)
    with h5py.File(path, "w") as file:
        group = file.create_group("matrix")
        writer = _MatrixWriter(group, np.int32, **options)
        for block in _stored_rows(h5ad, 0, shape.n_cells):
            writer.append(block)
        writer.finish()
        text = {"dtype": h5py.string_dtype("ascii")}
        group.create_dataset(
            "shape", data=np.array([shape.n_features, shape.n_cells], dtype=np.int32)
        )
        group.create_dataset("barcodes", data=list(obs.index), **text)
        features = group.create_group("features")
        for name, values in (
            ("id", list(var.index)),
            ("name", list(var["symbol"])),
            ("feature_type", ["Gene Expression"] * shape.n_features),
            ("genome", ["synthetic"] * shape.n_features),
        ):
            features.create_dataset(name, data=values, **text)
        features.create_dataset("_all_tag_keys", data=["genome"], **text)


def _write_10x_mtx(shape: Shape, h5ad: Path, folder: Path) -> None:
    """The counts as a Cell Ranger v3 matrix folder (gzipped text)."""
    import gzip

    from scipy import sparse
    from scipy.io import mmwrite

    obs, var, _ = _frames(shape)
    folder.mkdir()
    matrix = sparse.vstack(list(_stored_rows(h5ad, 0, shape.n_cells)), format="csr")
    with gzip.open(folder / "matrix.mtx.gz", "wb", compresslevel=1) as file:
        target: Any = file
        mmwrite(target, matrix.T.tocoo().astype(np.int32), field="integer")
    lines = {
        "barcodes.tsv.gz": list(obs.index),
        "features.tsv.gz": [
            f"{name}\t{symbol}\tGene Expression"
            for name, symbol in zip(var.index, var["symbol"], strict=True)
        ],
    }
    for name, rows in lines.items():
        with gzip.open(folder / name, "wt", encoding="utf-8") as file:
            file.write("\n".join(rows) + "\n")


def _remove(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    else:
        path.unlink(missing_ok=True)


def check_space(folder: Path, needed: int, keep_free: int) -> None:
    """Refuse to write ``needed`` bytes that would leave less than ``keep_free``.

    Parameters
    ----------
    folder : Path
        An existing folder on the disk.
    needed, keep_free : int
        Bytes.

    Raises
    ------
    SystemExit
        If the disk has not that much room.
    """
    free = shutil.disk_usage(folder).free
    if free - needed < keep_free:
        raise SystemExit(
            f"not enough disk space: {free / GIGABYTE:.0f} GB free, about "
            f"{needed / GIGABYTE:.1f} GB needed and {keep_free / GIGABYTE:.0f} GB to be "
            "kept free (--keep-free-gb)"
        )


class ShapeData:
    """The files of one shape under ``data_dir``, made when first asked for.

    Parameters
    ----------
    name : str
        A key of :data:`SHAPES`; the folder's name starts with it.
    shape : Shape
        What to make. A folder of another definition of the shape is not used.
    data_dir : Path
        The cache folder.
    keep_free : int
        Bytes that must stay free on its disk.
    """

    def __init__(self, name: str, shape: Shape, data_dir: Path, keep_free: int) -> None:
        self.name = name
        self.shape = shape
        self.keep_free = keep_free
        definition = json.dumps([VERSION, asdict(shape)], sort_keys=True)
        key = hashlib.sha256(definition.encode()).hexdigest()[:8]
        self.folder = data_dir / "shapes" / f"{name}-{key}"

    def _made(self, name: str, needed: int, write: Callable[[Path], Any]) -> Path:
        """The file ``name``, written by ``write`` if it is not there."""
        path = self.folder / name
        if not path.exists():
            self.folder.mkdir(parents=True, exist_ok=True)
            check_space(self.folder, needed, self.keep_free)
            # The suffix stays: some writers go by it.
            partial = self.folder / f"partial-{name}"
            _remove(partial)
            write(partial)
            os.replace(partial, path)
        return path

    @property
    def h5ad(self) -> Path:
        """The matrix, tables and embedding as an uncompressed ``.h5ad``."""

        def write(path: Path) -> None:
            facts = _write_h5ad(self.shape, path, blocks(self.shape))
            (self.folder / "facts.json").write_text(json.dumps(facts) + "\n")

        return self._made("counts.h5ad", self.shape.h5ad_bytes, write)

    @property
    def facts(self) -> dict[str, Any]:
        """``n_cells``, ``n_features``, ``nnz`` and the ``sha256`` of the matrix."""
        folder = self.h5ad.parent
        return json.loads((folder / "facts.json").read_text())

    def path(self, form: str) -> Path:
        """The shape as ``form``: ``h5ad``, ``store``, ``10x_h5``, ``10x_mtx``, or
        ``first_half`` and ``second_half`` (``.h5ad`` files of half the cells each)."""
        h5ad = self.h5ad
        shape, size = self.shape, h5ad.stat().st_size
        if form == "h5ad":
            return h5ad
        if form == "store":
            return self._made("store.cpx", size, lambda path: _write_store(h5ad, path))
        if form == "10x_h5":
            return self._made(
                "10x.h5", size, lambda path: _write_10x_h5(shape, h5ad, path)
            )
        if form == "10x_mtx":
            return self._made(
                "10x_mtx", size, lambda path: _write_10x_mtx(shape, h5ad, path)
            )
        middle = shape.n_cells // 2
        cells = slice(0, middle) if form == "first_half" else slice(middle, None)
        if form not in ("first_half", "second_half"):
            raise ValueError(f"unknown form {form!r}")
        rows = _stored_rows(h5ad, cells.start, cells.stop or shape.n_cells)
        return self._made(
            f"{form}.h5ad", size, lambda path: _write_h5ad(shape, path, rows, cells)
        )

    def remove(self) -> None:
        """Delete every file of the shape."""
        shutil.rmtree(self.folder, ignore_errors=True)


def clean(data_dir: Path) -> int:
    """Delete the files of every shape under ``data_dir``; the bytes that freed.

    Parameters
    ----------
    data_dir : Path
        The cache folder given to :class:`ShapeData`.

    Returns
    -------
    int
        Bytes the files took.
    """
    folder = data_dir / "shapes"
    size = sum(path.stat().st_size for path in folder.rglob("*") if path.is_file())
    shutil.rmtree(folder, ignore_errors=True)
    return size
