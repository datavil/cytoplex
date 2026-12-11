"""anndata writing the same content as cytoplex's workflow sink (task 12.8, carrying 5.24).

Usage: ``scanpy_write.py SOURCE.h5ad OUT --format h5ad|zarr [--threads N]``.

``SOURCE.h5ad`` is cytoplex's ``sink_h5ad`` of the 10.8 workflow, so the AnnData read into
memory holds exactly what cytoplex writes: ``X`` = ``counts``, ``layers`` ``log1p`` and
``normalized`` (CSR, float32, int32 indices), ``obs`` and ``var`` (with ``leiden``,
the HVG statistics), ``obsm`` (``X_pca``, ``X_umap``), ``varm`` (the PCA loadings)
and ``obsp`` (``distances``, ``connectivities``). The read is not timed; only the
write is, as scanpy's step in ``run_scanpy.py`` (where its matrices are in memory).

- ``--format h5ad``: ``write_h5ad`` uncompressed (anndata's default), as cytoplex's
  ``sink_h5ad`` writes.
- ``--format zarr``: ``write_zarr`` with zstd level 3 (cytoplex's level) on every array,
  without checksums, as cytoplex's ``sink_zarr``; anndata's default chunking.
- ``--format none``: the read alone; ``interleave.py`` times whole processes, so a
  write's cost is its arm's median minus this arm's.

``--threads`` caps zarr-python's thread pool and the BLAS/OpenMP pools (h5py writes
on one thread). Prints one JSON line: ``seconds``, ``cpu_seconds`` (this process,
user + system, during the write) and ``peak_mb``.
"""

from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import sys
import time
from pathlib import Path


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far, in MB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3


def cpu_seconds() -> float:
    """User plus system CPU seconds of this process so far."""
    usage = resource.getrusage(resource.RUSAGE_SELF)
    return usage.ru_utime + usage.ru_stime


def main() -> None:
    """Read the source into memory, then time one write."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument("output")
    parser.add_argument("--format", required=True, choices=("h5ad", "zarr", "none"))
    parser.add_argument("--threads", type=int, default=1)
    arguments = parser.parse_args()
    for variable in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ[variable] = str(arguments.threads)

    import anndata
    import anndata.io
    import zarr
    from zarr.codecs import ZstdCodec

    zarr.config.set({"threading.max_workers": arguments.threads})  # pyright: ignore[reportUnknownMemberType]
    annotated = anndata.read_h5ad(arguments.source)
    output = Path(arguments.output)
    shutil.rmtree(output, ignore_errors=True)
    output.unlink(missing_ok=True)
    cpu_before = cpu_seconds()
    start = time.perf_counter()
    if arguments.format == "h5ad":
        annotated.write_h5ad(output)
    elif arguments.format == "zarr":
        anndata.io.write_zarr(  # pyright: ignore[reportUnknownMemberType]
            output, annotated, compressor=ZstdCodec(level=3, checksum=False)
        )
    seconds = time.perf_counter() - start
    print(
        json.dumps(
            {
                "task": "scanpy write",
                "format": arguments.format,
                "threads": arguments.threads,
                "seconds": seconds,
                "cpu_seconds": cpu_seconds() - cpu_before,
                "peak_mb": peak_rss_mb(),
            }
        )
    )


if __name__ == "__main__":
    main()
