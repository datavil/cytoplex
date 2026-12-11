"""cytoplex's sinks alone, on the workflow's output (task 12.8).

Usage: ``cytoplex_sink.py STORE OUT --sink zarr|h5ad|none [--threads N]``.

``STORE`` is the 10.8 workflow's output store (``cytoplex_steps.py --with-write``): the
``counts``, ``normalized`` and ``log1p`` layers of the kept cells and HVGs, the tables,
``X_pca``, its loadings, ``X_umap`` and the neighbour graphs. The plan scans it with
``counts`` as the default layer (``X`` of an ``.h5ad``, as in the workflow) and ends in
``sink_zarr`` or ``sink_h5ad`` to ``OUT``; ``none`` streams the same plan to nowhere
(``_execute``), so a sink's own cost is its arm's median minus ``none``'s, timed
interleaved with ``interleave.py`` (the busy-machine rule). The workflow's ``write`` row
(the full plan to the sink minus the UMAP prefix) measures the same difference with the
whole analysis in front of it.

Prints one JSON line: ``seconds`` of the terminal and ``peak_mb``.
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import sys
import time
from pathlib import Path


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far, in MB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3


def main() -> None:
    """Run the plan to the chosen terminal once."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("store")
    parser.add_argument("output")
    parser.add_argument("--sink", required=True, choices=("zarr", "h5ad", "none"))
    parser.add_argument("--threads", type=int, default=1)
    arguments = parser.parse_args()

    import cytoplex as cp

    plan = cp.scan(arguments.store).with_default_layer("counts")
    output = Path(arguments.output)
    shutil.rmtree(output, ignore_errors=True)
    output.unlink(missing_ok=True)
    start = time.perf_counter()
    if arguments.sink == "zarr":
        plan.sink_zarr(output, threads=arguments.threads)
    elif arguments.sink == "h5ad":
        plan.sink_h5ad(output, threads=arguments.threads)
    else:
        plan._execute(threads=arguments.threads)  # pyright: ignore[reportPrivateUsage]
    seconds = time.perf_counter() - start
    print(
        json.dumps(
            {
                "task": f"cytoplex sink {arguments.sink}",
                "threads": arguments.threads,
                "seconds": seconds,
                "peak_mb": peak_rss_mb(),
            }
        )
    )


if __name__ == "__main__":
    main()
