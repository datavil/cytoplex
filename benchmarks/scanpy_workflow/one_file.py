"""One store operation, as one ``.cpx`` file or as a folder (issue 75).

Usage: ``one_file.py {convert,sink,read,pack,unpack} SOURCE OUT [--layout file|folder]
[--threads N]``, timed interleaved with ``interleave.py``: one arm per layout.

- ``convert``: an ``.h5ad`` to a store. ``convert`` takes no thread count and uses every core.
- ``sink``: ``normalize_total`` and ``log1p`` of the counts of a store, written with
  ``sink_zarr``: three layers at once.
- ``read``: the same steps, their output dropped (``_execute``); ``OUT`` is not used.
  Compare ``SOURCE`` as a file with ``SOURCE`` as a folder.
- ``pack``, ``unpack``: turn one form into the other.

Prints one JSON line: ``seconds``, ``peak_mb`` (resident memory of the process), the
``bytes`` of the output and ``peak_disk``, the most that ``OUT`` and its temporary took on
disk while it was written, looked at every 20 ms. Any old ``OUT`` is deleted first.
"""

from __future__ import annotations

import argparse
import json
import resource
import shutil
import sys
import threading
import time
from pathlib import Path


def peak_rss_mb() -> float:
    """Peak resident memory of this process so far, in MB."""
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / 1e6 if sys.platform == "darwin" else peak / 1e3


def disk_bytes(path: Path) -> int:
    """Bytes ``path``, a file or a folder, takes on disk."""
    total = 0
    for file in [path, *path.rglob("*")]:
        try:
            total += file.stat().st_blocks * 512
        except FileNotFoundError:
            continue  # Renamed or deleted since it was listed.
    return total


def main() -> None:
    """Run the operation once."""
    parser = argparse.ArgumentParser(description=__doc__)
    operations = ("convert", "sink", "read", "pack", "unpack")
    parser.add_argument("operation", choices=operations)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--layout", choices=("file", "folder"), default="folder")
    parser.add_argument("--threads", type=int, default=None)
    arguments = parser.parse_args()

    import cytoplex as cp

    source, output = arguments.source, arguments.output
    shutil.rmtree(output, ignore_errors=True)
    output.unlink(missing_ok=True)
    peak_disk, done = 0, threading.Event()

    def watch() -> None:
        nonlocal peak_disk
        while not done.wait(0.02):
            found = output.parent.glob(f"*{output.name}*")
            peak_disk = max(peak_disk, sum(disk_bytes(path) for path in found))

    watcher = threading.Thread(target=watch)
    if arguments.operation != "read":
        watcher.start()
    start = time.perf_counter()
    if arguments.operation == "convert":
        cp.convert(source, output, layout=arguments.layout)
    elif arguments.operation == "pack":
        cp.pack(source, output)
    elif arguments.operation == "unpack":
        cp.unpack(source, output)
    else:
        plan = cp.scan(source).with_default_layer("counts").normalize_total(1e4).log1p()
        if arguments.operation == "sink":
            plan.sink_zarr(output, layout=arguments.layout, threads=arguments.threads)
        else:
            plan._execute(threads=arguments.threads)  # pyright: ignore[reportPrivateUsage]
    seconds = time.perf_counter() - start
    done.set()
    result = {"seconds": seconds, "peak_mb": peak_rss_mb()}
    if arguments.operation != "read":
        watcher.join()
        result |= {"bytes": disk_bytes(output), "peak_disk": peak_disk}
    print(json.dumps(result))


if __name__ == "__main__":
    main()
