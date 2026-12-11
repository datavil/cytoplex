"""Task 6.22: interleaved rounds of ``outlier_qc.py``, both clocks from each run.

Each run reports the whole process (wall, CPU from ``wait4``, peak RSS) and the script's
own clock without the imports, so the two columns always come from the same run (timed
apart, under different load, they disagreed). Rounds rotate the arms and hold the
benchmark lock, as ``interleave.py`` does. Prints a Markdown table of medians and writes
every run to ``--out``.

    uv run python outlier_qc_rounds.py --pbmc3k DIR --large DIR [--repeats 5]

Each folder holds ``store.cpx`` and ``counts.h5ad``; ``--large`` may be omitted.
"""

import argparse
import fcntl
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

from interleave import DEFAULT_LOCK

SCRIPT = Path(__file__).resolve().parent / "outlier_qc.py"


def arms(folders: dict[str, Path]) -> dict[str, list[str]]:
    """Each arm's arguments to ``outlier_qc.py``, by name."""
    found: dict[str, list[str]] = {}
    for data, folder in folders.items():
        store, h5ad = str(folder / "store.cpx"), str(folder / "counts.h5ad")
        found[f"{data} scanpy, 1 thread"] = ["scanpy", h5ad, "--threads", "1"]
        found[f"{data} cytoplex, 1 thread"] = ["cytoplex", store, "--threads", "1"]
        found[f"{data} cytoplex, all"] = ["cytoplex", store]
    return found


def run(arguments: list[str]) -> dict[str, float]:
    """One run: the process's wall, CPU and peak RSS, and the script's own clocks."""
    start = time.perf_counter()
    process = subprocess.Popen(
        [sys.executable, str(SCRIPT), *arguments], stdout=subprocess.PIPE, text=True
    )
    assert process.stdout is not None
    output = process.stdout.read()
    _, status, usage = os.wait4(process.pid, 0)
    wall = time.perf_counter() - start
    if status != 0:
        raise SystemExit(f"{arguments} exited with status {status}")
    inner = json.loads(output.strip().splitlines()[-1])
    return {
        "wall": wall,
        "cpu": usage.ru_utime + usage.ru_stime,
        "peak_rss_mb": usage.ru_maxrss / 2**20,
        "inner_wall": float(inner["seconds"]),
        "inner_cpu": float(inner["cpu_seconds"]),
        "load": os.getloadavg()[0],
    }


def main() -> None:
    """Run the rounds and print the medians."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pbmc3k", type=Path, required=True)
    parser.add_argument("--large", type=Path, default=None)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--out", type=Path, default=Path("outlier_qc_rounds.json"))
    arguments = parser.parse_args()
    folders = {"pbmc3k": arguments.pbmc3k}
    if arguments.large is not None:
        folders["large"] = arguments.large
    plan = arms(folders)
    runs: dict[str, list[dict[str, float]]] = {name: [] for name in plan}
    names = list(plan)
    with DEFAULT_LOCK.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        for round_ in range(arguments.repeats):
            shift = round_ % len(names)
            for name in names[shift:] + names[:shift]:
                runs[name].append(run(plan[name]))
                print(name, runs[name][-1], file=sys.stderr, flush=True)
    arguments.out.write_text(json.dumps(runs, indent=1) + "\n")
    loads = [entry["load"] for entries in runs.values() for entry in entries]
    print(
        "| Arm | Process wall (s) | Process CPU (s) | Without imports, wall (s)"
        " | Without imports, CPU (s) | Peak RSS (MB) |"
    )
    print("|---|---|---|---|---|---|")
    for name, entries in runs.items():

        def median(field: str, entries: list[dict[str, float]] = entries) -> float:
            return statistics.median(entry[field] for entry in entries)

        print(
            f"| {name} | {median('wall'):.2f} | {median('cpu'):.2f}"
            f" | {median('inner_wall'):.2f} | {median('inner_cpu'):.2f}"
            f" | {median('peak_rss_mb'):.0f} |"
        )
    print(f"\n1-minute load during the runs: {min(loads):.1f} to {max(loads):.1f}.")


if __name__ == "__main__":
    main()
