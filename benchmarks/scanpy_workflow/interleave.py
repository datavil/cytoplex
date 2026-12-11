"""Time several commands fairly on a busy machine (decided by the user, Nov 30, 2026).

The Mac that runs cytoplex's benchmarks is also the user's daily machine, so a quiet machine
cannot be assumed. Instead of waiting for one, this script:

- runs the arms interleaved, round by round (A B C, then B C A, ...), so background load
  falls on every arm alike and the ratios between arms stay fair;
- records each child's CPU time (user + system, from ``wait4``) beside its wall time; on
  one thread, CPU time barely moves when other processes compete for cores;
- logs the 1-minute load average before and after each run and the busiest process that
  is not one of the arms, and drops a run whose load moved by more than ``--max-load-swing``;
- holds an exclusive lock (``--lock``) over the whole timed part, so two sessions never
  time at the same moment.

Usage::

    uv run python interleave.py --repeats 5 --out times.json \\
        --arm before='builds/before/bin/python cytoplex_steps.py store.cpx o1 --threads 1' \\
        --arm after='.venv/bin/python cytoplex_steps.py store.cpx o2 --threads 1'

Each ``--arm NAME=COMMAND`` is split with ``shlex``. The first arm is the reference for
the ratios. The result JSON holds every run; stdout gets a Markdown table of medians.
"""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import shlex
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

DEFAULT_LOCK = Path("/Volumes/ZKT7/LIFE/dev/datavil/cytoplex-bench.lock")


@dataclass
class Run:
    arm: str
    round: int
    wall_s: float
    cpu_s: float
    peak_rss_mb: float
    exit_code: int
    load_before: float
    load_after: float
    busiest_other: str
    dropped: bool


def load_1min() -> float:
    return os.getloadavg()[0]


def busiest_other(root_pid: int) -> str:
    """The process using the most CPU now, outside ``root_pid``'s process tree."""
    out = subprocess.run(
        ["ps", "-Ao", "pid=,ppid=,pcpu=,comm="],
        capture_output=True,
        text=True,
        check=False,
    ).stdout
    rows: list[tuple[int, int, float, str]] = []
    for line in out.splitlines():
        parts = line.split(None, 3)
        if len(parts) == 4:
            rows.append((int(parts[0]), int(parts[1]), float(parts[2]), parts[3]))
    ours = {root_pid}
    grew = True
    while grew:
        grew = False
        for pid, ppid, _, _ in rows:
            if ppid in ours and pid not in ours:
                ours.add(pid)
                grew = True
    best = ("-", 0.0)
    for pid, _, pct, comm in rows:
        if pid not in ours and pct > best[1]:
            best = (Path(comm).name, pct)
    return f"{best[0]} ({best[1]:.0f}%)"


def run_once(command: list[str], name: str, round_index: int, max_swing: float) -> Run:
    # Sampled just before the run: `ps` reports a decaying average, so this names what
    # was competing for the cores, without adding anything to the timed span.
    other = busiest_other(os.getpid())
    load_before = load_1min()
    start = time.perf_counter()
    child = subprocess.Popen(command, stdout=subprocess.DEVNULL)
    _, status, usage = os.wait4(child.pid, 0)
    wall = time.perf_counter() - start
    load_after = load_1min()
    # ru_maxrss is in bytes on macOS and in kilobytes on Linux.
    rss_mb = (
        usage.ru_maxrss / 1e6 if sys.platform == "darwin" else usage.ru_maxrss / 1e3
    )
    return Run(
        arm=name,
        round=round_index,
        wall_s=wall,
        cpu_s=usage.ru_utime + usage.ru_stime,
        peak_rss_mb=rss_mb,
        exit_code=os.waitstatus_to_exitcode(status),
        load_before=load_before,
        load_after=load_after,
        busiest_other=other,
        dropped=abs(load_after - load_before) > max_swing,
    )


def parse_arm(text: str) -> tuple[str, list[str]]:
    name, sep, command = text.partition("=")
    if not sep or not name or not command:
        raise argparse.ArgumentTypeError(f"--arm wants NAME=COMMAND, got {text!r}")
    return name, shlex.split(command)


def summarize(runs: list[Run], names: list[str]) -> str:
    kept = {
        n: [r for r in runs if r.arm == n and not r.dropped and r.exit_code == 0]
        for n in names
    }
    medians: dict[str, tuple[float, float]] = {}
    for n in names:
        if kept[n]:
            medians[n] = (
                statistics.median(r.wall_s for r in kept[n]),
                statistics.median(r.cpu_s for r in kept[n]),
            )
    ref = medians.get(names[0])
    lines = [
        "| Arm | Runs kept | Wall median (s) | CPU median (s) | Wall / ref | CPU / ref | Peak RSS (MB) |",
        "|---|---|---|---|---|---|---|",
    ]
    for n in names:
        total = sum(1 for r in runs if r.arm == n)
        if n not in medians:
            lines.append(f"| {n} | 0 of {total} | - | - | - | - | - |")
            continue
        wall, cpu = medians[n]
        ratio_w = f"{wall / ref[0]:.3f}" if ref else "-"
        ratio_c = f"{cpu / ref[1]:.3f}" if ref else "-"
        rss = max(r.peak_rss_mb for r in kept[n])
        lines.append(
            f"| {n} | {len(kept[n])} of {total} | {wall:.3f} | {cpu:.3f} | {ratio_w} | {ratio_c} | {rss:.0f} |"
        )
    loads = [r.load_before for r in runs]
    lines.append("")
    lines.append(f"1-minute load before runs: {min(loads):.1f} to {max(loads):.1f}.")
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--arm",
        action="append",
        type=parse_arm,
        required=True,
        help="NAME=COMMAND (repeatable)",
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=5,
        help="rounds; each runs every arm once (default 5)",
    )
    parser.add_argument(
        "--max-load-swing",
        type=float,
        default=3.0,
        help="drop a run whose load moved more",
    )
    parser.add_argument(
        "--lock", type=Path, default=DEFAULT_LOCK, help="lock file held while timing"
    )
    parser.add_argument("--out", type=Path, help="write every run as JSON")
    args = parser.parse_args()
    arms: list[tuple[str, list[str]]] = args.arm
    names = [n for n, _ in arms]
    if len(set(names)) != len(names):
        parser.error("arm names must be unique")

    args.lock.parent.mkdir(parents=True, exist_ok=True)
    runs: list[Run] = []
    with args.lock.open("a") as lock:
        print(f"waiting for {args.lock} ...", file=sys.stderr)
        fcntl.flock(lock, fcntl.LOCK_EX)
        for round_index in range(args.repeats):
            shift = round_index % len(arms)
            for name, command in arms[shift:] + arms[:shift]:
                run = run_once(command, name, round_index, args.max_load_swing)
                runs.append(run)
                flag = " (dropped)" if run.dropped else ""
                print(
                    f"round {round_index} {name}: wall {run.wall_s:.3f} s, cpu {run.cpu_s:.3f} s, "
                    f"load {run.load_before:.1f}->{run.load_after:.1f}, top {run.busiest_other}{flag}",
                    file=sys.stderr,
                )
    if args.out:
        args.out.write_text(json.dumps([asdict(r) for r in runs], indent=2) + "\n")
    print(summarize(runs, names))
    return 0 if all(r.exit_code == 0 for r in runs) else 1


if __name__ == "__main__":
    raise SystemExit(main())
