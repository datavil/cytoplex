"""What limma computes for the shares of cell types between conditions (issue #93): make and
load the results.

What it does: ``python -m fixtures.make_propeller_references`` (run from ``tests/``) simulates
the counts of each case, runs ``fixtures/propeller_references.R`` and stores the counts and the
results in ``fixtures/reference/r/propeller.npz``, with a manifest: the digests of the arrays
and the versions of R and the packages. :func:`load_propeller_references` reads them back,
checked against the manifest, with numpy only.

What it does not: run in the tests, or run speckle itself (see the R script). R finds packages
in a folder of their own through ``R_LIBS``.
"""

import csv
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fixtures.reference import array_entry

R_DIR = Path(__file__).resolve().parent / "reference" / "r"
ARRAYS_PATH = R_DIR / "propeller.npz"
MANIFEST_PATH = R_DIR / "propeller.json"
SCRIPT = Path(__file__).resolve().parent / "propeller_references.R"
GENERATOR = "uv run --directory tests python -m fixtures.make_propeller_references"

Arrays = dict[str, NDArray[Any]]


def _counts(
    seed: int, conditions: list[int], n_groups: int, spread: float
) -> NDArray[np.int64]:
    """Counts of samples by groups: 200 to 3,000 cells a sample, the shares gamma around the
    groups' (a smaller ``spread``, more varied ones); the first group doubles in ``b``."""
    rng = np.random.default_rng(seed)
    base = rng.gamma(1.5, size=n_groups) + 0.1
    rows: list[NDArray[np.int64]] = []
    for condition, n_samples in enumerate(conditions):
        for _ in range(n_samples):
            mean = base * np.where((np.arange(n_groups) == 0) & (condition == 1), 2, 1)
            shares = rng.gamma(spread, mean / spread)
            rows.append(rng.multinomial(rng.integers(200, 3000), shares / shares.sum()))
    return np.stack(rows).astype(np.int64)


def _cases() -> Arrays:
    """The counts, and the condition and covariate of each sample, of every case."""
    cases: dict[str, tuple[list[int], NDArray[np.int64], int]] = {
        # Conditions of 3 and 5 samples.
        "unequal": ([3, 5], _counts(1, [3, 5], 8, 10), 0),
        # Two groups: limma leaves the variances as they are.
        "two_groups": ([4, 4], _counts(2, [4, 4], 2, 10), 0),
        "covariate": ([4, 5, 6], _counts(3, [4, 5, 6], 12, 10), 3),
        "many_groups": ([6, 6, 5], _counts(4, [6, 6, 5], 30, 8), 0),
        # The variances differ by chance only, but for one group.
        "even": ([5, 5], _counts(5, [5, 5], 25, 1e6), 0),
        # Of 200 groups, most have no cell in some samples.
        "rare_groups": ([4, 4], _counts(6, [4, 4], 200, 5), 0),
    }
    # An outlying variance: one group far off in one sample.
    cases["many_groups"][1][2, 5] += 3000
    cases["even"][1][7, 3] *= 8
    absent = _counts(7, [4, 3], 9, 10)
    absent[:4, 2] = 0  # from all of condition a
    absent[4:, 3] = 0  # from all of condition b
    absent[1, 4] = 0  # from one sample
    cases["absent"] = ([4, 3], absent, 0)
    arrays: Arrays = {}
    for case, (conditions, counts, n_levels) in cases.items():
        arrays[f"{case}/counts"] = counts
        arrays[f"{case}/condition"] = np.repeat(
            list("abc")[: len(conditions)], conditions
        )
        if n_levels:
            arrays[f"{case}/covariate"] = np.array(
                [f"v{index % n_levels}" for index in range(len(counts))]
            )
    return arrays


def main() -> None:
    """Regenerate ``reference/r/propeller.*``: write the inputs, run R, store both."""
    arrays = _cases()
    cases = sorted({name.partition("/")[0] for name in arrays})
    with tempfile.TemporaryDirectory(dir=R_DIR) as scratch:
        folder = Path(scratch)
        (folder / "cases.txt").write_text("".join(f"{case}\n" for case in cases))
        for case in cases:
            np.savetxt(
                folder / f"{case}_counts.csv", arrays[f"{case}/counts"], "%d", ","
            )
            names = [n for n in ("condition", "covariate") if f"{case}/{n}" in arrays]
            with (folder / f"{case}_samples.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(names)
                writer.writerows(
                    zip(*(arrays[f"{case}/{name}"] for name in names), strict=True)
                )
        subprocess.run(["Rscript", str(SCRIPT), str(folder)], check=True)
        for path in sorted(folder.glob("out_*.csv")):
            name = f"r/{path.stem.removeprefix('out_')}"
            arrays[name] = np.genfromtxt(path, delimiter=",")
        with (folder / "versions.csv").open(newline="") as file:
            versions = {row["package"]: row["version"] for row in csv.DictReader(file)}
    np.savez_compressed(ARRAYS_PATH, **arrays)  # pyright: ignore[reportArgumentType]
    manifest = {
        "generator": GENERATOR,
        "script": "fixtures/propeller_references.R",
        "versions": versions,
        "arrays": {
            name: array_entry(name, array) for name, array in sorted(arrays.items())
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")


def load_propeller_references() -> Arrays:
    """The stored counts and limma's results, checked against their manifest.

    Raises
    ------
    ValueError
        If an array differs from the manifest. Regenerate with
        ``uv run --directory tests python -m fixtures.make_propeller_references``.
    """
    manifest = json.loads(MANIFEST_PATH.read_text())
    with np.load(ARRAYS_PATH) as stored:
        arrays = {name: stored[name] for name in stored.files}
    entries = {name: array_entry(name, array) for name, array in arrays.items()}
    if entries != manifest["arrays"]:
        raise ValueError(
            f"limma's results differ from their manifest. Regenerate with `{GENERATOR}`."
        )
    return arrays


if __name__ == "__main__":
    main()
