"""What R computes for genes that change along a numeric column (issue #91): make and load
the results.

What it does: ``python -m fixtures.make_trend_references`` (run from ``tests/``) simulates the
genes and cells of each case, runs ``fixtures/trend_references.R`` and stores both in
``fixtures/reference/r/trend.npz``, with a manifest: the digests of the arrays and the version
of R. :func:`load_trend_references` reads them back, checked against the manifest, with numpy
only.

What it does not: run in the tests.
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
ARRAYS_PATH = R_DIR / "trend.npz"
MANIFEST_PATH = R_DIR / "trend.json"
SCRIPT = Path(__file__).resolve().parent / "trend_references.R"
GENERATOR = "uv run --directory tests python -m fixtures.make_trend_references"

Arrays = dict[str, NDArray[Any]]

DEGREES_OF_FREEDOM = {
    "plain": [1, 2, 5, 9],
    "covariates": [1, 5],
    "nested": [4],
    "missing": [5],
    "skewed": [3, 5],
    "few": [3],
    "whole": [5],
}
"""The degrees of freedom each case is run with."""


def _values(rng: np.random.Generator, x: NDArray[Any]) -> NDArray[np.float32]:
    """Log-normalised genes over cells at ``x`` (0 to 1): 5 of each kind."""
    shapes = [
        np.full_like(x, 1.0),  # no change
        0.3 + 2 * x,  # rises
        2.3 - 2 * x,  # falls
        0.3 + 2 * np.exp(-(((x - 0.5) / 0.15) ** 2)),  # peaks
        0.05 + 0.1 * x,  # rarely seen
    ]
    genes = [np.log1p(rng.poisson(mean)) for mean in shapes for _ in range(5)]
    # Far from 0 with a small spread, below 0, and two that do not vary.
    genes.append(20 + rng.normal(scale=0.01, size=len(x)))
    genes.append(rng.normal(size=len(x)) - x)
    genes.extend([np.zeros_like(x), np.full_like(x, 1.7)])
    return np.stack(genes, axis=1).astype(np.float32)


def _cases() -> Arrays:
    """The values, the column and the covariates of every case."""
    rng = np.random.default_rng(91)
    arrays: Arrays = {}

    def add(case: str, x: NDArray[Any], scaled: NDArray[Any]) -> None:
        arrays[f"{case}/x"] = x
        arrays[f"{case}/values"] = _values(rng, scaled)

    uniform = rng.uniform(size=300)
    add("plain", uniform, uniform)
    # Two covariates that go with the column a little, one with an effect on the genes.
    time = rng.uniform(size=400)
    batch = (time + rng.normal(scale=0.5, size=400) > 0.5).astype(int)
    donor = rng.integers(0, 4, 400)
    add("covariates", 100 * time - 7, time)
    arrays["covariates/values"] += (0.5 * batch)[:, None].astype(np.float32)
    arrays["covariates/batch"] = np.array([f"b{level}" for level in batch])
    arrays["covariates/donor"] = np.array([f"d{level}" for level in donor])
    # Each plate is in one batch, so the batches repeat the plates.
    plate = rng.integers(0, 6, 200)
    time = rng.uniform(size=200)
    add("nested", time, time)
    arrays["nested/plate"] = np.array([f"p{level}" for level in plate])
    arrays["nested/batch"] = np.array([f"b{level % 2}" for level in plate])
    time = rng.uniform(size=250)
    missing = time.copy()
    missing[::7], missing[3::11], missing[5::13] = np.nan, np.inf, -np.inf
    add("missing", missing, time)
    # Most cells close together, a few far away.
    tail = np.exp(rng.normal(scale=2.5, size=300))
    add("skewed", tail, tail / tail.max())
    few = rng.uniform(size=9)
    add("few", few, few)
    # Whole numbers, many cells at each.
    whole = rng.integers(0, 21, 300).astype(np.float64)
    add("whole", whole, whole / 20)
    return arrays


def main() -> None:
    """Regenerate ``reference/r/trend.*``: write the inputs, run R, store both."""
    arrays = _cases()
    with tempfile.TemporaryDirectory(dir=R_DIR) as scratch:
        folder = Path(scratch)
        (folder / "cases.txt").write_text(
            "".join(f"{case}\n" for case in DEGREES_OF_FREEDOM)
        )
        for case, degrees in DEGREES_OF_FREEDOM.items():
            (folder / f"{case}_df.txt").write_text("".join(f"{df}\n" for df in degrees))
            values = arrays[f"{case}/values"].astype(np.float64)
            np.savetxt(folder / f"{case}_values.csv", values, "%.17g", ",")
            names = [
                name.partition("/")[2]
                for name in arrays
                if name.startswith(f"{case}/") and not name.endswith("/values")
            ]
            with (folder / f"{case}_cells.csv").open("w", newline="") as file:
                writer = csv.writer(file)
                writer.writerow(names)
                columns = [arrays[f"{case}/{name}"].tolist() for name in names]
                for row in zip(*columns, strict=True):
                    writer.writerow(
                        [
                            str(value).replace("inf", "Inf").replace("nan", "NaN")
                            if isinstance(value, float)
                            else value
                            for value in row
                        ]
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
        "script": "fixtures/trend_references.R",
        "versions": versions,
        "arrays": {
            name: array_entry(name, array) for name, array in sorted(arrays.items())
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")


def load_trend_references() -> Arrays:
    """The stored cells and R's results, checked against their manifest.

    Raises
    ------
    ValueError
        If an array differs from the manifest. Regenerate with
        ``uv run --directory tests python -m fixtures.make_trend_references``.
    """
    manifest = json.loads(MANIFEST_PATH.read_text())
    with np.load(ARRAYS_PATH) as stored:
        arrays = {name: stored[name] for name in stored.files}
    entries = {name: array_entry(name, array) for name, array in arrays.items()}
    if entries != manifest["arrays"]:
        raise ValueError(
            f"R's results differ from their manifest. Regenerate with `{GENERATOR}`."
        )
    return arrays


if __name__ == "__main__":
    main()
