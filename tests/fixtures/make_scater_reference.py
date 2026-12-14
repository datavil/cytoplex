"""scater's ``isOutlier`` flags on the fixtures (task 6.22): make and load them.

What it does: ``python -m fixtures.make_scater_reference`` (run from ``tests/``)
writes each fixture's counts, gene symbols and batches for R, runs
``fixtures/scater_outliers.R`` (scuttle's ``perCellQCMetrics`` and ``isOutlier``,
which scater re-exports) and stores the flags and limits in
``fixtures/reference/scater/outliers.npz``, with a manifest recording each array's
digest, the fixture digests and the R and scuttle versions.
:func:`load_scater_reference` reads them back, checked against the manifest, with
numpy only, so the parity test runs where R is not installed.

What it does not: run in the full check. R is needed only to regenerate the file, on
purpose (say so in the commit), as for the scanpy references.
"""

import csv
import json
import subprocess
import tempfile
from pathlib import Path
from typing import cast

import numpy as np
from numpy.typing import NDArray

from fixtures.hashing import array_digest
from fixtures.reference import array_entry
from fixtures.registry import EXPECTED_DIGESTS, FixtureName, load_fixture

SCATER_DIR = Path(__file__).resolve().parent / "reference" / "scater"
ARRAYS_PATH = SCATER_DIR / "outliers.npz"
MANIFEST_PATH = SCATER_DIR / "manifest.json"
SCRIPT = Path(__file__).resolve().parent / "scater_outliers.R"
GENERATOR = "uv run --directory tests python -m fixtures.make_scater_reference"

# The fixtures and whether scater's batch is their `batch` column (the multi-sample
# case); the R script reads `<fixture>_batches.txt` when it exists.
FIXTURES: dict[FixtureName, bool] = {"pbmc3k": False, "synthetic": True}

# Each case as the R script computes it: its metric, nmads and type.
CASES: dict[str, tuple[str, float, str]] = {
    "log1p_total_counts": ("log1p(sum)", 5.0, "both"),
    "log1p_genes_detected": ("log1p(detected)", 5.0, "both"),
    "percent_top_20": ("percent.top_20", 5.0, "both"),
    "percent_mito_higher": ("subsets_Mito_percent (MT- genes)", 3.0, "higher"),
    "total_counts_lower": ("sum", 3.0, "lower"),
}


def _write_inputs(folder: Path) -> None:
    """Write each fixture's counts (Matrix Market), symbols and batches to `folder`."""
    from scipy.io import mmwrite
    from scipy.sparse import csr_matrix

    for fixture, batched in FIXTURES.items():
        data = load_fixture(fixture)
        counts = csr_matrix(
            (data.data, data.indices, data.indptr), shape=(data.n_cells, data.n_genes)
        )
        mmwrite(folder / f"{fixture}.mtx", counts, field="integer")
        symbols = "\n".join(str(symbol) for symbol in data.genes["symbol"])
        (folder / f"{fixture}_symbols.txt").write_text(symbols + "\n")
        if batched:
            batches = "\n".join(str(batch) for batch in data.cells["batch"])
            (folder / f"{fixture}_batches.txt").write_text(batches + "\n")


def _read_outputs(folder: Path) -> dict[str, NDArray[np.generic]]:
    """The R script's flags and limits as named arrays.

    ``<fixture>/<case>/flag`` is ``int8`` per cell (1 outlier, 0 not, -1 for R's
    ``NA``); ``<fixture>/<case>/group``, ``lower`` and ``higher`` list each group's
    limits (group ``""`` without batches).
    """
    arrays: dict[str, NDArray[np.generic]] = {}
    codes = {"TRUE": 1, "FALSE": 0, "NA": -1}
    for fixture in FIXTURES:
        with (folder / f"{fixture}_flags.csv").open(newline="") as file:
            rows = list(csv.DictReader(file))
        for case in CASES:
            arrays[f"{fixture}/{case}/flag"] = np.array(
                [codes[row[case]] for row in rows], dtype=np.int8
            )
        with (folder / f"{fixture}_thresholds.csv").open(newline="") as file:
            limits = list(csv.DictReader(file))
        for case in CASES:
            mine = [row for row in limits if row["case"] == case]
            arrays[f"{fixture}/{case}/group"] = np.array(
                [row["group"] for row in mine], dtype=np.str_
            )
            for side in ("lower", "higher"):
                arrays[f"{fixture}/{case}/{side}"] = np.array(
                    [float(row[side]) for row in mine], dtype=np.float64
                )
    return arrays


def main() -> None:
    """Regenerate ``reference/scater/``: run R on the fixtures, store the outputs."""
    SCATER_DIR.mkdir(parents=True, exist_ok=True)
    # Scratch next to the outputs (on the repository's volume), removed afterwards.
    with tempfile.TemporaryDirectory(dir=SCATER_DIR) as scratch:
        folder = Path(scratch)
        _write_inputs(folder)
        subprocess.run(["Rscript", str(SCRIPT), str(folder)], check=True)
        arrays = _read_outputs(folder)
        with (folder / "versions.csv").open(newline="") as file:
            versions = {row["package"]: row["version"] for row in csv.DictReader(file)}
    np.savez_compressed(ARRAYS_PATH, **arrays)  # pyright: ignore[reportArgumentType]
    manifest = {
        "generator": GENERATOR,
        "script": "fixtures/scater_outliers.R",
        "versions": versions,
        "fixture_digests": {fixture: EXPECTED_DIGESTS[fixture] for fixture in FIXTURES},
        "cases": {
            case: {"metric": metric, "nmads": nmads, "type": side}
            for case, (metric, nmads, side) in CASES.items()
        },
        "batch": {
            fixture: "batch" if batched else None
            for fixture, batched in FIXTURES.items()
        },
        "arrays": {
            name: array_entry(name, array) for name, array in sorted(arrays.items())
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")


def load_scater_reference() -> dict[str, NDArray[np.generic]]:
    """The stored scater flags and limits, checked against their manifest.

    Returns
    -------
    dict[str, NDArray[np.generic]]
        The arrays :func:`main` stored, by name.

    Raises
    ------
    ValueError
        If a fixture changed since the reference was made, or an array's names,
        dtype, shape or digest differ from the manifest. Regenerate with
        ``uv run --directory tests python -m fixtures.make_scater_reference``.
    """
    manifest = json.loads(MANIFEST_PATH.read_text())
    regenerate = f"Regenerate with `{GENERATOR}`."
    for fixture, digest in manifest["fixture_digests"].items():
        if digest != EXPECTED_DIGESTS[cast("FixtureName", fixture)]:
            raise ValueError(
                f"the scater reference predates fixture {fixture!r}. {regenerate}"
            )
    with np.load(ARRAYS_PATH) as stored:
        arrays = {name: stored[name] for name in stored.files}
    recorded = cast("dict[str, dict[str, object]]", manifest["arrays"])
    if sorted(arrays) != sorted(recorded):
        raise ValueError(
            f"the scater reference's arrays differ from its manifest. {regenerate}"
        )
    for name, array in arrays.items():
        entry = recorded[name]
        actual = array_entry(name, array)
        if actual != entry or array_digest({name: array}) != entry["digest"]:
            raise ValueError(
                f"scater reference array {name!r} is {actual}, manifest records {entry}. {regenerate}"
            )
    return arrays


if __name__ == "__main__":
    main()
