"""What the R packages dsb and SoupX compute on a real sample with all its droplets
(issue #95): make and load the results.

What it does: ``python -m fixtures.make_droplet_references`` (run from ``tests/``) takes the
CITE-seq sample of :mod:`fixtures.real_samples`, picks the empty droplets with numpy, groups
the cells with scanpy, runs ``fixtures/droplet_references.R`` and stores the groups and the
results in ``fixtures/reference/r/droplets.npz``, with a manifest: the digests of the arrays
and of the sample's files, and the versions of R and the packages.
:func:`load_droplet_references` reads them back, checked against the manifest.

What it does not: run in the tests, or store the counts. R finds packages in a folder of
their own through ``R_LIBS``.
"""

# anndata, scanpy and scipy ship without complete type information; strict pyright cannot
# see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import csv
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fixtures.pbmc import CACHE_DIR
from fixtures.real_samples import REAL_SAMPLES
from fixtures.reference import array_entry
from fixtures.tutorial_samples import fetch_sample

R_DIR = Path(__file__).resolve().parent / "reference" / "r"
ARRAYS_PATH = R_DIR / "droplets.npz"
MANIFEST_PATH = R_DIR / "droplets.json"
SCRIPT = Path(__file__).resolve().parent / "droplet_references.R"
GENERATOR = "uv run --directory tests python -m fixtures.make_droplet_references"

#: The cells whose dsb values are stored: every tenth.
EVERY = 10
#: The isotype controls, by feature ID.
CONTROLS = ["IgG1", "IgG2a", "IgG2b"]
_FILES = ("cite_raw", "cite_cells")

Arrays = dict[str, NDArray[Any]]


def _groups(cells: Any) -> NDArray[np.str_]:
    """Leiden clusters of the RNA, by scanpy's usual recipe."""
    import scanpy as sc

    cells = cells.copy()
    sc.pp.normalize_total(cells, target_sum=1e4)
    sc.pp.log1p(cells)
    sc.pp.highly_variable_genes(cells, n_top_genes=2000)
    sc.pp.pca(cells, n_comps=30)
    sc.pp.neighbors(cells)
    sc.tl.leiden(cells, resolution=0.8, flavor="igraph", n_iterations=2, random_state=0)
    return cells.obs["leiden"].astype(str).to_numpy(dtype=np.str_)


def main() -> None:
    """Regenerate ``reference/r/droplets.*``: write the inputs, run R, store the results."""
    import scanpy as sc
    from scipy.io import mmwrite
    from scipy.sparse import csr_matrix

    read: list[Any] = [
        sc.read_10x_h5(
            fetch_sample(REAL_SAMPLES[name], CACHE_DIR / REAL_SAMPLES[name].file_name),
            gex_only=False,
        )
        for name in _FILES
    ]
    raw, cells = read
    protein = (cells.var["feature_types"] == "Antibody Capture").to_numpy()
    for part in (raw, cells):
        part.var_names = part.var["gene_ids"].astype(str).to_list()
    groups = _groups(cells[:, ~protein])
    with tempfile.TemporaryDirectory(dir=R_DIR) as scratch:
        folder = Path(scratch)
        counts: Any = csr_matrix(raw[:, protein].X)
        totals = np.asarray(counts.sum(axis=1)).ravel()
        # The defaults of dsb_background and ambient_profile, written out.
        empty = (totals >= 32) & (totals < 1000) & ~raw.obs_names.isin(cells.obs_names)
        np.savetxt(folder / "empty.csv", counts[empty].toarray(), "%d", ",")
        np.savetxt(folder / "cells.csv", cells[:, protein].X.toarray(), "%d", ",")
        genes: Any = csr_matrix(raw[:, ~protein].X)
        totals = np.asarray(genes.sum(axis=1)).ravel()
        soup = np.asarray(genes[(totals > 0) & (totals < 100)].sum(axis=0)).ravel()
        np.savetxt(folder / "soup.csv", soup, "%d")
        matrix: Any = csr_matrix(cells[:, ~protein].X).astype(np.int32)
        mmwrite(folder / "genes.mtx", matrix, field="integer")
        for name, values in (
            ("groups", groups),
            ("proteins", cells.var_names[protein]),
            ("controls", CONTROLS),
        ):
            (folder / f"{name}.txt").write_text("".join(f"{v}\n" for v in values))
        subprocess.run(["Rscript", str(SCRIPT), str(folder)], check=True)
        arrays: Arrays = {"groups": groups, "n_empty": np.array(empty.sum())}
        for path in sorted(folder.glob("out_*.csv")):
            values = np.genfromtxt(path, delimiter=",")
            name = path.stem.removeprefix("out_")
            arrays[name] = values[::EVERY] if name.startswith("dsb") else values
        with (folder / "versions.csv").open(newline="") as file:
            versions = {row["package"]: row["version"] for row in csv.DictReader(file)}
    np.savez_compressed(ARRAYS_PATH, **arrays)  # pyright: ignore[reportArgumentType]
    manifest = {
        "generator": GENERATOR,
        "script": "fixtures/droplet_references.R",
        "data": "10x Genomics, 5k PBMCs with cell surface proteins (Next GEM), CC BY 4.0",
        "versions": versions,
        "sample_digests": _digests(),
        "arrays": {
            name: array_entry(name, array) for name, array in sorted(arrays.items())
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")


def _digests() -> dict[str, str]:
    return {name: REAL_SAMPLES[name].sha256 for name in _FILES}


def load_droplet_references() -> Arrays:
    """The stored groups and R's results, checked against their manifest.

    Raises
    ------
    ValueError
        If the sample changed since the results were made, or an array differs from the
        manifest. Regenerate with
        ``uv run --directory tests python -m fixtures.make_droplet_references``.
    """
    manifest = json.loads(MANIFEST_PATH.read_text())
    with np.load(ARRAYS_PATH) as stored:
        arrays = {name: stored[name] for name in stored.files}
    entries = {name: array_entry(name, array) for name, array in arrays.items()}
    if entries != manifest["arrays"] or manifest["sample_digests"] != _digests():
        raise ValueError(
            f"R's results differ from their manifest. Regenerate with `{GENERATOR}`."
        )
    return arrays


if __name__ == "__main__":
    main()
