"""Results of the R packages dsb, DESeq2, SoupX, Seurat and fgsea: make and load them
(issues #95 and #62).

What it does: ``python -m fixtures.make_r_references`` (run from ``tests/``) writes the
inputs for R, runs ``fixtures/r_references.R`` and stores the inputs and the results in
``fixtures/reference/r/results.npz``, with a manifest recording each array's digest and the
versions of R and of the packages. :func:`load_r_references` reads them back, checked against
the manifest, with numpy only, so the tests run where R is not installed. The inputs are
stored too, as random numbers may differ between platforms; SoupX's counts are the pbmc3k
fixture's, checked by its digest.

What it does not: run in the tests. R is needed only to regenerate the file, on purpose (say
so in the commit). R finds packages in a folder of their own through ``R_LIBS``.
"""

# pandas, anndata and scipy ship without complete type information; strict pyright cannot
# see their types, so the unknown-type checks are relaxed in this file only. The inputs are
# those of the tests against the Python tools, whose helpers are private.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false
# pyright: reportPrivateUsage=false

import csv
import json
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from fixtures.reference import array_entry
from fixtures.registry import EXPECTED_DIGESTS, load_fixture

R_DIR = Path(__file__).resolve().parent / "reference" / "r"
ARRAYS_PATH = R_DIR / "results.npz"
MANIFEST_PATH = R_DIR / "manifest.json"
SCRIPT = Path(__file__).resolve().parent / "r_references.R"
GENERATOR = "uv run --directory tests python -m fixtures.make_r_references"

Arrays = dict[str, NDArray[Any]]

# The cases of tests/test_deseq2.py: samples per condition, seed, outliers, covariates.
DESEQ2_CASES: dict[str, tuple[int, int, bool, list[str]]] = {
    "parametric": (4, 1, False, []),
    "donor": (4, 1, False, ["donor"]),
    "dropped_outliers": (4, 7, True, []),
    "mean_replaced_outliers": (8, 3, True, []),
    "replaced_outliers": (8, 4, True, []),
}
# The cells of pbmc3k whose corrected counts are stored one by one.
SOUPX_SHOWN = np.arange(0, 2700, 100)


def _dsb_inputs() -> Arrays:
    """Simulated proteins, and 100 cells of a real sample with simulated empty droplets."""
    import test_dsb

    sample = test_dsb._sample()
    cells, names = test_dsb._real_proteins(100)
    rng = np.random.default_rng(0)
    level = np.quantile(cells, 0.2, axis=0) / 10 + 0.3
    return {
        "dsb/simulated/cells": sample.cells.astype(np.int32),
        "dsb/simulated/empty": sample.empty.astype(np.int32),
        "dsb/simulated/controls": np.arange(3),
        "dsb/real/cells": cells.astype(np.int32),
        "dsb/real/empty": test_dsb._ambient(rng, level, 200).astype(np.int32),
        "dsb/real/controls": np.flatnonzero(["IgG" in name for name in names]),
    }


def _wnn_inputs() -> Arrays:
    """Two embeddings of the same cells: simulated ones, where some groups of cells differ in
    the first alone and some in the second, and the RNA and protein PCA of a real sample."""
    import test_weighted_neighbors

    simulated = test_weighted_neighbors.simulated()
    real = test_weighted_neighbors.real(600)
    return {
        f"wnn/{data}/{modality}": values
        for data, pair in (("simulated", simulated), ("real", real))
        for modality, values in zip(("rna", "protein"), pair, strict=True)
    }


def _deseq2_inputs(folder: Path) -> Arrays:
    """The pseudobulk counts of each case, of the features ``filterByExpr`` keeps."""
    import decoupler
    import test_deseq2

    arrays: Arrays = {}
    for case, (per_condition, seed, outliers, covariates) in DESEQ2_CASES.items():
        cells = folder / f"cells_{case}"
        cells.mkdir()
        test_deseq2._write(cells, per_condition, seed, outliers=outliers)
        bulk: Any = test_deseq2._pseudobulk(cells, covariates)
        keep = decoupler.pp.filter_by_expr(bulk, group="condition", inplace=False)
        arrays[f"deseq2/{case}/counts"] = np.asarray(bulk[:, keep].X).astype(np.int32)
        for column in ["condition", *covariates]:
            labels = bulk.obs[column].astype(str).to_numpy(dtype=np.str_)
            arrays[f"deseq2/{case}/{column}"] = labels
    return arrays


def _soupx_clusters(counts: Any, symbols: NDArray[np.str_]) -> NDArray[np.str_]:
    """Rough cell types: the marker a cell has most of, ``other`` with none."""
    markers = {"B": "CD79A", "mono": "S100A8", "NK": "GNLY", "T": "CD3D"}
    levels = np.stack(
        [
            np.asarray(counts[:, np.flatnonzero(symbols == symbol)].sum(axis=1)).ravel()
            for symbol in markers.values()
        ]
    )
    names = np.array([*markers, "other"])
    return names[np.where(levels.max(axis=0) > 0, levels.argmax(axis=0), len(markers))]


def _inputs(folder: Path) -> Arrays:
    """Every input that is stored, by name."""
    import test_clr
    import test_enrichment
    from scipy.sparse import csr_matrix

    pbmc3k = load_fixture("pbmc3k")
    counts = csr_matrix(
        (pbmc3k.data, pbmc3k.indices, pbmc3k.indptr),
        shape=(pbmc3k.n_cells, pbmc3k.n_genes),
    )
    symbols = np.array([str(symbol) for symbol in pbmc3k.genes["symbol"]])
    proteins: Any = test_clr._proteins(200).X
    ranked = test_enrichment._ranked()
    network = test_enrichment._sets(ranked)
    return {
        **_dsb_inputs(),
        "clr/counts": proteins.toarray().astype(np.int32),
        **_wnn_inputs(),
        **_deseq2_inputs(folder),
        "soupx/clusters": _soupx_clusters(counts, symbols),
        "gsea/feature": np.array(test_enrichment.GENES),
        **{
            f"gsea/statistic/{group}": ranked.filter(group=group)[
                "statistic"
            ].to_numpy()
            for group in ("a", "b")
        },
        "gsea/source": network["source"].to_numpy().astype(np.str_),
        "gsea/target": network["target"].to_numpy().astype(np.str_),
    }


def _write_inputs(folder: Path, arrays: Arrays) -> list[str]:
    """Write the files ``r_references.R`` reads; the sets with five tested genes or more."""
    from scipy.io import mmwrite
    from scipy.sparse import csr_matrix

    def matrix(name: str, array: NDArray[np.generic]) -> None:
        np.savetxt(folder / name, array, fmt="%d", delimiter=",")

    def lines(name: str, values: Any) -> None:
        (folder / name).write_text("".join(f"{value}\n" for value in values))

    def table(name: str, columns: dict[str, Any]) -> None:
        with (folder / name).open("w", newline="") as file:
            writer = csv.writer(file)
            writer.writerow(columns)
            writer.writerows(zip(*columns.values(), strict=True))

    for data in ("simulated", "real"):
        for part in ("cells", "empty"):
            matrix(f"dsb_{data}_{part}.csv", arrays[f"dsb/{data}/{part}"])
        controls = arrays[f"dsb/{data}/controls"]
        lines(f"dsb_{data}_controls.txt", [f"protein{index}" for index in controls])
    matrix("clr_counts.csv", arrays["clr/counts"])
    for data in ("simulated", "real"):
        for modality in ("rna", "protein"):
            values = arrays[f"wnn/{data}/{modality}"]
            path = folder / f"wnn_{data}_{modality}.csv"
            np.savetxt(path, values, fmt="%.17g", delimiter=",")
    lines("deseq2_cases.txt", DESEQ2_CASES)
    for case, (*_, covariates) in DESEQ2_CASES.items():
        matrix(f"deseq2_{case}_counts.csv", arrays[f"deseq2/{case}/counts"])
        columns = {
            name: arrays[f"deseq2/{case}/{name}"] for name in ["condition", *covariates]
        }
        table(f"deseq2_{case}_samples.csv", columns)
    pbmc3k = load_fixture("pbmc3k")
    counts = csr_matrix(
        (pbmc3k.data, pbmc3k.indices, pbmc3k.indptr),
        shape=(pbmc3k.n_cells, pbmc3k.n_genes),
    )
    mmwrite(folder / "soupx_counts.mtx", counts, field="integer")
    lines("soupx_clusters.txt", arrays["soupx/clusters"])
    lines("soupx_shown.txt", SOUPX_SHOWN)
    statistics = {group: arrays[f"gsea/statistic/{group}"].tolist() for group in "ab"}
    table("gsea_statistics.csv", {"feature": arrays["gsea/feature"], **statistics})
    source, target = arrays["gsea/source"], arrays["gsea/target"]
    table("gsea_network.csv", {"source": source, "target": target})
    tested = np.isin(target, arrays["gsea/feature"])
    names, sizes = np.unique(source[tested], return_counts=True)
    sets = [str(name) for name in names[sizes >= 5]]
    lines("gsea_sets.txt", sets)
    return sets


def _read_outputs(folder: Path) -> Arrays:
    """The files R wrote, as arrays named ``r/<file>``; the corrected counts sparse."""
    arrays: Arrays = {}
    for path in sorted(folder.glob("out_*.csv")):
        values = np.genfromtxt(
            path, delimiter=",", missing_values="NA", filling_values=np.nan
        )
        name = f"r/{path.stem.removeprefix('out_')}"
        if path.stem.endswith("_shown"):
            rows, columns = np.nonzero(values)
            arrays[f"{name}/row"] = rows.astype(np.int32)
            arrays[f"{name}/column"] = columns.astype(np.int32)
            values = values[rows, columns]
        elif path.stem.endswith("_neighbors"):
            values = values.astype(np.int32)
        arrays[name] = values
    return arrays


def main() -> None:
    """Regenerate ``reference/r/``: write the inputs, run R, store both."""
    R_DIR.mkdir(parents=True, exist_ok=True)
    # Scratch next to the outputs (on the repository's volume), removed afterwards.
    with tempfile.TemporaryDirectory(dir=R_DIR) as scratch:
        folder = Path(scratch)
        arrays = _inputs(folder)
        arrays["gsea/sets"] = np.array(_write_inputs(folder, arrays))
        subprocess.run(["Rscript", str(SCRIPT), str(folder)], check=True)
        arrays |= _read_outputs(folder)
        with (folder / "versions.csv").open(newline="") as file:
            versions = {row["package"]: row["version"] for row in csv.DictReader(file)}
    np.savez_compressed(ARRAYS_PATH, **arrays)  # pyright: ignore[reportArgumentType]
    manifest = {
        "generator": GENERATOR,
        "script": "fixtures/r_references.R",
        "versions": versions,
        "fixture_digests": {"pbmc3k": EXPECTED_DIGESTS["pbmc3k"]},
        "arrays": {
            name: array_entry(name, array) for name, array in sorted(arrays.items())
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n")


def load_r_references() -> Arrays:
    """The stored inputs and R's results, checked against their manifest.

    Returns
    -------
    dict[str, NDArray[np.generic]]
        The arrays :func:`main` stored, by name; R's results start with ``r/``.

    Raises
    ------
    ValueError
        If the pbmc3k fixture changed since the results were made, or an array differs from
        the manifest. Regenerate with
        ``uv run --directory tests python -m fixtures.make_r_references``.
    """
    manifest = json.loads(MANIFEST_PATH.read_text())
    if manifest["fixture_digests"] != {"pbmc3k": EXPECTED_DIGESTS["pbmc3k"]}:
        raise ValueError(
            f"R's results predate the pbmc3k fixture. Regenerate with `{GENERATOR}`."
        )
    with np.load(ARRAYS_PATH) as stored:
        arrays = {name: stored[name] for name in stored.files}
    if {name: array_entry(name, array) for name, array in arrays.items()} != manifest[
        "arrays"
    ]:
        raise ValueError(
            f"R's results differ from their manifest. Regenerate with `{GENERATOR}`."
        )
    return arrays


if __name__ == "__main__":
    main()
