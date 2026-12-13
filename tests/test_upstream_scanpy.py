"""Tests ported from scanpy's own test suite (scanpy 1.12.5, BSD-3-Clause).

Each docstring names the test it ports; inputs and expected values are scanpy's, the
calls cytoplex's. Licence, commit and stored files: ``tests/upstream/NOTICE.md``. The 10x
Genomics sample files scanpy ships are not copied (their terms are unclear): the tests
write small files of the same layout. Skips where scanpy has no wheels.

What it does not: compare on the fixtures of task 1.5 (the parity tests do).
"""

# scanpy, anndata, pandas and h5py ship without complete type information; strict
# pyright cannot see their types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest

pytest.importorskip("scanpy")


def _padded(values: list[str]) -> Any:
    """Strings as Cell Ranger pads them in a probe matrix (256 bytes each)."""
    return np.array([value.encode() for value in values], "S256")


def _probe_h5(path: Path) -> Path:
    """A ``raw_probe_bc_matrix.h5`` as Cell Ranger 7 writes it: 40 barcodes x 12 probes
    of 5 genes, the layout of scanpy's ``visium_data/2.1.0`` sample with made-up
    values."""
    import h5py
    from scipy.sparse import random as random_matrix

    n_cells, n_probes = 40, 12
    generator = np.random.default_rng(15)
    genes = [f"ENSMUSG{probe % 5:011d}" for probe in range(n_probes)]
    probes = [f"Gene{probe % 5}|{probe:07x}" for probe in range(n_probes)]
    counts: Any = random_matrix(
        n_cells, n_probes, density=0.2, format="csr", rng=generator
    )
    gzip: dict[str, Any] = {"compression": "gzip"}
    with h5py.File(path, "w") as file:
        matrix = file.create_group("matrix")
        barcodes = np.array([f"AAAC{cell:012d}-1".encode() for cell in range(n_cells)])
        matrix.create_dataset("barcodes", data=barcodes.astype("S45"), **gzip)
        matrix.create_dataset("data", data=np.ceil(counts.data * 9).astype("i8"))
        matrix.create_dataset("indices", data=counts.indices.astype("i4"))
        matrix.create_dataset("indptr", data=counts.indptr.astype("i4"))
        matrix.create_dataset("shape", data=np.array([n_probes, n_cells], "i4"))
        matrix.create_dataset("filtered_barcodes", data=np.arange(n_cells) % 3 == 0)
        features = matrix.create_group("features")
        for name, values in {
            "id": [f"{g}|{p}" for g, p in zip(genes, probes, strict=True)],
            "name": probes,
            "gene_id": genes,
            "gene_name": [probe.split("|")[0] for probe in probes],
            "feature_type": ["Gene Expression"] * n_probes,
            "genome": ["mm10"] * n_probes,
            "probe_region": [["spliced", "unspliced"][p % 2] for p in range(n_probes)],
        }.items():
            features.create_dataset(name, data=_padded(values), **gzip)
        features.create_dataset("filtered_probes", data=np.arange(n_probes) % 4 != 0)
        targets = features.create_group("target_sets")
        targets.create_dataset("Probe Set", data=np.arange(0, n_probes, 2).astype("u4"))
    return path


def test_10x_probe_barcode_read(tmp_path: Path) -> None:
    """scanpy 1.12.5, ``tests/test_read_10x.py::test_10x_probe_barcode_read``.

    The file is a small one of the same layout. ``probe_gene_id`` is scanpy's
    ``gene_ids`` and ``gene_id`` its ``probe_ids`` (deviations.md).
    """
    import scanpy as sc

    source = _probe_h5(tmp_path / "raw_probe_bc_matrix.h5")
    cytoplex.convert(source, tmp_path / "probes.cpx")
    atlas = cytoplex.scan(tmp_path / "probes.cpx")
    genes = atlas.genes.to_polars()
    expected: Any = sc.read_10x_h5(source)
    columns = {
        "gene_id": "probe_ids",
        "probe_gene_id": "gene_ids",
        "feature_type": "feature_types",
        "filtered_probes": "filtered_probes",
        "gene_name": "gene_name",
        "genome": "genome",
        "probe_region": "probe_region",
    }
    assert set(expected.var.columns) == set(columns.values())
    assert set(genes.columns) == {*columns, "symbol"}
    for ours, theirs in columns.items():
        assert genes[ours].to_list() == expected.var[theirs].tolist(), ours
    assert genes["symbol"].to_list() == expected.var_names.tolist()
    assert genes["filtered_probes"].dtype == pl.Boolean
    assert genes["probe_gene_id"].n_unique() == 5
    assert atlas.cell_ids().to_list() == expected.obs_names.tolist()
    stored = atlas.layer("counts").to_scipy()
    assert stored.shape == (40, 12)
    assert stored.nnz == expected.X.nnz == 96
    np.testing.assert_array_equal(stored.toarray(), expected.X.toarray())


@pytest.mark.xfail(
    strict=True,
    reason="convert() does not import matrix/filtered_barcodes (deviations.md '10x "
    "probe matrices'); scanpy reads it into obs",
)
def test_10x_probe_filtered_barcodes(tmp_path: Path) -> None:
    """scanpy 1.12.5, ``tests/test_read_10x.py::test_10x_probe_barcode_read``, its
    assertion that ``obs`` has ``filtered_barcodes``."""
    source = _probe_h5(tmp_path / "raw_probe_bc_matrix.h5")
    cytoplex.convert(source, tmp_path / "probes.cpx")
    cells = cytoplex.scan(tmp_path / "probes.cpx").cells.to_polars()
    assert "filtered_barcodes" in cells.columns
