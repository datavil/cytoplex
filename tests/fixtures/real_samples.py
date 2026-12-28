"""Larger public samples for ``tests/test_real_samples.py`` (issue #95): 497 MB in all.

What it does: ``uv run --directory tests python -m fixtures.real_samples`` downloads them
into the gitignored fixture cache, each checked by its SHA-256; :func:`cached_sample` finds
one there and skips the test without it.

- ``cite_raw``, ``cite_cells``: 10x Genomics, "5k Peripheral Blood Mononuclear Cells (PBMCs)
  from a Healthy Donor with Cell Surface Proteins (Next GEM)", Cell Ranger 3.1.0, CC BY 4.0:
  every droplet, and the cells among them.
- ``mouse``: 10x Genomics, "1k Brain Cells from an E18 Mouse (v3 chemistry)", Cell Ranger
  3.0.0.
- ``pancreas``: figshare 10.6084/m9.figshare.12420968, ``human_pancreas_norm_complexBatch``:
  human pancreas by nine techniques. It names no licence, so nothing made of it is stored.

What it does not: download anything during the tests, or commit raw data.
"""

from pathlib import Path
from typing import NamedTuple

import pytest

from fixtures.pbmc import CACHE_DIR
from fixtures.tutorial_samples import fetch_sample

GENERATOR = "uv run --directory tests python -m fixtures.real_samples"
_TENX = "https://cf.10xgenomics.com/samples/cell-exp"
_CITE = "5k_pbmc_protein_v3_nextgem"


class RealSample(NamedTuple):
    """One downloadable sample: its name, URL, SHA-256 and file name."""

    name: str
    url: str
    sha256: str
    file_name: str


REAL_SAMPLES = {
    sample.name: sample
    for sample in (
        RealSample(
            "cite_raw",
            f"{_TENX}/3.1.0/{_CITE}/{_CITE}_raw_feature_bc_matrix.h5",
            "8f51b3f331110026d54b1ff40ade535698de6d5552d48186c3bb2ca547b15896",
            f"{_CITE}_raw_feature_bc_matrix.h5",
        ),
        RealSample(
            "cite_cells",
            f"{_TENX}/3.1.0/{_CITE}/{_CITE}_filtered_feature_bc_matrix.h5",
            "71ae2a092b62924a42baba03abfb2731807c2b40828a004f2d76dd771d2fe8d2",
            f"{_CITE}_filtered_feature_bc_matrix.h5",
        ),
        RealSample(
            "mouse",
            f"{_TENX}/3.0.0/neuron_1k_v3/neuron_1k_v3_filtered_feature_bc_matrix.h5",
            "78166dda24a6103f6b690e0e5a392d89f9da429b84ee265ee4a0f4621f607695",
            "neuron_1k_v3_filtered_feature_bc_matrix.h5",
        ),
        RealSample(
            "pancreas",
            "https://ndownloader.figshare.com/files/24539828",
            "97e6dfd65553e4d10aa3ef5d904362970a75c677c31d70fabc9234191a09db8c",
            "human_pancreas_norm_complexBatch.h5ad",
        ),
    )
}


def cached_sample(name: str) -> Path:
    """The verified file of the sample ``name``; skips the test if it is not downloaded."""
    sample = REAL_SAMPLES[name]
    path = CACHE_DIR / sample.file_name
    if not path.exists():
        pytest.skip(f"{sample.file_name} is not downloaded (`{GENERATOR}`)")
    return fetch_sample(sample, path)


if __name__ == "__main__":
    for sample in REAL_SAMPLES.values():
        print(fetch_sample(sample, CACHE_DIR / sample.file_name))
