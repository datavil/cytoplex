"""A store with two modalities (docs/format.md section 2.2) for the docstring examples.

``convert`` writes it from a 10x file, with the same cells in both. The stores of
``test_modalities.py`` and ``test_sink_modalities.py`` are written by ``sink_modalities``.
"""

import shutil
from pathlib import Path

import cytoplex


def two_modalities(target: Path) -> Path:
    """The one-file store ``target``, two cells with the modalities ``rna`` and ``protein`` of
    three features each: what the examples call ``multimodal_store``."""
    source = target.with_suffix(".source")
    source.mkdir()
    (source / "matrix.mtx").write_text(
        "%%MatrixMarket matrix coordinate integer general\n6 2 6\n"
        "1 1 5\n3 1 1\n2 2 7\n4 1 50\n5 2 70\n6 1 10\n"
    )
    (source / "barcodes.tsv").write_text("AAAC-1\nAAAG-1\n")
    (source / "features.tsv").write_text(
        "ENSG01\tCD3E\tGene Expression\nENSG02\tCD4\tGene Expression\n"
        "ENSG03\tMS4A1\tGene Expression\nCD3\tCD3_protein\tAntibody Capture\n"
        "CD4\tCD4_protein\tAntibody Capture\nCD20\tCD20_protein\tAntibody Capture\n"
    )
    kinds = {"rna": "Gene Expression", "protein": "Antibody Capture"}
    cytoplex.convert(source, target, modalities=kinds)
    shutil.rmtree(source)
    return target
