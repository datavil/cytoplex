"""A small annotated reference store for ``transfer_labels`` (issue #88).

What it does: writes a store of 6 cells whose IDs, features and layers fit the 2-cell store
of the docstring examples (``ENSG01`` to ``ENSG03``), with the text column ``cell_type``, a
PCA and its loadings.

What it does not: need anndata or scanpy, or hold real data
(``tests/test_label_transfer.py`` splits pbmc3k).
"""

import gzip
import shutil
from pathlib import Path

import cytoplex
import polars as pl

_COUNTS = ((5, 0, 1), (6, 1, 1), (4, 0, 2), (0, 7, 0), (1, 6, 0), (0, 5, 1))


def write_reference(target: Path) -> Path:
    """Write the reference store ``target`` and return its path."""
    source = target.with_suffix(".source")
    source.mkdir()
    entries = [
        f"{feature} {cell} {count}"
        for cell, row in enumerate(_COUNTS, start=1)
        for feature, count in enumerate(row, start=1)
        if count
    ]
    header = "%%MatrixMarket matrix coordinate integer general"
    text = "\n".join([header, f"3 {len(_COUNTS)} {len(entries)}", *entries, ""])
    (source / "matrix.mtx").write_text(text)
    names = [f"R{cell}" for cell in range(len(_COUNTS))]
    (source / "barcodes.tsv").write_text("\n".join([*names, ""]))
    features = "".join(f"ENSG0{n}\tS{n}\tGene Expression\n" for n in (1, 2, 3))
    (source / "features.tsv.gz").write_bytes(gzip.compress(features.encode()))
    raw = target.with_suffix(".raw.cpx")
    cytoplex.convert(source, raw, layer="counts")
    types = pl.DataFrame({"cell_id": names, "cell_type": ["T"] * 3 + ["B"] * 3})
    atlas = cytoplex.scan(raw).join_cells(types, on="cell_id")
    atlas = atlas.normalize_total(1e4, layer="counts").log1p()
    atlas.pca(n_components=2, seed=0).sink_zarr(target)
    shutil.rmtree(source)
    raw.unlink()
    return target
