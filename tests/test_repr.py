"""``repr(atlas)`` is a tree of what the atlas holds and never triggers compute.

It shows the sizes (``≤`` when only the data can tell, after a filter), the columns, layers,
embeddings, graphs and steps, with ``planned`` on what a step has yet to compute; Jupyter
shows the same with colors (``_repr_html_``). Done when (task 7.7): a test asserts
``repr()`` performs zero I/O. Here the store is deleted before ``repr()`` runs and the folder
is still empty afterwards, so nothing can have been read or written. The text itself comes
from ``Plan::display_text`` (Rust tests: ``crates/cytoplex-plan/tests/it/display_tree.rs``),
which is given the plan alone.
"""

import gzip
import json
import re
import shutil
from pathlib import Path

import cytoplex
import pytest
from cytoplex import cell_column, feature_column
from cytoplex._cytoplex import Atlas


@pytest.fixture
def store(tmp_path: Path) -> Path:
    """A 2-cell, 3-feature store with the layer ``counts``, alone in its folder."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "matrix.mtx").write_text(
        "%%MatrixMarket matrix coordinate integer general\n3 2 3\n1 1 5\n3 1 1\n2 2 7\n"
    )
    (source / "barcodes.tsv").write_text("AAAC-1\nAAAG-1\n")
    features = (
        b"ENSG01\tCD3E\tGene Expression\nENSG02\tCD4\tGene Expression\n"
        b"ENSG03\tMS4A1\tAntibody Capture\n"
    )
    (source / "features.tsv.gz").write_bytes(gzip.compress(features))
    folder = tmp_path / "stores"
    folder.mkdir()
    target = folder / "pbmc.cpx"
    cytoplex.convert(source, target, layer="counts", layout="folder")
    return target


def _pipeline(atlas: Atlas) -> Atlas:
    return (
        atlas.filter(feature_column("feature_type") == "Gene Expression")
        .normalize_total(1e4, layer="counts", into="norm")
        .log1p(layer="norm", into="log1p")
        .filter(cell_column("cell_id") != "AAAC-1")
        .pca(layer="log1p", into="X_pca", n_components=1, seed=0)
    )


SCANNED = """\
Atlas  2 cells × 3 features
├─ cells
│  └─ cell_id       String
├─ features
│  ├─ feature_id    String
│  ├─ symbol        Enum
│  └─ feature_type  Enum
├─ layers
│  └─ counts        uint32
└─ plan  scan"""

PLANNED = """\
Atlas  ≤ 2 cells × ≤ 3 features
├─ cells
│  └─ cell_id         String
├─ features
│  ├─ feature_id      String
│  ├─ symbol          Enum
│  └─ feature_type    Enum
├─ layers
│  ├─ counts          uint32
│  ├─ norm            float32              planned
│  └─ log1p           float32              planned
├─ embeddings
│  ├─ X_pca           1 column             planned
│  └─ X_pca_loadings  1 column (features)  planned
└─ plan  scan → filter_features → normalize_total → log1p → filter_cells → pca"""


def test_repr_is_a_tree_of_what_the_atlas_holds(store: Path) -> None:
    atlas = cytoplex.scan(store)
    assert repr(atlas) == SCANNED
    assert repr(_pipeline(atlas)) == PLANNED
    counts = repr(atlas.with_default_layer("counts"))
    assert "│  └─ counts        uint32  default\n" in counts


def test_repr_performs_zero_io(store: Path) -> None:
    atlas = cytoplex.scan(store)
    pipeline = _pipeline(atlas)
    shutil.rmtree(store)  # nothing left to read
    assert (repr(atlas), repr(pipeline)) == (SCANNED, PLANNED)
    assert "planned" in pipeline._repr_html_()  # pyright: ignore[reportPrivateUsage]
    # Nothing was written or created either.
    assert list(store.parent.iterdir()) == []


def test_a_collected_atlas_has_nothing_planned(store: Path) -> None:
    collected = (
        cytoplex.scan(store)
        .filter(cell_column("cell_id") != "AAAC-1")
        .log1p(layer="counts", into="log1p")
        .collect()
    )
    text = repr(collected)
    assert text.startswith("Atlas  1 cell × 3 features\n")
    assert "planned" not in text
    assert text.endswith("└─ plan  collect")
    assert repr(collected.log1p(layer="counts", into="again")).endswith(
        "└─ plan  collect → log1p"
    )


def test_jupyter_gets_the_same_tree_with_colors(store: Path) -> None:
    html = _pipeline(cytoplex.scan(store))._repr_html_()  # pyright: ignore[reportPrivateUsage]
    assert html.startswith("<pre ") and html.endswith("</pre>")
    plain = re.sub(r"<[^>]*>", "", html)
    assert "\n".join(line.rstrip() for line in plain.splitlines()) == PLANNED
    for name in ("cell_id", "feature_id"):
        assert re.search(rf'<span style="font-weight:bold;[^"]*">{name}</span>', html)


def test_str_is_still_the_plan_node_by_node(store: Path) -> None:
    atlas = cytoplex.scan(store).with_default_layer("counts")
    assert str(atlas).splitlines() == [
        'WITH_DEFAULT_LAYER "counts"',
        f"SCAN {json.dumps(str(store))} (2 cells x 3 features)",
    ]
