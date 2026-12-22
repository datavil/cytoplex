"""Tasks 4.5 and 4.7: ``explain()`` shows the logical and optimized trees, with the
device and pass count of every optimized node, as text or (``format="json"``) a dict.

From Python, the plans that can be built are scans, ``with_default_layer`` and
``filter_features`` (on feature metadata, or on the values of a cell, which needs a statistics
pass over all cells). Each optimized node line ends with its device and passes.
Nothing is read: the store is deleted before ``explain()`` runs. Every node kind and
rule is covered by the Rust tests (``crates/cytoplex-plan/tests/it/physical_plan.rs``), and the
text and JSON snapshots of 5 reference pipelines by ``crates/cytoplex-plan/tests/it/explain.rs``.
"""

import gzip
import json
import shutil
from pathlib import Path

import cytoplex
import pytest
from cytoplex import _cytoplex, col, feature_column


@pytest.fixture
def store(tmp_path: Path) -> Path:
    """A 2-cell, 3-feature store with a ``feature_type`` feature column."""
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
    target = tmp_path / "pbmc.cpx"
    cytoplex.convert(source, target, layer="counts", layout="folder")
    return target


def _node_lines(atlas: _cytoplex.Atlas) -> list[str]:
    """The optimized node lines of ``explain()`` (after the output line), unindented."""
    text = atlas.explain()
    assert text.startswith("logical plan\n")
    _, optimized = text.split("\noptimized plan\n")
    lines = optimized.splitlines()
    assert lines[0].startswith("  output #")
    return [line.removeprefix("  ") for line in lines[1:]]


def test_every_node_shows_device_and_passes(store: Path) -> None:
    atlas = _cytoplex.scan(store)
    plans = [
        atlas,
        atlas.with_default_layer("counts"),
        atlas.filter(feature_column("feature_type") == "Gene Expression"),
        atlas.with_default_layer("counts").filter(
            col("AAAC-1", layer="counts") > 0, axis="features"
        ),
    ]
    shutil.rmtree(store)  # explain() reads nothing
    for plan in plans:
        lines = _node_lines(plan)
        assert len(lines) == len(str(plan).splitlines())
        for line in lines:
            assert " [device=cpu passes=" in line, line


def test_passes_per_node(store: Path) -> None:
    atlas = _cytoplex.scan(store).with_default_layer("counts")
    metadata = atlas.filter(feature_column("feature_type") == "Gene Expression")
    profile = atlas.filter(col("AAAC-1", layer="counts") > 0, axis="features")
    assert _node_lines(metadata) == [
        (
            "#2 FILTER_FEATURES feature_column('feature_type') == 'Gene Expression' <- #1 (node 2)"
            " [device=cpu passes=1 blocks=4096 cells]"
        ),
        '#1 WITH_DEFAULT_LAYER "counts" <- #0 (node 1) [device=cpu passes=0 no data]',
        _node_lines(atlas)[-1],
    ]
    # A feature filter on the data: a statistics pass over all cells, then the stream.
    assert _node_lines(profile)[0].endswith(
        "[device=cpu passes=2 (statistics=1 apply=1) blocks=4096 cells]"
    )
    assert _node_lines(atlas)[-1].endswith("[device=cpu passes=1 blocks=4096 cells]")


def test_explain_leaves_the_plan_unchanged(store: Path) -> None:
    atlas = _cytoplex.scan(store).filter(
        feature_column("feature_type") == "Gene Expression"
    )
    before = atlas.to_json()
    assert atlas.explain() == atlas.explain()
    assert atlas.to_json() == before


def test_text_snapshot(store: Path) -> None:
    atlas = (
        _cytoplex.scan(store)
        .with_default_layer("counts")
        .filter(col("AAAC-1", layer="counts") > 0, axis="features")
    )
    # The path is printed quoted, its backslashes (Windows) escaped.
    text = atlas.explain().replace(json.dumps(str(store)), '"<store>"')
    assert text == (
        "logical plan\n"
        "  node 2 FILTER_FEATURES col('AAAC-1', layer='counts') > 0 <- node 1\n"
        '  node 1 WITH_DEFAULT_LAYER "counts" <- node 0\n'
        '  node 0 SCAN "<store>" (2 cells x 3 features)\n'
        "optimized plan\n"
        "  output #2 reads [layer:counts, features:feature_type, features:symbol]\n"
        "  #2 FILTER_FEATURES col('AAAC-1', layer='counts') > 0 <- #1 (node 2)"
        " [device=cpu passes=2 (statistics=1 apply=1) blocks=4096 cells]\n"
        '  #1 WITH_DEFAULT_LAYER "counts" <- #0 (node 1) [device=cpu passes=0 no data]\n'
        '  #0 SCAN "<store>" (2 cells x 3 features) reads [layer:counts, features:feature_type,'
        " features:symbol] (node 0) [device=cpu passes=1 blocks=4096 cells input held]"
    )


def test_json_is_the_same_as_a_dict(store: Path) -> None:
    atlas = _cytoplex.scan(store).filter(
        feature_column("feature_type") == "Gene Expression"
    )
    explained = atlas.explain(format="json")
    path = json.dumps(str(store))
    assert explained == {
        "logical": [
            {
                "id": 1,
                "name": "FILTER_FEATURES",
                "parameters": "feature_column('feature_type') == 'Gene Expression'",
                "input": 0,
                "note": None,
            },
            {
                "id": 0,
                "name": "SCAN",
                "parameters": f"{path} (2 cells x 3 features)",
                "input": None,
                "note": None,
            },
        ],
        "optimized": {
            "device": {"requested": "cpu", "found": "cpu"},
            "outputs": [
                {
                    "node": 1,
                    "reads": [
                        "layer:counts",
                        "features:feature_type",
                        "features:symbol",
                    ],
                }
            ],
            "nodes": [
                {
                    "index": 1,
                    "name": "FILTER_FEATURES",
                    "parameters": "feature_column('feature_type') == 'Gene Expression'",
                    "reads": None,
                    "input": 0,
                    "origin": [1],
                    "device": "cpu",
                    "device_note": None,
                    "moves": None,
                    "passes": 1,
                    "statistics_passes": 0,
                    "stops_early": False,
                    "apply_pass": True,
                    "blocks": "cells",
                    "block_cells": 4096,
                    "holds_input": False,
                },
                {
                    "index": 0,
                    "name": "SCAN",
                    "parameters": f"{path} (2 cells x 3 features)",
                    "reads": [
                        "layer:counts",
                        "features:feature_type",
                        "features:symbol",
                    ],
                    "input": None,
                    "origin": [0],
                    "device": "cpu",
                    "device_note": None,
                    "moves": None,
                    "passes": 1,
                    "statistics_passes": 0,
                    "stops_early": False,
                    "apply_pass": True,
                    "blocks": "cells",
                    "block_cells": 4096,
                    "holds_input": False,
                },
            ],
        },
    }
    # Each entry's name and parameters start its text line, in the same order.
    text = atlas.explain(format="text")
    assert text == atlas.explain()
    for step in explained["logical"]:
        assert f"  node {step['id']} {step['name']} {step['parameters']}" in text
    # A new dict each call: changing one leaves the next alone.
    explained["logical"].clear()
    assert len(atlas.explain(format="json")["logical"]) == 2


def test_unknown_format_is_ky_e215(store: Path) -> None:
    atlas = _cytoplex.scan(store)
    with pytest.raises(cytoplex.PlanError) as raised:
        atlas.explain(format="xml")  # pyright: ignore[reportCallIssue, reportArgumentType]
    assert raised.value.code == "CP-E215"
    assert isinstance(raised.value, ValueError)
    message = str(raised.value)
    assert "explain(..., format='xml')" in message
    assert "'text' or 'json'" in message
    with pytest.raises(TypeError):
        atlas.explain("json")  # pyright: ignore[reportCallIssue]


def test_threads_show_the_runs_blocks(store: Path) -> None:
    """Task 5.14: ``threads`` shows a run's blocks, smaller on more than 2 threads."""
    atlas = _cytoplex.scan(store).filter(
        feature_column("feature_type") == "Gene Expression"
    )

    def block_cells(threads: int | None) -> list[int | None]:
        explained = atlas.explain(format="json", threads=threads)
        return [node["block_cells"] for node in explained["optimized"]["nodes"]]

    assert block_cells(None) == [4096, 4096]
    assert block_cells(1) == block_cells(2) == [4096, 4096]
    # ceil(2 x 4096 / threads): the cells in flight of 2 store cell blocks.
    assert block_cells(4) == [2048, 2048]
    assert block_cells(10) == [820, 820]
    assert "blocks=820 cells" in atlas.explain(threads=10)
    assert atlas.explain(threads=2) == atlas.explain()
    for threads in (0, -1):
        with pytest.raises(cytoplex.PlanError) as raised:
            atlas.explain(threads=threads)
        assert raised.value.code == "CP-E215"
        assert "explain(..., threads=" in str(raised.value)
