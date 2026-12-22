"""Task 4.3: the plan JSON round trip is exact.

Done when: ``from_json(atlas.to_json())`` gives back an equal plan for every plan in the
test suite. From Python, the plans the suite builds are scans of a store (with and
without gene symbols), ``with_default_layer`` and ``filter_features`` with the feature
expressions the suite uses; each one here writes the same text again after the round
trip and prints the same tree. The Rust side (``crates/cytoplex-plan/tests/it/plan_json.rs``)
covers every node kind, every expression form, stores without symbols and random
chains. Then the refusals:
``CP-E217`` for broken text, ``CP-E218`` for another version, and the builders' own
errors for text edited into a plan that does not build; and reading needs no store.
"""

import gzip
import json
import shutil
from pathlib import Path
from typing import Any

import cytoplex
import pytest
from cytoplex import (
    _cytoplex,
    col,
    feature_column,
    from_json,
)


def _store(folder: Path) -> Path:
    """A 2-cell, 3-feature store with a ``symbol`` and a ``feature_type`` feature column."""
    source = folder / "source"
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
    store = folder / "pbmc.cpx"
    cytoplex.convert(source, store, layer="counts", layout="folder")
    return store


@pytest.fixture
def store(tmp_path: Path) -> Path:
    return _store(tmp_path)


def _plans(store: Path) -> list[_cytoplex.Atlas]:
    atlas = _cytoplex.scan(store)
    layered = atlas.with_default_layer("counts")
    feature_expressions = (
        feature_column("feature_type") == "Gene Expression",
        feature_column("feature_id").str.starts_with("ENSG0"),
        feature_column("feature_id").str.ends_with("1"),
        ~feature_column("symbol").is_null(),
        feature_column("symbol").is_not_null() & (feature_column("symbol") != "CD4"),
        col("AAAC-1", layer="counts") > 0,
        (col("AAAG-1", layer="counts") * 2.5 + 1) / 3 >= 0.1 + 0.2,
        (col("AAAG-1", layer="counts") > float("inf"))
        | (col("AAAG-1", layer="counts") < -1e300),
        col("AAAG-1", layer="counts") != float("nan"),  # noqa: PLW0177 (builds an expression)
        (feature_column("feature_type") == "Gene Expression") == True,
    )
    plans = [atlas, layered]
    plans += [
        layered.filter(expression, axis="features")
        for expression in feature_expressions
    ]
    chained = layered
    for expression in feature_expressions[:4]:
        chained = chained.filter(expression, axis="features")
    plans.append(chained)
    plans.append(layered.with_default_layer("counts"))
    return plans


def test_every_plan_round_trips_exactly(store: Path) -> None:
    for atlas in _plans(store):
        text = atlas.to_json()
        back = from_json(text)
        assert isinstance(back, _cytoplex.Atlas)
        assert back is not atlas
        assert back.to_json() == text
        assert str(back) == str(atlas)
        assert back.features.names() == atlas.features.names()
        assert back.layer("counts").schema() == atlas.layer("counts").schema()


def test_the_text_is_versioned_with_stable_ids(store: Path) -> None:
    atlas = (
        _cytoplex.scan(store)
        .with_default_layer("counts")
        .filter(col("AAAC-1", layer="counts") > 0, axis="features")
    )
    document: dict[str, Any] = json.loads(atlas.to_json())
    assert document["format"] == "cytoplex-plan"
    assert document["version"] == 2
    nodes: list[dict[str, Any]] = document["nodes"]
    assert [node["id"] for node in nodes] == [0, 1, 2]
    assert [node["input"] for node in nodes] == [None, 0, 1]
    assert [node["step"]["method"] for node in nodes] == [
        "scan",
        "with_default_layer",
        "filter_features",
    ]
    assert nodes[0]["step"]["source"] == str(store)
    assert nodes[0]["step"]["feature_ids"] == ["ENSG01", "ENSG02", "ENSG03"]
    assert nodes[0]["step"]["symbols"] == ["CD3E", "CD4", "MS4A1"]
    # Names are stored resolved (R6): the default layer is written in full.
    assert nodes[2]["step"]["predicate"][0] == {
        "op": "cell_values",
        "layer": "counts",
        "cell_id": "AAAC-1",
    }


def test_reading_needs_no_store(store: Path) -> None:
    atlas = _cytoplex.scan(store).filter(
        feature_column("feature_type") == "Gene Expression"
    )
    text = atlas.to_json()
    shutil.rmtree(store)
    back = from_json(text)
    assert back.to_json() == text
    assert str(back) == str(atlas)


def test_broken_text_is_ky_e217(store: Path) -> None:
    text = _cytoplex.scan(store).with_default_layer("counts").to_json()
    document: dict[str, Any] = json.loads(text)
    document["nodes"][1]["step"]["method"] = "explode"
    for broken, expected in (
        ("", "line 1 column 0"),
        ("[]", "line 1 column"),
        ('{"format":"cytoplex-plan","version":2,"nodes":[]}', "at least one node"),
        (json.dumps(document), "unknown variant `explode`"),
    ):
        with pytest.raises(cytoplex.PlanError) as raised:
            from_json(broken)
        assert raised.value.code == "CP-E217", str(raised.value)
        assert expected in str(raised.value), str(raised.value)
        assert isinstance(raised.value, ValueError)


def test_another_version_is_ky_e218() -> None:
    with pytest.raises(cytoplex.PlanError) as raised:
        from_json('{"format":"cytoplex-plan","version":7,"nodes":"?"}')
    assert raised.value.code == "CP-E218"
    assert "version 7" in str(raised.value)


def test_text_edited_into_an_invalid_plan_raises_the_builders_error(
    store: Path,
) -> None:
    text = _cytoplex.scan(store).with_default_layer("counts").to_json()
    document: dict[str, Any] = json.loads(text)
    document["nodes"][1]["step"]["layer"] = "raw"
    with pytest.raises(cytoplex.MissingMemberError) as raised:
        from_json(json.dumps(document))
    assert raised.value.code == "CP-E109"
    assert "'raw'" in str(raised.value)


def test_expressions_of_the_other_axis_are_refused(store: Path) -> None:
    atlas = _cytoplex.scan(store).filter(
        col("AAAC-1", layer="counts") > 0, axis="features"
    )
    document: dict[str, Any] = json.loads(atlas.to_json())
    document["nodes"][1]["step"]["predicate"][0] = {
        "op": "feature_values",
        "layer": "counts",
        "feature_id": "ENSG01",
    }
    with pytest.raises(cytoplex.PlanError) as raised:
        from_json(json.dumps(document))
    assert raised.value.code == "CP-E217"
    assert "node 1 (filter_features), predicate entry 0" in str(raised.value)
