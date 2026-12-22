"""Task 8.4: ``validate_plan`` lists what is wrong with a plan JSON, without raising.

Done when: deliberately broken plans each return the expected diagnostic. The full
table (27 broken plans over every check: syntax, version, shape against the schema,
replay through the plan methods) is in ``crates/cytoplex-plan/tests/it/plan_validate.rs``;
here the Python surface: the dict shape, agreement with ``from_json`` (no diagnostics
exactly when it reads the text; the first diagnostic has the code it raises, and past
the shape check is that error), a set of broken plans with their code and path, and the
published schema.
"""

import json
from collections.abc import Callable
from typing import Any

import pytest
from cytoplex import (
    CytoplexError,
    feature_column,
    from_json,
    plan_json_schema,
    validate_plan,
)

# A plan JSON written by hand: 2 cells, 3 features, a `counts` layer.
_SCAN: dict[str, Any] = {
    "id": 0,
    "input": None,
    "step": {
        "method": "scan",
        "source": "pbmc.cpx",
        "schema": {
            "n_cells": 2,
            "n_features": 3,
            "tiling": {"cell_block_size": 4096, "feature_block_size": 1024},
            "cells": {"columns": [{"name": "cell_id", "dtype": "String"}]},
            "features": {
                "columns": [
                    {"name": "feature_id", "dtype": "String"},
                    {"name": "highly_variable", "dtype": "Boolean"},
                ]
            },
            "layers": [{"name": "counts", "dtype": "uint32", "nnz": 3}],
            "embeddings": [],
            "graphs": [],
        },
        "feature_ids": ["ENSG01", "ENSG02", "ENSG03"],
        "symbols": None,
    },
}


def _document() -> dict[str, Any]:
    """Nodes: 0 scan, 1 with_default_layer, 2 filter_features."""
    scan = from_json(
        json.dumps({"format": "cytoplex-plan", "version": 2, "nodes": [_SCAN]})
    )
    plan = scan.with_default_layer("counts").filter(
        feature_column("highly_variable")
        & feature_column("feature_id").str.starts_with("ENSG")
    )
    document: dict[str, Any] = json.loads(plan.to_json())
    return document


def _edited(edit: Callable[[dict[str, Any]], None]) -> str:
    document = _document()
    edit(document)
    return json.dumps(document)


def _raised(text: str) -> CytoplexError:
    with pytest.raises(CytoplexError) as caught:
        from_json(text)
    return caught.value


def test_a_valid_plan_has_no_diagnostics() -> None:
    text = json.dumps(_document())
    assert validate_plan(text) == []
    assert validate_plan(json.dumps(_document(), indent=2)) == []
    from_json(text)


def test_diagnostics_are_fresh_dicts_of_four_strings() -> None:
    text = '{"format": "cytoplex-plan", "version": 2, "nodes": []}'
    first = validate_plan(text)
    second = validate_plan(text)
    assert first == second
    assert first is not second
    assert first[0] is not second[0]
    assert list(first[0]) == ["code", "path", "message", "hint"]
    assert all(isinstance(value, str) for value in first[0].values())


def _set(path: list[str | int], value: object) -> Callable[[dict[str, Any]], None]:
    def edit(document: dict[str, Any]) -> None:
        target: Any = document
        for key in path[:-1]:
            target = target[key]
        target[path[-1]] = value

    return edit


def _delete(path: list[str | int]) -> Callable[[dict[str, Any]], None]:
    def edit(document: dict[str, Any]) -> None:
        target: Any = document
        for key in path[:-1]:
            target = target[key]
        del target[path[-1]]

    return edit


_STEP_2 = ["nodes", 2, "step"]
_SCHEMA = ["nodes", 0, "step", "schema"]

# (name, edit, code, path): the diagnostic each broken plan must return.
_BROKEN: list[tuple[str, Callable[[dict[str, Any]], None], str, str]] = [
    ("version 1", _set(["version"], 1), "CP-E218", "/version"),
    ("version text", _set(["version"], "1"), "CP-E217", "/version"),
    ("format", _set(["format"], "cytoplex"), "CP-E217", "/format"),
    ("unknown key", _set(["comment"], "mine"), "CP-E217", ""),
    ("no nodes", _set(["nodes"], []), "CP-E217", "/nodes"),
    ("method", _set([*_STEP_2, "method"], "filter_feature"), "CP-E217", "/nodes/2/step/method"),
    ("missing layer key", _delete(["nodes", 1, "step", "layer"]), "CP-E217", "/nodes/1/step"),
    ("layer type", _set(["nodes", 1, "step", "layer"], 3), "CP-E217", "/nodes/1/step/layer"),
    ("op", _set([*_STEP_2, "predicate", 0, "op"], "columns"), "CP-E217", "/nodes/2/step/predicate/0/op"),
    ("block size", _set([*_SCHEMA, "tiling", "feature_block_size"], 0), "CP-E217", "/nodes/0/step/schema/tiling/feature_block_size"),
    ("id", _set(["nodes", 2, "id"], 7), "CP-E217", "/nodes/2/id"),
    ("input", _set(["nodes", 2, "input"], 0), "CP-E217", "/nodes/2/input"),
    ("feature count", _set(["nodes", 0, "step", "feature_ids"], ["ENSG01"]), "CP-E217", "/nodes/0/step/feature_ids"),
    ("operand order", _set([*_STEP_2, "predicate", -1, "left"], 9), "CP-E217", "/nodes/2/step/predicate/3"),
    ("missing layer", _set(["nodes", 1, "step", "layer"], "spliced"), "CP-E109", "/nodes/1/step"),
    ("unknown column", _set([*_STEP_2, "predicate", 0, "name"], "highly_variabel"), "CP-E210", "/nodes/2/step"),
]  # fmt: skip


@pytest.mark.parametrize(
    ("edit", "code", "path"),
    [case[1:] for case in _BROKEN],
    ids=[case[0] for case in _BROKEN],
)
def test_broken_plans_return_the_expected_diagnostic(
    edit: Callable[[dict[str, Any]], None], code: str, path: str
) -> None:
    text = _edited(edit)
    diagnostics = validate_plan(text)
    assert any(
        diagnostic["code"] == code and diagnostic["path"] == path
        for diagnostic in diagnostics
    ), diagnostics
    # The first diagnostic has the code `from_json` raises.
    assert diagnostics[0]["code"] == _raised(text).code


def test_past_the_shape_a_diagnostic_is_the_error_from_json_raises() -> None:
    text = _edited(_set(["nodes", 1, "step", "layer"], "spliced"))
    error = _raised(text)
    [diagnostic] = validate_plan(text)
    assert diagnostic == {
        "code": error.code,
        "path": "/nodes/1/step",
        "message": error.message,
        "hint": error.hint,
    }


def test_every_shape_problem_is_listed() -> None:
    def edit(document: dict[str, Any]) -> None:
        document["nodes"][1]["step"]["layer"] = 3
        document["nodes"][2]["step"]["predicate"][0]["op"] = "columns"

    paths = [diagnostic["path"] for diagnostic in validate_plan(_edited(edit))]
    assert "/nodes/1/step/layer" in paths
    assert "/nodes/2/step/predicate/0/op" in paths


def test_the_schema_is_published_as_json_text() -> None:
    text = plan_json_schema()
    assert text == plan_json_schema()
    schema = json.loads(text)
    assert schema["$schema"] == "https://json-schema.org/draft/2020-12/schema"
    assert schema["properties"]["version"] == {
        "const": 2,
        "description": "The plan JSON version. Another version is CP-E218.",
    }
    methods = schema["$defs"]["later_node"]["allOf"][1]["properties"]["step"][
        "properties"
    ]["method"]["enum"]
    assert "filter_features" in methods
    assert "scan" not in methods
