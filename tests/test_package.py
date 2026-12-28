"""Smoke tests for the installed package: import and version."""

import re
from pathlib import Path
from types import ModuleType

import cytoplex

ROOT = Path(__file__).resolve().parents[1]


def test_version_matches_workspace_cargo_toml() -> None:
    # A regex, not tomllib: tomllib needs Python 3.11 and cytoplex supports 3.10.
    text = (ROOT / "Cargo.toml").read_text(encoding="utf-8")
    match = re.search(
        r'^\[workspace\.package\][^\[]*?^version\s*=\s*"([^"]+)"',
        text,
        re.MULTILINE | re.DOTALL,
    )
    assert match is not None
    assert cytoplex.__version__ == match.group(1)


def test_version_is_pep440_release() -> None:
    assert re.fullmatch(r"\d+\.\d+\.\d+", cytoplex.__version__)


def test_extension_is_compiled() -> None:
    from cytoplex import _cytoplex

    assert _cytoplex.__file__ is not None
    assert Path(_cytoplex.__file__).suffix in {".so", ".pyd"}


# Task 7.1: the top-level surface, checked in. `scan`, `convert`, `concat` (2.9),
# `from_json`, the expression constructors (3.4, with the embedding constructors 3.4 added), the plan
# JSON checks of 8.4 (`cp.validate_plan`, as that task names it, and its schema), the
# exception classes (8.1) and `Atlas`, for annotations and `isinstance` (issue 20).
# Change it only on purpose, with the plan entry or the issue.
EXPECTED_ALL = [
    "Atlas",
    "AxisError",
    "CorruptStoreError",
    "CytoplexError",
    "DeviceError",
    "DuplicateIdError",
    "ExpressionError",
    "FormatVersionError",
    "InputFileError",
    "LayerDtypeError",
    "LineageError",
    "MemoryLimitError",
    "MissingMemberError",
    "NotImplementedYetError",
    "PackageVersionError",
    "PlanError",
    "PlotNotFoundError",
    "RemovedFeatureError",
    "ResolutionError",
    "RunCancelledError",
    "StaleColumnError",
    "StoreIOError",
    "StoreInputError",
    "cell_col",  # alias of cell_column (7.11)
    "cell_column",
    "cell_embedding",
    "col",
    "concat",
    "convert",
    "feature_col",  # alias of feature_column (7.11)
    "feature_column",
    "feature_embedding",
    "from_anndata",  # issue 24
    "from_json",
    "gsea",  # issue 92
    "over_representation",  # issue 92
    "pack",  # issue 75
    "plan_json_schema",
    "scan",
    "sink_modalities",  # issue 56
    "unpack",  # issue 75
    "validate_plan",
]

EXPECTED_QC_ALL = [
    "cells_detected",
    "feature_mean_counts",
    "feature_total_counts",
    "features_detected",
    "is_outlier",
    "percent_counts_in",
    "percent_counts_in_top_features",
    "percent_dropout",
    "total_counts",
    "total_counts_in",
]

# Public namespaces: module attributes of `cytoplex` (imported by `import cytoplex`), not exports.
NAMESPACES = {"dtypes", "errors", "qc"}


def test_all_matches_checked_in_list() -> None:
    assert cytoplex.__all__ == EXPECTED_ALL


def test_qc_namespace_matches_checked_in_list() -> None:
    import cytoplex.qc

    assert cytoplex.qc.__all__ == EXPECTED_QC_ALL
    assert not set(EXPECTED_QC_ALL) & set(dir(cytoplex))


def test_nothing_else_at_top_level() -> None:
    public = {name for name in dir(cytoplex) if not name.startswith("_")}
    modules = {
        name for name in public if isinstance(getattr(cytoplex, name), ModuleType)
    }
    assert modules == NAMESPACES
    assert public - modules == set(EXPECTED_ALL)
    assert "__version__" not in cytoplex.__all__


def test_every_exception_class_is_exported() -> None:
    classes = {
        name
        for name in cytoplex.errors.__all__
        if isinstance(value := getattr(cytoplex.errors, name), type)
        and issubclass(value, cytoplex.CytoplexError)
    }
    assert len(classes) == 22
    assert classes == {name for name in EXPECTED_ALL if name[0].isupper()} - {"Atlas"}
    for name in classes:
        assert getattr(cytoplex, name) is getattr(cytoplex.errors, name)


def test_every_export_resolves() -> None:
    for name in EXPECTED_ALL:
        assert getattr(cytoplex, name) is not None
