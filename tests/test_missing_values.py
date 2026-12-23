"""Task 3.7: the missing-value rules of R9, from Python.

Done when: tests cover all three cases.

- An absent sparse value densifies to 0: no Python terminal reads the matrix yet
  (``CP-E601`` until 7.3), so the rule is tested where it lives, on ``CellBlock`` in
  ``crates/cytoplex-store/tests/it/missing_values.rs``, through the tile reader. Here, the
  stored layer of a converted ``.h5ad`` holds no null or ``NaN`` for its zeros.
- Missing metadata is null: an ``.h5ad`` categorical code ``-1`` and masked nullable
  entries become Polars nulls in the store, and so does ``NaN`` in a float column
  (anndata has no nullable float; decided by the user, Nov 7, 2026; format.md §5.5),
  and expressions test for nulls with ``is_null()`` / ``is_not_null()``; ``x == None``
  is ``CP-E212``, naming the null test to write. How nulls flow through operations is tested in
  ``crates/cytoplex-core/tests/it/missing_values.rs``.
- A feature removed by a filter raises ``CP-E203``: no plan node removes features before
  task 4.1, so the resolver check is tested in Rust (``missing_values.rs`` in
  cytoplex-core); here, the error class and its message.
"""

# pandas and anndata ship without complete type information; strict pyright cannot see
# their types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import math
import operator
from collections.abc import Callable
from pathlib import Path

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import _cytoplex, cell_column, col, dtypes, feature_column
from cytoplex.dtypes import Unknown


def _store(path: Path) -> Path:
    """A 4-cell store whose cell columns have a missing value in row 1 (``NaN`` for
    the float columns), converted from an ``.h5ad`` written by anndata."""
    anndata = pytest.importorskip("anndata")
    import pandas as pd
    from scipy.sparse import csr_matrix

    counts = csr_matrix(
        np.array([[1, 0, 2], [0, 0, 0], [0, 3, 0], [4, 0, 0]], dtype=np.float32)
    )
    obs = pd.DataFrame(
        {
            "cell_type": pd.Categorical(["B", None, "T", "T"]),
            "n_features": pd.array([2, None, 1, 1], dtype="Int32"),
            "is_doublet": pd.array([False, None, True, False], dtype="boolean"),
            "score": np.array([0.5, np.nan, -0.0, np.inf]),
            "score32": np.array([np.nan, np.nan, 1.0, 2.0], dtype=np.float32),
        },
        index=["AAAC-1", "AAAG-1", "AACT-1", "AAGT-1"],
    )
    adata = anndata.AnnData(
        counts, obs=obs, var=pd.DataFrame(index=["CD3E", "CD4", "MS4A1"])
    )
    source = path.with_suffix(".h5ad")
    adata.write_h5ad(source)
    cytoplex.convert(source, path, overwrite=True, layout="folder")
    return path


def test_missing_metadata_is_null(tmp_path: Path) -> None:
    store = _store(tmp_path / "pbmc.cpx")
    frame = pl.read_parquet(store / "cells.parquet")
    for name in ["cell_type", "n_features", "is_doublet", "score"]:
        # Categorical code -1, masked nullable entries and float NaN: null, where
        # pandas says isna.
        assert frame[name].is_null().to_list() == [False, True, False, False], name
    assert frame["score32"].is_null().to_list() == [True, True, False, False]
    assert frame["score"].dtype == pl.Float64
    assert frame["score32"].dtype == pl.Float32
    # Other float values are kept exactly, -0.0 and inf included.
    score = frame["score"].to_list()
    assert score[0] == 0.5
    assert score[2] == 0.0 and math.copysign(1.0, score[2]) == -1.0
    assert score[3] == math.inf
    assert not frame["score"].is_nan().any()
    # Read by cytoplex: Polars before 1.32 reads the file's Enum as a Categorical.
    cells = _cytoplex.scan(store).cells.to_polars()
    assert cells["cell_type"].dtype == pl.Enum(["B", "T"])


def test_absent_matrix_entries_are_not_stored_as_null_or_nan(tmp_path: Path) -> None:
    store = _store(tmp_path / "pbmc.cpx")
    schema = _cytoplex.scan(store).layer("counts").schema()
    # Four stored values: every zero of the 4 x 3 matrix is absent, which reads as 0.
    assert schema["nnz"] == 4


@pytest.mark.parametrize("constructor", [cell_column, feature_column])
def test_null_tests_are_boolean_expressions(
    constructor: Callable[
        [str], _cytoplex.CellExpr[Unknown] | _cytoplex.FeatureExpr[Unknown]
    ],
) -> None:
    name = constructor.__name__
    expr = constructor("cell_type")
    assert repr(expr.is_null()) == f"{name}('cell_type').is_null()"
    assert repr(expr.is_not_null()) == f"{name}('cell_type').is_not_null()"
    assert expr.is_null().dtype is dtypes.Boolean
    assert repr(~expr.is_null()) == f"~{name}('cell_type').is_null()"
    assert repr((expr == "B").is_null()) == f"({name}('cell_type') == 'B').is_null()"


def test_null_tests_resolve_against_the_schema(tmp_path: Path) -> None:
    atlas = _cytoplex.scan(_store(tmp_path / "pbmc.cpx")).with_default_layer("counts")
    keep = cell_column("n_features").is_not_null() & (cell_column("n_features") > 1)
    resolved = atlas.resolve(keep)
    assert repr(resolved) == repr(keep)
    assert resolved.dtype is dtypes.Boolean
    # A matrix value is never null; the test is allowed (and always False).
    assert repr(atlas.resolve(col("CD3E").is_null())) == (
        "col('CD3E', layer='counts').is_null()"
    )
    with pytest.raises(cytoplex.ResolutionError) as raised:
        atlas.resolve(cell_column("missing").is_null())
    assert raised.value.code == "CP-E210"


@pytest.mark.parametrize(
    ("compare", "operation", "test", "reversed_operands"),
    [
        (operator.eq, "==", "is_null", False),
        (operator.ne, "!=", "is_not_null", False),
        (operator.eq, "==", "is_null", True),
    ],
)
def test_comparing_with_none_names_the_null_test(
    compare: Callable[[object, object], object],
    operation: str,
    test: str,
    reversed_operands: bool,
) -> None:
    expr = cell_column("cell_type")
    with pytest.raises(cytoplex.ExpressionError) as raised:
        # `None == expr` falls back to `expr == None`.
        compare(None, expr) if reversed_operands else compare(expr, None)
    assert raised.value.code == "CP-E212"
    assert isinstance(raised.value, TypeError)
    message, hint = str(raised.value).splitlines()[:2]
    assert message == (
        f"CP-E212: '{operation}' with None does not test for missing values: "
        f"cell_column('cell_type') {operation} None"
    )
    assert hint == (
        f"hint: write cell_column('cell_type').{test}() instead; "
        "missing values are null (R9)"
    )


def test_comparing_an_operation_with_none_keeps_its_parentheses() -> None:
    with pytest.raises(cytoplex.ExpressionError) as raised:
        _ = (cell_column("n_features") > 1) == None
    message, hint = str(raised.value).splitlines()[:2]
    assert message.endswith(": (cell_column('n_features') > 1) == None")
    assert "write (cell_column('n_features') > 1).is_null() instead" in hint


def test_other_operators_with_none_are_ky_e205() -> None:
    with pytest.raises(cytoplex.ExpressionError) as raised:
        _ = cell_column("n_features") + None  # pyright: ignore[reportOperatorIssue]
    assert raised.value.code == "CP-E205"
    assert "got a NoneType: None" in str(raised.value)


def test_removed_feature_error() -> None:
    error = cytoplex.RemovedFeatureError(
        "CP-E203", feature="CD3E", removed_by="select_features"
    )
    assert isinstance(error, ValueError)
    assert error.code == "CP-E203"
    assert "feature 'CD3E' was removed by 'select_features'" in str(error)
