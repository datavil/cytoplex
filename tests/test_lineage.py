"""Task 3.8: derived-column lineage, from Python.

Done when: ``n_features`` read after ``filter_features`` raises ``CP-E301``. The store is an
``.h5ad`` converted with ``cytoplex.convert`` (it needs anndata and skips without it); no
cytoplex writer computes derived columns yet (6.1), so the test marks ``n_features`` as
derived by adding ``lineage`` to its ``schema.json`` entry, as format.md section 8
defines it. Every case is also covered by ``crates/cytoplex-plan/tests/it/lineage.rs``.
"""

# pandas and anndata ship without complete type information; strict pyright cannot see
# their types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import doctest
import json
from pathlib import Path

import cytoplex
import numpy as np
import pytest
from cytoplex import _cytoplex, cell_column, dtypes, feature_column


def _store(path: Path) -> Path:
    """A 3-cell, 3-feature store whose cell column ``n_features`` records lineage."""
    anndata = pytest.importorskip("anndata")
    import pandas as pd
    from scipy.sparse import csr_matrix

    counts = csr_matrix(np.array([[1, 0, 2], [0, 3, 0], [4, 0, 0]], dtype=np.float32))
    adata = anndata.AnnData(
        counts,
        obs=pd.DataFrame(
            {
                "n_features": np.array([2, 1, 1], dtype=np.int32),
                "batch": pd.Categorical(["a", "b", "a"]),
            },
            index=["AAAC-1", "AAAG-1", "AACT-1"],
        ),
        var=pd.DataFrame(
            {"highly_variable": [True, False, True]}, index=["CD3E", "CD4", "MS4A1"]
        ),
    )
    source = path.with_suffix(".h5ad")
    adata.write_h5ad(source)
    cytoplex.convert(source, path, layer="counts", layout="folder")
    schema_path = path / "schema.json"
    schema = json.loads(schema_path.read_text(encoding="utf-8"))
    for column in schema["cells"]["columns"]:
        if column["name"] == "n_features":
            column["lineage"] = {"layer": "counts", "node": "n3"}
    schema_path.write_text(json.dumps(schema), encoding="utf-8")
    return path


@pytest.fixture
def store(tmp_path: Path) -> Path:
    return _store(tmp_path / "pbmc.cpx")


def test_n_features_read_after_filter_features_is_ky_e301(store: Path) -> None:
    atlas = _cytoplex.scan(store)
    assert (
        repr(atlas.resolve(cell_column("n_features") > 1))
        == "cell_column('n_features') > 1"
    )

    filtered = atlas.filter(feature_column("highly_variable"))
    with pytest.raises(cytoplex.StaleColumnError) as raised:
        filtered.resolve(cell_column("n_features") > 1)
    error = raised.value
    assert error.code == "CP-E301"
    assert isinstance(error, ValueError)
    assert str(error).splitlines()[0] == (
        "CP-E301: column 'n_features' was computed before 'filter_features' changed its inputs"
    )
    assert ".recompute()" in str(error)
    with pytest.raises(cytoplex.StaleColumnError):
        filtered.resolve(cytoplex.col("n_features"))
    # The plan it was built from is unchanged (R2).
    assert str(atlas) == f"SCAN {json.dumps(str(store))} (3 cells x 3 features)"
    assert repr(atlas.resolve(cell_column("n_features"))) == "cell_column('n_features')"


def test_recompute_is_accepted_after_the_filter(store: Path) -> None:
    filtered = _cytoplex.scan(store).filter(feature_column("highly_variable"))
    resolved = filtered.resolve(cell_column("n_features").recompute() > 1)
    assert repr(resolved) == "cell_column('n_features').recompute() > 1"
    assert resolved.dtype is dtypes.Boolean
    # Columns without lineage are read as stored.
    assert repr(filtered.resolve(cell_column("batch"))) == "cell_column('batch')"
    with pytest.raises(cytoplex.LineageError) as raised:
        filtered.resolve(cell_column("batch").recompute())
    assert raised.value.code == "CP-E302"
    assert "'batch'" in str(raised.value)


def test_recompute_needs_a_plain_column() -> None:
    with pytest.raises(cytoplex.ExpressionError) as raised:
        (cell_column("n_features") + 1).recompute()
    assert raised.value.code == "CP-E213"
    assert isinstance(raised.value, TypeError)
    assert str(raised.value).splitlines()[0] == (
        "CP-E213: '.recompute()' needs a plain column read such as "
        "cell_column('n_features').recompute(), got cell_column('n_features') + 1"
    )
    assert (
        repr(feature_column("n_cells").recompute())
        == "feature_column('n_cells').recompute()"
    )


def test_feature_filter_checks_its_predicate(store: Path) -> None:
    atlas = _cytoplex.scan(store)
    filtered = atlas.filter(feature_column("highly_variable"))
    assert (
        str(filtered).splitlines()[0]
        == "FILTER_FEATURES feature_column('highly_variable')"
    )
    with pytest.raises(cytoplex.ExpressionError) as raised:
        atlas.filter(1)  # pyright: ignore[reportArgumentType, reportCallIssue]
    assert raised.value.code == "CP-E205"
    assert "'filter' needs a boolean CellExpr or FeatureExpr, got an int" in str(
        raised.value
    )
    with pytest.raises(cytoplex.ExpressionError) as raised:
        atlas.filter(feature_column("feature_id"))
    assert raised.value.code == "CP-E205"
    with pytest.raises(cytoplex.ResolutionError) as raised:
        atlas.filter(feature_column("hvg"))
    assert raised.value.code == "CP-E210"


def test_docstring_examples_run() -> None:
    parser = doctest.DocTestParser()
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    globs = {
        "cell_column": cell_column,
        "feature_column": feature_column,
    }
    # Atlas.filter runs with the other Atlas examples (tests/test_atlas.py).
    docstring = _cytoplex.CellExpr.recompute.__doc__
    assert docstring is not None
    runner.run(parser.get_doctest(docstring, globs, "CellExpr.recompute", None, 0))
    assert runner.failures == 0
    assert runner.tries == 1


def test_handles_after_filter_features_report_unknown_sizes(store: Path) -> None:
    """Task 4.1: a feature filter makes the feature count and every nnz unknown until the
    plan runs; the cell count stays exact and the names list the features that may remain.
    """
    atlas = _cytoplex.scan(store)
    filtered = atlas.filter(feature_column("highly_variable"))
    layer = "counts"
    estimate = filtered.layer(layer).estimate()
    assert estimate["n_rows"] == 3
    assert estimate["n_columns"] is None
    assert estimate["nnz"] is None
    assert estimate["dense_bytes"] is None
    assert filtered.layer(layer).names() == atlas.layer(layer).names()
    assert filtered.features.estimate()["n_rows"] is None
    assert filtered.cells.estimate()["n_rows"] == 3
