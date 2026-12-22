"""Task 3.5: the feature resolver, from Python through ``Atlas.resolve``.

Done when: adding a column named ``CD3E`` after a plan is built does not change that
plan's output. The stores are ``.h5ad`` files converted with ``cytoplex.convert`` (they need
anndata and skip without it); the grammar is ``docs/col_names.md``. Every case is
also covered without a store by ``crates/cytoplex-core/tests/it/resolve.rs`` and
``crates/cytoplex-plan/tests/it/resolve_in_plan.rs``.
"""

# pandas and anndata ship without complete type information; strict pyright cannot see
# their types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import shutil
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import _cytoplex, dtypes


def _store(path: Path, *, cd3e_column: bool = False) -> Path:
    """A 3-cell store with features CD3E, CD4, MS4A1, layers counts and log1p, and cell
    columns ``n_features`` and ``cluster`` (and ``CD3E``). The importer does not bring
    ``obsm`` over yet, so embeddings are tested in Rust only."""
    anndata = pytest.importorskip("anndata")
    import pandas as pd
    from scipy.sparse import csr_matrix

    counts = csr_matrix(np.array([[1, 0, 2], [0, 3, 0], [4, 0, 0]], dtype=np.float32))
    obs = pd.DataFrame(
        {
            "n_features": np.array([2, 1, 1], dtype=np.int32),
            "cluster": pd.Categorical(["T", "B", "T"]),
        },
        index=["AAAC-1", "AAAG-1", "AACT-1"],
    )
    if cd3e_column:
        obs["CD3E"] = np.array([0.5, 0.0, 1.5], dtype=np.float32)
    adata = anndata.AnnData(
        counts,
        obs=obs,
        var=pd.DataFrame(index=["CD3E", "CD4", "MS4A1"]),
        layers={"log1p": csr_matrix(np.log1p(counts.toarray()))},
    )
    source = path.with_suffix(".h5ad")
    adata.write_h5ad(source)
    cytoplex.convert(source, path, overwrite=True)
    return path


def _code(raised: pytest.ExceptionInfo[cytoplex.CytoplexError], code: str) -> str:
    assert raised.value.code == code
    return str(raised.value).splitlines()[0]


def test_adding_a_column_named_cd3e_does_not_change_a_built_plan(
    tmp_path: Path,
) -> None:
    store = _store(tmp_path / "pbmc.cpx")
    plan = _cytoplex.scan(store).with_default_layer("log1p")
    high = cytoplex.feature("CD3E") > 1
    resolved = plan.resolve(high)
    assert repr(resolved) == "gene_expression('CD3E', layer='log1p') > 1"
    plan_text = str(plan)

    # The store at the same path is rewritten with a cell column named CD3E.
    shutil.rmtree(store)
    _store(store, cd3e_column=True)
    rebuilt = _cytoplex.scan(store).with_default_layer("log1p")
    with pytest.raises(cytoplex.ResolutionError) as raised:
        rebuilt.resolve(high)
    assert _code(raised, "CP-E201") == (
        "CP-E201: ambiguous name 'CD3E': it matches 'meta:CD3E', 'log1p:CD3E'"
    )

    # The plan built before is unchanged and resolves exactly as it did.
    assert str(plan) == plan_text
    assert repr(plan.resolve(high)) == repr(resolved)
    assert repr(rebuilt.resolve(resolved)) == repr(resolved)
    assert repr(high) == "feature('CD3E') > 1"


@pytest.fixture
def atlas(tmp_path: Path) -> _cytoplex.Atlas:
    return _cytoplex.scan(_store(tmp_path / "pbmc.cpx")).with_default_layer("counts")


@pytest.mark.parametrize(
    ("expression", "expected"),
    [
        (cytoplex.feature("CD4"), "gene_expression('CD4', layer='counts')"),
        (cytoplex.feature("log1p:CD4"), "gene_expression('CD4', layer='log1p')"),
        (cytoplex.feature("n_features") > 1, "cell_column('n_features') > 1"),
        (cytoplex.feature("meta:cluster") == "T", "cell_column('cluster') == 'T'"),
        (cytoplex.gene_expression("MS4A1"), "gene_expression('MS4A1', layer='counts')"),
        (cytoplex.cell_profile("AAAC-1"), "cell_profile('AAAC-1', layer='counts')"),
        (cytoplex.feature_column("feature_id").str.ends_with("4"), None),
    ],
)
def test_resolves_to_full_names(
    atlas: _cytoplex.Atlas,
    expression: _cytoplex.CellExpr[Any] | _cytoplex.FeatureExpr[Any],
    expected: str | None,
) -> None:
    resolved = atlas.resolve(expression)
    assert type(resolved) is type(expression)
    assert repr(resolved) == (expected or repr(expression))


def test_resolved_kinds_come_from_the_schema(atlas: _cytoplex.Atlas) -> None:
    assert atlas.resolve(cytoplex.cell_column("n_features")).dtype is dtypes.Numeric
    assert atlas.resolve(cytoplex.feature("cluster")).dtype is dtypes.String
    assert cytoplex.cell_column("n_features").dtype is dtypes.Unknown


@pytest.mark.parametrize(
    ("expression", "code", "message"),
    [
        (
            cytoplex.feature("CD3"),
            "CP-E210",
            (
                "unknown feature 'CD3' in feature('CD3'): it is not a column of the cell table, "
                "a feature ID or a gene symbol"
            ),
        ),
        (
            cytoplex.cell_column(""),
            "CP-E210",
            (
                "unknown cell column '' in cell_column(''): the cell table has no column with "
                "this name"
            ),
        ),
        (
            cytoplex.feature_column("n_features"),
            "CP-E210",
            "unknown feature column 'n_features'",
        ),
        (cytoplex.gene_expression(""), "CP-E210", "unknown feature ''"),
        (cytoplex.cell_profile(""), "CP-E210", "cell IDs are never empty"),
        (
            cytoplex.cell_embedding("X_umap", 0),
            "CP-E109",
            "no embedding named 'X_umap'",
        ),
        (
            cytoplex.gene_expression("CD4", layer="raw"),
            "CP-E109",
            "no layer named 'raw'",
        ),
        (~cytoplex.cell_column("n_features"), "CP-E205", "got a numeric expression"),
        (
            cytoplex.cell_column("cluster") < "T",
            "CP-E205",
            "an unordered categorical column",
        ),
    ],
)
def test_names_are_checked(
    atlas: _cytoplex.Atlas,
    expression: _cytoplex.CellExpr[Any] | _cytoplex.FeatureExpr[Any],
    code: str,
    message: str,
) -> None:
    with pytest.raises(cytoplex.CytoplexError) as raised:
        atlas.resolve(expression)
    assert message in _code(raised, code)


def test_short_feature_names_need_a_default_layer(tmp_path: Path) -> None:
    atlas = _cytoplex.scan(_store(tmp_path / "pbmc.cpx"))
    with pytest.raises(cytoplex.ResolutionError) as raised:
        atlas.resolve(cytoplex.feature("CD3E"))
    assert _code(raised, "CP-E211") == (
        "CP-E211: feature('CD3E') reads the default layer, but the plan has none"
    )
    assert "'counts', 'log1p'" in raised.value.hint
    assert repr(atlas.resolve(cytoplex.feature("counts:CD3E"))) == (
        "gene_expression('CD3E', layer='counts')"
    )


def test_resolve_rejects_other_objects(atlas: _cytoplex.Atlas) -> None:
    with pytest.raises(cytoplex.ExpressionError) as raised:
        atlas.resolve("CD3E")  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]
    assert "'resolve' needs a CellExpr or a FeatureExpr, got a str" in _code(
        raised, "CP-E205"
    )


def test_scan_reads_feature_ids_and_checks_them(tmp_path: Path) -> None:
    store = _store(tmp_path / "pbmc.cpx")
    features = pl.read_parquet(store / "features.parquet")
    features.head(2).write_parquet(store / "features.parquet")
    with pytest.raises(cytoplex.CorruptStoreError) as raised:
        _cytoplex.scan(store)
    assert "it has 2 rows, but schema.json says 3" in _code(raised, "CP-E113")


def test_resolve_names_the_wrong_type_with_its_article(atlas: _cytoplex.Atlas) -> None:
    with pytest.raises(cytoplex.ExpressionError) as raised:
        atlas.resolve(5)  # type: ignore[call-overload]  # pyright: ignore[reportCallIssue, reportArgumentType]
    assert "got an int: 5" in _code(raised, "CP-E205")


def test_select_takes_symbols_and_reads_the_latest_layer(tmp_path: Path) -> None:
    """``select("leiden", "CST3")`` as in scanpy: a short name that is no column or feature ID
    is a gene symbol, read from the layer the latest step wrote."""
    source = tmp_path / "mtx"
    source.mkdir()
    (source / "matrix.mtx").write_text(
        "%%MatrixMarket matrix coordinate integer general\n3 2 4\n"
        "1 1 4\n2 1 1\n3 1 2\n2 2 9\n"
    )
    (source / "barcodes.tsv").write_text("A-1\nB-1\n")
    (source / "features.tsv").write_text(
        "ENSG01\tCST3\tGene Expression\nENSG02\tTBCE\tGene Expression\n"
        "ENSG03\tTBCE\tGene Expression\n"
    )
    store = tmp_path / "pbmc.cpx"
    cytoplex.convert(source, store, layer="counts")
    atlas = cytoplex.scan(store).normalize_total(10.0, layer="counts").log1p()
    frame = atlas.select("CST3")
    assert frame.columns == ["cell_id", "CST3"]
    expected = np.log1p(np.array([4 / 7 * 10, 0.0], dtype=np.float32))
    assert np.allclose(frame["CST3"].to_numpy(), expected, rtol=1e-6)
    resolved = atlas.resolve(cytoplex.feature("CST3"))
    assert repr(resolved) == "gene_expression('ENSG01', layer='log1p')"
    with pytest.raises(cytoplex.ResolutionError) as raised:
        atlas.resolve(cytoplex.feature("TBCE"))
    assert "ENSG02" in _code(raised, "CP-E204")
    # Without a step that wrote a layer, a feature still needs one.
    with pytest.raises(cytoplex.ResolutionError) as raised:
        cytoplex.scan(store).select("CST3")
    _code(raised, "CP-E211")
