"""Task 3.2: ``Atlas`` is an immutable plan; every method returns a new ``Atlas`` (R2).

Done when: the original plan is unchanged after 10 chained calls. The stores are built
with ``cytoplex.convert`` from a tiny Matrix Market directory and opened with
``cytoplex._cytoplex.scan`` (exported as ``cytoplex.scan`` since task 7.1). Rust tests:
``crates/cytoplex-plan/tests/it/plan_chain.rs``.
"""

import doctest
import gzip
import json
from pathlib import Path
from typing import get_type_hints

import cytoplex
import pytest
from cytoplex import _cytoplex


def _store(folder: Path, layer: str = "counts") -> Path:
    """A 2-cell, 3-feature store with one layer named ``layer``."""
    source = folder / "source"
    source.mkdir()
    (source / "matrix.mtx").write_text(
        "%%MatrixMarket matrix coordinate integer general\n3 2 3\n1 1 5\n3 1 1\n2 2 7\n"
    )
    (source / "barcodes.tsv").write_text("AAAC-1\nAAAG-1\n")
    (source / "features.tsv.gz").write_bytes(
        gzip.compress(
            b"ENSG01\tCD3E\tGene Expression\nENSG02\tCD4\tGene Expression\n"
            b"ENSG03\tMS4A1\tGene Expression\n"
        )
    )
    store = folder / "pbmc.cpx"
    cytoplex.convert(source, store, layer=layer)
    return store


@pytest.fixture
def store(tmp_path: Path) -> Path:
    return _store(tmp_path)


def test_original_unchanged_after_ten_chained_calls(store: Path) -> None:
    original = _cytoplex.scan(store)
    before = repr(original)
    plans = [original]
    for _ in range(10):
        plans.append(plans[-1].with_default_layer("counts"))
    texts = [str(plan) for plan in plans]

    assert repr(original) == before
    assert str(original) == f"SCAN {json.dumps(str(store))} (2 cells x 3 features)"
    for depth, (plan, text) in enumerate(zip(plans, texts, strict=True)):
        assert plan is not plans[depth - 1] or depth == 0
        assert str(plan) == text
        assert len(text.splitlines()) == depth + 1
    assert texts[-1].splitlines()[0] == 'WITH_DEFAULT_LAYER "counts"'


def test_branches_do_not_affect_each_other(tmp_path: Path) -> None:
    base = _cytoplex.scan(_store(tmp_path, layer="raw"))
    first = base.with_default_layer("raw")
    second = base.with_default_layer("raw")
    assert first is not second and first is not base
    assert str(first) == str(second)
    assert len(str(base).splitlines()) == 1


def test_atlas_is_exported_for_isinstance_and_annotations(store: Path) -> None:
    """Issue 20: the type names itself ``cytoplex.Atlas``, so that name must exist."""
    from cytoplex import Atlas

    assert Atlas is _cytoplex.Atlas
    assert getattr(cytoplex, Atlas.__name__) is Atlas
    assert Atlas.__module__ == "cytoplex"
    atlas = cytoplex.scan(store)
    assert isinstance(atlas, Atlas)
    assert isinstance(atlas.with_default_layer("counts"), Atlas)
    assert not isinstance("pbmc.cpx", Atlas)

    def plot(data: str | Atlas) -> None: ...

    assert get_type_hints(plot)["data"] == str | Atlas
    # Exported for its type only: `scan` and `from_json` build one.
    with pytest.raises(TypeError, match="cannot create 'cytoplex.Atlas' instances"):
        Atlas()


def test_atlas_is_frozen_and_has_no_matrix_accessors(store: Path) -> None:
    atlas = _cytoplex.scan(store)
    with pytest.raises(AttributeError):
        atlas.plan = None  # type: ignore[attr-defined]  # pyright: ignore[reportAttributeAccessIssue]
    with pytest.raises(TypeError):
        _cytoplex.Atlas()  # type: ignore[call-arg]  # pyright: ignore[reportCallIssue]
    # R4: no indexing, no .X, no obs/var.
    for name in ("__getitem__", "__setitem__", "X", "obs", "var", "__dict__"):
        assert not hasattr(atlas, name), name
    public = {name for name in dir(_cytoplex.Atlas) if not name.startswith("_")}
    # The handle accessors (task 3.6, taken early from 7.3) are read-only too; the
    # chain methods and terminals are task 7.2's.
    assert public == {
        "resolve",
        "with_default_layer",
        "default_layer",
        "layers",
        "embeddings",
        "graphs",
        "shape",
        "filter",
        "select_features",
        "take_cells",
        "sample",
        "downsample_counts",
        "with_cells",
        "with_features",
        "with_embedding",
        "join_cells",
        "join_features",
        "normalize_total",
        "log1p",
        "scale",
        "normalize_pearson_residuals",
        "regress_out",
        "tfidf",
        "normalize_clr",
        "normalize_dsb",
        "dsb_background",
        "lsi",
        "harmony_integrate",
        "highly_variable_genes",
        "hvg",  # alias of highly_variable_genes (7.11)
        "agg",  # alias of aggregate (7.11)
        "pca",
        "neighbors",
        "leiden",
        "louvain",
        "umap",
        "tsne",
        "weighted_neighbors",
        "diffmap",
        "dpt",
        "velocity_moments",
        "velocity",
        "metacells",
        "aggregate",
        "scrublet",
        "score_genes",
        "score_genes_cell_cycle",
        "score_gene_sets",
        "annotate_cell_types",
        "transfer_labels",
        "paga",
        "ambient_profile",
        "remove_ambient",
        "rank_genes_groups",
        "differential_expression",
        "differential_expression_along",
        "differential_abundance",
        "on",
        "collect",
        "sink_zarr",
        "sink_h5ad",
        "sink_h5mu",
        # Plotting hand-off (task 7.8).
        "to_anndata",
        "cells",
        # cellestial's plots (issue 50).
        "pl",
        "names",
        "features",
        "layer",
        "embedding",
        "graph",
        "modality",
        "modalities",
        "images",
        "image",
        "scale_factors",
        "to_json",
        "explain",
        "estimate",
        # Feature access (task 7.4).
        "pull",
        "select",
        "pull_features",
        "cell_ids",
        "feature_ids",
        "count_cells",
        "count_features",
        "metadata",
        # Provenance (task 8.5).
        "provenance",
        # Functions of other packages in a chain (issue 23).
        "pipe",
        # Inspection (task 8.3).
        "schema",
        "peek",
    }


def test_unknown_layer_is_ky_e109(store: Path) -> None:
    atlas = _cytoplex.scan(store)
    with pytest.raises(cytoplex.MissingMemberError) as raised:
        atlas.with_default_layer("Counts")
    assert raised.value.code == "CP-E109"
    assert "'Counts'" in str(raised.value)
    assert str(store) in str(raised.value)
    assert isinstance(raised.value, cytoplex.CytoplexError)
    assert str(atlas) == f"SCAN {json.dumps(str(store))} (2 cells x 3 features)"


def test_scan_of_a_missing_store_is_coded(tmp_path: Path) -> None:
    with pytest.raises(cytoplex.CorruptStoreError) as raised:
        _cytoplex.scan(tmp_path / "missing.cpx")
    assert raised.value.code == "CP-E116"
    assert not (tmp_path / "missing.cpx").exists()


def test_docstring_examples_run(store: Path) -> None:
    parser = doctest.DocTestParser()
    runner = doctest.DocTestRunner(optionflags=doctest.ELLIPSIS)
    for name, docstring in (
        ("Atlas", _cytoplex.Atlas.__doc__),
        ("Atlas.with_default_layer", _cytoplex.Atlas.with_default_layer.__doc__),
        ("Atlas.resolve", _cytoplex.Atlas.resolve.__doc__),
        ("Atlas.filter", _cytoplex.Atlas.filter.__doc__),
        ("Atlas.to_json", _cytoplex.Atlas.to_json.__doc__),
        ("Atlas.explain", _cytoplex.Atlas.explain.__doc__),
        ("Atlas.estimate", _cytoplex.Atlas.estimate.__doc__),
    ):
        assert docstring is not None
        globs = {
            "scan": _cytoplex.scan,
            "store": store,
            "col": cytoplex.col,
            "feature_column": cytoplex.feature_column,
            "from_json": cytoplex.from_json,
            "total_counts": cytoplex.qc.total_counts,
        }
        runner.run(parser.get_doctest(docstring, globs, name, None, 0))
    assert runner.failures == 0
    assert runner.tries == 26
