"""Issue 4: the text columns a plan computes (cluster and metacell labels, copies of the
IDs) accept and refuse the same expressions before and after ``collect()``.

A store holds such a column as an unordered ``Enum``, which has no order (``CP-E205``),
so the plan must say so when it is built. ``schema()`` calls labels ``Enum`` from the
start, without ``n_categories``: only the run finds how many there are.
"""

# pandas and anndata ship without complete type information; strict pyright cannot see
# their types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import json
import operator
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import cell_column, feature_column, from_json
from cytoplex._cytoplex import Atlas
from cytoplex.errors import ExpressionError
from scipy.sparse import csr_matrix

pytest.importorskip("anndata")

import anndata
import pandas as pd

N = 40
ORDERINGS = [operator.lt, operator.le, operator.gt, operator.ge]


@pytest.fixture(scope="module")
def scanned(tmp_path_factory: pytest.TempPathFactory) -> Atlas:
    """Forty cells in four well separated groups, with both kinds of categoricals."""
    directory = tmp_path_factory.mktemp("labels")
    group = np.arange(N) % 4
    cells = pd.DataFrame(
        {
            "batch": pd.Categorical(np.where(group < 2, "x", "y")),
            "stage": pd.Categorical(
                np.where(group < 2, "lo", "hi"), categories=["lo", "hi"], ordered=True
            ),
        },
        index=[f"c{i:02d}" for i in range(N)],
    )
    features = pd.DataFrame(index=[f"g{i}" for i in range(3)])
    values = csr_matrix(np.ones((N, 3), dtype="float32"))
    anndata.AnnData(values, obs=cells, var=features).write_h5ad(directory / "a.h5ad")
    cytoplex.convert(directory / "a.h5ad", directory / "a.cpx", layout="folder")
    rows = np.stack([10.0 * group, np.arange(N) / N], axis=1).astype("float32")
    return (
        cytoplex.scan(directory / "a.cpx")
        .with_default_layer("counts")
        .with_embedding("X_pca", rows)
        .neighbors(n_neighbors=10)
    )


def _leiden(atlas: Atlas) -> Atlas:
    return atlas.leiden(seed=0, into="label")


def _louvain(atlas: Atlas) -> Atlas:
    return atlas.louvain(seed=0, into="label")


def _metacells(atlas: Atlas) -> Atlas:
    return atlas.metacells(n_metacells=4, seed=0, into="label")


def _copied_label(atlas: Atlas) -> Atlas:
    copied = atlas.leiden(seed=0).with_cells(first=cell_column("leiden"))
    return copied.with_cells(label=cell_column("first"))


def _copied_id(atlas: Atlas) -> Atlas:
    return atlas.with_cells(label=cell_column("cell_id"))


def _renamed_label(atlas: Atlas) -> Atlas:
    renamed = cell_column("first").replace({"0": "a"}).replace({"a": "0"})
    return atlas.leiden(seed=0, into="first").with_cells(label=renamed)


def _label_groups(atlas: Atlas) -> Atlas:
    return _leiden(atlas).aggregate("label", layer="counts")


def _id_groups(atlas: Atlas) -> Atlas:
    return _copied_id(atlas).aggregate("label", layer="counts")


LABELS = [_leiden, _louvain, _metacells, _copied_label, _renamed_label, _label_groups]
TEXT = [*LABELS, _copied_id, _id_groups]
Step = Callable[[Atlas], Atlas]


def _column(atlas: Atlas, name: str) -> dict[str, Any]:
    columns = atlas.schema()["cells"]["columns"]
    return dict(next(column for column in columns if column["name"] == name))


def _refused(build: Callable[[], object]) -> str:
    with pytest.raises(ExpressionError) as raised:
        build()
    assert raised.value.code == "CP-E205"
    return str(raised.value)


@pytest.mark.parametrize("step", TEXT)
def test_ordering_is_refused_before_and_after_collect(
    scanned: Atlas, step: Step
) -> None:
    """When the plan is built, so nothing runs first, and in every place an expression
    can stand."""
    lazy = step(scanned)
    label = cell_column("label")
    for atlas in (lazy, lazy.collect()):
        for order in ORDERINGS:
            assert "unordered categorical column: cell_column('label')" in _refused(
                lambda atlas=atlas, order=order: atlas.filter(order(label, "2"))
            )
        _refused(lambda atlas=atlas: atlas.with_cells(flag=label < "2"))
        _refused(lambda atlas=atlas: atlas.filter(cell_column("cell_id") > label))
        _refused(lambda atlas=atlas: atlas.filter(~(label < "2") | (label == "2")))
        _refused(lambda atlas=atlas: atlas.pull(label < "2"))


@pytest.mark.parametrize("step", TEXT)
def test_labels_compare_the_same_before_and_after_collect(
    scanned: Atlas, step: Step
) -> None:
    lazy = step(scanned)
    collected = lazy.collect()
    label = cell_column("label")
    some = lazy.pull("label")[0]
    for expression in (
        label == some,
        label != some,
        label == "none",
        (label == some) | (label == "1"),
        label.str.starts_with("c1"),
        label == cell_column("cell_id"),
        label.is_null(),
    ):
        kept = lazy.filter(expression).cell_ids().to_list()
        assert kept == collected.filter(expression).cell_ids().to_list()


def test_a_copied_feature_id_has_no_order(scanned: Atlas) -> None:
    lazy = scanned.with_features(copy=feature_column("feature_id"))
    for atlas in (lazy, lazy.collect()):
        _refused(lambda atlas=atlas: atlas.filter(feature_column("copy") < "g1"))
        assert atlas.filter(feature_column("copy") == "g1").count_features() == 1


def test_ids_and_ordered_categoricals_keep_their_order(scanned: Atlas) -> None:
    lazy = scanned.with_cells(copy=cell_column("stage"))
    for atlas in (lazy, lazy.collect()):
        assert atlas.filter(cell_column("cell_id") < "c10").count_cells() == 10
        assert atlas.filter(cell_column("copy") < "hi").count_cells() == N // 2
        assert atlas.filter(feature_column("feature_id") >= "g1").count_features() == 2
        _refused(lambda atlas=atlas: atlas.filter(cell_column("batch") < "y"))


@pytest.mark.parametrize("step", LABELS)
def test_the_schema_says_enum_from_the_start(scanned: Atlas, step: Step) -> None:
    lazy = step(scanned)
    assert _column(lazy, "label") == {
        "name": "label",
        "dtype": "Enum",
        "ordered": False,
    }
    collected = lazy.collect()
    assert _column(collected, "label") == {
        "name": "label",
        "dtype": "Enum",
        "n_categories": 4,
        "ordered": False,
    }
    categories = pl.Enum(["0", "1", "2", "3"])
    assert lazy.pull("label").dtype == collected.pull("label").dtype == categories


def test_a_written_store_records_the_number_of_categories(
    scanned: Atlas, tmp_path: Path
) -> None:
    _leiden(scanned).sink_zarr(tmp_path / "out.cpx", layout="folder")
    schema = json.loads((tmp_path / "out.cpx" / "schema.json").read_text())
    column = next(c for c in schema["cells"]["columns"] if c["name"] == "label")
    assert (column["n_categories"], column["ordered"]) == (4, False)


def test_a_label_that_replaces_a_stored_column(scanned: Atlas) -> None:
    """The name of an ordered stored column does not lend the labels its order."""
    lazy = scanned.leiden(seed=0, into="stage")
    for atlas in (lazy, lazy.collect()):
        _refused(lambda atlas=atlas: atlas.filter(cell_column("stage") < "2"))
    none = lazy.filter(cell_column("cell_id") == "none")
    assert none.pull("stage").dtype == pl.Enum([])


def test_saved_plans(scanned: Atlas) -> None:
    """A plan on labels loads as before; one saved by 0.1.0 that orders them is refused
    when it is loaded, by the same error."""
    plan = _leiden(scanned).filter(cell_column("label") == "2")
    text = plan.to_json()
    loaded = from_json(text)
    assert loaded.to_json() == text
    assert loaded.schema() == plan.schema()
    assert loaded.count_cells() == plan.count_cells() == N // 4
    assert text.count('"operator":"=="') == 1
    old = text.replace('"operator":"=="', '"operator":"<"')
    assert "cell_column('label')" in _refused(lambda: from_json(old))
