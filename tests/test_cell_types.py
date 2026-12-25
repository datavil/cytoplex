"""Cell types from CellTypist models against celltypist's ``annotate`` (issue #38, plan
task 6.27).

What it does: compare ``annotate_cell_types`` with celltypist on pbmc3k, with two of its
published models and with models of awkward shapes, with and without majority voting; check
that a model file is read without running anything in it (:data:`_ATTACKS`, and files
changed at random); and that threads, the plan's JSON, a sink and the way the genes were
filtered change nothing.
"""

# celltypist, scanpy, pandas and scipy ship without complete type information; strict
# pyright cannot see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import contextlib
import json
import os
import pickle
import struct
import tempfile
import time
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import pandas as pd
import polars as pl
import pytest
from cytoplex import _cytoplex
from cytoplex.qc import cells_detected
from fixtures.celltypist_models import ModelName, fetch_model, model_bytes

pytest.importorskip("scanpy")
# It makes its folder when it is imported.
os.environ.setdefault("CELLTYPIST_FOLDER", tempfile.mkdtemp(prefix="celltypist-"))
celltypist = pytest.importorskip("celltypist")

import scanpy as sc
from anndata import AnnData
from fixtures.interop import to_anndata
from fixtures.registry import load_fixture
from parity import tolerance
from parity.side_by_side import assert_close
from scipy.sparse import csr_matrix

PUBLISHED: tuple[ModelName, ...] = ("Immune_All_Low", "Healthy_COVID19_PBMC")


@pytest.fixture(scope="module")
def pbmc(tmp_path_factory: pytest.TempPathFactory) -> tuple[Any, Path]:
    """pbmc3k log-normalized by scanpy, with clusters of about 20 cells, and its store,
    whose features are Ensembl IDs with symbols (91 of them of several features)."""
    adata: Any = to_anndata(load_fixture("pbmc3k"))
    sc.pp.normalize_total(adata, target_sum=1e4)
    sc.pp.log1p(adata)
    rng = np.random.default_rng(0)
    # Cells by their highest marker, split at random: neither pure nor random groups.
    markers = [
        np.asarray(
            adata.X[:, np.asarray(adata.var["symbol"] == symbol)].sum(axis=1)
        ).ravel()
        for symbol in ("CD79A", "LYZ", "NKG7", "CD3D")
    ]
    kind = np.argmax([*markers, np.full(adata.n_obs, 0.1)], axis=0)
    groups = kind * 100 + rng.integers(0, 20, adata.n_obs)
    adata.obs["groups"] = pd.Categorical([f"g{group}" for group in groups])
    folder = tmp_path_factory.mktemp("cell_types")
    adata.write_h5ad(folder / "pbmc.h5ad")
    cytoplex.convert(folder / "pbmc.h5ad", folder / "pbmc.cpx", layer="log1p")
    adata.var_names = [str(symbol) for symbol in pd.DataFrame(adata.var)["symbol"]]
    adata.var_names_make_unique()
    return adata, folder / "pbmc.cpx"


def _scan(store: Path) -> _cytoplex.Atlas:
    return cytoplex.scan(store).with_default_layer("log1p")


def _annotate(adata: Any, model: Path, **args: Any) -> Any:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # scikit-learn's, of a model of another version
        return celltypist.annotate(adata.copy(), model=str(model), **args)


def _assert_numbers(cells: pl.DataFrame, expected: Any, *, decision: bool) -> None:
    assert cells.columns[-expected.shape[1] :] == [str(name) for name in expected]
    kind = "decisions" if decision else "probabilities"
    assert_close(
        cells.select(expected.columns).to_numpy(),
        expected.to_numpy(),
        relative=tolerance("cell_types.decisions") if decision else 0.0,
        absolute=tolerance(
            "cell_types.decisions_near_zero" if decision else f"cell_types.{kind}"
        ),
    )


def _labels(cells: pl.DataFrame, name: str) -> list[str]:
    return cells[name].cast(pl.String).to_list()


@pytest.mark.parametrize("name", PUBLISHED)
@pytest.mark.parametrize("min_probability", [None, 0.5, 0.05])
def test_published_models_equal_celltypist(
    pbmc: tuple[Any, Path], name: ModelName, min_probability: float | None
) -> None:
    """The plan task's check: labels and probabilities, with and without the vote."""
    adata, store = pbmc
    model = fetch_model(name)
    args: dict[str, Any] = (
        {}
        if min_probability is None
        else {"mode": "prob match", "p_thres": min_probability}
    )
    expected = _annotate(
        adata,
        model,
        majority_voting=True,
        over_clustering="groups",
        min_prop=0.4,
        **args,
    )
    atlas = _scan(store)
    alone = atlas.annotate_cell_types(
        model, by="symbol", min_probability=min_probability, scores="probability"
    ).cells.to_polars()
    voted = atlas.annotate_cell_types(
        model,
        by="symbol",
        min_probability=min_probability,
        clusters="groups",
        min_proportion=0.4,
        scores="decision",
    ).cells.to_polars()
    labels = expected.predicted_labels
    for cells in (alone, voted):
        assert _labels(cells, "predicted_labels") == list(labels["predicted_labels"])
        assert_close(
            cells["conf_score"].to_numpy(),
            expected.probability_matrix.max(axis=1).to_numpy(),
            absolute=tolerance("cell_types.probabilities"),
        )
    assert "majority_voting" not in alone.columns
    votes = _labels(voted, "majority_voting")
    assert votes == list(labels["majority_voting"])
    assert "Heterogeneous" in votes and len(set(votes)) > 3
    _assert_numbers(alone, expected.probability_matrix, decision=False)
    _assert_numbers(voted, expected.decision_matrix, decision=True)


def _own_names(adata: Any) -> list[str]:
    """The genes whose name is their symbol: no ``TBCE-1`` that anndata made up for the
    second feature of a symbol, which the store does not have."""
    symbols = pd.DataFrame(adata.var)["symbol"].astype(str)
    known = set(symbols)
    return [name for name in adata.var_names if name in known]


def _small(adata: Any, n_types: int, seed: int) -> dict[str, Any]:
    """The parts of a model of random numbers over some genes and some others."""
    rng = np.random.default_rng(seed)
    genes = [str(gene) for gene in rng.choice(_own_names(adata), 300, replace=False)]
    genes += ["CD79A", "MALAT1", "absent 1", "absent 2"]
    genes = list(dict.fromkeys(genes))
    n_scores = 1 if n_types == 2 else n_types
    return {
        "cell_types": [f"type {index:02} é" for index in range(n_types)],
        "features": genes,
        "coefficients": rng.normal(size=(n_scores, len(genes))),
        "intercepts": rng.normal(size=n_scores),
        # A tiny deviation makes values above the 10 they are cut at.
        "scales": rng.uniform(0.01, 1, len(genes)),
        "means": rng.uniform(0, 1, len(genes)),
    }


@pytest.mark.parametrize(
    ("n_types", "changes"),
    [
        (2, {}),
        (3, {"protocol": 3, "order": "F"}),
        (7, {"protocol": 5, "dtype": "U"}),
        (4, {"protocol": 5, "order": "F", "means": None}),
    ],
)
def test_models_of_every_shape_equal_celltypist(
    pbmc: tuple[Any, Path], tmp_path: Path, n_types: int, changes: dict[str, Any]
) -> None:
    """Two types, no means, arrays by column, text arrays, pickle protocols 3 to 5."""
    adata, store = pbmc
    model = tmp_path / "model.pkl"
    model.write_bytes(model_bytes(**{**_small(adata, n_types, n_types), **changes}))
    if changes.get("means", 0) is None:  # which celltypist needs a dense matrix for
        adata = AnnData(adata.X.toarray(), obs=adata.obs, var=adata.var)
    expected = _annotate(adata, model, majority_voting=True, over_clustering="groups")
    cells = (
        _scan(store)
        .annotate_cell_types(model, by="symbol", clusters="groups", scores="decision")
        .cells.to_polars()
    )
    _assert_numbers(cells, expected.decision_matrix, decision=True)
    for name in ("predicted_labels", "majority_voting"):
        assert _labels(cells, name) == list(expected.predicted_labels[name])


def test_a_model_celltypist_trained(pbmc: tuple[Any, Path], tmp_path: Path) -> None:
    """Written by celltypist and the installed scikit-learn, whatever they put into it."""
    adata, store = pbmc
    own = adata[:, _own_names(adata)]
    some = own[:, np.asarray(own.X.sum(axis=0)).ravel() > 200].copy()
    labels = np.where(np.asarray(some[:, "CST3"].X.todense()).ravel() > 1, "M", "L")
    labels[np.asarray(some[:, "CD79A"].X.todense()).ravel() > 1] = "B"
    trained = celltypist.train(
        some, labels=labels, use_SGD=True, max_iter=20, check_expression=False
    )
    trained.write(str(tmp_path / "trained.pkl"))
    expected = _annotate(adata, tmp_path / "trained.pkl")
    cells = (
        _scan(store)
        .annotate_cell_types(tmp_path / "trained.pkl", by="symbol", scores="decision")
        .cells.to_polars()
    )
    _assert_numbers(cells, expected.decision_matrix, decision=True)
    assert _labels(cells, "predicted_labels") == list(
        expected.predicted_labels["predicted_labels"]
    )


def test_threads_json_filters_and_sinks(pbmc: tuple[Any, Path], tmp_path: Path) -> None:
    adata, store = pbmc
    model = fetch_model("Immune_All_Low")
    args: dict[str, Any] = {"by": "symbol", "clusters": "groups", "scores": "decision"}
    plan = _scan(store).filter(cells_detected() >= 30)
    atlas = plan.annotate_cell_types(model, prefix="ct_", **args)
    expected = atlas.cells.to_polars(threads=1)
    assert atlas.cells.to_polars(threads=8).equals(expected)
    again = cytoplex.from_json(atlas.to_json())
    assert again.to_json() == atlas.to_json()
    assert again.cells.to_polars().equals(expected)
    # celltypist on the genes that are left: the model's other genes do not count.
    kept = np.asarray((adata.X > 0).sum(axis=0)).ravel() >= 30
    filtered = adata[:, kept].copy()
    filtered.var_names = [str(symbol) for symbol in filtered.var["symbol"]]
    filtered.var_names_make_unique()
    reference = _annotate(filtered, model)
    assert _labels(expected, "ct_predicted_labels") == list(
        reference.predicted_labels["predicted_labels"]
    )
    numbers = expected.rename(lambda name: name.removeprefix("ct_"))
    _assert_numbers(numbers, reference.decision_matrix, decision=True)
    # Stores keep the columns; the h5ad's names have the "/" of "CD8a/a".
    atlas.sink_zarr(tmp_path / "out.cpx")
    stored = cytoplex.scan(tmp_path / "out.cpx").cells.to_polars()
    assert stored.equals(expected)
    # A filter and a vote on the plan's own columns.
    later = atlas.filter(cytoplex.cell_column("ct_conf_score") > 0.9)
    assert later.count_cells() == int((expected["ct_conf_score"] > 0.9).sum())
    own = atlas.annotate_cell_types(model, by="symbol", clusters="ct_predicted_labels")
    cells = own.cells.to_polars()
    assert _labels(cells, "majority_voting") == _labels(cells, "predicted_labels")


def test_an_h5ad_keeps_the_labels(pbmc: tuple[Any, Path], tmp_path: Path) -> None:
    model = tmp_path / "model.pkl"
    model.write_bytes(model_bytes(**_small(pbmc[0], 3, 1)))
    atlas = _scan(pbmc[1]).annotate_cell_types(model, by="symbol", clusters="groups")
    atlas.sink_h5ad(tmp_path / "out.h5ad")
    adata = sc.read_h5ad(tmp_path / "out.h5ad")
    cells = atlas.cells.to_polars()
    for name in ("predicted_labels", "majority_voting"):
        assert list(adata.obs[name].astype(str)) == _labels(cells, name)


# -- Files that are no plain model. -------------------------------------------------------

_HEADER = b"\x80\x04"


def _text(text: str) -> bytes:
    return b"\x8c" + bytes([len(text)]) + text.encode()


def _global(module: str, name: str) -> bytes:
    return _text(module) + _text(name) + b"\x93"


class _Calls:
    """Pickles as a call, as an attacker writes one."""

    def __init__(self, function: Callable[..., object], *arguments: object) -> None:
        self.call = (function, arguments)

    def __reduce__(self) -> tuple[Callable[..., object], tuple[object, ...]]:
        return self.call


def _attacks(mark: Path) -> dict[str, bytes]:
    """Files that make ``mark`` when Python loads them, or that ask for what a model does
    not need."""
    make = f"open({str(mark)!r}, 'w').close()"
    good = _good()
    touch = _global("os", "mkdir") + _text(str(mark)) + b"\x85R"
    old = b"cos\nmkdir\n(X" + struct.pack("<I", len(str(mark))) + str(mark).encode()
    return {
        "call": pickle.dumps(_Calls(exec, make)),
        "in a model": pickle.dumps(
            {"Model": _Calls(exec, make), "Scaler_": 1, "description": 1}
        ),
        "protocol 0": pickle.dumps(_Calls(exec, make), protocol=0),
        "protocol 2": pickle.dumps(_Calls(exec, make), protocol=2),
        "before a model": _HEADER + touch + b"0" + good[2:],
        "after a model": good[:-1] + touch + b"0.",
        "inside a model": good[:-1] + _text("x") + touch + b"s.",
        "INST": b"\x80\x02(X"
        + struct.pack("<I", len(make))
        + make.encode()
        + b"ibuiltins\nexec\n.",
        "OBJ": b"\x80\x02(cbuiltins\nexec\nX"
        + struct.pack("<I", len(make))
        + make.encode()
        + b"o.",
        "GLOBAL": b"\x80\x02" + old + b"tR.",
        "NEWOBJ": _HEADER + _global("os", "mkdir") + _text(str(mark)) + b"\x85\x81.",
        "NEWOBJ_EX": _HEADER + _global("os", "mkdir") + b")}\x92.",
        "extension registry": _HEADER + b"\x82\x01)R.",
        "persistent id": _HEADER + _text("x") + b"Q.",
        "a name with dots": _HEADER + _global("numpy", "f2py.os.system") + b".",
        "numpy's other loaders": _HEADER + _global("numpy", "load") + b".",
        "getattr": _HEADER + _global("builtins", "getattr") + b".",
        "an estimator called": _HEADER
        + _global("sklearn.linear_model._logistic", "LogisticRegression")
        + b")R.",
    }


def _good() -> bytes:
    return model_bytes(["A", "B"], ["CD79A", "LYZ"], [[1.0, -2.0]], [0.5])


@pytest.mark.parametrize("case", range(18))
def test_a_file_that_runs_code_is_refused(
    pbmc: tuple[Any, Path], tmp_path: Path, case: int
) -> None:
    mark = tmp_path / "it ran"
    attacks = _attacks(mark)
    assert len(attacks) == 18
    name = list(attacks)[case]
    model = tmp_path / "model.pkl"
    model.write_bytes(attacks[name])
    with pytest.raises(cytoplex.PlanError, match="CP-E215") as raised:
        _scan(pbmc[1]).annotate_cell_types(model, by="symbol")
    print(raised.value)
    assert not mark.exists()
    if case in (0, 2, 3, 4, 6, 7, 8, 9):
        # The file is no dud: Python's own loader runs it.
        # What is left of some files after the call is no pickle.
        with contextlib.suppress(Exception):
            pickle.loads(attacks[name])
        assert mark.exists(), name


def test_changed_files_never_crash(pbmc: tuple[Any, Path], tmp_path: Path) -> None:
    """Cut anywhere, and with bytes changed at random: refused or read, never a crash."""
    atlas = _scan(pbmc[1])
    model = tmp_path / "model.pkl"
    rng = np.random.default_rng(0)
    n_read = 0

    def check(content: bytes) -> None:
        nonlocal n_read
        model.write_bytes(content)
        try:
            atlas.annotate_cell_types(model, by="symbol", scores="decision")
            n_read += 1
        except (cytoplex.PlanError, cytoplex.ResolutionError) as error:
            assert error.code in ("CP-E215", "CP-E210")

    for protocol in (3, 4, 5):
        good = model_bytes(
            ["A", "B"], ["CD79A", "LYZ"], [[1.0, -2.0]], [0.5], protocol=protocol
        )
        for end in range(len(good)):
            check(good[:end])
        assert n_read == 0
    good = _good()
    for _ in range(3000):
        content = bytearray(good)
        for position in rng.integers(0, len(good), rng.integers(1, 4)):
            content[position] = rng.integers(0, 256)
        check(bytes(content))
    assert 0 < n_read < 3000


def _cycle() -> bytes:
    """A dict that is its own model."""
    return _HEADER + b"}\x94" + _text("Model") + b"h\x00s."


@pytest.mark.parametrize(
    ("message", "content"),
    [
        ("ends in the middle", b"\x80\x04\x8e" + b"\xff" * 8),
        ("ends in the middle", b"\x80\x04X\xff\xff\xff\xffabc"),
        ("an item it does not have", b"\x80\x04h\x05."),
        ("an item it does not have", b"\x80\x04u."),
        ("not of the class", _cycle()),
        ("not a pickle file", b"PK\x03\x04"),
        ("not a pickle file", b""),
        ("a list, not a dict", b"\x80\x04" + b"]\x94h\x00a."),
        ("no 'Model'", pickle.dumps({"model": 1})),
        ("left over", b"\x80\x04NN."),
    ],
)
def test_other_broken_files(
    pbmc: tuple[Any, Path], tmp_path: Path, message: str, content: bytes
) -> None:
    model = tmp_path / "model.pkl"
    model.write_bytes(content)
    with pytest.raises(cytoplex.PlanError, match=message):
        _scan(pbmc[1]).annotate_cell_types(model, by="symbol")


def _filled(coefficients: bytes, classes: bytes) -> bytes:
    """A model whose arrays are these pickled parts, after ``_reconstruct`` and ``dtype``."""
    estimator = (
        _global("sklearn.linear_model._logistic", "LogisticRegression") + b")\x81"
    )
    scaler = _global("sklearn.preprocessing._data", "StandardScaler") + b")\x81}b"
    return (
        _HEADER
        + b"}("
        + _text("Model")
        + estimator
        + b"}("
        + _text("classes_")
        + classes
        + _text("features")
        + _array("|", "O8", b"K\x02\x85", b"](" + _text("CD79A") + _text("LYZ") + b"e")
        + _text("coef_")
        + coefficients
        + b"ub"
        + _text("Scaler_")
        + scaler
        + b"u."
    )


def _array(
    order: str, code: str, shape: bytes, data: bytes, *, by: bytes = b"\x89"
) -> bytes:
    make = _global("numpy._core.multiarray", "_reconstruct")
    make += _global("numpy", "ndarray") + b"K\x00\x85C\x01b\x87R"
    dtype = (
        _global("numpy", "dtype") + _text(code) + b"\x89\x88\x87R(K\x03" + _text(order)
    )
    dtype += b"NNNJ\xff\xff\xff\xffJ\xff\xff\xff\xffK\x00tb"
    return make + b"(K\x01" + shape + dtype + by + data + b"tb"


@pytest.mark.parametrize("case", ["one long text many times", "no columns", "marks"])
def test_small_files_stay_small(
    pbmc: tuple[Any, Path], tmp_path: Path, case: str
) -> None:
    """Files that would take hundreds of GB, or years: refused at once."""
    two = _array("|", "O8", b"K\x02\x85", b"](" + _text("A") + _text("B") + b"e")
    empty = _array(
        "<",
        "f8",
        b"\x8a\x08" + (1 << 60).to_bytes(8, "little") + b"K\x00\x86",
        b"C\x00",
        by=b"\x88",
    )
    if case == "no columns":
        message, content = "'coef_' has the shape", _filled(empty, two)
    elif case == "marks":
        message, content = "more parts", _HEADER + b"(" * 5_000_000
    else:
        long = b"X" + struct.pack("<I", 1 << 20) + b"a" * (1 << 20) + b"q\x07"
        count = 1_000_000
        many = _array(
            "|",
            "O8",
            b"J" + struct.pack("<i", count) + b"\x85",
            b"](" + long + b"h\x07" * (count - 1) + b"e",
        )
        message, content = "'classes_' holds .* twice", _filled(empty, many)
    model = tmp_path / "model.pkl"
    model.write_bytes(content)
    start = time.perf_counter()
    with pytest.raises(cytoplex.PlanError, match=message):
        _scan(pbmc[1]).annotate_cell_types(model, by="symbol")
    assert time.perf_counter() - start < 10


def test_the_next_feature_of_a_symbol_counts(tmp_path: Path) -> None:
    """As in celltypist on the filtered data: a filter on the data drops the first feature
    of the symbol ``D``, and the second one has the name."""
    counts = np.array([[0, 5, 1], [0, 0, 2], [0, 1, 3]], dtype=np.float32)
    var = pd.DataFrame({"symbol": ["D", "D", "E"]}, index=["E1", "E2", "E3"])
    adata = AnnData(
        csr_matrix(counts), obs=pd.DataFrame(index=["a", "b", "c"]), var=var
    )
    adata.write_h5ad(tmp_path / "d.h5ad")
    cytoplex.convert(tmp_path / "d.h5ad", tmp_path / "d.cpx", layer="log1p")
    model = tmp_path / "model.pkl"
    model.write_bytes(model_bytes(["A", "B"], ["D", "E"], [[1.0, 0.0]], [-2.0]))
    atlas = _scan(tmp_path / "d.cpx")

    def labels(plan: _cytoplex.Atlas) -> list[str]:
        cells = plan.annotate_cell_types(model, by="symbol").cells.to_polars()
        return _labels(cells, "predicted_labels")

    assert labels(atlas) == ["A", "A", "A"]
    assert labels(atlas.select_features(["E2", "E3"])) == ["B", "A", "A"]
    dropped = atlas.filter(cells_detected() >= 1)
    assert labels(dropped) == ["B", "A", "A"]
    again = cytoplex.from_json(
        dropped.annotate_cell_types(model, by="symbol").to_json()
    )
    assert _labels(again.cells.to_polars(), "predicted_labels") == ["B", "A", "A"]
    # A plan's text that names a feature the store does not have.
    content = json.loads(atlas.annotate_cell_types(model, by="symbol").to_json())
    content["nodes"][-1]["step"]["model"]["features"] = ["E1", "E9"]
    with pytest.raises(cytoplex.CytoplexError, match="does not have"):
        cytoplex.from_json(json.dumps(content))


@pytest.mark.parametrize(
    ("message", "changes"),
    [
        ("shape", {"coefficients": [[1.0, 2.0, 3.0]]}),
        ("shape", {"coefficients": [[1.0, 2.0], [1.0, 2.0]]}),
        ("shape", {"scales": [1.0]}),
        ("not positive", {"scales": [1.0, 0.0]}),
        ("nan|NaN", {"coefficients": [[1.0, float("nan")]]}),
        ("inf", {"intercepts": [float("inf")]}),
        ("twice", {"features": ["CD79A", "CD79A"]}),
        ("twice", {"cell_types": ["A", "A"]}),
        ("fewer than two", {"cell_types": ["A"]}),
        ("text only", {"features": ["CD79A", 1]}),
        ("none of its 2 genes", {"features": ["x", "y"]}),
    ],
)
def test_models_that_do_not_fit_are_refused(
    pbmc: tuple[Any, Path], tmp_path: Path, message: str, changes: dict[str, Any]
) -> None:
    parts: dict[str, Any] = {
        "cell_types": ["A", "B"],
        "features": ["CD79A", "LYZ"],
        "coefficients": [[1.0, -2.0]],
        "intercepts": [0.5],
    }
    model = tmp_path / "model.pkl"
    model.write_bytes(model_bytes(**{**parts, **changes}))
    with pytest.raises(cytoplex.PlanError, match=message) as raised:
        _scan(pbmc[1]).annotate_cell_types(model, by="symbol")
    print(raised.value)


def test_arguments_and_layers_are_checked(
    pbmc: tuple[Any, Path], tmp_path: Path
) -> None:
    atlas = _scan(pbmc[1])
    model = tmp_path / "model.pkl"
    model.write_bytes(_good())
    annotate = atlas.annotate_cell_types
    calls: list[tuple[str, Callable[[], object]]] = [
        ("cannot be read", lambda: annotate(tmp_path / "absent.pkl")),
        ("folder", lambda: annotate(tmp_path)),
        ("by='symbol'", lambda: annotate(model)),
        ("by takes one of", lambda: annotate(model, by="name")),  # pyright: ignore[reportArgumentType]
        ("as scores", lambda: annotate(model, by="symbol", scores="both")),  # pyright: ignore[reportArgumentType]
        ("min_proportion", lambda: annotate(model, by="symbol", min_proportion=0.5)),
        ("from 0 to 1", lambda: annotate(model, by="symbol", min_probability=2)),
        ("CP-E210", lambda: annotate(model, by="symbol", clusters="none")),
        ("CP-E109", lambda: annotate(model, by="symbol", layer="none")),
        ("without ':'", lambda: annotate(model, by="symbol", prefix="a:")),
    ]
    for message, call in calls:
        with pytest.raises(cytoplex.CytoplexError) as raised:
            call()
        assert message in str(raised.value), message
    clash = tmp_path / "clash.pkl"
    clash.write_bytes(model_bytes(["A", "conf_score"], ["LYZ"], [[1.0]], [0.0]))
    with pytest.raises(cytoplex.PlanError, match="name of another column"):
        annotate(clash, by="symbol", scores="decision")
    # Values no log1p of normalized counts has, below and above, before any label.
    for scaled in (atlas.scale(), atlas.scale(zero_center=False)):
        with pytest.raises(cytoplex.PlanError, match="10,000 per cell"):
            scaled.annotate_cell_types(model, by="symbol").pull("predicted_labels")
    # The model's genes gone when the plan runs, and a cell without a cluster.
    gone = atlas.filter(cells_detected() > 2699)
    with pytest.raises(cytoplex.PlanError, match="dropped every one of its genes"):
        gone.annotate_cell_types(model, by="symbol").pull("conf_score")
    groups = atlas.select("groups").with_columns(pl.col("groups").cast(pl.String))
    holes = atlas.join_cells(groups[1:].rename({"groups": "holes"}), on="cell_id")
    with pytest.raises(cytoplex.PlanError, match="has no cluster") as raised:
        holes.annotate_cell_types(model, by="symbol", clusters="holes").pull(
            "majority_voting"
        )
    assert groups["cell_id"][0] in str(raised.value)


def test_without_cells_and_twice(pbmc: tuple[Any, Path], tmp_path: Path) -> None:
    model = fetch_model("Healthy_COVID19_PBMC")
    args: dict[str, Any] = {"by": "symbol", "clusters": "groups"}
    empty = _scan(pbmc[1]).filter(cytoplex.qc.total_counts() < 0)
    cells = empty.annotate_cell_types(model, **args).cells.to_polars()
    assert cells.height == 0 and "majority_voting" in cells.columns
    # Annotated twice, the later columns replace the earlier ones.
    atlas = _scan(pbmc[1]).annotate_cell_types(model, **args)
    twice = atlas.annotate_cell_types(fetch_model("Immune_All_Low"), by="symbol")
    alone = _scan(pbmc[1]).annotate_cell_types(
        fetch_model("Immune_All_Low"), by="symbol"
    )
    assert twice.cells.to_polars().columns == atlas.cells.to_polars().columns
    assert twice.pull("predicted_labels").equals(alone.pull("predicted_labels"))
