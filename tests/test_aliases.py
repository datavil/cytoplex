"""Task 7.11: short aliases of the most-typed names.

An alias is a thin delegate: it takes the original's exact parameters and builds the
same plan, which shows the full name everywhere (``repr``, ``explain()``, plan JSON,
error messages). These tests fail if an alias's signature drifts from its original's
(at run time and in the stub), if its plan or its result differs, or if the full name
stops being the one printed. The static typing checks are in
``tests/typing/aliases.py``.
"""

import ast
import inspect
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cytoplex
import polars as pl
import pytest
from cytoplex import _cytoplex
from test_chain import _store  # pyright: ignore[reportPrivateUsage]
from test_deseq2 import _write  # pyright: ignore[reportPrivateUsage]
from test_docs_site import _script  # pyright: ignore[reportPrivateUsage]

# (owner, alias, original): owner is the class name, or "" for a module function.
ALIASES = [
    ("", "cell_col", "cell_column"),
    ("", "feature_col", "feature_column"),
    ("Atlas", "agg", "aggregate"),
    ("Atlas", "hvg", "highly_variable_genes"),
]


@pytest.fixture
def store(tmp_path: Path) -> Path:
    return _store(tmp_path)


def _sums(atlas: _cytoplex.Atlas) -> list[list[float]]:
    """The run's matrix as nested lists (a copy), to compare two runs exactly."""
    pytest.importorskip("anndata")
    adata: Any = atlas.to_anndata()
    return adata.X.toarray().tolist()


def _runtime(owner: str, name: str) -> Callable[..., object]:
    if owner:
        return getattr(getattr(_cytoplex, owner), name)
    return getattr(cytoplex, name)


def _stub_functions() -> dict[tuple[str, str], list[ast.FunctionDef]]:
    stub = Path(_cytoplex.__file__).with_name("_cytoplex.pyi")
    tree = ast.parse(stub.read_text(encoding="utf-8"))
    found: dict[tuple[str, str], list[ast.FunctionDef]] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            found.setdefault(("", node.name), []).append(node)
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    found.setdefault((node.name, item.name), []).append(item)
    return found


def _stub_signature(definitions: list[ast.FunctionDef]) -> list[str]:
    """Each overload's arguments, defaults and return type, docstring left out."""
    return [
        ast.unparse(definition.args)
        + " -> "
        + (ast.unparse(definition.returns) if definition.returns else "")
        + " "
        + ",".join(ast.unparse(decorator) for decorator in definition.decorator_list)
        for definition in definitions
    ]


@pytest.mark.parametrize(("owner", "alias", "original"), ALIASES)
def test_runtime_signature_is_the_originals(
    owner: str, alias: str, original: str
) -> None:
    assert inspect.signature(_runtime(owner, alias)) == inspect.signature(
        _runtime(owner, original)
    )


@pytest.mark.parametrize(("owner", "alias", "original"), ALIASES)
def test_stub_signature_is_the_originals(owner: str, alias: str, original: str) -> None:
    stubs = _stub_functions()
    assert _stub_signature(stubs[(owner, alias)]) == _stub_signature(
        stubs[(owner, original)]
    )


@pytest.mark.parametrize(("owner", "alias", "original"), ALIASES)
def test_docstring_names_the_original(owner: str, alias: str, original: str) -> None:
    docstring = _runtime(owner, alias).__doc__
    assert docstring is not None
    full = f"{owner}.{original}" if owner else original
    assert docstring.startswith(f"Alias of ``{full}``")
    assert ">>> " in docstring


def test_module_aliases_are_exported_next_to_the_originals() -> None:
    # `__all__` is sorted (ruff RUF022), which puts each alias just before its original.
    names = cytoplex.__all__
    assert names.index("cell_col") + 1 == names.index("cell_column")
    assert names.index("feature_col") + 1 == names.index("feature_column")


def test_llms_txt_lists_each_alias_right_after_its_original() -> None:
    root = Path(__file__).parents[1]
    for file in ("llms.txt", "llms-full.txt"):
        headings = [
            line.removeprefix("### ")
            for line in (root / file).read_text(encoding="utf-8").splitlines()
            if line.startswith("### ")
        ]
        for owner, alias, original in ALIASES:
            full = f"{owner}.{original}" if owner else original
            short = f"{owner}.{alias}" if owner else alias
            assert headings.index(short) == headings.index(full) + 1, (file, short)


def test_column_aliases_build_the_same_expression() -> None:
    assert repr(cytoplex.cell_col("n_features") > 200) == repr(
        cytoplex.cell_column("n_features") > 200
    )
    assert repr(cytoplex.cell_col("n_features")) == "cell_column('n_features')"
    assert repr(cytoplex.feature_col("symbol")) == "feature_column('symbol')"
    assert type(cytoplex.cell_col("a")) is type(cytoplex.cell_column("a"))
    assert type(cytoplex.feature_col("a")) is type(cytoplex.feature_column("a"))


def test_column_aliases_give_the_same_plan_and_result(store: Path) -> None:
    atlas = _cytoplex.scan(store)
    by_alias = atlas.filter(cytoplex.feature_col("symbol") != "CD4").filter(
        cytoplex.cell_col("cell_id") != "AAAG-1"
    )
    by_name = atlas.filter(cytoplex.feature_column("symbol") != "CD4").filter(
        cytoplex.cell_column("cell_id") != "AAAG-1"
    )
    assert by_alias.to_json() == by_name.to_json()
    assert 'cell_col"' not in by_alias.to_json()
    assert str(by_alias.explain()) == str(by_name.explain())
    assert by_alias.features.to_polars().equals(by_name.features.to_polars())
    assert by_alias.cells.to_polars().equals(by_name.cells.to_polars())


@pytest.mark.parametrize(
    "arguments",
    [
        {"layer": "counts", "n_top_genes": 2},
        {"layer": "counts", "flavor": "cell_ranger"},
        {"layer": "counts", "flavor": "seurat", "n_top_genes": 1},
    ],
)
def test_hvg_gives_the_same_plan_and_result(
    store: Path, arguments: dict[str, object]
) -> None:
    atlas = _cytoplex.scan(store)
    by_alias = atlas.hvg(**arguments)  # pyright: ignore[reportArgumentType]
    by_name = atlas.highly_variable_genes(**arguments)  # pyright: ignore[reportArgumentType]
    assert by_alias.to_json() == by_name.to_json()
    assert str(by_alias) == str(by_name)
    assert str(by_alias).startswith("HIGHLY_VARIABLE_GENES ")
    assert '"hvg"' not in by_alias.to_json()
    first: pl.DataFrame = by_alias.features.to_polars()
    second: pl.DataFrame = by_name.features.to_polars()
    assert "highly_variable" in first.columns
    assert first.equals(second)


def test_hvg_follows_the_chain_layer(store: Path) -> None:
    atlas = (
        _cytoplex.scan(store).with_default_layer("counts").normalize_total(1e4).log1p()
    )
    assert atlas.hvg().to_json() == atlas.highly_variable_genes().to_json()


def test_hvg_errors_name_the_full_method(store: Path) -> None:
    atlas = _cytoplex.scan(store)
    with pytest.raises(cytoplex.PlanError) as raised:
        atlas.hvg(layer="counts", n_top_genes=0)
    assert raised.value.code == "CP-E215"
    assert "highly_variable_genes" in str(raised.value)
    with pytest.raises(cytoplex.PlanError) as raised:
        atlas.hvg(layer="counts", flavor="pearson")  # pyright: ignore[reportArgumentType]
    assert raised.value.code == "CP-E215"
    with pytest.raises(TypeError):
        atlas.hvg("counts")  # type: ignore[misc]  # pyright: ignore[reportCallIssue]


@pytest.mark.parametrize(
    "arguments",
    [
        {"by": "cell_id", "layer": "counts"},
        {"by": ["cell_id"], "layer": "counts", "how": "mean"},
    ],
)
def test_agg_gives_the_same_plan_and_result(
    store: Path, arguments: dict[str, object]
) -> None:
    atlas = _cytoplex.scan(store)
    by_alias = atlas.agg(**arguments)  # pyright: ignore[reportArgumentType]
    by_name = atlas.aggregate(**arguments)  # pyright: ignore[reportArgumentType]
    assert by_alias.to_json() == by_name.to_json()
    assert str(by_alias) == str(by_name)
    assert str(by_alias).startswith("AGGREGATE ")
    assert '"agg"' not in by_alias.to_json()
    assert by_alias.cells.to_polars().equals(by_name.cells.to_polars())
    assert _sums(by_alias) == _sums(by_name)


def test_agg_by_several_columns_gives_the_same_plan_and_result(tmp_path: Path) -> None:
    _write(tmp_path, 2, 3)
    atlas = _cytoplex.scan(tmp_path / "cells.cpx")
    by = ["cell_type", "donor", "condition"]
    by_alias = atlas.agg(by, layer="counts", how="mean")
    by_name = atlas.aggregate(by, layer="counts", how="mean")
    assert by_alias.to_json() == by_name.to_json()
    assert str(by_alias.explain()) == str(by_name.explain())
    cells = by_alias.cells.to_polars()
    assert cells.columns == ["cell_id", *by, "n_cells"]
    assert cells.equals(by_name.cells.to_polars())
    assert _sums(by_alias) == _sums(by_name)


def test_agg_errors_name_the_full_method(store: Path) -> None:
    atlas = _cytoplex.scan(store)
    with pytest.raises(cytoplex.PlanError) as raised:
        atlas.agg("cell_id", layer="counts", how="median")  # pyright: ignore[reportArgumentType]
    assert raised.value.code == "CP-E215"
    assert "aggregate" in str(raised.value)
    assert "agg(" not in str(raised.value)
    with pytest.raises(cytoplex.ResolutionError) as resolution:
        atlas.agg("cell_type", layer="counts")
    assert resolution.value.code == "CP-E210"
    with pytest.raises(TypeError):
        atlas.agg("cell_id", "counts")  # type: ignore[misc]  # pyright: ignore[reportCallIssue]


@pytest.mark.parametrize(
    ("entries", "expected"),
    [
        # An alias sorted before its original moves right after it.
        ([("b", "a"), ("a", None), ("z", None)], ["a", "b", "z"]),
        # An alias of an alias and a self-reference keep their place, never dropped.
        ([("c", "b"), ("b", "a"), ("a", None), ("z", "z")], ["c", "a", "b", "z"]),
        # An original listed twice gets its alias once.
        ([("a", None), ("a", None), ("b", "a")], ["a", "b", "a"]),
        # An original outside the list: the alias stays where it is.
        ([("b", "elsewhere"), ("a", None)], ["b", "a"]),
    ],
)
def test_llms_txt_reorder_keeps_every_entry(
    entries: list[tuple[str, str | None]], expected: list[str]
) -> None:
    llms_txt = _script("llms_txt")
    given = [
        llms_txt.Entry(name, (), f"Alias of ``{target}``: x." if target else "Summary.")
        for name, target in entries
    ]
    ordered = llms_txt._aliases_after_originals(given)
    assert [entry.name for entry in ordered] == expected
