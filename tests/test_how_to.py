"""The how-to page (``docs/guide/how-to.md``) runs as written and shows what it prints.

A reader pastes "Start here" once and then any one card, so each card runs on its own
after the setup, in a copy of the setup's names. The ``text`` box under a snippet must be
the repr of the snippet's last expression, as a notebook shows it, character for
character. To correct a box, copy the text from the failure
(``pytest -vv``).
"""

import ast
import re
from collections.abc import Iterator
from pathlib import Path
from typing import Any, NamedTuple

import polars as pl
import pytest

pytest.importorskip("anndata")

PAGE = Path(__file__).resolve().parents[1] / "docs" / "guide" / "how-to.md"

# A python fence, and the text fence right under it if there is one.
_SNIPPET = re.compile(
    r"^(?P<indent> *)```python\n(?P<code>.*?)^(?P=indent)```\n"
    r"(?:\n(?P=indent)```text\n(?P<output>.*?)^(?P=indent)```\n)?",
    re.DOTALL | re.MULTILINE,
)
# The cards that show no output: they end in an assignment.
_SILENT = {"Open 10x data"}


class Snippet(NamedTuple):
    code: str
    output: str | None


def _dedent(text: str, indent: str) -> str:
    return "\n".join(line.removeprefix(indent) for line in text.splitlines())


def _snippets(text: str) -> list[Snippet]:
    return [
        Snippet(
            _dedent(match["code"], match["indent"]),
            None
            if match["output"] is None
            else _dedent(match["output"], match["indent"]),
        )
        for match in _SNIPPET.finditer(text)
    ]


_SETUP, *_CARDS = re.split(
    r"^-   ### ", PAGE.read_text(encoding="utf-8"), flags=re.MULTILINE
)
CARDS = {card.partition("\n")[0]: _snippets(card) for card in _CARDS}


def _run(code: str, namespace: dict[str, Any]) -> str | None:
    """Run a snippet; the repr of its last expression, as the page writes it."""
    module = ast.parse(code)
    last = module.body[-1]
    if isinstance(last, ast.Expr):
        module.body.pop()
    exec(compile(module, str(PAGE), "exec"), namespace)  # noqa: S102
    if not isinstance(last, ast.Expr):
        return None
    value = eval(compile(ast.Expression(last.value), str(PAGE), "eval"), namespace)
    # Polars indents a Series with tabs; the page has four spaces.
    return "\n".join(line.rstrip() for line in repr(value).expandtabs(4).splitlines())


def _write_10x(folder: Path) -> None:
    """The Cell Ranger folder the 10x card opens: 2 cells, 3 genes."""
    folder.mkdir()
    (folder / "matrix.mtx").write_text(
        "%%MatrixMarket matrix coordinate integer general\n3 2 3\n1 1 5\n3 1 1\n2 2 7\n"
    )
    (folder / "barcodes.tsv").write_text("AAAC-1\nAAAG-1\n")
    (folder / "features.tsv").write_text(
        "ENSG01\tCD3E\tGene Expression\nENSG02\tCD4\tGene Expression\n"
        "ENSG03\tMS4A1\tGene Expression\n"
    )


@pytest.fixture(scope="module")
def start(tmp_path_factory: pytest.TempPathFactory) -> Iterator[dict[str, Any]]:
    """The names "Start here" defines, in the folder it wrote its store to."""
    folder = tmp_path_factory.mktemp("how_to")
    _write_10x(folder / "filtered_feature_bc_matrix")
    (setup,) = _snippets(_SETUP)
    namespace: dict[str, Any] = {}
    with pytest.MonkeyPatch.context() as patch, pl.Config(restore_defaults=True):
        patch.chdir(folder)
        _run(setup.code, namespace)
        yield namespace


def test_every_snippet_is_on_a_card() -> None:
    """The cards hold every fence of the page, so none is skipped unseen."""
    text = PAGE.read_text(encoding="utf-8")
    found = [snippet for card in CARDS.values() for snippet in card]
    assert len(CARDS) == len(_CARDS) >= 30, "two cards share a title"
    assert len(found) + 1 == text.count("```python\n")
    assert sum(snippet.output is not None for snippet in found) == text.count(
        "```text\n"
    )


@pytest.mark.parametrize("title", CARDS)
def test_card_shows_what_it_prints(title: str, start: dict[str, Any]) -> None:
    namespace = dict(start)
    assert CARDS[title], "a card without a snippet"
    for snippet in CARDS[title]:
        assert _run(snippet.code, namespace) == snippet.output, snippet.code
        assert (snippet.output is None) == (title in _SILENT)


def test_a_column_of_both_tables_needs_the_axis(start: dict[str, Any]) -> None:
    """What the card on ``axis=`` says: without it, an error asks which one."""
    with pytest.raises(ValueError, match="CP-E222"):
        _run('atlas.filter(cp.col("total_counts") >= 14)', dict(start))
