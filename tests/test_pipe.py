"""``Atlas.pipe`` (issue 23): a function in a chain, with nothing added to the plan."""

from pathlib import Path
from typing import cast

import cytoplex
import pytest
from cytoplex import Atlas
from cytoplex.errors import ExpressionError


@pytest.fixture
def atlas(tmp_path: Path) -> Atlas:
    """A plan on a 2-cell, 3-feature store, layer ``counts``."""
    source = tmp_path / "source"
    source.mkdir()
    (source / "matrix.mtx").write_text(
        "%%MatrixMarket matrix coordinate integer general\n3 2 3\n1 1 5\n3 1 1\n2 2 7\n"
    )
    (source / "barcodes.tsv").write_text("AAAC-1\nAAAG-1\n")
    (source / "genes.tsv").write_text("ENSG01\tCD3E\nENSG02\tCD4\nENSG03\tMS4A1\n")
    cytoplex.convert(source, tmp_path / "pbmc.cpx")
    return cytoplex.scan(tmp_path / "pbmc.cpx").with_default_layer("counts")


def _normalize(atlas: Atlas, target_sum: float, *, log: bool = False) -> Atlas:
    normalized = atlas.normalize_total(target_sum)
    return normalized.log1p() if log else normalized


def test_the_plan_is_the_functions_own(atlas: Atlas) -> None:
    piped = atlas.pipe(_normalize, 1e4, log=True).filter(
        cytoplex.cell_column("cell_id") == "AAAC-1"
    )
    direct = _normalize(atlas, 1e4, log=True).filter(
        cytoplex.cell_column("cell_id") == "AAAC-1"
    )
    assert piped.to_json() == direct.to_json()
    assert piped.explain() == direct.explain()


def test_arguments_and_result_pass_through_unchanged(atlas: Atlas) -> None:
    seen: list[object] = []
    result = object()

    def function(*args: object, **kwargs: object) -> object:
        seen.extend([args, kwargs])
        return result

    argument = object()
    assert atlas.pipe(function, argument, key=argument) is result
    assert seen == [(atlas, argument), {"key": argument}]
    assert cast("tuple[object, ...]", seen[0])[0] is atlas


def test_an_exception_passes_through_unchanged(atlas: Atlas) -> None:
    error = TypeError("from the function")

    def function(atlas: Atlas) -> Atlas:
        raise error

    with pytest.raises(TypeError) as raised:
        atlas.pipe(function)
    assert raised.value is error


def test_what_cannot_be_called_is_coded(atlas: Atlas) -> None:
    with pytest.raises(ExpressionError, match="'pipe' needs a function") as raised:
        atlas.pipe("log1p")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    assert raised.value.code == "CP-E205"
