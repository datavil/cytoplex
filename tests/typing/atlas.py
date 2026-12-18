"""Static checks of the exported `Atlas` (issue 20) and `Atlas.pipe` (issue 23), run by ``uv run pyright``.

Never executed. Code that takes a cytoplex atlas or another container annotates it with
the public name and tells the two apart with ``isinstance``. Each line marked
``# pyright: ignore[rule]`` must be a type error (``reportUnnecessaryTypeIgnoreComment``
is on for this file), every other line must type-check.
"""
# pyright: reportUnnecessaryTypeIgnoreComment=error

from typing import assert_type

import cytoplex
from anndata import AnnData
from cytoplex import Atlas, scan


def accepted(data: AnnData | Atlas) -> Atlas | None:
    assert_type(scan("store.cpx"), Atlas)
    assert_type(scan("store.cpx"), cytoplex.Atlas)
    if isinstance(data, Atlas):
        assert_type(data, Atlas)
        return data.log1p()
    assert_type(data, AnnData)
    return None


def annotate(atlas: Atlas, reference: str, *, n: int = 1) -> int:
    return atlas.count_cells() + len(reference) + n


def piped(atlas: Atlas) -> None:
    assert_type(atlas.pipe(annotate, "pbmc", n=2), int)
    assert_type(atlas.pipe(Atlas.log1p).log1p(), Atlas)
    _ = atlas.pipe(annotate)  # pyright: ignore[reportCallIssue]
    _ = atlas.pipe(annotate, 1)  # pyright: ignore[reportArgumentType]
    _ = atlas.pipe(annotate, "pbmc", m=2)  # pyright: ignore[reportCallIssue]


def rejected() -> None:
    _ = accepted("store.cpx")  # pyright: ignore[reportArgumentType]
