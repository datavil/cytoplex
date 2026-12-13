"""Static checks of the exported `Atlas` (issue 20), run by ``uv run pyright``.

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


def rejected() -> None:
    _ = accepted("store.cpx")  # pyright: ignore[reportArgumentType]
