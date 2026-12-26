"""``Atlas.pl`` (issue 50): cellestial's plots, called on an atlas.

What it does: finds the function of cellestial with the name asked for and gives it the
atlas as its first argument, so ``atlas.pl.umap(key="leiden")`` is
``cellestial.umap(atlas, key="leiden")``. The functions are read from the cellestial that
is installed: those whose ``data`` accepts an ``Atlas``, so a new plot there needs no new
cytoplex.

What it does not: draw anything, change or check the arguments, keep what a plot computed
(each call runs the plan again), or import cellestial at cytoplex's import (an optional
dependency, ``cytoplex[plot]``).
"""

import difflib
import inspect
import re
from collections.abc import Callable
from types import MethodType, ModuleType
from typing import TYPE_CHECKING, Any, TypeGuard

from cytoplex.errors import PackageVersionError, PlotNotFoundError

if TYPE_CHECKING:
    from cytoplex import Atlas

# cellestial ships without complete type information.
# pyright: reportMissingTypeStubs=false

#: The first cellestial that reads an atlas of this version (features, not genes).
LEAST_CELLESTIAL = (1, 1, 1)


def _takes(function: object, kind: str) -> TypeGuard[Callable[..., Any]]:
    """Whether the first parameter of ``function`` is ``data``, annotated with ``kind``."""
    if not inspect.isfunction(function):
        return False
    first = next(iter(inspect.signature(function).parameters.values()), None)
    if first is None or first.name != "data":
        return False
    return re.search(rf"\b{kind}\b", str(first.annotation)) is not None


def _cellestial() -> ModuleType:
    """The installed cellestial, refused if it cannot read an atlas of this version."""
    try:
        import cellestial
    except ModuleNotFoundError as error:
        if error.name != "cellestial":
            raise  # one of its own dependencies: say which
        error.msg = (
            "atlas.pl draws with cellestial, which is not installed: "
            'pip install "cytoplex[plot]"'
        )
        raise
    version = str(cellestial.__version__)
    numbers = tuple(int(part) for part in re.findall(r"\d+", version)[:3])
    if numbers < LEAST_CELLESTIAL:
        least = ".".join(map(str, LEAST_CELLESTIAL))
        raise PackageVersionError(
            "CP-E702",
            feature="atlas.pl",
            package="cellestial",
            least=least,
            version=version,
        )
    return cellestial


class Plots:
    """cellestial's plots of one atlas: what ``Atlas.pl`` returns.

    ``atlas.pl.umap(key="leiden")`` is ``cellestial.umap(atlas, key="leiden")``: every
    argument goes on as given, and what cellestial returns comes back. ``dir(atlas.pl)``
    lists the plots and ``help(atlas.pl.umap)`` shows cellestial's documentation.

    Parameters
    ----------
    atlas : Atlas
        The atlas the plots read.
    """

    __slots__ = ("_atlas",)

    def __init__(self, atlas: "Atlas") -> None:
        self._atlas = atlas

    def __getattr__(self, name: str) -> Callable[..., Any]:
        problem = "cellestial has no such plot of an atlas"
        solution = "check the spelling"
        close: list[str] = []
        # Python and notebooks probe for special names: no plot, and no reason to import.
        if not name.startswith("_"):
            cellestial = _cellestial()
            function = getattr(cellestial, name, None)
            if _takes(function, "Atlas"):
                return MethodType(function, self._atlas)
            if _takes(function, "AnnData"):
                problem = "cellestial's does not read an atlas"
                solution = (
                    f"call cellestial.{name}(atlas.to_anndata(var_names='symbol'), ...)"
                )
            elif function is not None and name in getattr(cellestial, "__all__", ()):
                problem = "it is not a plot"
                solution = f"use cellestial.{name}"
            else:
                close = difflib.get_close_matches(name, dir(self), n=3)
        raise PlotNotFoundError(
            "CP-E701", name=name, problem=problem, suggestions=close, solution=solution
        )

    def __dir__(self) -> list[str]:
        cellestial = _cellestial()
        return sorted(
            name
            for name in getattr(cellestial, "__all__", ())
            if _takes(getattr(cellestial, name, None), "Atlas")
        )

    def __repr__(self) -> str:
        return "Atlas.pl: cellestial's plots of this atlas, such as .umap(key=...); dir() lists them"
