"""A pytest plugin that hides the packages Windows ARM64 and macOS x86_64 do not have.

Does: make the import system not find them, as if they were not installed, so that any machine
can load the test files as those platforms do: ``pytest -p fixtures.hide_packages`` with
``PYTEST_DISABLE_PLUGIN_AUTOLOAD=1`` (plugins of hidden packages do not load) and ``tests`` on
``PYTHONPATH``.
Does not: change what is installed, or anything about the operating system.
"""

import sys
from collections.abc import Sequence
from importlib.machinery import ModuleSpec, PathFinder

# The dev group's packages with a platform marker (``pyproject.toml``) and what they bring.
HIDDEN = frozenset(
    [
        "anndata",
        "cellestial",
        "celltypist",
        "decoupler",
        "fast_array_utils",
        "h5py",
        "harmonypy",
        "igraph",
        "leidenalg",
        "llvmlite",
        "matplotlib",
        "mudata",
        "muon",
        "numba",
        "numcodecs",
        "pandas",
        "pyarrow",
        "pydeseq2",
        "pynndescent",
        "scanpy",
        "skimage",
        "sklearn",
        "skmisc",
        "soupx",
        "statsmodels",
        "umap",
        "zarr",
    ]
)


class _Hider(PathFinder):
    @classmethod
    def find_spec(
        cls, fullname: str, path: Sequence[str] | None = None, target: object = None
    ) -> ModuleSpec | None:
        if fullname.split(".")[0] in HIDDEN:
            return None
        return super().find_spec(fullname, path)


sys.meta_path[:] = [
    _Hider if finder is PathFinder else finder for finder in sys.meta_path
]
