"""Test files load where anndata, scanpy, pandas and h5py are not installed.

They have no builds for Windows ARM64 and macOS x86_64 (``pyproject.toml``, the dev group). A
test file that imports one at its top stops the whole Python run there, which CI only shows
after an hour; ``pytest.importorskip`` before the import skips the file instead.
"""

import ast
from pathlib import Path

OPTIONAL = {"anndata", "scanpy", "pandas", "h5py"}


def _too_early(source: str) -> list[str]:
    """Optional packages imported at the top of ``source`` before an ``importorskip``."""
    found: list[str] = []
    for statement in ast.parse(source).body:
        if "importorskip" in ast.unparse(statement):
            return found
        if isinstance(statement, ast.Import):
            names = [alias.name for alias in statement.names]
        elif isinstance(statement, ast.ImportFrom):
            names = [statement.module or ""]
        else:
            continue
        found += [name for name in names if name.split(".")[0] in OPTIONAL]
    return found


def test_the_check_sees_an_early_import() -> None:
    skip = 'pytest.importorskip("anndata")\n'
    assert _too_early("import pandas as pd\n" + skip) == ["pandas"]
    assert _too_early("from anndata.io import read_h5ad\n") == ["anndata.io"]
    assert _too_early(skip + "import pandas as pd\n") == []


def test_optional_packages_are_not_imported_before_a_skip() -> None:
    files = sorted(Path(__file__).parent.glob("test_*.py"))
    assert len(files) > 50
    early = {
        file.name: names
        for file in files
        if (names := _too_early(file.read_text("utf-8")))
    }
    assert early == {}
