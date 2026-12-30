"""Test files load where anndata, scanpy, pandas and h5py are not installed.

They have no builds for Windows ARM64 and macOS x86_64 (``pyproject.toml``, the dev group). A
test file that imports one at its top stops the whole Python run there, which CI only shows
after an hour; ``pytest.importorskip`` before the import skips the file instead. The packages
must also stay away from there: an override in ``pyproject.toml`` replaces the markers of
the dev group.
"""

import ast
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest
from packaging.requirements import Requirement

if sys.version_info >= (3, 11):
    import tomllib
else:
    tomllib: Any = pytest.importorskip("tomli")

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


@pytest.mark.parametrize(
    ("sys_platform", "platform_machine"), [("win32", "ARM64"), ("darwin", "x86_64")]
)
def test_overrides_keep_the_platforms_of_the_dev_group(
    sys_platform: str, platform_machine: str
) -> None:
    root = Path(__file__).parent.parent
    project = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))
    platform = {
        "sys_platform": sys_platform,
        "platform_machine": platform_machine,
        "python_version": "3.13",
        "python_full_version": "3.13.0",
    }

    def installed(entries: list[Any]) -> dict[str, bool]:
        found: dict[str, bool] = {}
        for entry in entries:
            if isinstance(entry, str):
                one = Requirement(entry)
                here = one.marker is None or one.marker.evaluate(platform)
                found[one.name] = found.get(one.name, False) or here
        return found

    dev = installed(project["dependency-groups"]["dev"])
    overrides = installed(project["tool"]["uv"]["override-dependencies"])
    assert not dev["anndata"]
    assert [
        name for name in overrides if overrides[name] and not dev.get(name, True)
    ] == []


def test_every_file_loads_without_the_optional_packages() -> None:
    """In a process of its own, with the packages hidden."""
    tests = Path(__file__).parent
    command = [sys.executable, "-m", "pytest", "--collect-only", "-q", str(tests)]
    command += ["-p", "fixtures.hide_packages", "-p", "_hypothesis_pytestplugin"]
    run = subprocess.run(
        [*command, "-p", "no:cacheprovider"],
        cwd=tests.parent,
        env={
            **os.environ,
            "PYTHONPATH": str(tests),
            "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1",
        },
        capture_output=True,
        text=True,
        encoding="utf-8",
        check=False,
    )
    assert run.returncode == 0, run.stdout[-3000:] + run.stderr[-3000:]
