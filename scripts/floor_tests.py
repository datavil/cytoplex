"""Test the lowest numpy, polars and scipy that cytoplex accepts (issue 71).

Does: read the floors of ``[project] dependencies`` in ``pyproject.toml``, install exactly
those versions beside a built wheel in a new environment, run the smoke test of the wheel, and run the tests of what crosses into the three
packages: tables, lazy frames, arrays, sparse matrices, DLPack and the errors a lazy frame
raises. The ``floors`` job of ``.github/workflows/ci.yml`` runs it, so a floor is a
version that was tested, not a guess.

Does not: touch the project's ``.venv``, or test other versions (the dev environment has
the latest ones). Tests that need scanpy or another tool that wants newer versions skip.

Usage::

    uv build --wheel -o target/floors
    uv run --no-project python scripts/floor_tests.py target/floors/*.whl
    uv run --no-project python scripts/floor_tests.py target/floors/*.whl --set polars=1.31.0

Lower a floor only when this passes with it. ``--python`` is the oldest Python that the
test suite runs on; cytoplex itself also runs on 3.10.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = "3.11"
TOOLS = ("pytest", "hypothesis", "typing_extensions", "anndata", "pyarrow")
TESTS = (
    "aggregate",
    "atlas",
    "batches",
    "categorical_comparisons",
    "deseq2",
    "dlpack",
    "embeddings_graphs",
    "empty_enum",
    "expressions",
    "feature_access",
    "handles",
    "id_columns",
    "join_table",
    "label_columns",
    "llms_txt",
    "missing_values",
    "rank_genes_groups",
    "shortcuts",
    "terminals",
)


def floors(pyproject: str) -> dict[str, str]:
    """The lowest version of each runtime dependency.

    Parameters
    ----------
    pyproject : str
        The text of ``pyproject.toml``.

    Returns
    -------
    dict of str to str
        Package name to version, in the order of the file.

    Raises
    ------
    ValueError
        The dependencies are not a list of ``"name>=version"``.
    """
    block = re.search(
        r"^dependencies = \[(.*?)^\]", pyproject, re.MULTILINE | re.DOTALL
    )
    found = re.findall(r'^\s*"(.*)",$', block.group(1), re.MULTILINE) if block else []
    parsed = [re.fullmatch(r"([a-z]+)>=([\d.]+)", item) for item in found]
    if not parsed or None in parsed:
        raise ValueError(f"expected name>=version dependencies, found {found}")
    return {match[1]: match[2] for match in parsed if match}


def main() -> int:
    """Run the tests; the exit code is that of the first command that failed."""
    parser = argparse.ArgumentParser(description="Test the dependency floors.")
    parser.add_argument("wheel", type=Path, help="the built cytoplex wheel")
    parser.add_argument("--python", default=PYTHON, help=f"default {PYTHON}")
    parser.add_argument(
        "--set",
        action="append",
        default=[],
        metavar="NAME=VERSION",
        help="another version than the floor",
    )
    arguments = parser.parse_args()
    versions = floors((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    for change in arguments.set:
        name, _, version = change.partition("=")
        if name not in versions or not version:
            parser.error(f"--set takes one of {', '.join(versions)}=VERSION")
        versions[name] = version
    pins = [f"{name}=={version}" for name, version in versions.items()]
    print("testing", *pins, f"on Python {arguments.python}", flush=True)

    with tempfile.TemporaryDirectory(prefix="cytoplex-floors-") as folder:
        environment = Path(folder) / "env"
        # --no-config: the repository's [tool.uv] overrides are for the dev environment.
        # The wheel is installed with its dependencies, so its own floors are checked too.
        wheel = str(arguments.wheel.resolve())
        install = ["uv", "pip", "install", "--no-config", "--only-binary", ":all:"]
        # The floors are lower than what the newest pytest plugins or anndata may want:
        # the resolver then takes an older one of those, never another floor.
        packages = [*pins, *TOOLS, wheel]
        windows = sys.platform == "win32"
        python = environment / ("Scripts/python.exe" if windows else "bin/python")
        tests = [str(ROOT / "tests" / f"test_{name}.py") for name in TESTS]
        for command in (
            ["uv", "venv", "--no-config", "--python", arguments.python, environment],
            [*install, "--python", environment, *packages],
            [python, "-I", ROOT / "scripts" / "wheel_smoke.py"],
            [python, "-m", "pytest", "-q", "-p", "no:cacheprovider", *tests],
        ):
            words = [str(part) for part in command]
            code = subprocess.run(words, cwd=ROOT, check=False).returncode
            if code != 0:
                return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
