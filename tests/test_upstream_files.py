"""The files in ``tests/upstream`` are the ones its ``NOTICE.md`` lists, unchanged.

What it does: compares the folder with the notice's table (path and SHA-256), so no
stored file lacks its origin and licence, and checks that both licences are there.
What it does not: use the files (``test_upstream_scanpy.py``, ``test_upstream_anndata.py``).
"""

import hashlib
import re
from pathlib import Path

FOLDER = Path(__file__).parent / "upstream"
ROW = re.compile(r"^\| `([^`]+)` \|.*\| `([0-9a-f]{64})` \|$", re.MULTILINE)


def test_notice_lists_every_stored_file() -> None:
    notice = (FOLDER / "NOTICE.md").read_text(encoding="utf-8")
    stored = {
        path.relative_to(FOLDER).as_posix(): hashlib.sha256(
            path.read_bytes()
        ).hexdigest()
        for path in FOLDER.rglob("*")
        if path.is_file() and path.name not in {"NOTICE.md", ".DS_Store"}
    }
    assert dict(ROW.findall(notice)) == stored
    assert notice.count("BSD 3-Clause License") == 2
    assert notice.count("THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS") == 2
