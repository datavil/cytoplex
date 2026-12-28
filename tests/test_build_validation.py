"""Task 4.2: every error of the 2xx range (names, axes, expressions) fires from a plan
that has read no data.

Done when: each code is raised while a plan or an expression is built, with an I/O
counter of 0. Here the counter is the store itself: it is converted from an ``.h5ad``,
scanned (which reads ``schema.json`` and the feature IDs and symbols, metadata only),
and then deleted, so any read of the matrix or the tables would fail with a storage
error (a 1xx code) instead of the expected code. The codes no Python method reaches
yet (``CP-E203`` needs ``select_features``, ``CP-E215`` and ``CP-E216`` the other plan
steps, 7.2) are covered in ``crates/cytoplex-plan/tests/it/build_validation.rs``, which also
checks every code of the registry.
"""

# pandas and anndata ship without complete type information; strict pyright cannot see
# their types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, cast

import cytoplex
import numpy as np
import pytest
import tomllib
from cytoplex import (
    _cytoplex,
    cell_column,
    cell_embedding,
    col,
    feature_column,
)

REGISTRY = Path(__file__).parent.parent / "errors.toml"

# Raised only by plan steps that have no Python method yet (see the module docstring).
RUST_ONLY = {"CP-E203", "CP-E215", "CP-E216"}
# About the reference store of transfer_labels, which must exist: test_label_transfer.py.
REFERENCE = {"CP-E224", "CP-E225"}


def _store(path: Path) -> Path:
    """3 cells; cell column ``CD3E`` and feature ``CD3E``; two features with symbol TBCE."""
    anndata = pytest.importorskip("anndata")
    import pandas as pd
    from scipy.sparse import csr_matrix

    counts = csr_matrix(np.array([[1, 0, 2], [0, 3, 0], [4, 0, 0]], dtype=np.float32))
    adata = anndata.AnnData(
        counts,
        obs=pd.DataFrame(
            {
                "n_features": np.array([2, 1, 1], dtype=np.int32),
                "CD3E": np.array([0.5, 1.5, 2.5], dtype=np.float32),
            },
            index=["AAAC-1", "AAAG-1", "AACT-1"],
        ),
        var=pd.DataFrame(
            {
                "highly_variable": [True, False, True],
                "symbol": pd.Categorical(["CD3E", "TBCE", "TBCE"]),
            },
            index=["CD3E", "ENSG01", "ENSG02"],
        ),
    )
    source = path.with_suffix(".h5ad")
    adata.write_h5ad(source)
    cytoplex.convert(source, path, layer="counts", layout="folder")
    return path


def _deep() -> object:
    expression: Any = cell_column("n_features")
    for _ in range(1000):
        expression = expression + 1
    return expression


def test_every_ky_e2xx_code_fires_without_reading_the_store(tmp_path: Path) -> None:
    store = _store(tmp_path / "pbmc.cpx")
    bare = _cytoplex.scan(store)
    atlas = bare.with_default_layer("counts")
    shutil.rmtree(store)
    assert not store.exists()

    loose: Any = cell_column("n_features")
    cases: dict[str, Callable[[], object]] = {
        "CP-E201": lambda: atlas.resolve(col("CD3E")),
        "CP-E202": lambda: loose & feature_column("highly_variable"),
        "CP-E204": lambda: atlas.resolve(col("TBCE", by="symbol")),
        "CP-E205": lambda: atlas.filter(cast(Any, feature_column("symbol"))),
        "CP-E206": lambda: bool(cell_column("n_features") > 1),
        "CP-E207": _deep,
        "CP-E208": lambda: col("log1p:"),
        "CP-E209": lambda: cell_embedding("X_pca", -1),
        "CP-E210": lambda: atlas.resolve(cell_column("n_feature")),
        "CP-E211": lambda: bare.resolve(col("ENSG01")),
        "CP-E212": lambda: loose == None,
        "CP-E213": lambda: (cell_column("n_features") + 1).recompute(),
        "CP-E214": lambda: col("CD3E", by=cast(Any, "name")),
        "CP-E217": lambda: cytoplex.from_json(atlas.to_json()[:-1]),
        "CP-E218": lambda: cytoplex.from_json(
            atlas.to_json().replace('"version":2', '"version":1', 1)
        ),
        # `peek` refuses before it reads (task 8.3).
        "CP-E219": lambda: atlas.with_cells(
            total=cytoplex.qc.total_counts(layer="counts")
        ).peek(),
        # A bare step whose default name the plan already has (task 7.10).
        "CP-E220": lambda: atlas.log1p().log1p(),
        "CP-E221": lambda: atlas.filter(cell_column("CD3E") > 1).shape,
        "CP-E222": lambda: atlas.with_features(
            n_features=feature_column("highly_variable")
        ).filter(col("n_features") > 1),
        "CP-E223": lambda: cast(Any, atlas).filter(
            cell_column("CD3E") > 1, axis="features"
        ),
    }
    for code, build in cases.items():
        with pytest.raises(cytoplex.CytoplexError) as raised:
            build()
        assert raised.value.code == code, (code, str(raised.value))

    registry = tomllib.loads(REGISTRY.read_text(encoding="utf-8"))
    registered = {
        entry["code"]
        for entry in registry["errors"]
        if entry["code"].removeprefix("CP-E").startswith("2")
    }
    assert set(cases) | RUST_ONLY | REFERENCE == registered
    assert not set(cases) & (RUST_ONLY | REFERENCE)
    # The plans still work after all that: nothing was read, nothing was cached.
    assert repr(atlas.resolve(col("meta:CD3E") > 1)) == "cell_column('CD3E') > 1"
    assert not store.exists()
