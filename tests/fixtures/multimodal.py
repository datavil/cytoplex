"""Stores with several modalities (docs/format.md section 2.2), put together from stores.

Only the Rust writer writes them so far, so the tests build the folder by hand: the joint
level is a store without its matrix, and every modality a copy of a store.
"""

import json
import shutil
from pathlib import Path

import cytoplex
import polars as pl


def assemble(joint: Path, modalities: dict[str, Path], target: Path) -> Path:
    """The store ``target``, a folder, with the cells, cell embeddings and graphs of the
    folder store ``joint`` at its root and copies of the folder stores ``modalities``."""
    shutil.copytree(joint, target)
    for layer in (target / "layers").iterdir():
        if layer.is_dir():
            shutil.rmtree(layer)
    features = target / "features.parquet"
    pl.read_parquet(features).select("feature_id").clear().write_parquet(features)
    schema = json.loads((target / "schema.json").read_text())
    for kind in ("embeddings", "graphs"):
        for member in schema[kind]:
            if member["axis"] == "features":
                shutil.rmtree(target / kind / member["name"])
        schema[kind] = [each for each in schema[kind] if each["axis"] == "cells"]
    root_cells = pl.read_parquet(target / "cells.parquet")["cell_id"].to_list()
    entries: list[dict[str, object]] = []
    for name, store in modalities.items():
        shutil.copytree(store, target / "modalities" / name)
        cells = pl.read_parquet(store / "cells.parquet")["cell_id"].to_list()
        assert set(cells) <= set(root_cells)
        entries.append({"name": name, "same_cells": cells == root_cells})
    shutil.copy(target / "layers" / "zarr.json", target / "modalities" / "zarr.json")
    schema.pop("default_layer", None)
    id_column = [
        column
        for column in schema["features"]["columns"]
        if column["name"] == "feature_id"
    ]
    schema.update(
        n_features=0, features={"columns": id_column}, layers=[], modalities=entries
    )
    (target / "schema.json").write_text(json.dumps(schema))
    provenance = json.loads((target / "provenance.json").read_text())
    provenance.update(plan=None, source=None)
    (target / "provenance.json").write_text(json.dumps(provenance))
    return target


def two_modalities(store: Path, target: Path) -> Path:
    """The one-file store ``target`` with ``store``, a folder, as its modalities ``rna`` and
    ``protein``: what the examples call ``multimodal_store``."""
    folder = target.with_suffix(".folder")
    assemble(store, {"rna": store, "protein": store}, folder)
    cytoplex.pack(folder, target)
    shutil.rmtree(folder)
    return target
