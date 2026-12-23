"""Issue 53: Python on a store with several modalities (docs/format.md section 2.2).

``Atlas.modality()`` comes later (issue 54). Until then the store itself is refused with
``CP-E131`` by everything that needs one matrix, the folder of a modality is an ordinary
store, and no sink replaces a modality or the store it belongs to. The stores are put
together by hand here, as only the Rust writer writes them so far; it is tested in
``crates/cytoplex-store/tests/it/modalities.rs``.
"""

import json
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any

import cytoplex
import polars as pl
import pytest

MATRIX = """%%MatrixMarket matrix coordinate integer general
3 2 4
1 1 5
2 1 1
3 1 2
3 2 7
"""


def _edit(path: Path, change: Callable[[dict[str, Any]], object]) -> None:
    value = json.loads(path.read_text())
    change(value)
    path.write_text(json.dumps(value))


@pytest.fixture
def cite(tmp_path: Path) -> Path:
    """A store with the modalities ``rna`` and ``protein`` over the same two cells."""
    source = tmp_path / "mtx"
    source.mkdir()
    (source / "matrix.mtx").write_text(MATRIX)
    (source / "barcodes.tsv").write_text("A-1\nB-1\n")
    (source / "features.tsv").write_text(
        "G1\tX\tGene Expression\nG2\tY\tGene Expression\nG3\tZ\tGene Expression\n"
    )
    plain = tmp_path / "plain.cpx"
    cytoplex.convert(source, plain, layer="counts", layout="folder")
    root = tmp_path / "cite.cpx"
    shutil.copytree(plain, root)
    shutil.rmtree(root / "layers" / "counts")
    for name in ("rna", "protein"):
        shutil.copytree(plain, root / "modalities" / name)
    shutil.copy(root / "layers" / "zarr.json", root / "modalities" / "zarr.json")
    pl.read_parquet(root / "features.parquet").clear().write_parquet(
        root / "features.parquet"
    )
    modalities = [
        {"name": "rna", "same_cells": True},
        {"name": "protein", "same_cells": True},
    ]
    _edit(
        root / "schema.json",
        lambda schema: schema.update(n_features=0, layers=[], modalities=modalities),
    )
    return root


def _files(store: Path) -> dict[str, bytes]:
    return {
        path.relative_to(store).as_posix(): path.read_bytes()
        for path in store.rglob("*")
        if path.is_file()
    }


def test_the_store_itself_is_refused(cite: Path, tmp_path: Path) -> None:
    target = tmp_path / "out.cpx"
    calls: list[Callable[[], object]] = [
        lambda: cytoplex.scan(cite),
        lambda: cytoplex.concat(
            [cite, tmp_path / "plain.cpx"], target, layout="folder"
        ),
    ]
    for call in calls:
        with pytest.raises(cytoplex.StoreInputError) as raised:
            call()
        assert raised.value.code == "CP-E131"
        text = str(raised.value)
        assert "'rna', 'protein'" in text
        assert str(cite / "modalities" / "rna") in text
    assert not target.exists()


def test_a_modality_folder_is_a_store(cite: Path, tmp_path: Path) -> None:
    plain = cytoplex.scan(tmp_path / "plain.cpx")
    for name in ("rna", "protein"):
        atlas = cytoplex.scan(cite / "modalities" / name)
        assert atlas.schema()["modalities"] == []
        assert atlas.cells.to_polars().equals(plain.cells.to_polars())
        found, expected = (each.layer("counts").to_scipy() for each in (atlas, plain))
        assert (found.toarray() == expected.toarray()).all()


def test_each_modality_keeps_its_default_layer(cite: Path, tmp_path: Path) -> None:
    logged = tmp_path / "logged.cpx"
    plan = cytoplex.scan(tmp_path / "plain.cpx").log1p(layer="counts")
    plan.sink_zarr(logged, layout="folder")
    rna = cite / "modalities" / "rna"
    shutil.rmtree(rna)
    shutil.copytree(logged, rna)
    assert cytoplex.scan(rna).default_layer == "log1p"
    assert cytoplex.scan(rna).select("G1").equals(plan.select("G1"))
    assert cytoplex.scan(cite / "modalities" / "protein").default_layer is None


def test_a_plan_saved_before_the_store_changed_is_refused(
    cite: Path, tmp_path: Path
) -> None:
    store = tmp_path / "plain.cpx"
    text = cytoplex.scan(store).to_json()
    shutil.rmtree(store)
    shutil.move(cite, store)
    with pytest.raises(cytoplex.CytoplexError) as raised:
        cytoplex.from_json(text).cells.to_polars()
    assert raised.value.code in {"CP-E127", "CP-E131"}


def test_no_sink_replaces_a_modality_or_its_store(cite: Path, tmp_path: Path) -> None:
    before = _files(cite)
    rna = cytoplex.scan(cite / "modalities" / "rna")
    plain = cytoplex.scan(tmp_path / "plain.cpx")
    cases = [
        # The store holds what the plan reads.
        (rna, cite),
        # A modality is only written with its whole store.
        (rna, cite / "modalities" / "protein"),
        (plain, cite / "modalities" / "protein"),
        (plain, cite / "modalities" / "atac"),
    ]
    for atlas, target in cases:
        with pytest.raises(cytoplex.StoreInputError) as raised:
            atlas.sink_zarr(target, overwrite=True, layout="folder")
        assert raised.value.code == "CP-E118", target
    with pytest.raises(cytoplex.StoreInputError) as raised:
        cytoplex.concat(
            [cite / "modalities" / "rna", tmp_path / "plain.cpx"],
            cite,
            overwrite=True,
            layout="folder",
        )
    assert raised.value.code == "CP-E118"
    with pytest.raises(cytoplex.StoreInputError) as raised:
        plain.with_default_layer("counts").sink_h5ad(cite / "modalities" / "rna.h5ad")
    assert raised.value.code == "CP-E123"
    assert _files(cite) == before
    # A plan on another store may still replace it when asked.
    plain.sink_zarr(cite, overwrite=True, layout="folder")
    assert "modalities" not in json.loads((cite / "schema.json").read_text())
    assert not (cite / "modalities").exists()
