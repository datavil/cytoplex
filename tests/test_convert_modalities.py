"""Issue 55: ``cytoplex.convert(modalities=)`` splits a 10x input by feature type.

Each modality must equal its slice of the plain conversion and of what scanpy reads, for 10x
``.h5`` files and Matrix Market folders and for both layouts. What does not fit the input is
refused with a coded error and leaves nothing behind. The Rust test
``crates/cytoplex-store/tests/it/import_modalities.rs`` varies block sizes and budgets.

Issue 52: the guide's examples run on a file with genes and proteins, and splitting such an
atlas before normalizing gives what RNA alone gives.
"""

# h5py, scipy and scanpy ship without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import json
import re
from pathlib import Path
from typing import Any, Literal

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import feature_column
from numpy.typing import NDArray
from polars.testing import assert_frame_equal

RNA, PROTEIN = "Gene Expression", "Antibody Capture"
KINDS = {"rna": RNA, "protein": PROTEIN}
N_CELLS = 40
#: Mixed, so that positions within a modality are not those in the file.
TYPES = [RNA, RNA, PROTEIN, RNA, PROTEIN, RNA, RNA, PROTEIN, RNA]
#: ``CD4`` is a gene and a protein: IDs are unique within a modality only.
IDS = ["G0", "G1", "CD3", "G3", "CD4", "CD4", "G6", "CD8", "G8"]
Source = Literal["h5", "mtx"]


def _counts() -> NDArray[np.int32]:
    """Cells x features; proteins have far higher counts, as in real data."""
    rates = [40.0 if kind == PROTEIN else 1.0 for kind in TYPES]
    counts = np.random.default_rng(0).poisson(rates, (N_CELLS, len(TYPES)))
    counts[3] = 0
    return counts.astype(np.int32)


def _write(
    folder: Path,
    source: Source,
    *,
    ids: list[str] = IDS,
    types: list[str] | None = TYPES,
    cells: list[str] | None = None,
) -> Path:
    """``_counts()`` as a 10x input; ``types=None`` leaves the feature types out."""
    counts = _counts()
    cells = cells or [f"cell{number}" for number in range(N_CELLS)]
    names = [f"{name}_symbol" for name in ids]
    rows, columns = counts.nonzero()
    if source == "h5":
        h5py = pytest.importorskip("h5py")
        path = folder / "cite.h5"
        with h5py.File(path, "w") as file:
            matrix = file.create_group("matrix")
            matrix["barcodes"] = np.array(cells, "S")
            matrix["data"] = counts[rows, columns]
            matrix["indices"] = columns.astype(np.int64)
            matrix["indptr"] = np.append(0, (counts != 0).sum(axis=1).cumsum())
            matrix["shape"] = np.array(counts.T.shape, np.int32)
            features = matrix.create_group("features")
            features["id"] = np.array(ids, "S")
            features["name"] = np.array(names, "S")
            features["genome"] = np.array(["GRCh38"] * len(ids), "S")
            if types is not None:
                features["feature_type"] = np.array(types, "S")
        return path
    path = folder / "cite_mtx"
    path.mkdir()
    lines = [
        "%%MatrixMarket matrix coordinate integer general",
        f"{len(ids)} {len(cells)} {len(rows)}",
        *(
            f"{column + 1} {row + 1} {counts[row, column]}"
            for row, column in zip(rows, columns, strict=True)
        ),
    ]
    (path / "matrix.mtx").write_text("\n".join(lines) + "\n")
    (path / "barcodes.tsv").write_text("".join(f"{cell}\n" for cell in cells))
    fields = [ids, names] if types is None else [ids, names, types]
    (path / "features.tsv").write_text(
        "".join("\t".join(row) + "\n" for row in zip(*fields, strict=True))
    )
    return path


def _dense(atlas: cytoplex.Atlas, layer: str = "counts") -> Any:
    return atlas.layer(layer).to_scipy().toarray()


def _text(frame: pl.DataFrame) -> pl.DataFrame:
    """Categoricals as strings: the categories differ, as each table has its own."""
    return frame.with_columns(pl.col(pl.Enum).cast(pl.String))


@pytest.mark.parametrize("layout", ["file", "folder"])
@pytest.mark.parametrize("source", ["h5", "mtx"])
def test_each_modality_is_a_slice_of_the_plain_conversion(
    tmp_path: Path, source: Source, layout: Literal["file", "folder"]
) -> None:
    path = _write(tmp_path, source)
    target = tmp_path / "cite.cpx"
    cytoplex.convert(path, target, modalities=KINDS, layout=layout)
    assert target.is_file() == (layout == "file")
    # Without modalities nothing changes: one matrix, here with the shared ID made unique.
    plain_path = tmp_path / "plain.cpx"
    cytoplex.convert(path, plain_path, on_duplicate_ids="suffix")
    plain = cytoplex.scan(plain_path)
    assert (plain.modalities, plain.shape) == ([], (N_CELLS, len(IDS)))

    store = cytoplex.scan(target)
    assert store.modalities == ["rna", "protein"]
    assert (store.shape, store.layers) == ((N_CELLS, 0), [])
    assert store.features.to_polars().columns == ["feature_id"]
    assert_frame_equal(store.cells.to_polars(), plain.cells.to_polars())
    assert [each["same_cells"] for each in store.schema()["modalities"]] == [True, True]
    for name, kind in KINDS.items():
        columns = np.array(TYPES) == kind
        atlas = store.modality(name)
        assert atlas.layers == ["counts"]
        np.testing.assert_array_equal(_dense(atlas), _counts()[:, columns])
        np.testing.assert_array_equal(_dense(atlas), _dense(plain)[:, columns])
        assert_frame_equal(atlas.cells.to_polars(), plain.cells.to_polars())
        features = _text(atlas.features.to_polars())
        expected = _text(plain.features.to_polars()).filter(pl.Series(columns))
        assert_frame_equal(features.drop("feature_id"), expected.drop("feature_id"))
        ids = [each for each, keep in zip(IDS, columns, strict=True) if keep]
        assert features["feature_id"].to_list() == ids


@pytest.mark.parametrize("source", ["h5", "mtx"])
def test_each_modality_equals_scanpy(tmp_path: Path, source: Source) -> None:
    scanpy = pytest.importorskip("scanpy")
    path = _write(tmp_path, source, ids=[f"F{each}" for each in range(len(IDS))])
    if source == "h5":
        adata = scanpy.read_10x_h5(path, gex_only=False)
        adata.var_names = adata.var["gene_ids"]
    else:
        pytest.importorskip("anndata")
        import gzip

        for name in ("matrix.mtx", "barcodes.tsv", "features.tsv"):
            text = (path / name).read_bytes()
            (path / f"{name}.gz").write_bytes(gzip.compress(text))
        adata = scanpy.read_10x_mtx(path, var_names="gene_ids", gex_only=False)
    cytoplex.convert(path, tmp_path / "cite.cpx", modalities=KINDS)
    store = cytoplex.scan(tmp_path / "cite.cpx")
    for name, kind in KINDS.items():
        part = adata[:, (adata.var["feature_types"] == kind).to_numpy()]
        atlas = store.modality(name)
        np.testing.assert_array_equal(_dense(atlas), part.X.toarray())
        features = atlas.features.to_polars()
        assert features["feature_id"].to_list() == part.var_names.to_list()
        assert atlas.cells.to_polars()["cell_id"].to_list() == part.obs_names.to_list()


def test_the_other_options_hold_for_each_modality(tmp_path: Path) -> None:
    ids = ["G0", "G0", "CD3", "G3", "CD3", "CD3", "G6", "CD8", "G8"]
    cells = ["a", "a", *(f"cell{number}" for number in range(2, N_CELLS))]
    path = _write(tmp_path, "h5", ids=ids, cells=cells)
    target = tmp_path / "cite.cpx"
    with pytest.raises(cytoplex.DuplicateIdError):
        cytoplex.convert(path, target, modalities=KINDS)
    assert not target.exists()
    cytoplex.convert(
        path,
        target,
        modalities=KINDS,
        layer="umi",
        symbol="symbol",
        on_duplicate_ids="suffix",
    )
    store = cytoplex.scan(target)
    rna, protein = store.modality("rna"), store.modality("protein")
    assert rna.layers == protein.layers == ["umi"]
    # The first CD3 of each modality keeps its ID.
    found = rna.features.to_polars()["feature_id"].to_list()
    assert found == ["G0", "G0-1", "G3", "CD3", "G6", "G8"]
    found = protein.features.to_polars()["feature_id"].to_list()
    assert found == ["CD3", "CD3-1", "CD8"]
    for atlas in (store, rna, protein):
        assert atlas.cells.to_polars()["cell_id"].to_list()[:2] == ["a", "a-1"]

    before = target.read_bytes()
    with pytest.raises(cytoplex.StoreInputError) as raised:
        cytoplex.convert(path, target, modalities=KINDS, on_duplicate_ids="suffix")
    assert raised.value.code == "CP-E118"
    assert target.read_bytes() == before
    order = {"adt": PROTEIN, "rna": RNA}
    options: dict[str, Any] = {"on_duplicate_ids": "suffix", "overwrite": True}
    cytoplex.convert(path, target, modalities=order, layout="folder", **options)
    assert cytoplex.scan(target).modalities == ["adt", "rna"]
    for name, kind in order.items():
        record = target / "modalities" / name / "provenance.json"
        assert json.loads(record.read_text())["source"]["member"] == kind


def test_a_cell_column_of_the_file_is_on_every_level(tmp_path: Path) -> None:
    path = _write(tmp_path, "h5")
    h5py = pytest.importorskip("h5py")
    called = [number % 3 == 0 for number in range(N_CELLS)]
    with h5py.File(path, "a") as file:
        file["matrix/filtered_barcodes"] = np.array(called)
    cytoplex.convert(path, tmp_path / "cite.cpx", modalities=KINDS)
    store = cytoplex.scan(tmp_path / "cite.cpx")
    for atlas in (store, store.modality("rna"), store.modality("protein")):
        assert atlas.cells.to_polars()["filtered_barcodes"].to_list() == called


@pytest.mark.parametrize("source", ["h5", "mtx"])
@pytest.mark.parametrize(
    ("modalities", "code", "parts"),
    [
        ({"rna": RNA}, "CP-E120", ["'Antibody Capture' (3 features)", "nothing is"]),
        ({}, "CP-E104", ["modalities = {}", "'rna': 'Gene Expression'"]),
        (
            {**KINDS, "atac": "Peaks"},
            "CP-E104",
            ["modalities['atac'] = 'Peaks'", f"'{RNA}', '{PROTEIN}'"],
        ),
        ({**KINDS, "adt": PROTEIN}, "CP-E104", ["['adt']", "modalities['protein']"]),
        ({"rna": RNA, "Rna": PROTEIN}, "CP-E103", ["'Rna'", "'rna'"]),
        ({"rna": RNA, "a/b": PROTEIN}, "CP-E102", ["modality", "a/b"]),
    ],
)
def test_modalities_that_do_not_fit(
    tmp_path: Path,
    source: Source,
    modalities: dict[str, str],
    code: str,
    parts: list[str],
) -> None:
    path = _write(tmp_path, source)
    before = sorted(tmp_path.iterdir())
    with pytest.raises(cytoplex.CytoplexError) as raised:
        cytoplex.convert(path, tmp_path / "out.cpx", modalities=modalities)
    assert raised.value.code == code
    for part in parts:
        assert part in str(raised.value)
    assert sorted(tmp_path.iterdir()) == before


@pytest.mark.parametrize("source", ["h5", "mtx"])
def test_inputs_without_two_feature_types(tmp_path: Path, source: Source) -> None:
    for number, (types, part) in enumerate(
        [
            (None, "it has none"),
            ([RNA] * len(IDS), "nothing to split"),
        ]
    ):
        folder = tmp_path / str(number)
        folder.mkdir()
        ids = [f"F{each}" for each in range(len(IDS))]
        path = _write(folder, source, types=types, ids=ids)
        with pytest.raises(cytoplex.InputFileError) as raised:
            cytoplex.convert(path, folder / "out.cpx", modalities={"rna": RNA})
        assert raised.value.code == "CP-E120"
        assert part in str(raised.value)
        cytoplex.convert(path, folder / "out.cpx")


def test_a_feature_without_a_type_is_not_dropped(tmp_path: Path) -> None:
    path = _write(tmp_path, "mtx")
    features = path / "features.tsv"
    lines = features.read_text().splitlines()
    lines[0] = "G0\tG0_symbol"
    features.write_text("\n".join(lines) + "\n")
    with pytest.raises(cytoplex.InputFileError) as raised:
        cytoplex.convert(path, tmp_path / "out.cpx", modalities=KINDS)
    assert "no feature type (1 features)" in str(raised.value)


def test_an_anndata_has_no_feature_types_to_split_by(tmp_path: Path) -> None:
    anndata = pytest.importorskip("anndata")
    path = tmp_path / "in.h5ad"
    anndata.AnnData(np.ones((2, 2), np.float32)).write_h5ad(path)
    with pytest.raises(cytoplex.InputFileError) as raised:
        cytoplex.convert(path, tmp_path / "out.cpx", modalities=KINDS)
    assert raised.value.code == "CP-E120"
    assert "this is an AnnData" in str(raised.value)
    assert not (tmp_path / "out.cpx").exists()


def _guide(heading: str) -> str:
    """The one snippet under ``heading`` of the guide."""
    page = Path(__file__).resolve().parents[1] / "docs" / "guide" / "modalities.md"
    section = page.read_text(encoding="utf-8").split(f"\n## {heading}\n")[1]
    snippets = re.findall(
        r"^```python\n(.*?)^```", section.split("\n## ")[0], re.DOTALL | re.MULTILINE
    )
    assert len(snippets) == 1
    return snippets[0]


def test_the_guide_makes_a_store_from_a_10x_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _write(tmp_path, "h5")
    monkeypatch.chdir(tmp_path)
    exec(_guide("Make one from a 10x file"), {})  # noqa: S102
    assert cytoplex.scan("cite.cpx").modalities == ["rna", "protein"]


def test_the_guide_splits_one_matrix_before_normalizing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = _write(tmp_path, "mtx", ids=[f"F{each}" for each in range(len(IDS))])
    monkeypatch.chdir(tmp_path)
    cytoplex.convert(path, "one_matrix.cpx")
    names: dict[str, Any] = {}
    exec(_guide("Split an atlas loaded as one matrix"), names)  # noqa: S102
    genes = np.array(TYPES) == RNA
    counts = _counts().astype(np.float64)
    np.testing.assert_array_equal(_dense(names["protein"]), counts[:, ~genes])

    totals = np.maximum(counts[:, genes].sum(axis=1, keepdims=True), 1)
    expected = np.log1p(counts[:, genes] / totals * 1e4)
    np.testing.assert_allclose(_dense(names["rna"], "log1p"), expected, rtol=1e-5)
    # What the guide warns of: the proteins in the total make every gene's value smaller.
    whole = cytoplex.scan("one_matrix.cpx").normalize_total(1e4, layer="counts").log1p()
    whole = whole.filter(feature_column("feature_type") == RNA)
    distorted = _dense(whole, "log1p")
    assert (distorted[expected > 0] < 0.8 * expected[expected > 0]).all()
    # The easier way gives the same as the split.
    cytoplex.convert(path, "cite.cpx", modalities=KINDS)
    rna = cytoplex.scan("cite.cpx").modality("rna")
    rna = rna.normalize_total(1e4, layer="counts").log1p()
    np.testing.assert_array_equal(_dense(rna, "log1p"), _dense(names["rna"], "log1p"))
