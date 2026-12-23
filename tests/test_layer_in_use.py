"""Issue 80: the layer names are read from survives ``collect()``, saving and export.

It is the default layer, else the one written last. A store records it as ``default_layer``
in ``schema.json``, where the next plan starts.
"""

# anndata ships without complete type information.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import json
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

import cytoplex as cp
import numpy as np
import pytest
from cytoplex._cytoplex import Atlas
from cytoplex.errors import CytoplexError, ResolutionError
from polars.testing import assert_frame_equal

anndata = pytest.importorskip("anndata")
pd = pytest.importorskip("pandas")

COUNTS = np.array([[4, 0, 6], [1, 3, 0], [0, 2, 2], [5, 5, 0]], dtype=np.float32)


@pytest.fixture
def raw(tmp_path: Path) -> Atlas:
    """4 cells x 3 features with the layer ``counts`` and no default layer."""
    adata = anndata.AnnData(
        COUNTS,
        obs=pd.DataFrame(index=[f"c{i}" for i in range(4)]),
        var=pd.DataFrame(index=["g0", "g1", "g2"]),
    )
    return cp.from_anndata(adata, tmp_path / "raw.cpx")


def _logged(atlas: Atlas) -> Atlas:
    return atlas.normalize_total(1e4, layer="counts").log1p()


def _saved(atlas: Atlas, path: Path) -> Atlas:
    atlas.sink_zarr(path)
    return cp.scan(path)


def _schema(folder: Path) -> dict[str, Any]:
    return json.loads((folder / "schema.json").read_text())


def _ways(tmp_path: Path) -> list[Callable[[Atlas], Atlas]]:
    """The plan, collected, saved, and both."""
    return [
        lambda atlas: atlas,
        lambda atlas: atlas.collect(),
        lambda atlas: _saved(atlas, tmp_path / "one.cpx"),
        lambda atlas: _saved(atlas.collect(), tmp_path / "two.cpx"),
        lambda atlas: _saved(atlas, tmp_path / "three.cpx").collect(),
        lambda atlas: cp.from_json(atlas.to_json()),
    ]


def test_the_layer_written_last_is_kept(raw: Atlas, tmp_path: Path) -> None:
    plan = _logged(raw)
    expected = plan.select(g=cp.col("g0", layer="log1p"))
    for way in _ways(tmp_path):
        kept = way(plan)
        assert_frame_equal(kept.select(g="g0"), expected)


def test_a_step_never_takes_the_layer_of_names(raw: Atlas, tmp_path: Path) -> None:
    # Names read `counts` here and `scale()` reads `log1p`; the store records the first,
    # so a step after it must ask instead of scaling the counts.
    chosen = _logged(raw.with_default_layer("counts"))
    scaled = chosen.scale().select(g=cp.col("g0", layer="scaled"))
    logged = chosen.scale(layer="log1p").select(g=cp.col("g0", layer="scaled"))
    assert_frame_equal(scaled, logged)
    for plan in (chosen, _logged(raw)):
        saved = _saved(plan, tmp_path / f"{plan.default_layer}.cpx")
        for build in (saved.scale, partial(saved.log1p, into="again")):
            with pytest.raises(ResolutionError, match="CP-E211"):
                build()
    with pytest.raises(ResolutionError, match="CP-E211"):
        _logged(raw).collect().scale()


def test_a_later_step_moves_on(raw: Atlas, tmp_path: Path) -> None:
    normalized = raw.normalize_total(1e4, layer="counts")
    for way in _ways(tmp_path):
        atlas = way(normalized).log1p(layer="normalized")
        assert_frame_equal(atlas.select("g0"), normalized.log1p().select("g0"))
        assert atlas.default_layer is None


def test_with_default_layer_wins(raw: Atlas, tmp_path: Path) -> None:
    chosen = _logged(raw.with_default_layer("counts"))
    for way in _ways(tmp_path):
        kept = way(chosen)
        assert kept.default_layer == "counts"
        assert kept.pull("g0").to_list() == COUNTS[:, 0].tolist()
        assert kept.with_default_layer("log1p").default_layer == "log1p"
    # Across collect() it also wins over a step after it, as it did before.
    later = chosen.collect().log1p(layer="normalized", into="again")
    assert later.pull("g0").to_list() == COUNTS[:, 0].tolist()


def test_the_store_records_it_and_the_atlas_shows_it(
    raw: Atlas, tmp_path: Path
) -> None:
    _logged(raw).sink_zarr(tmp_path / "log.cpx", layout="folder")
    schema = _schema(tmp_path / "log.cpx")
    assert schema["default_layer"] == "log1p"
    assert list(schema)[5:7] == ["layers", "default_layer"]
    atlas = cp.scan(tmp_path / "log.cpx")
    assert atlas.default_layer == "log1p"
    assert atlas.schema()["default_layer"] == "log1p"
    (line,) = [line for line in repr(atlas).splitlines() if "default" in line]
    assert "log1p" in line
    raw.sink_zarr(tmp_path / "none.cpx", layout="folder")
    assert "default_layer" not in _schema(tmp_path / "none.cpx")


def test_a_store_without_the_key(raw: Atlas) -> None:
    assert raw.default_layer is None
    for build in (lambda: raw.select("g0"), raw.log1p, raw.collect().log1p):
        with pytest.raises(ResolutionError, match="CP-E211"):
            build()
    assert raw.to_anndata().X is None


def test_a_recorded_layer_that_is_missing(raw: Atlas, tmp_path: Path) -> None:
    folder = tmp_path / "log.cpx"
    _logged(raw).sink_zarr(folder, layout="folder")
    schema = _schema(folder)
    for value in ("gone", None, 1):
        text = json.dumps({**schema, "default_layer": value})
        (folder / "schema.json").write_text(text)
        with pytest.raises(CytoplexError, match=r"CP-E122.*default_layer|CP-E122"):
            cp.scan(folder)


def test_qc_metrics_still_ask_for_a_layer(raw: Atlas, tmp_path: Path) -> None:
    for way in _ways(tmp_path):
        atlas = way(_logged(raw))
        with pytest.raises(ResolutionError, match="CP-E211"):
            atlas.filter(cp.qc.total_counts() > 1)


def test_export_writes_it_as_x(raw: Atlas, tmp_path: Path) -> None:
    plan = _logged(raw)
    expected = plan.layer("log1p").to_scipy().toarray()
    for way in _ways(tmp_path):
        atlas = way(plan)
        atlas.sink_h5ad(tmp_path / "out.h5ad", overwrite=True)
        written = anndata.read_h5ad(tmp_path / "out.h5ad")
        objects: list[Any] = [atlas.to_anndata(), written]
        for adata in objects:
            assert np.array_equal(adata.X.toarray(), expected)
            assert sorted(filter(None, adata.layers)) == ["counts", "normalized"]
    chosen: Any = plan.with_default_layer("counts").to_anndata()
    assert np.array_equal(chosen.X.toarray(), COUNTS)
    assert sorted(filter(None, chosen.layers)) == ["log1p", "normalized"]


def test_aggregate_records_its_layer(raw: Atlas, tmp_path: Path) -> None:
    groups = (
        _logged(raw)
        .with_cells(name=cp.col("cell_id").replace({"c1": "c0"}))
        .aggregate("name", layer="counts")
    )
    for way in _ways(tmp_path):
        assert way(groups).pull("g0").to_list() == [5.0, 0.0, 5.0]


def test_concat_keeps_a_layer_all_sources_agree_on(raw: Atlas, tmp_path: Path) -> None:
    def concat(*plans: Atlas) -> str | None:
        paths = [tmp_path / f"s{number}.cpx" for number in range(len(plans))]
        for plan, path in zip(plans, paths, strict=True):
            plan.sink_zarr(path, overwrite=True)
        target = tmp_path / "all.cpx"
        cp.concat(paths, target, on_duplicate_ids="suffix", overwrite=True)
        return cp.scan(target).default_layer

    logged = _logged(raw)
    assert concat(logged, logged) == "log1p"
    assert concat(logged, logged.with_default_layer("counts")) is None
    assert concat(logged, raw) is None
    assert concat(raw, logged) is None
    assert concat(raw, raw) is None


# What an export wrote reads back: `uns["cytoplex_x_layer"]` names `X`.

KEY = "cytoplex_x_layer"


@pytest.fixture(params=["counts", "raw"])
def exported(request: pytest.FixtureRequest, tmp_path: Path) -> tuple[str, Atlas]:
    """A plan whose raw layer is called ``counts`` or ``raw``, and that name."""
    adata = anndata.AnnData(
        COUNTS,
        obs=pd.DataFrame(index=[f"c{i}" for i in range(4)]),
        var=pd.DataFrame(index=["g0", "g1", "g2"]),
    )
    raw: str = request.param
    atlas = cp.from_anndata(adata, tmp_path / "source.cpx", layer=raw)
    return raw, atlas.normalize_total(1e4, layer=raw).log1p()


@pytest.mark.parametrize("default", [None, "raw layer", "normalized", "log1p"])
def test_an_export_reads_back(
    exported: tuple[str, Atlas], default: str | None, tmp_path: Path
) -> None:
    raw, plan = exported
    if default is not None:
        plan = plan.with_default_layer(raw if default == "raw layer" else default)
    name = {None: "log1p", "raw layer": raw}.get(default, default)
    path = tmp_path / "out.h5ad"
    plan.sink_h5ad(path)
    adata: Any = plan.to_anndata()
    assert dict(adata.uns) == dict(anndata.read_h5ad(path).uns) == {KEY: name}
    # What anndata writes again keeps the name.
    adata[:, :].copy().write_h5ad(tmp_path / "again.h5ad")
    cp.convert(path, tmp_path / "converted.cpx")
    cp.concat([path], tmp_path / "combined.cpx")
    backs = [
        cp.from_anndata(adata, tmp_path / "memory.cpx"),
        cp.from_anndata(plan.to_anndata(), tmp_path / "folder.cpx", layout="folder"),
        cp.scan(path),
        cp.scan(tmp_path / "again.h5ad"),
        cp.scan(tmp_path / "converted.cpx"),
        cp.scan(tmp_path / "combined.cpx"),
        cp.from_json(cp.scan(path).to_json()),
        cp.scan(path).collect(),
    ]
    for back in backs:
        assert sorted(back.layers) == sorted(plan.layers)
        assert back.default_layer == name
        for layer in plan.layers:
            found, expected = (
                atlas.layer(layer).to_scipy().toarray() for atlas in (back, plan)
            )
            assert np.array_equal(found, expected), layer
        for gene in ("g0", "g1", "g2"):
            assert back.select(gene).equals(plan.select(gene))
    # Exported once more, it is the same object.
    again: Any = backs[2].to_anndata()
    assert np.array_equal(again.X.toarray(), adata.X.toarray())
    assert dict(again.uns) == {KEY: name}


def test_a_given_layer_wins_over_the_record(
    exported: tuple[str, Atlas], tmp_path: Path
) -> None:
    raw, plan = exported
    path = tmp_path / "out.h5ad"
    plan.sink_h5ad(path)
    cp.convert(path, tmp_path / "a.cpx", layer="scaled")
    cp.concat([path], tmp_path / "b.cpx", layer="scaled")
    for back in (
        cp.scan(path, layer="scaled"),
        cp.scan(tmp_path / "a.cpx"),
        cp.scan(tmp_path / "b.cpx"),
        cp.from_anndata(plan.to_anndata(), tmp_path / "c.cpx", layer="scaled"),
    ):
        assert sorted(back.layers) == sorted([raw, "normalized", "scaled"])
        assert back.default_layer is None


def test_a_recorded_name_that_is_a_layer_too(raw: Atlas, tmp_path: Path) -> None:
    adata: Any = _logged(raw).to_anndata()
    adata.layers["log1p"] = adata.X.copy()
    adata.write_h5ad(tmp_path / "both.h5ad")
    for read in (
        lambda: cp.scan(tmp_path / "both.h5ad"),
        lambda: cp.convert(tmp_path / "both.h5ad", tmp_path / "a.cpx"),
        lambda: cp.from_anndata(adata, tmp_path / "b.cpx"),
    ):
        with pytest.raises(CytoplexError, match=r"(?s)CP-E103.*'log1p'.*layer="):
            read()
    back = cp.from_anndata(adata, tmp_path / "c.cpx", layer="X")
    assert sorted(back.layers) == ["X", "counts", "log1p", "normalized"]


@pytest.mark.parametrize(
    "value",
    ["", "a/b", ".hidden", "zarr.json", "x" * 300, "a\nb", "a\0b", 3, ["log1p"], None]
    + [{"name": "log1p"}, np.array(["log1p"]), b"log1p"],
)
def test_a_malformed_record_is_ignored(raw: Atlas, value: Any, tmp_path: Path) -> None:
    adata: Any = raw.with_default_layer("counts").to_anndata()
    adata.uns[KEY] = value
    back = cp.from_anndata(adata, tmp_path / "memory.cpx")
    assert back.layers == ["counts"]
    assert back.default_layer is None
    if value is None or isinstance(value, bytes) or value == "a\0b":
        return  # Not every anndata can write these to a file.
    adata.write_h5ad(tmp_path / "file.h5ad")
    scanned = cp.scan(tmp_path / "file.h5ad")
    assert scanned.layers == ["counts"]
    assert scanned.default_layer is None


def test_no_x_no_record(raw: Atlas) -> None:
    assert dict(raw.to_anndata().uns) == {}


def test_scanpy_leaves_the_record_alone(raw: Atlas, tmp_path: Path) -> None:
    sc: Any = pytest.importorskip("scanpy")
    adata: Any = _logged(raw).to_anndata()
    plain = adata.copy()
    del plain.uns[KEY]
    for each in (adata, plain):
        sc.pp.pca(each, n_comps=2)
        sc.pp.neighbors(each, n_neighbors=2)
        sc.pp.scale(each)
    assert np.array_equal(adata.X, plain.X)
    assert np.array_equal(adata.obsm["X_pca"], plain.obsm["X_pca"])
    # The record is of the export: `X` is scaled now, and `layer=` says so.
    assert adata.uns[KEY] == "log1p"
    back = cp.from_anndata(adata, tmp_path / "scaled.cpx", layer="scaled")
    assert sorted(back.layers) == ["counts", "normalized", "scaled"]
