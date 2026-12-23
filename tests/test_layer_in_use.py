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
import pandas as pd
import pytest
from cytoplex._cytoplex import Atlas
from cytoplex.errors import CytoplexError, ResolutionError
from polars.testing import assert_frame_equal

anndata = pytest.importorskip("anndata")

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
