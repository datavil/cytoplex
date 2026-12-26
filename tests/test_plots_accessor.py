"""Issue 50: ``Atlas.pl``, cellestial's plots called on an atlas.

A stand-in cellestial covers what cytoplex decides (which functions are offered, what is
passed on, every error); with a real one that reads this version's atlases, each kind of
plot is drawn both ways and compared.
"""

import inspect
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import Any

import cytoplex
import pytest
from cytoplex import _plots
from test_plotting import _store  # pyright: ignore[reportPrivateUsage]

# cellestial and ggrust ship without complete type information.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false
# pyright: reportAttributeAccessIssue=false


@pytest.fixture
def atlas(tmp_path: Path) -> cytoplex.Atlas:
    return cytoplex.scan(_store(tmp_path)).with_default_layer("counts")


def umap(data: "AnnData | Atlas", key: str | None = None, **options: object) -> Any:  # noqa: F821  # pyright: ignore
    """Draw a UMAP."""
    return data, key, options


def spatial(data: "AnnData | SpatialData") -> None:  # noqa: F821  # pyright: ignore
    raise AssertionError(data)


def layout(plots: "list[object]") -> None:
    raise AssertionError(plots)


@pytest.fixture
def stand_in(monkeypatch: pytest.MonkeyPatch) -> ModuleType:
    module: Any = ModuleType("cellestial")
    module.__version__ = "1.1.1"
    module.umap, module.spatial, module.layout = umap, spatial, layout
    module.RED = "#ff0000"
    module.__all__ = ["RED", "layout", "spatial", "umap"]
    monkeypatch.setitem(sys.modules, "cellestial", module)
    return module


@pytest.mark.usefixtures("stand_in")
def test_a_plot_gets_the_atlas_first_and_every_argument(atlas: cytoplex.Atlas) -> None:
    data, key, options = atlas.pl.umap("leiden", size=2)
    assert data is atlas
    assert (key, options) == ("leiden", {"size": 2})
    # help() and the notebook's signature: cellestial's own, without the atlas.
    assert inspect.getdoc(atlas.pl.umap) == "Draw a UMAP."
    assert list(inspect.signature(atlas.pl.umap).parameters) == ["key", "options"]


@pytest.mark.usefixtures("stand_in")
def test_dir_lists_the_plots_that_read_an_atlas(atlas: cytoplex.Atlas) -> None:
    assert dir(atlas.pl) == ["umap"]
    assert not hasattr(atlas.pl, "_repr_html_")
    assert hasattr(atlas.pl, "umap") and not hasattr(atlas.pl, "RED")


@pytest.mark.usefixtures("stand_in")
@pytest.mark.parametrize(
    ("name", "message"),
    [
        ("umpa", "no such plot of an atlas; did you mean 'umap'"),
        ("qqqq", "dir(atlas.pl) lists the plots"),
        ("spatial", "cellestial.spatial(atlas.to_anndata("),
        ("layout", "use cellestial.layout"),
    ],
)
def test_another_name_is_refused(
    atlas: cytoplex.Atlas, name: str, message: str
) -> None:
    with pytest.raises(cytoplex.errors.PlotNotFoundError) as raised:
        getattr(atlas.pl, name)
    assert isinstance(raised.value, AttributeError)
    assert message in str(raised.value)


@pytest.mark.parametrize("version", ["1.0.2", "1.1.0"])
def test_an_older_cellestial_is_refused(
    atlas: cytoplex.Atlas, stand_in: Any, version: str
) -> None:
    stand_in.__version__ = version
    with pytest.raises(ImportError, match=rf"1\.1\.1 or later, and {version}"):
        atlas.pl.umap("leiden")


def test_without_cellestial_the_error_says_what_to_install(
    atlas: cytoplex.Atlas, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setitem(sys.modules, "cellestial", None)
    plots = atlas.pl  # nothing is imported yet
    with pytest.raises(ModuleNotFoundError, match=r"cytoplex\[plot\]"):
        plots.umap("leiden")


def test_the_accessor_imports_nothing(tmp_path: Path) -> None:
    code = (
        "import sys, cytoplex\n"
        f"atlas = cytoplex.scan({str(_store(tmp_path))!r})\n"
        "repr(atlas.pl)\n"
        "assert not {'cellestial', 'anndata'} & set(sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_every_kind_of_plot_equals_cellestials_of_an_anndata(tmp_path: Path) -> None:
    pytest.importorskip("ggrust")
    cellestial = pytest.importorskip("cellestial")
    try:
        _plots._cellestial()  # pyright: ignore[reportPrivateUsage]
    except ImportError as error:
        pytest.skip(str(error))
    from fixtures.interop import to_anndata
    from fixtures.registry import load_fixture
    from ggrust import aes

    source = tmp_path / "pbmc.h5ad"
    to_anndata(load_fixture("pbmc3k"))[:600].copy().write_h5ad(source)
    atlas = (
        cytoplex.scan(source)
        .with_cells(n_counts=cytoplex.qc.total_counts(layer="counts"))
        .normalize_total(layer="counts")
        .log1p()
        .with_default_layer("log1p")
        .pca(n_components=10, seed=0)
        .neighbors()
        .umap(seed=0)
        .leiden(seed=0)
        .collect()
    )
    adata = atlas.to_anndata(var_names="symbol")
    features = ["CD14", "MS4A1", "NKG7"]
    calls: dict[str, dict[str, Any]] = {
        "umap": {"key": "CD14"},
        "violin": {"key": "CD14", "group_by": "leiden"},
        "histogram": {"key": "n_counts"},
        "bar": {"mapping": aes(x="leiden")},
        "dotplot": {"keys": features, "group_by": "leiden"},
        "matrixplot": {"keys": features, "group_by": "leiden"},
        "highest_expressed_genes": {"n": 5},
    }
    assert set(calls) <= set(dir(atlas.pl))
    for name, arguments in calls.items():
        plot: Callable[..., Any] = getattr(atlas.pl, name)
        drawn, expected = (
            plot(**arguments),
            getattr(cellestial, name)(adata, **arguments),
        )
        drawn.build()
        frame, other = drawn.data, expected.data
        assert frame.height == other.height > 0, name
        for column in set(frame.columns) & set(other.columns):
            ours, theirs = frame[column], other[column]
            if ours.dtype.is_float():
                assert (ours - theirs).abs().max() < 1e-4, (name, column)
            else:
                assert ours.cast(str).to_list() == theirs.cast(str).to_list(), (
                    name,
                    column,
                )
