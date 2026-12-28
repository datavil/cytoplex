"""The centred log-ratio of protein counts against muon and Seurat (issue #60).

What it does: compare ``normalize_clr`` in both directions with muon's ``prot.pp.clr`` on
``float64`` counts, and with the function in Seurat's ``NormalizeData``, written out here
from its source; check filters before and after the step, cells and features without counts,
one modality of a store with several, several thread counts and a memory limit, and what is
refused.

What it does not: compare with what Seurat computes (``test_r_references.py``), or with
muon's flavours ``stoeckius`` and ``standard``, which are other formulas (deviations.md).
"""

# scanpy, pandas and scipy ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from pathlib import Path
from typing import Any, Literal

import cytoplex
import numpy as np
import pytest
from cytoplex import cell_column, feature_column, qc

pytest.importorskip("muon")

from anndata import AnnData
from muon import prot
from numpy.typing import NDArray
from parity import tolerance
from parity.matrices import COUNT_MATRICES, MatrixName, make_matrix, paired
from parity.side_by_side import assert_close, to_dense
from scipy.sparse import csc_matrix, csr_matrix

Per = Literal["cell", "feature"]
PER: tuple[Per, ...] = ("cell", "feature")


def _muon(counts: NDArray[np.float64], per: Per) -> NDArray[np.float64]:
    axis = 1 if per == "cell" else 0
    adata = AnnData(csr_matrix(counts) if axis == 1 else csc_matrix(counts))
    prot.pp.clr(adata, axis=axis)
    return to_dense(adata.X)


def _seurat(counts: NDArray[np.float64], per: Per) -> NDArray[np.float64]:
    """``NormalizeData(normalization.method = "CLR")`` of Seurat 5 and 6: its function, on
    each cell (``margin = 2``) or each feature (``margin = 1``)."""

    def normalize(x: NDArray[np.float64]) -> NDArray[np.float64]:
        # log1p(x = x / (exp(x = sum(log1p(x = x[x > 0]), na.rm = TRUE) / length(x = x))))
        return np.log1p(x / np.exp(np.sum(np.log1p(x[x > 0])) / len(x)))

    return np.apply_along_axis(normalize, 1 if per == "cell" else 0, counts)


def _layer(atlas: cytoplex.Atlas, name: str = "clr") -> NDArray[np.float64]:
    return atlas.layer(name).to_scipy().toarray().astype(np.float64)


def _proteins(n_cells: int = 700, n_proteins: int = 30) -> AnnData:
    """Counts of a protein panel: high, dense, and of cells of very different depth."""
    rng = np.random.default_rng(60)
    group = rng.integers(0, 3, n_cells)
    staining = rng.lognormal(2.0, 1.5, n_proteins)
    fold = rng.choice([0.05, 1.0, 8.0], (3, n_proteins))
    depth = rng.lognormal(0.0, 0.6, n_cells)[:, None]
    counts = rng.poisson(staining * fold[group] * depth).astype(np.float32)
    adata = AnnData(csr_matrix(counts))
    adata.obs["batch"] = "a"
    adata.obs["group"] = group.astype(str)
    return adata


@pytest.mark.parametrize("per", PER)
@pytest.mark.parametrize("name", [*COUNT_MATRICES, "proteins"])
def test_it_is_muons_and_seurats(
    tmp_path: Path, name: MatrixName | Literal["proteins"], per: Per
) -> None:
    adata = _proteins() if name == "proteins" else make_matrix(name)
    counts = to_dense(adata.X)
    if name == "sparse":  # the cells and features without a count are in it
        assert not counts.any(axis=1).all()
        assert not counts.any(axis=0).all()
    atlas = paired(adata, tmp_path / "input").normalize_clr(layer="counts", per=per)
    values = _layer(atlas)
    assert_close(values, _muon(counts, per), relative=tolerance("clr.values"))
    assert_close(values, _seurat(counts, per), relative=tolerance("clr.values"))
    # As sparse as the counts, and never below 0.
    np.testing.assert_array_equal(values > 0, counts > 0)


def test_the_two_directions_differ_and_a_cell_is_the_default(tmp_path: Path) -> None:
    atlas = paired(_proteins(), tmp_path / "input")
    values = {per: _layer(atlas.normalize_clr(layer="counts", per=per)) for per in PER}
    default = _layer(atlas.normalize_clr(layer="counts"))
    np.testing.assert_array_equal(default, values["cell"])
    assert np.abs(values["cell"] - values["feature"]).max() > 0.5


@pytest.mark.parametrize("per", PER)
def test_the_means_are_of_what_reaches_the_step(tmp_path: Path, per: Per) -> None:
    adata = _proteins()
    counts = to_dense(adata.X)
    cells = (adata.obs["group"] != "2").to_numpy()
    features = counts[cells].sum(axis=0) >= 2_000
    assert 0 < features.sum() < len(features)
    atlas = (
        paired(adata, tmp_path / "input")
        .filter(cell_column("group") != "2")
        .filter(qc.feature_total_counts(layer="counts") >= 2_000)
        .normalize_clr(layer="counts", per=per)
    )
    expected = _muon(counts[cells][:, features], per)
    assert_close(_layer(atlas), expected, relative=tolerance("clr.values"))
    # Filters after the step do not change its means.
    first = atlas.features.to_polars()["feature_id"].to_list()[:3]
    group = (adata.obs["group"][cells] == "1").to_numpy()
    after = atlas.filter(cell_column("group") == "1").select_features(first)
    assert_close(
        _layer(after), expected[group][:, :3], relative=tolerance("clr.values")
    )
    several = atlas.filter(feature_column("feature_id").is_in(first))
    assert_close(_layer(several), expected[:, :3], relative=tolerance("clr.values"))


@pytest.mark.parametrize("per", PER)
def test_one_modality_of_a_store(tmp_path: Path, per: Per) -> None:
    proteins = _proteins()
    genes = proteins.copy()
    genes.X = csr_matrix(to_dense(proteins.X)[:, ::-1] + 1)
    store = tmp_path / "cite.cpx"
    cytoplex.sink_modalities(
        {
            "rna": paired(genes, tmp_path / "rna"),
            "protein": paired(proteins, tmp_path / "protein"),
        },
        store,
        cells="shared",
    )
    protein = cytoplex.scan(store).modality("protein")
    atlas = protein.normalize_clr(layer="counts", per=per)
    expected = _muon(to_dense(proteins.X), per)
    assert_close(_layer(atlas), expected, relative=tolerance("clr.values"))
    atlas.sink_zarr(tmp_path / "saved.cpx")
    saved = cytoplex.scan(tmp_path / "saved.cpx")
    np.testing.assert_array_equal(_layer(saved), _layer(atlas))


@pytest.mark.parametrize("per", PER)
def test_the_same_on_any_threads_and_memory(tmp_path: Path, per: Per) -> None:
    # More cells than one block holds.
    atlas = paired(_proteins(9_000), tmp_path / "input")
    atlas = atlas.normalize_clr(layer="counts", per=per)
    expected = atlas.layer("clr").to_scipy(threads=1)
    limit = atlas.estimate(threads=2)["peak_memory"]
    runs: tuple[dict[str, Any], ...] = (
        {"threads": 3},
        {"threads": 8},
        {"memory_limit": limit, "threads": 2},
    )
    for run in runs:
        matrix = atlas.layer("clr").to_scipy(**run)
        np.testing.assert_array_equal(matrix.data, expected.data)
        np.testing.assert_array_equal(matrix.indices, expected.indices)


def test_later_steps_read_it(tmp_path: Path) -> None:
    atlas = paired(_proteins(), tmp_path / "input").normalize_clr(layer="counts")
    text = str(atlas.pca(n_components=5, seed=0))
    assert text.startswith('PCA "clr" -> "X_pca"'), text
    labelled = (
        atlas.pca(n_components=5, seed=0)
        .neighbors(n_neighbors=10)
        .leiden(resolution=0.3, seed=0)
        .collect()
    )
    # No cluster mixes the simulated groups, whatever the depth of their cells.
    frame = labelled.cells.to_polars()
    assert frame["leiden"].n_unique() >= 3
    assert frame.select("leiden", "group").n_unique() == frame["leiden"].n_unique()


@pytest.mark.parametrize("per", PER)
def test_what_is_refused(tmp_path: Path, per: Per) -> None:
    adata = _proteins()
    atlas = paired(adata, tmp_path / "input")
    adata.X = csr_matrix(-to_dense(adata.X))
    negative = paired(adata, tmp_path / "negative")
    with pytest.raises(cytoplex.PlanError, match="layer holds -") as raised:
        negative.normalize_clr(layer="counts", per=per).collect()
    assert raised.value.code == "CP-E215"
    assert raised.value.fields["parameter"] == "layer"
    with pytest.raises(cytoplex.PlanError, match="'cell', 'feature'") as raised:
        atlas.normalize_clr(layer="counts", per="cells")  # type: ignore[arg-type]  # pyright: ignore[reportArgumentType]
    assert raised.value.code == "CP-E215"
    assert raised.value.fields["parameter"] == "per"
    once = atlas.normalize_clr(layer="counts", per=per)
    with pytest.raises(cytoplex.PlanError) as raised:
        once.normalize_clr(layer="counts", per=per)
    assert raised.value.code == "CP-E220"
    with pytest.raises(cytoplex.MissingMemberError) as raised:
        atlas.normalize_clr(layer="missing", per=per)
    assert raised.value.code == "CP-E109"


@pytest.mark.parametrize("per", PER)
def test_nothing_left_is_no_error(tmp_path: Path, per: Per) -> None:
    atlas = paired(_proteins(), tmp_path / "input")
    none = atlas.filter(cell_column("group") == "none")
    assert _layer(none.normalize_clr(layer="counts", per=per)).shape == (0, 30)


def test_the_plan_reads_back(tmp_path: Path) -> None:
    atlas = (
        paired(_proteins(), tmp_path / "input")
        .normalize_clr(layer="counts")
        .normalize_clr(layer="counts", into="by_protein", per="feature")
    )
    assert str(atlas).splitlines()[:2] == [
        'NORMALIZE_CLR "counts" -> "by_protein" per=feature',
        'NORMALIZE_CLR "counts" -> "clr" per=cell',
    ]
    assert str(cytoplex.from_json(atlas.to_json())) == str(atlas)
    assert not cytoplex.validate_plan(atlas.to_json())
