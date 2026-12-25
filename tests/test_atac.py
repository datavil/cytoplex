"""TF-IDF and LSI of accessibility matrices against muon (issue #46).

What it does: compare ``tfidf`` with muon's ``atac.pp.tfidf`` on ``float64`` counts, and
``lsi`` with ``atac.tl.lsi`` and with the exact SVD, on the matrices of
:mod:`parity.matrices`, on simulated peaks and on pbmc3k; check ``drop_first``, a
rank-deficient matrix, empty cells and features, several thread counts and a memory limit,
and what is refused.

What it does not: compare signs with muon, whose solver starts at random (cytoplex makes
each component's largest absolute loading positive).
"""

# scanpy, pandas and scipy ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import pytest
from cytoplex import cell_column, feature_column, qc

pytest.importorskip("muon")

from anndata import AnnData
from fixtures.interop import to_anndata
from fixtures.registry import load_fixture
from muon import atac
from numpy.typing import NDArray
from parity import tolerance
from parity.matrices import COUNT_MATRICES, MatrixName, make_matrix, paired
from parity.side_by_side import assert_close, to_dense
from scipy.linalg import subspace_angles, svd
from scipy.sparse import csr_matrix

OPTIONS: tuple[dict[str, Any], ...] = (
    {},
    {"scale_factor": 1.0},
    {"log_tf": False},
    {"log_idf": False},
    {"log_tf": False, "log_idf": False},
    {"log_tf": False, "log_idf": False, "log_tfidf": True, "scale_factor": 100.0},
)


def _tfidf(counts: NDArray[np.float64], **options: Any) -> NDArray[np.float64]:
    """muon's ``tfidf`` of ``counts``, which divides 0 by 0 on its way to 0."""
    adata = AnnData(csr_matrix(counts))
    with np.errstate(invalid="ignore", divide="ignore"):
        atac.pp.tfidf(adata, **options)
    return to_dense(adata.X)


def _svd(
    values: NDArray[np.float64],
) -> tuple[NDArray[np.float64], NDArray[np.float64], NDArray[np.float64]]:
    """The left vectors, singular values and right vectors (as columns), each right
    vector's largest absolute value positive as cytoplex's."""
    left, singular, right = svd(values, full_matrices=False)
    signs = np.sign(right[np.arange(len(right)), np.abs(right).argmax(axis=1)])
    return left * signs, singular, (right.T * signs)


def _standardised(vectors: NDArray[np.float64]) -> NDArray[np.float64]:
    return (vectors - vectors.mean(axis=0)) / vectors.std(axis=0)


def _layer(atlas: cytoplex.Atlas, name: str = "tfidf") -> NDArray[np.float64]:
    return to_dense(atlas.collect().to_anndata().layers[name])


def _peaks(n_cells: int = 900, n_peaks: int = 600) -> AnnData:
    """A sparse accessibility matrix of four cell types, whose first components are well
    apart, with a wide range of depths."""
    rng = np.random.default_rng(46)
    kind = rng.integers(0, 4, n_cells)
    openness = rng.beta(0.6, 6.0, n_peaks)
    fold = np.array([1.0, 2.2, 3.4, 4.6])
    boost = np.ones((4, n_peaks))
    for row in range(4):
        boost[row, row * 100 : row * 100 + 100] = 1 + fold[row]
    depth = rng.lognormal(0.0, 0.5, n_cells)[:, None]
    counts = rng.poisson(openness * boost[kind] * depth).astype(np.float32)
    adata = AnnData(csr_matrix(counts))
    adata.obs["batch"] = np.where(kind < 2, "a", "b")
    adata.obs["group"] = kind.astype(str)
    return adata


@pytest.mark.parametrize("options", OPTIONS, ids=str)
@pytest.mark.parametrize("name", COUNT_MATRICES)
def test_tfidf_is_muons(
    tmp_path: Path, name: MatrixName, options: dict[str, Any]
) -> None:
    adata = make_matrix(name)
    atlas = paired(adata, tmp_path / "input").tfidf(layer="counts", **options)
    expected = _tfidf(to_dense(adata.X).astype(np.float64), **options)
    if name == "sparse":  # the cells and features without a count are in it
        assert not to_dense(adata.X).any(axis=1).all()
        assert not to_dense(adata.X).any(axis=0).all()
    assert_close(_layer(atlas), expected, relative=tolerance("tfidf.values"))


def test_the_totals_are_of_what_reaches_the_step(tmp_path: Path) -> None:
    adata = _peaks()
    keep_cells = (adata.obs["group"] != "3").to_numpy()
    kept_features = to_dense(adata.X)[keep_cells].sum(axis=0) >= 40
    atlas = (
        paired(adata, tmp_path / "input")
        .filter(cell_column("group") != "3")
        .filter(qc.feature_total_counts(layer="counts") >= 40)
        .tfidf(layer="counts")
    )
    counts = to_dense(adata.X)[keep_cells][:, kept_features].astype(np.float64)
    expected = _tfidf(counts)
    assert_close(_layer(atlas), expected, relative=tolerance("tfidf.values"))
    # A filter after the step does not change its totals.
    after = atlas.filter(cell_column("group") == "1")
    assert_close(
        _layer(after),
        expected[(adata.obs["group"][keep_cells] == "1").to_numpy()],
        relative=tolerance("tfidf.values"),
    )


@pytest.mark.parametrize("scale_embeddings", [True, False])
def test_lsi_is_muons(tmp_path: Path, scale_embeddings: bool) -> None:
    adata = _peaks()
    n_components = 5
    atlas = (
        paired(adata, tmp_path / "input")
        .tfidf(layer="counts")
        .lsi(n_components=n_components, seed=0, scale_embeddings=scale_embeddings)
    )
    left, singular, right = _svd(_tfidf(to_dense(adata.X).astype(np.float64)))
    expected = _standardised(left) if scale_embeddings else left
    embedding = atlas.embedding("X_lsi")
    values = embedding.to_numpy()
    assert values.shape == (adata.n_obs, n_components)
    np.testing.assert_allclose(
        values,
        expected[:, :n_components],
        rtol=0,
        atol=tolerance("lsi.values") * expected[:, :n_components].std(),
    )
    np.testing.assert_allclose(
        atlas.embedding("X_lsi_loadings").to_numpy(),
        right[:, :n_components],
        rtol=0,
        atol=tolerance("lsi.values") * right[:, :n_components].std(),
    )
    # muon's `stdev` is the root of the variance.
    frame = embedding.variance_ratio()
    assert_close(
        frame["variance"].sqrt().to_numpy(),
        singular[:n_components] / np.sqrt(adata.n_obs - 1),
        relative=tolerance("lsi.stdev"),
    )
    assert_close(
        frame["variance_ratio"].to_numpy(),
        singular[:n_components] ** 2 / (singular**2).sum(),
        relative=tolerance("lsi.stdev"),
    )

    # And muon itself, its signs aside.
    reference = AnnData(csr_matrix(_tfidf(to_dense(adata.X).astype(np.float64))))
    atac.tl.lsi(reference, scale_embeddings=scale_embeddings, n_comps=n_components)
    theirs = np.asarray(reference.obsm["X_lsi"])
    theirs = theirs * np.sign((theirs * expected[:, :n_components]).sum(axis=0))
    np.testing.assert_allclose(
        values, theirs, rtol=0, atol=tolerance("lsi.values") * theirs.std()
    )
    assert_close(
        frame["variance"].sqrt().to_numpy(),
        reference.uns["lsi"]["stdev"],
        relative=tolerance("lsi.stdev"),
    )


@pytest.mark.parametrize("name", ["batches", "wide", "integers"])
def test_lsi_spans_the_first_components(tmp_path: Path, name: MatrixName) -> None:
    """The signs and order of close components aside: the space they span."""
    adata = make_matrix(name)
    atlas = paired(adata, tmp_path / "input").tfidf(layer="counts")
    atlas = atlas.lsi(n_components=10, seed=3, scale_embeddings=False)
    left, singular, _ = _svd(_tfidf(to_dense(adata.X).astype(np.float64)))
    values = atlas.embedding("X_lsi").to_numpy().astype(np.float64)
    angle = subspace_angles(values, left[:, :10]).max()
    print(name, "largest angle", angle, "gap", 1 - singular[10] / singular[9])
    assert angle < tolerance("lsi.angle")


def test_pbmc3k_with_fifty_components(tmp_path: Path) -> None:
    """Real sparse counts at the default size, against the exact SVD."""
    adata = to_anndata(load_fixture("pbmc3k"))
    atlas = paired(adata, tmp_path / "input").tfidf(layer="counts").lsi(seed=0)
    result = atlas.collect()
    counts = to_dense(adata.X).astype(np.float64)
    expected = _tfidf(counts[:, counts.any(axis=0)])
    # The squared singular values and left vectors, from the smaller Gram matrix.
    eigenvalues, vectors = np.linalg.eigh(expected @ expected.T)
    singular = np.sqrt(eigenvalues[::-1][:51])
    assert_close(
        result.embedding("X_lsi").variance_ratio()["variance"].sqrt().to_numpy(),
        singular[:50] / np.sqrt(adata.n_obs - 1),
        relative=tolerance("lsi.stdev"),
    )
    left = _standardised(vectors[:, ::-1][:, :50])
    values = result.embedding("X_lsi").to_numpy().astype(np.float64)
    angle = subspace_angles(values, left).max()
    print("largest angle", angle, "gap", 1 - singular[50] / singular[49])
    assert angle < tolerance("lsi.angle")


def test_drop_first(tmp_path: Path) -> None:
    atlas = paired(_peaks(), tmp_path / "input").tfidf(layer="counts")
    whole = atlas.lsi(n_components=6, seed=0)
    rest = atlas.lsi(n_components=6, seed=0, drop_first=True)
    assert [
        embedding["width"]
        for embedding in rest.schema()["embeddings"]
        if embedding["name"] == "X_lsi"
    ] == [5]
    for name in ("X_lsi", "X_lsi_loadings"):
        np.testing.assert_array_equal(
            rest.embedding(name).to_numpy(), whole.embedding(name).to_numpy()[:, 1:]
        )
    for name in ("variance", "variance_ratio"):
        assert (
            rest.embedding("X_lsi").variance_ratio()[name].to_list()
            == whole.embedding("X_lsi").variance_ratio()[name].to_list()[1:]
        )
    # The first component is the depth of the cells.
    depth = atlas.with_cells(n=qc.total_counts(layer="counts")).pull(cell_column("n"))
    first = whole.embedding("X_lsi").to_numpy()[:, 0]
    assert np.corrcoef(first, np.log(depth.to_numpy()))[0, 1] > 0.8


def test_neighbors_take_it(tmp_path: Path) -> None:
    adata = _peaks()
    atlas = (
        paired(adata, tmp_path / "input")
        .tfidf(layer="counts")
        .lsi(n_components=6, seed=0, drop_first=True)
        .neighbors(n_neighbors=10)
        .leiden(resolution=0.5, seed=0)
        .collect()
    )
    assert "leiden" in atlas.cells.columns
    values = atlas.embedding("X_lsi").to_numpy()
    distances = np.linalg.norm(values[:, None] - values[None], axis=2)
    expected = np.sort(distances, axis=1)[:, 1:10]
    graph = atlas.graph("distances").to_scipy()
    np.testing.assert_allclose(
        np.sort(graph.data.reshape(adata.n_obs, 9), axis=1), expected, rtol=1e-4
    )


def test_components_beyond_the_rank_are_zero(tmp_path: Path) -> None:
    """Not rounding scaled up to a standard deviation of 1, as muon gives."""
    rng = np.random.default_rng(1)
    profiles = rng.integers(0, 5, (3, 40))
    counts = profiles[rng.integers(0, 3, 60)] * rng.integers(1, 4, (60, 1))
    adata = AnnData(csr_matrix(counts.astype(np.float32)))
    adata.obs["batch"] = "a"
    adata.obs["group"] = "a"
    atlas = paired(adata, tmp_path / "input")
    for scale_embeddings in (True, False):
        values = (
            atlas.lsi(
                layer="counts",
                n_components=6,
                seed=0,
                scale_embeddings=scale_embeddings,
            )
            .embedding("X_lsi")
            .to_numpy()
        )
        assert np.isfinite(values).all()
        assert values[:, :3].any(axis=0).all()
        assert not values[:, 3:].any()


def test_the_same_on_any_threads_and_memory(tmp_path: Path) -> None:
    atlas = paired(_peaks(), tmp_path / "input").tfidf(layer="counts")
    lsi = atlas.lsi(n_components=8, seed=5)
    expected = lsi.embedding("X_lsi").to_numpy(threads=1)
    limit = lsi.estimate(threads=2)["peak_memory"]
    runs: tuple[dict[str, Any], ...] = (
        {"threads": 4},
        {"threads": 3},
        {"memory_limit": limit, "threads": 2},
    )
    for run in runs:
        np.testing.assert_array_equal(lsi.embedding("X_lsi").to_numpy(**run), expected)
    one, four = (atlas.layer("tfidf").to_scipy(threads=threads) for threads in (1, 4))
    np.testing.assert_array_equal(one.data, four.data)
    np.testing.assert_array_equal(one.indices, four.indices)
    # Saved and read back, the variances too.
    lsi.sink_zarr(tmp_path / "saved.cpx")
    saved = cytoplex.scan(tmp_path / "saved.cpx")
    np.testing.assert_array_equal(saved.embedding("X_lsi").to_numpy(), expected)
    assert (
        saved.embedding("X_lsi")
        .variance_ratio()
        .equals(lsi.embedding("X_lsi").variance_ratio())
    )


def test_what_is_refused(tmp_path: Path) -> None:
    adata = make_matrix("batches")
    atlas = paired(adata, tmp_path / "input")
    adata.X = csr_matrix(-to_dense(adata.X))
    negative = paired(adata, tmp_path / "negative")
    one = atlas.filter(cell_column("batch") == "none")
    two = atlas.take_cells(atlas.cells.to_polars().to_series(0)[:2].to_list())
    for run, parameter in (
        (lambda: atlas.tfidf(layer="counts", scale_factor=0), "scale_factor"),
        (lambda: atlas.tfidf(layer="counts", log_tfidf=True), "log_tfidf"),
        (
            lambda: atlas.tfidf(layer="counts", log_tfidf=True, log_tf=False),
            "log_tfidf",
        ),
        (lambda: negative.tfidf(layer="counts").collect(), "layer"),
        (lambda: atlas.lsi(layer="counts", n_components=0, seed=0), "n_components"),
        (lambda: atlas.lsi(layer="counts", n_components=501, seed=0), "n_components"),
        (lambda: atlas.lsi(layer="counts", seed=-1), "seed"),
        (
            lambda: atlas.lsi(layer="counts", n_components=1, seed=0, drop_first=True),
            "n_components",
        ),
        (lambda: one.lsi(layer="counts", seed=0).collect(), "layer"),
        (lambda: two.lsi(layer="counts", n_components=3, seed=0).collect(), None),
        (
            lambda: two.lsi(layer="counts", seed=0, drop_first=True).collect(),
            "drop_first",
        ),
    ):
        with pytest.raises(cytoplex.PlanError) as raised:
            run()
        assert raised.value.code == "CP-E215"
        if parameter is not None:
            assert raised.value.fields["parameter"] == parameter, raised.value
        assert "pca" not in str(raised.value)


def test_the_plan_reads_back(tmp_path: Path) -> None:
    atlas = (
        paired(make_matrix("dense"), tmp_path / "input")
        .tfidf(layer="counts", scale_factor=1, log_tf=False)
        .lsi(n_components=7, seed=4, drop_first=True, scale_embeddings=False)
        .lsi(layer="counts", seed=1, into="other")
    )
    assert str(cytoplex.from_json(atlas.to_json())) == str(atlas)
    assert "n_components=auto" in str(atlas)
    assert not cytoplex.validate_plan(atlas.to_json())
    kept = atlas.filter(feature_column("feature_id").is_not_null())
    assert kept.collect().embedding("X_lsi").to_numpy().shape == (300, 6)
