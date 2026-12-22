"""Issue #1: ``pca`` runs until its components have settled.

Done when: on scaled data (a flat spectrum: no component stands far above the next
one) the variances, the span of the components and each cell's nearest neighbours in
the embedding are those of the exact PCA, within ``tests/parity/tolerances.toml``.
With the fixed 9 products of before, 30 and 50 components of pbmc3k's scaled 2,000
highly variable genes missed the span by 0.23 and 0.14 rad and shared 90% and 95% of
the neighbours, and the log values of every feature missed them too. The exact PCA is
LAPACK's eigendecomposition of the centred matrix's Gram matrix, in ``float64``.

Also: a PCA that has not settled at the pass limit gives its result with a
``UserWarning``, and one that has gives none. The rule itself, the thread
counts (R11) and data of a low rank are ``crates/cytoplex-exec/tests/it/pca.rs``.
"""

import tarfile
import warnings
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import numpy.typing as npt
import pytest
from cytoplex import Atlas, feature_column
from fixtures.pbmc import _MEMBER_PREFIX, fetch_pbmc3k  # pyright: ignore[reportPrivateUsage]
from parity import tolerance

# anndata and scipy ship without complete type information; strict pyright sees their
# members as unknown.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false

N_TOP_GENES = 2000
N_NEIGHBORS = 15

Matrix = npt.NDArray[np.float64]


@pytest.fixture(scope="module")
def pbmc3k(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """pbmc3k as a store, converted from its 10x matrix directory."""
    directory = tmp_path_factory.mktemp("pbmc3k")
    matrix = directory / "hg19"
    matrix.mkdir()
    with tarfile.open(fetch_pbmc3k()) as archive:
        for name in ["matrix.mtx", "genes.tsv", "barcodes.tsv"]:
            member = archive.extractfile(_MEMBER_PREFIX + name)
            assert member is not None
            (matrix / name).write_bytes(member.read())
    store = directory / "pbmc3k.cpx"
    cytoplex.convert(matrix, store)
    return store


def _log1p(store: Path) -> Atlas:
    return (
        cytoplex.scan(store)
        .normalize_total(1e4, layer="counts", into="normalized")
        .log1p(layer="normalized", into="log1p")
    )


def _exact(values: Matrix) -> tuple[Matrix, Matrix, Matrix]:
    """The variances, loadings (features x components) and embedding of every component."""
    centred = values - values.mean(axis=0)
    n_cells, n_features = centred.shape
    if n_features <= n_cells:
        squares, loadings = np.linalg.eigh(centred.T @ centred)
        order = slice(None, None, -1)
        squares, loadings = squares[order], loadings[:, order]
        embedding = centred @ loadings
    else:
        squares, left = np.linalg.eigh(centred @ centred.T)
        order = slice(None, None, -1)
        # The smallest one is 0 (the centring takes one direction).
        squares, left = squares[order][:-1], left[:, order][:, :-1]
        embedding = left * np.sqrt(squares)
        loadings = centred.T @ left / np.sqrt(squares)
    return squares / (n_cells - 1), loadings, embedding


def _largest_angle(left: Matrix, right: Matrix) -> float:
    """The largest principal angle (radians) between two spans."""
    left, right = np.linalg.qr(left)[0], np.linalg.qr(right)[0]
    sine = np.linalg.norm(left - right @ (right.T @ left), ord=2)
    return float(np.arcsin(min(1.0, float(sine))))


def _neighbors(embedding: Matrix) -> list[set[int]]:
    """Each cell's nearest other cells."""
    squares = (embedding**2).sum(axis=1)
    distances = squares[:, None] + squares - 2 * embedding @ embedding.T
    np.fill_diagonal(distances, np.inf)
    nearest = np.argpartition(distances, N_NEIGHBORS, axis=1)[:, :N_NEIGHBORS]
    return [set(row) for row in nearest.tolist()]


@pytest.mark.parametrize("data", ["scaled", "log1p of every feature"])
def test_the_components_are_the_exact_ones(pbmc3k: Path, data: str) -> None:
    if data == "scaled":
        # As scanpy's tutorials: the highly variable genes, scaled and clipped.
        layer = "scaled"
        plan = (
            _log1p(pbmc3k)
            .highly_variable_genes(layer="log1p", n_top_genes=N_TOP_GENES)
            .filter(feature_column("highly_variable"))
            .scale(layer="log1p", into=layer, max_value=10)
        )
    else:
        layer = "log1p"
        plan = _log1p(pbmc3k)
    values = plan.layer(layer).to_dense(max_bytes=1 << 30)
    values = np.asarray(values, dtype=np.float64)
    expressed = values.any(axis=0)
    values = values[:, expressed]
    variances, loadings, embedding = _exact(values)
    for n_components in [10, 30, 50]:
        pca = plan.pca(layer=layer, n_components=n_components, seed=0)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            found = pca.embedding("X_pca").to_numpy().astype(np.float64)
            weights = pca.embedding("X_pca_loadings").to_numpy().astype(np.float64)
        weights = weights[expressed]
        expected = variances[:n_components]
        error = float(np.max(np.abs(found.var(axis=0, ddof=1) / expected - 1)))
        angle = _largest_angle(weights, loadings[:, :n_components])
        both = zip(
            _neighbors(found), _neighbors(embedding[:, :n_components]), strict=True
        )
        shared = float(np.mean([len(a & b) / N_NEIGHBORS for a, b in both]))
        measured = (
            f"{data}, {n_components} components: variance {error:.1e}, "
            f"angle {angle:.1e}, shared neighbours {shared:.4f}"
        )
        print(measured)
        assert error <= tolerance("pca.variance"), measured
        if n_components == 10:
            assert angle <= tolerance("pca.leading_angle"), measured
        assert angle <= tolerance("pca.all_angle"), measured
        assert shared >= tolerance("pca.shared_neighbors"), measured


def test_a_pca_that_has_not_settled_warns_and_gives_its_result(tmp_path: Path) -> None:
    anndata: Any = pytest.importorskip("anndata")
    scipy_sparse: Any = pytest.importorskip("scipy.sparse")
    # One feature per cell, their squares evenly spread: 2,000 variances without a gap.
    squares = np.linspace(1, 0.01, 2000)
    matrix = scipy_sparse.csr_matrix(np.diag(np.sqrt(squares)).astype(np.float32))
    source = tmp_path / "even.h5ad"
    anndata.AnnData(matrix).write_h5ad(source)
    cytoplex.convert(source, tmp_path / "even.cpx", layer="values")
    plan = cytoplex.scan(tmp_path / "even.cpx").pca(
        layer="values", n_components=2, seed=0
    )
    message = r"pca\(layer='values', n_components=2\) did not converge in 32 passes"
    with pytest.warns(UserWarning, match=message) as caught:
        collected = plan.collect()
    assert len(caught) == 1
    assert caught[0].filename == __file__
    embedding = collected.embedding("X_pca").to_numpy()
    assert embedding.shape == (2000, 2)
    assert np.isfinite(embedding).all()
    # The sink warns too, and has written its store.
    with pytest.warns(UserWarning, match=message):
        plan.sink_zarr(tmp_path / "out.cpx")
    written = cytoplex.scan(tmp_path / "out.cpx").embedding("X_pca").to_numpy()
    assert written.tobytes() == embedding.tobytes()


def test_explain_and_estimate_give_the_pass_limit(pbmc3k: Path) -> None:
    plan = cytoplex.scan(pbmc3k).pca(layer="counts", n_components=5, seed=0)
    assert "passes<=32 (statistics<=32 apply=0)" in plan.explain()
    node = plan.explain(format="json")["optimized"]["nodes"][0]
    assert (node["passes"], node["stops_early"]) == (32, True)
    scan = plan.explain(format="json")["optimized"]["nodes"][-1]
    assert (scan["passes"], scan["stops_early"]) == (1, False)
    estimate = plan.estimate()
    assert (estimate["passes"], estimate["passes_saved"]) == (1, 32)
