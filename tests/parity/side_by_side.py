"""Run one step on scanpy and cytoplex at once and compare the results.

What it does: :class:`SideBySide` holds one dataset as an AnnData and as an atlas; each
step method runs scanpy's function on the first and cytoplex's on the second with the
same parameters, then asserts that they agree within ``tolerances.toml`` (cell and feature
IDs in order, the matrix after the step, the columns it adds). Steps chain in any
order, so a workflow is a list of calls and each of its steps is checked.

How the steps that are free to differ are compared:

- ``pca``: subspace angle and explained variance (the trailing components of a flat
  spectrum rotate), and the leading components one by one;
- ``neighbors``: on scanpy's embedding, so every row's neighbours must be equal;
- ``leiden``: partition quality and agreement (ARI) over seeds.

What it does not: compare UMAP or Scrublet (the Rust parity tests do), or say which
side is right when they differ.

The calls of ``tolerance`` are here and not in the test files because
``tests/test_parity_suite.py`` asks the table to name every test file that calls it.
"""

# scanpy, pandas, scipy and scikit-learn ship without complete type information;
# strict pyright cannot see their types, so the unknown-type checks are relaxed in
# this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import math
from itertools import product
from pathlib import Path
from typing import Literal
from unittest.mock import patch

import numba
import numpy as np
import pandas as pd
import polars
import scanpy as sc
from anndata import AnnData
from cytoplex import _cytoplex, cell_column, feature_column, qc
from fixtures.make_reference import (
    _rb_quality,  # pyright: ignore[reportPrivateUsage]
)
from numpy.typing import NDArray
from scanpy.preprocessing._highly_variable_genes import (
    _get_disp_stats,  # pyright: ignore[reportPrivateUsage]
    _get_mean_bins,  # pyright: ignore[reportPrivateUsage]
)
from scipy.linalg import subspace_angles
from scipy.sparse import csr_matrix, issparse

from parity import tolerance
from parity.matrices import MatrixName, make_matrix, paired

HvgFlavor = Literal["seurat", "cell_ranger", "seurat_v3"]
TestMethod = Literal["t-test", "wilcoxon"]

#: The columns `highly_variable_genes` writes on both sides, per flavor.
_HVG_COLUMNS: dict[HvgFlavor, tuple[str, ...]] = {
    "seurat": ("means", "dispersions", "dispersions_norm"),
    "cell_ranger": ("means", "dispersions", "dispersions_norm"),
    "seurat_v3": ("means", "variances", "variances_norm"),
}


def to_dense(matrix: object) -> NDArray[np.float64]:
    """A sparse or dense matrix as a dense ``float64`` array."""
    if issparse(matrix):
        matrix = matrix.toarray()  # pyright: ignore[reportAttributeAccessIssue]
    return np.asarray(matrix, dtype=np.float64)


def column(frame: polars.DataFrame, name: str) -> NDArray[np.float64]:
    """A numeric or boolean column as ``float64``, null as NaN."""
    return frame[name].cast(polars.Float64).fill_null(float("nan")).to_numpy()


def assert_close(
    actual: object, expected: object, *, relative: float = 0.0, absolute: float = 0.0
) -> None:
    """Assert equal shapes, NaN positions and infinities, and values within the sum of
    both tolerances."""
    np.testing.assert_allclose(
        np.asarray(actual, dtype=np.float64),
        np.asarray(expected, dtype=np.float64),
        rtol=relative,
        atol=absolute,
    )


def _rounded_once(x: object, out: NDArray[np.generic] | None = None) -> object:
    """``numpy.expm1``, for ``float32`` through ``float64`` and rounded once."""
    if issparse(x):
        result = x.copy()  # pyright: ignore[reportAttributeAccessIssue]
        result.data = _rounded_once(result.data)
        return result
    values = np.asarray(x)
    exact = _NUMPY_EXPM1(values.astype(np.float64)).astype(values.dtype)
    if out is None:
        return exact
    out[...] = exact
    return out


_NUMPY_EXPM1 = np.expm1


def scanpy_highly_variable_genes(
    adata: AnnData,
    *,
    flavor: HvgFlavor,
    n_top_genes: int | None,
    batch_key: str | None = None,
    layer: str | None = None,
) -> pd.DataFrame:
    """The table of ``sc.pp.highly_variable_genes``, on the elementary functions cytoplex
    calls.

    numpy's own ``expm1`` (``float32``) and ``log10`` are one rounding step off on some
    inputs, and on other inputs on each processor. That is enough to change scanpy's
    answer: the loess of ``seurat_v3`` splits at a tied ``log10(mean)`` or not, and a
    normalised dispersion divides by the small spread of its bin (``deviations.md``)."""
    numba.njit(
        lambda: 0
    )()  # numba reads numpy's functions once, before they are replaced
    log10 = np.vectorize(math.log10, otypes=[np.float64])
    with patch.object(np, "expm1", _rounded_once), patch.object(np, "log10", log10):
        table = sc.pp.highly_variable_genes(
            adata,
            layer=layer,
            flavor=flavor,
            n_top_genes=n_top_genes,
            batch_key=batch_key,
            inplace=False,
        )
    assert table is not None
    return table


def hvg_has_one_answer(
    adata: AnnData, flavor: HvgFlavor, n_top_genes: int | None, batch_key: str | None
) -> tuple[bool, bool]:
    """Whether the normalised columns of ``sc.pp.highly_variable_genes``, and its flags,
    are more than rounding.

    A normalised dispersion is ``(value - average) / deviation`` within a bin of features
    (of one batch). Where a bin's dispersions are all equal that is 0/0, and rounding
    makes it NaN or an infinity of either sign (scanpy changes its own answer between
    ``float32`` and ``float64`` input). The flags follow it, and they are also open where
    features tie at the cutoff (``deviations.md``).
    """
    near = tolerance("hvg.statistics")
    parts = [adata]
    if batch_key is not None:
        labels = adata.obs[batch_key]
        parts = [adata[labels == label].copy() for label in np.unique(labels)]
    normalized = flags = True
    for part in parts:
        if batch_key is not None:
            part = part[:, to_dense(part.X).any(axis=0)].copy()
        table = scanpy_highly_variable_genes(
            part, flavor=flavor, n_top_genes=n_top_genes
        )
        if flavor == "seurat_v3":
            values = table["variances_norm"].to_numpy()
        else:
            means = pd.Series(table["means"].to_numpy(), index=table.index)
            table["mean_bin"] = _get_mean_bins(means, flavor, 20)
            spread = _get_disp_stats(table, flavor)
            _, position, sizes = np.unique(
                table["mean_bin"].astype(str).to_numpy(dtype=str),
                return_inverse=True,
                return_counts=True,
            )
            shared = sizes[position] > 1
            deviation = spread["dev"].to_numpy(dtype=np.float64)
            level = np.abs(table["dispersions"].to_numpy(dtype=np.float64))
            normalized &= not (shared & (deviation <= near * level)).any()
            values = table["dispersions_norm"].to_numpy()
        if n_top_genes is not None:
            ranked = np.sort(values[~np.isnan(values)])[::-1]
            if flavor == "seurat_v3" and batch_key is not None:
                # The median of the ranks: a tie anywhere above the cutoff moves it.
                ties = np.diff(ranked[: n_top_genes + 1])
            else:
                ties = np.diff(ranked[max(n_top_genes - 2, 0) : n_top_genes + 1])
            flags &= not (np.abs(ties) <= near).any()
    if batch_key is not None and n_top_genes is not None and flags:
        table = scanpy_highly_variable_genes(
            adata, flavor=flavor, n_top_genes=n_top_genes, batch_key=batch_key
        )
        if n_top_genes < len(table):
            last = (
                "highly_variable_rank" if flavor == "seurat_v3" else "dispersions_norm"
            )
            order = ["highly_variable_nbatches", last]
            ranks = pd.DataFrame(table[order]).fillna(-1.0)
            ranks = ranks.sort_values(by=order, ascending=False)
            pair = ranks.to_numpy(dtype=np.float64)[n_top_genes - 1 : n_top_genes + 1]
            if flavor == "seurat_v3":
                flags = np.unique(table[last].dropna()).size == table[last].count()
            else:
                flags = not (np.abs(pair[0] - pair[1]) <= near).all()
    return normalized, normalized and flags


class SideBySide:
    """One dataset in scanpy (``adata``) and in cytoplex (``atlas``).

    ``adata.X`` and the atlas's default layer are always the same matrix; a step that
    makes a new matrix moves both to it. ``counts`` stays available on the two sides
    (``adata.layers["counts"]``, layer ``counts``).
    """

    def __init__(self, adata: AnnData, atlas: _cytoplex.Atlas) -> None:
        self.adata = adata.copy()
        self.adata.layers["counts"] = csr_matrix(self.adata.X, copy=True)  # pyright: ignore[reportCallIssue, reportArgumentType]
        self.atlas = atlas
        self.layer = "counts"
        self._layers_made = 0

    @classmethod
    def of(cls, name: MatrixName, directory: Path) -> "SideBySide":
        """Both sides of the matrix ``name`` (:mod:`parity.matrices`)."""
        adata = make_matrix(name)
        return cls(adata, paired(adata, directory / name))

    def copy(self) -> "SideBySide":
        """An independent copy, to branch a workflow."""
        other = SideBySide.__new__(SideBySide)
        other.__dict__.update(self.__dict__)
        other.adata = self.adata.copy()
        return other

    def _new_layer(self, step: str) -> str:
        self._layers_made += 1
        return f"{step}_{self._layers_made}"

    def _move_to(self, atlas: _cytoplex.Atlas, layer: str) -> None:
        self.atlas = atlas.with_default_layer(layer)
        self.layer = layer

    def matrix(self) -> NDArray[np.float64]:
        """cytoplex's current matrix, dense."""
        return to_dense(self.atlas.layer(self.layer).to_scipy())

    def check_matrix(self, *, relative: float = 0.0, absolute: float = 0.0) -> None:
        """Assert the same cells, the same features and the same matrix."""
        assert self.atlas.cell_ids().to_list() == list(self.adata.obs_names)
        assert self.atlas.feature_ids().to_list() == list(self.adata.var_names)
        assert_close(
            self.matrix(), to_dense(self.adata.X), relative=relative, absolute=absolute
        )

    # Quality control and filters.

    def check_quality_control(self, feature_set: str, top: tuple[int, ...]) -> None:
        """Compare ``calculate_qc_metrics`` of the current matrix, with the boolean
        feature column ``feature_set`` and the ``top`` most expressed features."""
        metrics = sc.pp.calculate_qc_metrics(
            self.adata,
            qc_vars=[feature_set],
            percent_top=list(top),
            log1p=True,
            inplace=False,
        )
        assert metrics is not None
        cells, features = metrics
        flag = feature_column(feature_set)
        obs = self.atlas.with_cells(
            total=qc.total_counts(),
            detected=qc.features_detected(),
            in_set=qc.total_counts_in(flag),
            percent=qc.percent_counts_in(flag),
            log_total=qc.total_counts().log1p(),
            **{f"top_{n}": qc.percent_counts_in_top_features(n) for n in top},
        ).cells.to_polars()
        values = tolerance("qc.values")
        for name, reference in {
            "total": "total_counts",
            "detected": "n_genes_by_counts",
            "in_set": f"total_counts_{feature_set}",
            "percent": f"pct_counts_{feature_set}",
            "log_total": "log1p_total_counts",
        }.items():
            assert_close(column(obs, name), cells[reference], relative=values)
        for n in top:
            assert_close(
                column(obs, f"top_{n}"),
                cells[f"pct_counts_in_top_{n}_genes"],
                relative=tolerance("qc.top_features"),
            )
        var = self.atlas.with_features(
            total=qc.feature_total_counts(),
            mean=qc.feature_mean_counts(),
            detected=qc.cells_detected(),
            dropout=qc.percent_dropout(),
        ).features.to_polars()
        for name, reference in {
            "total": "total_counts",
            "mean": "mean_counts",
            "detected": "n_cells_by_counts",
            "dropout": "pct_dropout_by_counts",
        }.items():
            assert_close(column(var, name), features[reference], relative=values)

    def filter_cells(
        self, *, min_counts: float | None = None, min_genes: int | None = None
    ) -> None:
        """``sc.pp.filter_cells`` with the one limit that is given."""
        if min_counts is not None:
            sc.pp.filter_cells(self.adata, min_counts=min_counts)  # pyright: ignore[reportArgumentType]
            self.atlas = self.atlas.filter(qc.total_counts() >= min_counts)
        if min_genes is not None:
            sc.pp.filter_cells(self.adata, min_genes=min_genes)
            self.atlas = self.atlas.filter(qc.features_detected() >= min_genes)

    def filter_genes(
        self, *, min_counts: float | None = None, min_cells: int | None = None
    ) -> None:
        """``sc.pp.filter_genes`` with the one limit that is given."""
        if min_counts is not None:
            sc.pp.filter_genes(self.adata, min_counts=min_counts)  # pyright: ignore[reportArgumentType]
            self.atlas = self.atlas.filter(qc.feature_total_counts() >= min_counts)
        if min_cells is not None:
            sc.pp.filter_genes(self.adata, min_cells=min_cells)
            self.atlas = self.atlas.filter(qc.cells_detected() >= min_cells)

    def keep_cells(self, name: str, value: str) -> None:
        """Keep the cells whose column ``name`` is ``value``."""
        self.adata = self.adata[self.adata.obs[name] == value].copy()
        self.atlas = self.atlas.filter(cell_column(name) == value)

    def keep_named(self) -> None:
        """Drop the cells whose ``group`` is the empty text."""
        self.adata = self.adata[self.adata.obs["group"] != ""].copy()
        self.atlas = self.atlas.filter(cell_column("group") != "")

    def keep_highly_variable(self) -> None:
        """Keep the features flagged by the last :meth:`highly_variable_genes`."""
        self.adata = self.adata[:, self.adata.var["highly_variable"]].copy()
        self.atlas = self.atlas.filter(feature_column("highly_variable"))

    # Steps that make a matrix.

    def normalize_total(self, target_sum: float | None) -> None:
        """``sc.pp.normalize_total``; a matrix of integers becomes ``float32``."""
        self.adata.X = self.adata.X.astype(np.float32)  # pyright: ignore[reportOptionalMemberAccess, reportAttributeAccessIssue]
        sc.pp.normalize_total(self.adata, target_sum=target_sum)
        into = self._new_layer("normalized")
        self._move_to(
            self.atlas.normalize_total(target_sum, layer=self.layer, into=into), into
        )
        self.check_matrix(relative=tolerance("normalize_log1p.values"))

    def log1p(self) -> None:
        """``sc.pp.log1p``; both sides continue from cytoplex's matrix.

        numpy's ``float32`` ``log1p`` is one rounding step off on some inputs, on other
        inputs on each processor, and cytoplex's is correctly rounded (``deviations.md``).
        A later step can magnify that step past its own tolerance."""
        self.adata.uns.pop("log1p", None)
        sc.pp.log1p(self.adata)
        into = self._new_layer("log1p")
        self._move_to(self.atlas.log1p(layer=self.layer, into=into), into)
        self.check_matrix(relative=tolerance("normalize_log1p.values"))
        own = self.matrix().astype(np.float32)
        self.adata.X = csr_matrix(own) if issparse(self.adata.X) else own

    def log1p_of_values_not_finite(self) -> None:
        """numpy's ``log1p`` where the matrix holds NaN or infinities, which ``sc.pp.log1p``
        refuses; both sides stay where they are."""
        with np.errstate(invalid="ignore", divide="ignore"):
            expected = np.log1p(self.matrix())
        found = self.atlas.log1p(layer=self.layer, into="log1p_checked")
        assert_close(
            to_dense(found.layer("log1p_checked").to_scipy()),
            expected,
            relative=tolerance("normalize_log1p.values"),
        )

    def scale(self, *, zero_center: bool = True, max_value: float | None = 10) -> None:
        """``sc.pp.scale``."""
        sc.pp.scale(self.adata, zero_center=zero_center, max_value=max_value)
        into = self._new_layer("scaled")
        self._move_to(
            self.atlas.scale(
                layer=self.layer,
                into=into,
                zero_center=zero_center,
                max_value=max_value,
            ),
            into,
        )
        self.check_matrix(absolute=tolerance("scale.values"))

    # Features.

    def highly_variable_genes(
        self,
        flavor: HvgFlavor,
        n_top_genes: int | None,
        batch_key: str | None = None,
        *,
        layer: str | None = None,
        generated: bool = False,
    ) -> bool:
        """``sc.pp.highly_variable_genes`` on the current matrix, or on ``counts``.

        On ``generated`` data scanpy's own answer can be rounding: a value that moves when
        scanpy gets the same matrix as ``float64`` (a variance far below the square of
        its mean) is left out, and so are the columns :func:`hvg_has_one_answer` names.
        Returns whether the flags were compared."""
        reference = scanpy_highly_variable_genes(
            self.adata,
            layer=layer,
            flavor=flavor,
            n_top_genes=n_top_genes,
            batch_key=batch_key,
        )
        # Without `n_top_genes`, scanpy returns the batched table sorted by feature ID.
        reference = reference.loc[self.adata.var_names]
        check_normalized = check_flags = True
        steady = {
            name: np.ones(self.adata.n_vars, dtype=bool)
            for name in _HVG_COLUMNS[flavor]
        }
        if generated:
            check_normalized, check_flags = hvg_has_one_answer(
                self.adata, flavor, n_top_genes, batch_key
            )
            wide = self.adata.copy()
            wide.X = wide.X.astype(np.float64)  # pyright: ignore[reportOptionalMemberAccess, reportAttributeAccessIssue]
            other = scanpy_highly_variable_genes(
                wide, flavor=flavor, n_top_genes=n_top_genes, batch_key=batch_key
            )
            other = other.loc[self.adata.var_names]
            flag = "highly_variable"
            check_flags &= bool((other[flag] == reference[flag]).all())
            for name in steady:
                one, two = (table[name].to_numpy(float) for table in (reference, other))
                limit = tolerance("hvg.statistics") / 2
                steady[name] = np.isclose(one, two, limit, limit / 10, equal_nan=True)
        self.adata.var["highly_variable"] = reference["highly_variable"].to_numpy()
        self.atlas = self.atlas.highly_variable_genes(
            layer=layer or self.layer,
            flavor=flavor,
            n_top_genes=n_top_genes,
            batch_key=batch_key,
        )
        features = self.atlas.features.to_polars()
        exact = ["highly_variable"]
        if batch_key is not None:
            exact.append("highly_variable_nbatches")
        for name in exact if check_flags else ():
            assert_close(column(features, name), reference[name])
        statistics = tolerance("hvg.statistics")
        for name in _HVG_COLUMNS[flavor]:
            if name.endswith("_norm") and not check_normalized:
                continue
            keep = steady[name]
            # The dispersions of `seurat` are logarithms: near 0 their relative error says
            # nothing, and the absolute one is the relative one of the dispersion itself.
            around_zero = name.endswith("_norm") or (
                generated and flavor == "seurat" and name == "dispersions"
            )
            assert_close(
                column(features, name)[keep],
                reference[name].to_numpy()[keep],
                relative=statistics,
                absolute=statistics if around_zero else 0.0,
            )
        return check_flags

    # Embedding, graph, clusters.

    def pca(
        self,
        n_components: int,
        *,
        n_leading: int = 2,
        defaults: bool = False,
        up_to_sign: bool = False,
    ) -> None:
        """``sc.pp.pca`` of every feature of the current matrix, or with ``defaults`` of the
        features each side picks by default (scanpy's ``mask_var``, cytoplex's
        ``features="auto"``: ``highly_variable`` when it exists); both sides continue from
        scanpy's embedding.

        The first ``n_leading`` components (0 for none) are compared one by one, with
        ``up_to_sign`` whatever their signs: two loadings of one size and opposite signs
        leave the sign rule of both sides a tie."""
        if defaults:
            sc.pp.pca(self.adata, n_comps=n_components)
            result = self.atlas.pca(
                layer=self.layer, into="own_pca", n_components=n_components, seed=0
            )
        else:
            sc.pp.pca(self.adata, n_comps=n_components, mask_var=None)
            result = self.atlas.pca(
                layer=self.layer,
                into="own_pca",
                n_components=n_components,
                seed=0,
                features=None,
            )
        embedding = to_dense(result.embedding("own_pca").to_numpy())
        loadings = to_dense(result.embedding("own_pca_loadings").to_numpy())
        expected = to_dense(self.adata.obsm["X_pca"])
        axes = to_dense(self.adata.varm["PCs"])
        for columns, limit in (
            (n_leading, tolerance("pca.leading_angle")),
            (n_components, tolerance("pca.all_angle")),
        ):
            if columns == 0:
                continue
            angle = subspace_angles(loadings[:, :columns], axes[:, :columns]).max()
            assert angle <= limit, f"first {columns} components: {angle} rad"
        assert_close(
            embedding.var(axis=0, ddof=1),
            self.adata.uns["pca"]["variance"],
            relative=tolerance("pca.variance"),
        )
        if up_to_sign:
            signs = np.where((loadings * axes).sum(axis=0) < 0, -1.0, 1.0)
            loadings, embedding = loadings * signs, embedding * signs
        assert_close(
            loadings[:, :n_leading],
            axes[:, :n_leading],
            absolute=tolerance("pca.loadings"),
        )
        scale = np.abs(expected[:, :n_leading]).max(initial=0.0) or 1.0
        assert_close(
            embedding[:, :n_leading] / scale,
            expected[:, :n_leading] / scale,
            absolute=tolerance("pca.embedding"),
        )
        self.atlas = self.atlas.with_embedding(
            "X_pca", np.asarray(self.adata.obsm["X_pca"], dtype=np.float32)
        )

    def neighbors(
        self,
        n_neighbors: int,
        metric: Literal["euclidean", "cosine"] = "euclidean",
        n_components: int | None = None,
    ) -> None:
        """``sc.pp.neighbors`` on ``X_pca``: the same neighbours in every row, and the
        connectivities.

        scanpy gets the ``float32`` embedding as ``float64``. It computes distances in the
        dtype it is given, and in ``float32`` their rounding (it depends on the processor's
        linear algebra library) moves a weight of nearby cells by up to about 5e-5."""
        self.adata.obsm["wide"] = to_dense(self.adata.obsm["X_pca"])
        sc.pp.neighbors(
            self.adata,
            n_neighbors=n_neighbors,
            metric=metric,
            use_rep="wide",
            n_pcs=n_components,
        )
        del self.adata.obsm["wide"]
        self.atlas = self.atlas.neighbors(
            "X_pca",
            n_neighbors=n_neighbors,
            metric=metric,
            n_components=n_components,
        )
        distances = self.atlas.graph("distances").to_scipy().tocsr()
        reference = csr_matrix(self.adata.obsp["distances"])
        for row in range(reference.shape[0]):
            own = distances.indices[distances.indptr[row] : distances.indptr[row + 1]]
            other = reference.indices[reference.indptr[row] : reference.indptr[row + 1]]
            assert set(own.tolist()) == set(other.tolist()), f"cell {row}"
        assert_close(
            to_dense(self.atlas.graph("connectivities").to_scipy()),
            to_dense(self.adata.obsp["connectivities"]),
            absolute=tolerance("connectivities.search_weights"),
        )

    def exact_neighbors(
        self,
        embedding: NDArray[np.float32],
        n_neighbors: int,
        metric: Literal["euclidean", "cosine"],
    ) -> bool:
        """The neighbours of any ``embedding`` against every distance scipy computes, in
        ``float64``; and, where no cell ties at its last neighbour or sits on another cell,
        :meth:`neighbors` against scanpy. Returns whether scanpy was compared too."""
        from scipy.spatial.distance import cdist

        self.adata.obsm["X_pca"] = embedding
        self.atlas = self.atlas.with_embedding("X_pca", embedding)
        graph = self.atlas.neighbors("X_pca", n_neighbors=n_neighbors, metric=metric)
        found = graph.graph("distances").to_scipy().tocsr()
        exact = cdist(
            embedding.astype(np.float64), embedding.astype(np.float64), metric
        )
        np.fill_diagonal(exact, np.inf)
        ranked = np.sort(exact, axis=1)
        assert (np.diff(found.indptr) == n_neighbors - 1).all()
        rows = np.repeat(np.arange(len(exact)), n_neighbors - 1)
        limits = {
            "relative": tolerance("neighbors.distance"),
            "absolute": tolerance("neighbors.distance_floor"),
        }
        # Each neighbour is at its distance, and they are the nearest ones.
        assert_close(found.data, exact[rows, found.indices], **limits)
        ours = np.sort(found.data.reshape(len(exact), -1), axis=1)
        assert_close(ours, ranked[:, : n_neighbors - 1], **limits)
        # scanpy's distances carry the rounding of float32 squares: |x|^2 - 2xy + |y|^2.
        size = np.square(embedding.astype(np.float64)).sum(axis=1).max()
        noise = 1e-5 * (size if metric == "euclidean" else 1.0)
        power = 2 if metric == "euclidean" else 1
        last, following = ranked[:, n_neighbors - 2], ranked[:, n_neighbors - 1]
        if (following**power - last**power < noise).any() or (
            ranked[:, 0] ** power < 100 * noise
        ).any():
            return False
        self.neighbors(n_neighbors, metric)
        return True

    def leiden(self, resolution: float, n_seeds: int = 3) -> None:
        """``sc.tl.leiden``: the worst quality of cytoplex's partitions against the
        best of scanpy's, and the mean ARI over pairs of seeds."""
        from sklearn.metrics import adjusted_rand_score

        graph = csr_matrix(self.adata.obsp["connectivities"])
        reference: list[NDArray[np.int64]] = []
        labels: list[NDArray[np.int64]] = []
        for seed in range(n_seeds):
            sc.tl.leiden(
                self.adata,
                resolution=resolution,
                random_state=seed,
                flavor="leidenalg",
                key_added="clusters",
            )
            reference.append(self.adata.obs["clusters"].astype(int).to_numpy())
            cells = self.atlas.leiden(
                resolution=resolution, seed=seed, into="clusters"
            ).cells.to_polars()
            labels.append(
                cells["clusters"].cast(polars.String).cast(polars.Int64).to_numpy()
            )
        best = max(_rb_quality(graph, member, resolution) for member in reference)
        worst = min(_rb_quality(graph, member, resolution) for member in labels)
        assert best - worst <= tolerance("cluster.quality_slack")
        agreement = np.mean(
            [adjusted_rand_score(a, b) for a, b in product(reference, labels)]
        )
        assert agreement >= tolerance("cluster.leiden_ari")

    # Groups.

    @staticmethod
    def _expression_fold_changes(
        adata: AnnData, groupby: str, groups: list[str], reference: str
    ) -> polars.DataFrame:
        """``log2`` of the ratio of the mean ``expm1`` in each group and in what it is
        compared with, by ``group`` and ``feature_id``."""
        expression = np.expm1(to_dense(adata.X).astype(np.float64))
        labels = adata.obs[groupby].astype(object).to_numpy()
        frames: list[polars.DataFrame] = []
        for group in groups:
            chosen = labels == group
            others = ~chosen if reference == "rest" else labels == reference
            means = expression[chosen].mean(axis=0) + 1e-9
            other_means = expression[others].mean(axis=0) + 1e-9
            frames.append(
                polars.DataFrame(
                    {
                        "group": group,
                        "feature_id": adata.var_names.to_list(),
                        "logfoldchanges": np.log2(means / other_means),
                    }
                )
            )
        return polars.concat(frames)

    def rank_genes_groups(
        self,
        groupby: str,
        method: TestMethod,
        *,
        reference: str = "rest",
        groups: list[str] | None = None,
        tie_correct: bool = False,
        mean_in_log_space: bool = True,
    ) -> None:
        """``sc.tl.rank_genes_groups`` of every feature, joined by group and feature (tied
        scores may come in another order).

        scanpy ranks cytoplex's matrix, which the step that made it compared with
        scanpy's: a log fold change of scaled values magnifies the rounding of the two
        (``float64`` there, ``float32`` here).

        scanpy before 1.13 has no ``mean_in_log_space``: without it, the log fold changes
        expected are its formula, computed here on dense ``float64`` values."""
        adata = self.adata.copy()
        adata.X = self.matrix().astype(np.float32)
        adata.uns.pop("log1p", None)
        sc.tl.rank_genes_groups(
            adata,
            groupby,
            method=method,
            reference=reference,
            groups=groups or "all",
            n_genes=adata.n_vars,
            tie_correct=tie_correct,
            pts=True,
            use_raw=False,
        )
        if reference != "rest":
            # scanpy has the reference's share as one more group of `pts`.
            ranked = adata.uns["rank_genes_groups"]
            ranked["pts_rest"] = pd.DataFrame(
                dict.fromkeys(ranked["pts"].columns, ranked["pts"][reference])
            )
        frames = [
            polars.from_pandas(sc.get.rank_genes_groups_df(adata, group))
            .with_columns(group=polars.lit(group))
            .rename({"names": "feature_id"})
            for group in adata.uns["rank_genes_groups"]["names"].dtype.names
        ]
        expected = polars.concat(frames)
        if not mean_in_log_space:
            expected = expected.drop("logfoldchanges").join(
                self._expression_fold_changes(
                    adata, groupby, expected["group"].unique().to_list(), reference
                ),
                on=["group", "feature_id"],
                maintain_order="left",
            )
        result = self.atlas.rank_genes_groups(
            groupby,
            layer=self.layer,
            method=method,
            reference=None if reference == "rest" else reference,
            groups=groups,
            tie_correct=tie_correct,
            mean_in_log_space=mean_in_log_space,
            pts=True,
        ).collect()
        assert (
            result["group"].unique(maintain_order=True).to_list()
            == expected["group"].unique(maintain_order=True).to_list()
        )
        assert result.height == expected.height
        joined = expected.join(
            result.with_columns(polars.col("group", "feature_id").cast(polars.String)),
            on=["group", "feature_id"],
            how="inner",
        )
        assert joined.height == expected.height
        values = tolerance("rank_genes.values")
        for own, other in (
            ("statistic", "scores"),
            ("log_fold_change", "logfoldchanges"),
        ):
            # scanpy stores these two as float32; relative to max(|reference|, 1).
            wanted = column(joined, other)
            unit = np.where(np.isfinite(wanted), np.maximum(np.abs(wanted), 1.0), 1.0)
            actual = column(joined, own).astype(np.float32)
            assert_close(actual / unit, wanted / unit, absolute=values)
        for own, other in (
            ("p_value", "pvals"),
            ("adjusted_p_value", "pvals_adj"),
        ):
            assert_close(
                column(joined, own),
                column(joined, other),
                relative=values,
                absolute=1e-300,
            )
        for own, other in (
            ("fraction_in_group", "pct_nz_group"),
            ("fraction_in_reference", "pct_nz_reference"),
        ):
            np.testing.assert_array_equal(column(joined, own), column(joined, other))

    def aggregate(self, by: list[str], how: Literal["sum", "mean"]) -> None:
        """``sc.get.aggregate``; both sides continue with the groups as cells."""
        result = sc.get.aggregate(self.adata, by, how)
        atlas = self.atlas.aggregate(by, layer=self.layer, how=how)
        cells = atlas.cells.to_polars()
        for name in by:
            assert cells[name].cast(polars.String).to_list() == list(
                result.obs[name].astype(str)
            )
        actual = to_dense(atlas.layer(self.layer).to_scipy())
        expected = to_dense(result.layers[how])
        assert_close(actual, expected, relative=tolerance("aggregate.mean"))
        result.X = expected.astype(np.float32)
        result.obs_names = atlas.cell_ids().to_list()
        del result.layers[how]
        self.adata = result
        self._move_to(atlas, self.layer)
