"""Issue #77, part 1: every step against scanpy on generated matrices.

``tests/test_scanpy_steps.py`` compares the steps on eight chosen matrices; here
hypothesis draws the matrix (:mod:`parity.generated`) and the parameters. The comparisons
and their tolerances are the same ones, in :mod:`parity.side_by_side`.

Where the two sides are known to differ (``deviations.md``) the case is not dropped: the
part that has one answer is still compared, and each property counts what it compared
and fails if that was too little.
"""

# scanpy, pandas and scipy ship without complete type information; strict pyright
# cannot see their types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from collections import Counter
from pathlib import Path
from typing import Literal

import numpy as np
import pytest
from hypothesis import event, given
from hypothesis import strategies as st
from scipy.sparse import csr_matrix

sc = pytest.importorskip("scanpy")

from anndata import AnnData
from parity.generated import Recipe, recipes
from parity.matrices import paired
from parity.side_by_side import (
    HvgFlavor,
    SideBySide,
    scanpy_highly_variable_genes,
)
from property_settings import attempt, property_cases

TARGETS = st.sampled_from((None, 1.0, 0.37, 1e4, 1e6))


def _both(recipe: Recipe, folder: Path) -> SideBySide:
    adata = recipe.build()
    return SideBySide(adata, paired(adata, folder))


def _log(recipe: Recipe, folder: Path) -> SideBySide:
    both = _both(recipe, folder)
    both.normalize_total(1e4)
    both.log1p()
    return both


@property_cases(base_examples=10)
@given(recipe=recipes(), top=st.integers(1, 6))
def test_quality_control(
    tmp_path_factory: pytest.TempPathFactory, recipe: Recipe, top: int
) -> None:
    both = _both(recipe, tmp_path_factory.mktemp("qc"))
    both.check_matrix()
    both.check_quality_control("chosen", top=(1, top))


@property_cases(base_examples=12)
@given(
    recipe=recipes(),
    target_sum=TARGETS,
    zero_center=st.booleans(),
    max_value=st.sampled_from((None, 0.5, 10.0)),
)
def test_normalize_log1p_scale(
    tmp_path_factory: pytest.TempPathFactory,
    recipe: Recipe,
    target_sum: float | None,
    zero_center: bool,
    max_value: float | None,
) -> None:
    both = _both(recipe, tmp_path_factory.mktemp("matrix"))
    both.normalize_total(target_sum)
    both.log1p()
    both.scale(zero_center=zero_center, max_value=max_value)


def _scanpy_ranks(
    both: SideBySide, flavor: HvgFlavor, n_top_genes: int | None, batch_key: str | None
) -> bool:
    """Whether scanpy has an answer: repeated bin edges (``cell_ranger``) and too few
    distinct means (the loess of ``seurat_v3``) raise there (``deviations.md``)."""
    if flavor == "seurat_v3":
        # The loess library ends the process on 2 or 3 features: do not come near.
        keys = (
            np.zeros(both.adata.n_obs)
            if batch_key is None
            else both.adata.obs[batch_key]
        )
        for key in np.unique(keys):
            part = both.matrix()[np.asarray(keys == key)]
            if np.count_nonzero(part.var(axis=0) > 0) < 20:
                return False
    try:
        scanpy_highly_variable_genes(
            both.adata, flavor=flavor, n_top_genes=n_top_genes, batch_key=batch_key
        )
    except ValueError:
        return False
    return True


@pytest.mark.parametrize("flavor", ["seurat", "cell_ranger", "seurat_v3"])
def test_highly_variable_genes(
    tmp_path_factory: pytest.TempPathFactory,
    flavor: HvgFlavor,
) -> None:
    outcomes: Counter[str] = Counter()

    @property_cases(base_examples=6)
    @given(
        recipe=recipes(
            cells=(30, 150),
            features=(60, 250),
            means=(0.5, 3.0, 40.0),
            values=("float32", "int64")
            if flavor == "seurat_v3"
            else ("float32", "int64", "fractional"),
        ),
        share=st.sampled_from((None, 0.1, 0.5, 2.0)),
        batch_key=st.sampled_from((None, "batch", "group")),
    )
    def compare(recipe: Recipe, share: float | None, batch_key: str | None) -> None:
        folder = tmp_path_factory.mktemp("hvg")
        both = (_both if flavor == "seurat_v3" else _log)(recipe, folder)
        n_top = None if share is None else int(share * recipe.n_features)
        if _scanpy_ranks(both, flavor, n_top, batch_key):
            flags = both.highly_variable_genes(flavor, n_top, batch_key, generated=True)
            outcomes["compared"] += flags
            outcomes["compared in part"] += not flags
            return
        # scanpy has no answer: cytoplex refuses too, or (its loess) finds one.
        features = attempt(
            lambda: both.atlas.highly_variable_genes(
                layer=both.layer,
                flavor=flavor,
                n_top_genes=n_top,
                batch_key=batch_key,
            ).features.to_polars()
        )
        assert features is None or flavor == "seurat_v3"
        outcomes["scanpy refuses"] += 1

    compare()
    assert outcomes["compared"] >= outcomes.total() / 4, outcomes


@property_cases(base_examples=9)
@given(recipe=recipes(), scaled=st.booleans(), data=st.data())
def test_pca(
    tmp_path_factory: pytest.TempPathFactory,
    recipe: Recipe,
    scaled: bool,
    data: st.DataObject,
) -> None:
    both = _log(recipe, tmp_path_factory.mktemp("pca"))
    if scaled:
        both.scale()
    # A subspace has one answer only where the spectrum has a gap after it.
    matrix = both.matrix()
    spectrum = np.linalg.svd(matrix - matrix.mean(axis=0), compute_uv=False)
    gaps = (spectrum[:-1] - spectrum[1:]) / max(spectrum[0], 1e-12)
    separated = [k + 1 for k in range(min(len(gaps), 30)) if gaps[k] > 0.01]
    separated = [k for k in separated if k < min(matrix.shape)]
    if not separated:
        event("no component has one answer")
        return
    n_components = data.draw(st.sampled_from(separated), label="n_components")
    n_leading = 0
    while n_leading < n_components and gaps[n_leading] > 0.01:
        n_leading += 1
    event(f"leading components {min(n_leading, 5)}")
    both.pca(n_components, n_leading=n_leading, up_to_sign=True)


def test_neighbors(tmp_path_factory: pytest.TempPathFactory) -> None:
    outcomes: Counter[bool] = Counter()

    @property_cases(base_examples=9)
    @given(
        seed=st.integers(0, 2**32 - 1),
        n_cells=st.integers(4, 200),
        width=st.integers(1, 12),
        scale=st.sampled_from((1e-3, 1.0, 1e3)),
        equal_cells=st.booleans(),
        metric=st.sampled_from(("euclidean", "cosine")),
        data=st.data(),
    )
    def compare(
        seed: int,
        n_cells: int,
        width: int,
        scale: float,
        equal_cells: bool,
        metric: Literal["euclidean", "cosine"],
        data: st.DataObject,
    ) -> None:
        rng = np.random.default_rng(seed)
        centers = rng.normal(0, 4, (3, width))
        points = centers[rng.integers(0, 3, n_cells)] + rng.normal(
            0, 1, (n_cells, width)
        )
        if equal_cells:
            points[: n_cells // 3] = points[0]
        # scanpy lowers more neighbours than this, with a warning (deviations.md).
        most = min(1 + n_cells // 2, 30)
        n_neighbors = data.draw(st.integers(2, most), label="n_neighbors")
        adata = AnnData(csr_matrix(np.ones((n_cells, 1), np.float32)))
        both = SideBySide(adata, paired(adata, tmp_path_factory.mktemp("neighbors")))
        embedding = (points * scale).astype(np.float32)
        outcomes[both.exact_neighbors(embedding, n_neighbors, metric)] += 1

    compare()
    assert outcomes[True] >= outcomes.total() / 4, outcomes


@pytest.mark.parametrize("method", ["t-test", "wilcoxon"])
def test_rank_genes_groups(
    tmp_path_factory: pytest.TempPathFactory, method: Literal["t-test", "wilcoxon"]
) -> None:
    @property_cases(base_examples=9)
    @given(
        recipe=recipes(),
        reference=st.sampled_from(("rest", "g0", "g4")),
        tie_correct=st.booleans() if method == "wilcoxon" else st.just(False),
        mean_in_log_space=st.booleans(),
        log=st.booleans(),
    )
    def compare(
        recipe: Recipe,
        reference: str,
        tie_correct: bool,
        mean_in_log_space: bool,
        log: bool,
    ) -> None:
        folder = tmp_path_factory.mktemp("markers")
        both = (_log if log else _both)(recipe, folder)
        both.rank_genes_groups(
            "group",
            method,
            reference=reference,
            tie_correct=tie_correct,
            # expm1 of raw counts overflows, and says nothing.
            mean_in_log_space=mean_in_log_space or not log,
        )

    compare()


@property_cases(base_examples=9)
@given(
    recipe=recipes(),
    by=st.sampled_from((["group"], ["batch"], ["batch", "group"])),
    how=st.sampled_from(("sum", "mean")),
    log=st.booleans(),
)
def test_aggregate(
    tmp_path_factory: pytest.TempPathFactory,
    recipe: Recipe,
    by: list[str],
    how: Literal["sum", "mean"],
    log: bool,
) -> None:
    folder = tmp_path_factory.mktemp("aggregate")
    (_log if log else _both)(recipe, folder).aggregate(by, how)
