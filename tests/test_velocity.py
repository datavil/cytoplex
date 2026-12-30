"""RNA velocity: moments and the steady-state model (issue #90).

What it does: compare ``velocity_moments`` and ``velocity`` with the formulas of scVelo's
``pp.moments`` and ``tl.velocity(mode="deterministic")``, written here in numpy and scipy;
find the known rates of simulated cells; and check genes and cells without counts, cells
without neighbours, filters around the steps, block sizes, thread counts, memory limits,
stored results and the refusals.

What it does not: run scVelo, which is not a dependency. The formulas are from reading it
(``deviations.md``).
"""

# scipy and anndata ship without complete type information; strict pyright cannot see their
# types, so the unknown-type checks are relaxed in this file only.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import _cytoplex, cell_column, feature_column

anndata = pytest.importorskip("anndata")

import pandas as pd
from numpy.typing import NDArray
from parity import tolerance
from parity.side_by_side import assert_close
from scipy import sparse

# Three blocks of a store.
N_CELLS, N_GENES, N_DYNAMIC = 9_000, 80, 40
SILENT, NO_UNSPLICED, NO_SPLICED = 0, 1, 2
"""Genes without counts, and without counts in one of the layers."""

Floats = NDArray[np.float64]


@dataclass
class Simulated:
    """Cells along a process: the first genes are switched on, reach a steady state, and off;
    the others stay in one, and hold most counts, as in real cells."""

    path: Path
    spliced: Floats
    unspliced: Floats
    gamma: Floats
    rising: NDArray[np.bool_]
    falling: NDArray[np.bool_]


def _write(path: Path, spliced: Any, unspliced: Any) -> Path:
    layers = {
        name: sparse.csr_matrix(np.asarray(counts, dtype=np.float32))
        for name, counts in (("spliced", spliced), ("unspliced", unspliced))
    }
    n_cells, n_genes = layers["spliced"].shape
    adata = anndata.AnnData(
        layers["spliced"].copy(),
        obs=pd.DataFrame(index=[f"c{cell}" for cell in range(n_cells)]),
        var=pd.DataFrame(index=[f"g{gene}" for gene in range(n_genes)]),
        layers=layers,
    )
    source = path.with_suffix(".h5ad")
    adata.write_h5ad(source)
    cytoplex.convert(source, path, layer="counts")
    return path


@pytest.fixture(scope="module")
def simulated(tmp_path_factory: pytest.TempPathFactory) -> Simulated:
    rng = np.random.default_rng(0)
    time = np.sort(rng.uniform(0, 20, N_CELLS))[:, None]
    # In units of the splicing rate, so gamma is the slope of the steady state.
    alpha = rng.uniform(20, 60, N_GENES)
    gamma = rng.uniform(0.4, 1.5, N_GENES)
    gamma[np.abs(gamma - 1) < 0.02] = 0.95  # the solution below divides by gamma - 1
    off = rng.uniform(9, 11, N_GENES)

    def solve(elapsed: Any, u0: Any, s0: Any, rate: Any) -> tuple[Any, Any]:
        spliced_out, degraded = np.exp(-elapsed), np.exp(-gamma * elapsed)
        u = u0 * spliced_out + rate * (1 - spliced_out)
        s = s0 * degraded + rate / gamma * (1 - degraded)
        return u, s + (rate - u0) / (gamma - 1) * (degraded - spliced_out)

    on = solve(time, 0.0, 0.0, alpha)
    decay = solve(np.maximum(time - off, 0), *solve(off, 0.0, 0.0, alpha), 0.0)
    u, s = (np.where(time < off, *pair) for pair in zip(on, decay, strict=True))
    constant = np.arange(N_GENES) >= N_DYNAMIC
    u[:, constant] = 10 * alpha[constant]
    s[:, constant] = (10 * alpha / gamma)[constant]
    depth = rng.lognormal(0, 0.2, (N_CELLS, 1))
    spliced = rng.poisson(s * depth).astype(np.float64)
    unspliced = rng.poisson(u * depth).astype(np.float64)
    spliced[:, [SILENT, NO_SPLICED]] = 0
    unspliced[:, [SILENT, NO_UNSPLICED]] = 0
    return Simulated(
        path=_write(
            tmp_path_factory.mktemp("velocity") / "cells.cpx", spliced, unspliced
        ),
        spliced=spliced,
        unspliced=unspliced,
        gamma=gamma,
        rising=np.broadcast_to((time > 0.5) & (time < 1.5), spliced.shape),
        falling=(time > off + 0.5) & (time < off + 1.5),
    )


def _normalized(path: Path) -> _cytoplex.Atlas:
    atlas = cytoplex.scan(path)
    for layer in ("spliced", "unspliced"):
        atlas = atlas.normalize_total(layer=layer, into=layer)
    return atlas


def _with_graph(path: Path, n_neighbors: int = 30) -> _cytoplex.Atlas:
    atlas = _normalized(path).normalize_total(layer="counts", into="log")
    # More components than the process has would be the noise of single genes, which the
    # neighbours would then share.
    atlas = atlas.log1p(layer="log", into="log").pca(n_components=2, seed=0)
    return atlas.neighbors(n_neighbors=n_neighbors)


def _dense(atlas: _cytoplex.Atlas, layer: str, **run: Any) -> Any:
    return atlas.layer(layer).to_dense(max_bytes=10**9, **run)


# The formulas of scVelo ------------------------------------------------------------------


def _normalize(counts: Floats) -> Floats:
    totals = counts.sum(axis=1, keepdims=True)
    return counts * np.median(totals[totals > 0]) / np.where(totals > 0, totals, 1)


def _reference_moments(layer: Floats, connectivities: Any) -> Floats:
    """The mean over the cells with a weight above 0 and the cell itself."""
    weights = (connectivities > 0).astype(np.float64).tolil()
    weights.setdiag(1)
    weights = sparse.csr_matrix(weights)
    return np.asarray(weights @ layer) / np.asarray(weights.sum(axis=1))


@dataclass
class Fit:
    velocity: Floats
    gamma: Floats
    r2: Floats
    genes: NDArray[np.bool_]


def _reference_velocity(
    ms: Any, mu: Any, percentile: float = 95, allowed: Any = True
) -> Fit:
    ms, mu = np.asarray(ms, np.float32), np.asarray(mu, np.float32)
    along = ms / np.clip(ms.max(axis=0), 1e-3, None)
    along = along + mu / np.clip(mu.max(axis=0), 1e-3, None)
    # In float64: NumPy 2 rounds the percentile of float32 values to float32, which can
    # move one cell over it (deviations.md).
    fitted = along >= np.percentile(along.astype(np.float64), percentile, axis=0)
    ms, mu = ms.astype(np.float64), mu.astype(np.float64)
    with np.errstate(divide="ignore", invalid="ignore"):
        gamma = np.nan_to_num((fitted * ms * mu).sum(0) / (fitted * ms**2).sum(0))
        residual = mu - gamma * ms
        total = ((mu - mu.mean(axis=0)) ** 2).sum(axis=0)
        r2 = np.where(total > 0, 1 - (residual**2).sum(axis=0) / total, 0)
    genes = (r2 > 0.01) & (gamma > 0.01) & (ms.max(0) > 0) & (mu.max(0) > 0) & allowed
    return Fit(residual, gamma, r2, genes)


def _assert_velocity(atlas: _cytoplex.Atlas, expected: Fit, name: str) -> None:
    velocity = _dense(atlas, name)
    assert velocity.dtype == np.float32
    assert_close(
        velocity,
        expected.velocity,
        absolute=tolerance("velocity.velocity") * np.abs(expected.velocity).max(),
    )
    table = atlas.features.to_polars()
    assert_close(
        table[f"{name}_gamma"], expected.gamma, absolute=tolerance("velocity.gamma")
    )
    assert_close(table[f"{name}_r2"], expected.r2, absolute=tolerance("velocity.r2"))
    assert table[f"{name}_genes"].to_list() == expected.genes.tolist()


def test_moments_are_the_means_over_the_neighbours(simulated: Simulated) -> None:
    atlas = _with_graph(simulated.path).velocity_moments()
    connectivities = atlas.graph("connectivities").to_scipy()
    for name, counts in (("Ms", simulated.spliced), ("Mu", simulated.unspliced)):
        expected = _reference_moments(_normalize(counts), connectivities)
        actual = _dense(atlas, name)
        assert actual.dtype == np.float32
        assert_close(
            actual,
            expected,
            relative=tolerance("velocity_moments.values"),
        )
        # Denser than the counts, and no zero is stored.
        stored = atlas.layer(name).to_scipy()
        assert stored.nnz == np.count_nonzero(expected) > np.count_nonzero(counts)


@pytest.mark.parametrize("percentile", [95, 80, 0, 100])
def test_velocity_is_the_residual_of_the_fit(
    simulated: Simulated, percentile: float
) -> None:
    moments = _with_graph(simulated.path).velocity_moments()
    atlas = moments.velocity(percentile=percentile)
    ms, mu = _dense(atlas, "Ms"), _dense(atlas, "Mu")
    expected = _reference_velocity(ms, mu, percentile)
    assert 0 < expected.genes.sum() < N_GENES
    _assert_velocity(atlas, expected, "velocity")


def test_the_known_rates_of_simulated_cells(simulated: Simulated) -> None:
    atlas = _with_graph(simulated.path).velocity_moments().velocity()
    table = atlas.features.to_polars()
    dynamic = np.arange(N_GENES) < N_DYNAMIC
    dynamic[[SILENT, NO_UNSPLICED, NO_SPLICED]] = False
    assert table["velocity_genes"].to_numpy()[dynamic].all()
    found = table["velocity_gamma"].to_numpy()[dynamic]
    ratio = found / simulated.gamma[dynamic]
    assert np.median(np.abs(ratio - 1)) < 0.05
    assert np.abs(ratio - 1).max() < 0.15
    velocity = _dense(atlas, "velocity")
    assert (velocity[simulated.rising & dynamic] > 0).mean() > 0.99
    assert (velocity[simulated.falling & dynamic] < 0).mean() > 0.95


def test_a_perfect_line_is_found(tmp_path: Path) -> None:
    rng = np.random.default_rng(1)
    ms = rng.integers(0, 64, (300, 6)).astype(np.float64)
    gamma = np.array([0.25, 0.5, 1, 2, 0, 0.005])
    path = _write(tmp_path / "line.cpx", ms, ms * gamma)
    atlas = cytoplex.scan(path).velocity(spliced="spliced", unspliced="unspliced")
    table = atlas.features.to_polars()
    np.testing.assert_allclose(table["velocity_gamma"], gamma, atol=1e-9)
    np.testing.assert_allclose(table["velocity_r2"], [1, 1, 1, 1, 0, 1], atol=1e-6)
    # No unspliced count, and a rate below min_ratio.
    assert table["velocity_genes"].to_list() == [True] * 4 + [False] * 2
    assert np.abs(_dense(atlas, "velocity")).max() < 1e-5


def test_genes_without_counts(simulated: Simulated) -> None:
    atlas = _with_graph(simulated.path).velocity_moments().velocity()
    table = atlas.features.to_polars()
    velocity, mu = _dense(atlas, "velocity"), _dense(atlas, "Mu")
    for gene in (SILENT, NO_UNSPLICED):
        assert table["velocity_gamma"][gene] == table["velocity_r2"][gene] == 0
        assert not velocity[:, gene].any()
    # Without spliced counts there is no line: the velocity is the unspliced moment.
    assert table["velocity_gamma"][NO_SPLICED] == 0
    np.testing.assert_array_equal(velocity[:, NO_SPLICED], mu[:, NO_SPLICED])
    assert not table["velocity_genes"][:3].any()


def test_a_constant_gene_has_no_fit(tmp_path: Path) -> None:
    counts = np.full((50, 2), 0.1)
    path = _write(tmp_path / "constant.cpx", counts, counts * [1, 3])
    atlas = cytoplex.scan(path).velocity(spliced="spliced", unspliced="unspliced")
    table = atlas.features.to_polars()
    np.testing.assert_allclose(table["velocity_gamma"], [1, 3], rtol=1e-6)
    assert table["velocity_r2"].to_list() == [0, 0]
    assert table["velocity_genes"].to_list() == [False, False]


def _graph_store(folder: Path, edges: Any, counts: Any) -> Path:
    """Cells with the graph `edges`, as a file of scanpy holds one."""
    matrix = sparse.csr_matrix(np.asarray(counts, np.float32))
    adata = anndata.AnnData(
        matrix,
        obs=pd.DataFrame(index=[f"c{cell}" for cell in range(matrix.shape[0])]),
        var=pd.DataFrame(index=[f"g{gene}" for gene in range(matrix.shape[1])]),
        layers={"spliced": matrix, "unspliced": matrix * 2},
        obsp={"connectivities": sparse.csr_matrix(np.asarray(edges, np.float32))},
    )
    adata.write_h5ad(folder / "graph.h5ad")
    cytoplex.convert(folder / "graph.h5ad", folder / "graph.cpx", layer="counts")
    return folder / "graph.cpx"


def test_cells_without_neighbours_or_counts(tmp_path: Path) -> None:
    edges = [[0, 0.2, 0, 1], [0.2, 0, 0, 0], [0, 0, 0, 0], [1, 0, 0, 0]]
    counts = [[3, 0], [6, 3], [5, 0], [0, 0]]
    atlas = cytoplex.scan(_graph_store(tmp_path, edges, counts)).velocity_moments()
    # Whatever the weights; the third cell has no neighbour and keeps its own values.
    expected = [[3, 1], [4.5, 1.5], [5, 0], [1.5, 0]]
    np.testing.assert_array_equal(_dense(atlas, "Ms"), expected)
    np.testing.assert_array_equal(_dense(atlas, "Mu"), 2 * np.array(expected))
    # A neighbour filtered away, after the means and before them.
    kept = atlas.filter(cell_column("cell_id") != "c3")
    np.testing.assert_array_equal(_dense(kept, "Ms"), expected[:3])
    before = cytoplex.scan(tmp_path / "graph.cpx")
    before = before.filter(cell_column("cell_id") != "c3").velocity_moments()
    np.testing.assert_array_equal(
        _dense(before, "Ms"), [[4.5, 1.5], [4.5, 1.5], [5, 0]]
    )
    turned = cytoplex.scan(tmp_path / "graph.cpx").take_cells(["c3", "c1", "c0"])
    turned = turned.velocity_moments()
    # The cells stream in the store's order.
    np.testing.assert_array_equal(_dense(turned, "Ms"), [[3, 1], [4.5, 1.5], [1.5, 0]])
    none = cytoplex.scan(tmp_path / "graph.cpx").filter(cell_column("cell_id") == "x")
    empty = none.velocity_moments().velocity()
    assert _dense(empty, "velocity").shape == (0, 2)
    table = empty.features.to_polars()
    assert table["velocity_gamma"].to_list() == [0, 0]
    assert table["velocity_genes"].to_list() == [False, False]


def test_threads_and_memory_change_nothing(simulated: Simulated) -> None:
    atlas = _with_graph(simulated.path).velocity_moments().velocity()

    def values(plan: _cytoplex.Atlas, **run: Any) -> list[bytes]:
        layers = [_dense(plan, name, **run) for name in ("Ms", "Mu", "velocity")]
        table = plan.features.to_polars(**run).select(pl.selectors.starts_with("vel"))
        return [array.tobytes() for array in (*layers, *map(pl.Series.to_numpy, table))]

    expected = values(atlas, threads=1)
    assert values(atlas, threads=8) == expected
    assert values(atlas, threads=2, memory_limit="300MB") == expected
    assert values(cytoplex.from_json(atlas.to_json())) == expected
    with pytest.raises(cytoplex.MemoryLimitError, match="CP-E401"):
        _dense(atlas, "velocity", memory_limit="1MB")


def test_a_filter_of_features_or_cells_before_the_steps(simulated: Simulated) -> None:
    whole = _with_graph(simulated.path)
    ids = [f"g{gene}" for gene in range(0, N_GENES, 3)]
    some = whole.select_features(ids).velocity_moments().velocity()
    everything = whole.velocity_moments().velocity()
    np.testing.assert_array_equal(
        _dense(some, "velocity"), _dense(everything, "velocity")[:, ::3]
    )
    gammas = [
        plan.features.to_polars()["velocity_gamma"] for plan in (some, everything)
    ]
    assert gammas[0].to_list() == gammas[1][::3].to_list()
    # Cells filtered after the graph are nobody's neighbours; the fit is on those left.
    keep = np.arange(N_CELLS) % 4 != 0
    left = whole.take_cells([f"c{cell}" for cell in np.flatnonzero(keep)])
    left = left.velocity_moments().velocity()
    graph = whole.graph("connectivities").to_scipy()[keep][:, keep]
    ms, mu = _dense(left, "Ms"), _dense(left, "Mu")
    expected = _reference_moments(_normalize(simulated.spliced)[keep], graph)
    assert_close(ms, expected, relative=tolerance("velocity_moments.values"))
    _assert_velocity(left, _reference_velocity(ms, mu), "velocity")
    # A filter after them changes no value.
    after = everything.filter(cell_column("cell_id").is_in(["c5", "c300"]))
    np.testing.assert_array_equal(
        _dense(after, "velocity"), _dense(everything, "velocity")[[5, 300]]
    )


def test_highly_variable_genes_limit_the_velocity_genes(simulated: Simulated) -> None:
    whole = _with_graph(simulated.path)
    marked = whole.highly_variable_genes(layer="log", n_top_genes=20).velocity_moments()
    auto, every = marked.velocity(), marked.velocity(features=None)
    table, all_genes = auto.features.to_polars(), every.features.to_polars()
    assert "features=feature_column('highly_variable')" in str(auto).splitlines()[0]
    expected = all_genes["velocity_genes"] & all_genes["highly_variable"]
    assert table["velocity_genes"].to_list() == expected.to_list()
    assert 0 < expected.sum() < all_genes["velocity_genes"].sum()
    assert table["velocity_gamma"].equals(all_genes["velocity_gamma"])
    np.testing.assert_array_equal(_dense(auto, "velocity"), _dense(every, "velocity"))
    chosen = marked.velocity(features=feature_column("feature_id") == "g5")
    names = chosen.features.to_polars().filter("velocity_genes")["feature_id"]
    assert names.to_list() == ["g5"]


def test_the_later_steps_read_the_same_layer(simulated: Simulated) -> None:
    before = _with_graph(simulated.path)
    after = before.velocity_moments().velocity()
    scaled = after.scale(into="scaled")
    np.testing.assert_array_equal(
        _dense(scaled, "scaled"), _dense(before.scale(into="scaled"), "scaled")
    )
    assert 'SCALE "log"' in str(scaled).splitlines()[0]


@pytest.mark.parametrize("name", ["Ms", "Mu"])
def test_one_layer_alone(simulated: Simulated, name: str) -> None:
    both = _with_graph(simulated.path).velocity_moments()
    alone = both.velocity().with_cells(total=cytoplex.qc.total_counts(layer=name))
    np.testing.assert_allclose(
        alone.cells.to_polars()["total"], _dense(both, name).sum(axis=1), rtol=1e-5
    )


def test_stored_results(simulated: Simulated, tmp_path: Path) -> None:
    atlas = _with_graph(simulated.path).velocity_moments().velocity()
    atlas.sink_zarr(tmp_path / "out.cpx")
    stored = cytoplex.scan(tmp_path / "out.cpx")
    again = stored.velocity(into="again")
    for left, right in (
        (_dense(stored, "velocity"), _dense(atlas, "velocity")),
        (_dense(again, "again"), _dense(atlas, "velocity")),
    ):
        np.testing.assert_array_equal(left, right)
    table = again.features.to_polars()
    for column in ("gamma", "r2", "genes"):
        assert table[f"again_{column}"].equals(
            table[f"velocity_{column}"], check_names=False
        )
    # A default name is not written over, a given one is.
    for step in (stored.velocity, stored.velocity_moments):
        with pytest.raises(cytoplex.PlanError, match="CP-E220"):
            step()
    replaced = stored.velocity(into="velocity", percentile=0)
    assert not np.array_equal(_dense(replaced, "velocity"), _dense(stored, "velocity"))
    other = stored.velocity_moments(spliced_into="Ms", unspliced_into="Mu")
    np.testing.assert_array_equal(_dense(other, "Ms"), _dense(stored, "Ms"))
    # scVelo's names in an .h5ad.
    atlas.sink_h5ad(tmp_path / "out.h5ad")
    adata = anndata.read_h5ad(tmp_path / "out.h5ad")
    assert {"Ms", "Mu", "velocity"} <= set(adata.layers)
    assert {"velocity_gamma", "velocity_r2", "velocity_genes"} <= set(adata.var)


def test_moments_replacing_their_own_input(simulated: Simulated) -> None:
    whole = _with_graph(simulated.path)
    expected = whole.velocity_moments()
    turned = whole.velocity_moments(spliced_into="unspliced", unspliced_into="spliced")
    np.testing.assert_array_equal(_dense(turned, "unspliced"), _dense(expected, "Ms"))
    np.testing.assert_array_equal(_dense(turned, "spliced"), _dense(expected, "Mu"))
    over = expected.velocity(into="Ms")
    np.testing.assert_array_equal(
        _dense(over, "Ms"), _dense(expected.velocity(), "velocity")
    )


def test_refusals(simulated: Simulated, tmp_path: Path) -> None:
    whole = _with_graph(simulated.path)
    plan_error, missing = cytoplex.PlanError, cytoplex.MissingMemberError
    for call, kind, message in (
        # The missing layer is named.
        (
            lambda: whole.velocity_moments(unspliced="intron"),
            missing,
            "CP-E109.*intron",
        ),
        (lambda: whole.velocity_moments(spliced="exon"), missing, "CP-E109.*exon"),
        (lambda: whole.velocity_moments(graph="other"), missing, "CP-E109.*other"),
        (lambda: whole.velocity(), missing, "CP-E109.*Ms"),
        (
            lambda: whole.velocity_moments(unspliced="spliced"),
            plan_error,
            "CP-E215.*same layer",
        ),
        (
            lambda: whole.velocity_moments(unspliced_into="ms"),
            plan_error,
            "CP-E215.*unspliced_into",
        ),
        (
            lambda: whole.velocity_moments(graph="distances"),
            plan_error,
            "CP-E215.*distances",
        ),
        (
            lambda: whole.velocity_moments().velocity(percentile=101),
            plan_error,
            "CP-E215.*percentile",
        ),
        (
            lambda: whole.velocity_moments().velocity(min_r2=float("nan")),
            plan_error,
            "CP-E215.*min_r2",
        ),
        (
            lambda: whole.velocity_moments().velocity(features="hvg"),  # pyright: ignore[reportArgumentType]
            cytoplex.ExpressionError,
            "CP-E205.*velocity",
        ),
    ):
        with pytest.raises(kind, match=f"(?s){message}"):
            _dense(call(), "Ms")
    # Integer counts are not normalised.
    counts = sparse.csr_matrix(simulated.spliced.astype(np.uint32))
    adata = anndata.AnnData(counts, layers={"spliced": counts, "unspliced": counts})
    adata.obsp["connectivities"] = sparse.identity(N_CELLS, format="csr")
    integers = cytoplex.from_anndata(adata, tmp_path / "integers.cpx", layer="counts")
    with pytest.raises(plan_error, match=r"(?s)CP-E215.*normalize_total\(layer='spl"):
        integers.velocity_moments()
    # Values no count can have, found when the plan runs.
    for value in (-1.0, np.inf, np.nan):
        broken = np.ones((3, 2))
        broken[1, 1] = value
        path = _write(tmp_path / f"broken{value}.cpx", np.ones((3, 2)), broken)
        atlas = cytoplex.scan(path)
        with pytest.raises(plan_error, match="(?s)CP-E215.*'unspliced'"):
            _dense(atlas.velocity(spliced="spliced", unspliced="unspliced"), "velocity")
