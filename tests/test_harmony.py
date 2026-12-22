"""``harmony_integrate`` (task 6.21): native Harmony against harmonypy.

The Done-when, on the two samples of scanpy's clustering tutorial (``s1d1`` and
``s1d3``, two donors: a real batch effect; 17,041 cells after the tutorial's filters,
a 50-component PCA on the 2,000 highly variable genes):

- the corrected embedding matches harmonypy's (``run_harmony`` with its defaults,
  ``random_state=0``) on the same PCA. cytoplex draws harmonypy's random numbers as its
  macOS wheels draw them (mt19937 with libc++'s distributions), so there the two agree
  to float32 rounding (``harmony.max_abs``, ``harmony.rows``); harmonypy's Linux and
  Windows wheels shuffle with their own standard library, which differs as another
  seed does (``harmony.rows_other_draws``, ``harmony.knn_other_draws``);
- the integration metrics are no worse than harmonypy's: batch mixing (iLISI, mean)
  and label conservation (cLISI, mean, of the Leiden clusters of the uncorrected PCA),
  both from harmonypy's ``compute_lisi`` (``harmony.ilisi``, ``harmony.clisi``);
- the result is bit-identical at 1, 4 and all threads (R11).

Skips without harmonypy (a dev dependency on scanpy's platforms) or pandas.
"""

# harmonypy, pandas and scikit-learn ship without complete type information.
# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
# pyright: reportUnknownArgumentType=false, reportMissingTypeStubs=false

import os
import sys
from typing import Any

import cytoplex
import numpy as np
import pytest
from cytoplex import _cytoplex, cell_column, feature_column, qc
from fixtures.tutorial_samples import fetch_tutorial_samples
from numpy.typing import NDArray
from parity import tolerance

harmonypy: Any = pytest.importorskip("harmonypy")
pandas: Any = pytest.importorskip("pandas")

ALL_THREADS = os.cpu_count() or 1
# harmonypy's macOS wheels use libc++, whose shuffle cytoplex replays; elsewhere its
# update order is another draw.
SAME_DRAWS = sys.platform == "darwin"


@pytest.fixture(scope="module")
def samples(tmp_path_factory: pytest.TempPathFactory) -> _cytoplex.Atlas:
    """The tutorial's samples combined, filtered, normalised, PCA'd and clustered."""
    paths = fetch_tutorial_samples()
    store = tmp_path_factory.mktemp("harmony") / "samples.cpx"
    cytoplex.concat(
        [paths["s1d1"], paths["s1d3"]],
        store,
        keys=["s1d1", "s1d3"],
        on_duplicate_ids="suffix",
    )
    return (
        _cytoplex.scan(store)
        .filter(feature_column("feature_type") == "Gene Expression")
        .with_default_layer("counts")
        .with_cells(n_features=qc.features_detected())
        .filter(cell_column("n_features") >= 100)
        .filter(qc.cells_detected() >= 3)
        .normalize_total()
        .log1p()
        .with_default_layer("log1p")
        .highly_variable_genes(n_top_genes=2000, batch_key="sample")
        .pca(n_components=50, seed=0, features=feature_column("highly_variable"))
        .neighbors()
        .leiden(seed=0, resolution=0.5)
        .collect()
    )


def _column(atlas: _cytoplex.Atlas, name: str) -> NDArray[Any]:
    return atlas.cells.to_polars().get_column(name).cast(str).to_numpy()


def _harmonypy(values: NDArray[Any], batch: NDArray[Any]) -> NDArray[np.float64]:
    run = harmonypy.run_harmony(
        values, {"batch": batch}, "batch", random_state=0, verbose=False
    )
    return np.asarray(run.Z_corr)


@pytest.fixture(scope="module")
def corrected(samples: _cytoplex.Atlas) -> tuple[NDArray[Any], NDArray[Any]]:
    """cytoplex's and harmonypy's corrections of the same PCA."""
    found = samples.harmony_integrate("sample", seed=0)
    ours = found.embedding("X_pca_harmony").to_numpy()
    theirs = _harmonypy(
        samples.embedding("X_pca").to_numpy(), _column(samples, "sample")
    )
    return ours, theirs


def _same_bits(left: NDArray[Any], right: NDArray[Any]) -> bool:
    return left.dtype == right.dtype and left.tobytes() == right.tobytes()


def _knn_overlap(left: NDArray[Any], right: NDArray[Any]) -> float:
    from sklearn.neighbors import NearestNeighbors

    def knn(values: NDArray[Any]) -> NDArray[np.intp]:
        found = NearestNeighbors(n_neighbors=16).fit(values)
        return found.kneighbors(values, return_distance=False)[:, 1:]

    pairs = zip(knn(left), knn(right), strict=True)
    return float(np.mean([len(set(a) & set(b)) / 15 for a, b in pairs]))


def test_matches_harmonypy_on_two_samples(
    corrected: tuple[NDArray[Any], NDArray[Any]],
) -> None:
    ours, theirs = corrected
    assert ours.dtype == np.float32
    assert ours.shape == theirs.shape == (17041, 50)
    rows = np.linalg.norm(ours - theirs, axis=1) / np.linalg.norm(theirs, axis=1)
    median = float(np.median(rows))
    largest = float(np.abs(ours - theirs).max())
    print(f"Harmony vs harmonypy: max abs {largest:.1e}, median row error {median:.1e}")
    if SAME_DRAWS:
        assert largest <= tolerance("harmony.max_abs"), largest
        assert median <= tolerance("harmony.rows"), median
    else:
        assert median <= tolerance("harmony.rows_other_draws"), median
        overlap = _knn_overlap(ours, theirs)
        assert overlap >= tolerance("harmony.knn_other_draws"), overlap


def test_integration_metrics_are_no_worse_than_harmonypys(
    samples: _cytoplex.Atlas, corrected: tuple[NDArray[Any], NDArray[Any]]
) -> None:
    ours, theirs = corrected
    frame = pandas.DataFrame(
        {"batch": _column(samples, "sample"), "label": _column(samples, "leiden")}
    )

    def lisi(values: NDArray[Any]) -> tuple[float, float]:
        found = harmonypy.compute_lisi(values, frame, ["batch", "label"])
        return float(found[:, 0].mean()), float(found[:, 1].mean())

    before = lisi(samples.embedding("X_pca").to_numpy())
    (ours_batch, ours_label), (theirs_batch, theirs_label) = lisi(ours), lisi(theirs)
    print(
        f"iLISI {before[0]:.4f} -> cytoplex {ours_batch:.4f}, harmonypy {theirs_batch:.4f}; "
        f"cLISI {before[1]:.4f} -> cytoplex {ours_label:.4f}, harmonypy {theirs_label:.4f}"
    )
    # The batches mix more than before the correction.
    assert ours_batch > before[0]
    # Batch mixing: higher is better; label conservation: lower is better.
    assert ours_batch >= theirs_batch * (1 - tolerance("harmony.ilisi"))
    assert ours_label <= theirs_label * (1 + tolerance("harmony.clisi"))


def test_identical_on_one_four_and_all_threads(samples: _cytoplex.Atlas) -> None:
    plan = samples.harmony_integrate("sample", seed=0)
    found = [
        plan.embedding("X_pca_harmony").to_numpy(threads=threads)
        for threads in sorted({1, 4, ALL_THREADS})
    ]
    assert all(_same_bits(values, found[0]) for values in found)


def test_after_a_cell_filter_only_the_kept_cells_are_corrected(
    samples: _cytoplex.Atlas,
) -> None:
    kept = samples.filter(cell_column("n_features") >= 1000)
    ours = kept.harmony_integrate("sample", seed=0).embedding("X_pca_harmony")
    values = ours.to_numpy()
    n_kept = kept.count_cells()
    assert values.shape == (n_kept, 50)
    assert n_kept < 17041
    theirs = _harmonypy(kept.embedding("X_pca").to_numpy(), _column(kept, "sample"))
    if SAME_DRAWS:
        assert float(np.abs(values - theirs).max()) <= tolerance("harmony.max_abs")


def test_a_computed_batch_column_and_a_later_step(samples: _cytoplex.Atlas) -> None:
    computed = samples.with_cells(donor=cell_column("sample") == "s1d1")
    plan = computed.harmony_integrate("donor", seed=0, into="harmony")
    values = plan.embedding("harmony").to_numpy()
    reference = samples.harmony_integrate("sample", seed=0).embedding("X_pca_harmony")
    # The same batches under other names: the batch order differs ("false" < "true"
    # puts s1d3 first), so the sums run in another order, a rounding apart.
    assert float(np.abs(values - reference.to_numpy()).max()) <= tolerance(
        "harmony.max_abs"
    )
    clustered = plan.neighbors("harmony").leiden(seed=0, into="harmony_leiden")
    labels = clustered.cells.to_polars().get_column("harmony_leiden")
    assert labels.n_unique() > 1


def test_explain_and_plan_json_show_the_node(samples: _cytoplex.Atlas) -> None:
    plan = samples.harmony_integrate("sample", seed=3, theta=1.5, n_clusters=20)
    first = str(plan).splitlines()[0]
    assert first.startswith('HARMONY "X_pca" by "sample" -> "X_pca_harmony"')
    assert "n_clusters=20 theta=1.5" in first and "seed=3" in first
    assert str(cytoplex.from_json(plan.to_json())) == str(plan)


def test_arguments_are_coded(samples: _cytoplex.Atlas) -> None:
    for arguments, message in [
        ({"n_clusters": 0}, "n_clusters"),
        ({"n_clusters": 17042}, "n_clusters"),
        ({"theta": -1.0}, "theta"),
        ({"sigma": 0.0}, "sigma"),
        ({"alpha": float("nan")}, "alpha"),
        ({"block_size": 0.0}, "block_size"),
        ({"block_size": 1.5}, "block_size"),
        ({"max_iter_harmony": 0}, "max_iter_harmony"),
        ({"max_iter_kmeans": 1001}, "max_iter_kmeans"),
        ({"epsilon_harmony": -1e-3}, "epsilon_harmony"),
        ({"seed": 2**32}, "32-bit"),
        ({"into": "X pca"}, "into"),
        ({"into": "X_pca_loadings"}, "feature embedding"),
    ]:
        arguments = {"seed": 0, **arguments}
        with pytest.raises(cytoplex.errors.PlanError, match=message) as raised:
            samples.harmony_integrate("sample", **arguments)  # pyright: ignore[reportArgumentType]
        assert raised.value.code == "CP-E215", arguments
    with pytest.raises(cytoplex.errors.MissingMemberError) as missing:
        samples.harmony_integrate("sample", "X_umap", seed=0)
    assert missing.value.code == "CP-E109"
    with pytest.raises(cytoplex.errors.CytoplexError) as unknown:
        samples.harmony_integrate("donor", seed=0)
    assert "donor" in str(unknown.value)
    taken = samples.harmony_integrate("sample", seed=0)
    with pytest.raises(cytoplex.errors.PlanError) as default_taken:
        taken.harmony_integrate("sample", seed=1)
    assert default_taken.value.code == "CP-E220"
    # Known only when the plan runs: too few cells for the default cluster count.
    few = samples.take_cells(samples.cell_ids().to_list()[:10])
    with pytest.raises(cytoplex.errors.PlanError, match="n_clusters") as small:
        few.harmony_integrate("sample", seed=0).embedding("X_pca_harmony").to_numpy()
    assert small.value.code == "CP-E215"
