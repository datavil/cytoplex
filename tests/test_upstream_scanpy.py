"""Tests ported from scanpy's own test suite (scanpy 1.12.5, BSD-3-Clause).

Each docstring names the test it ports; inputs and expected values are scanpy's, the
calls cytoplex's. Licence, commit and stored files: ``tests/upstream/NOTICE.md``. The 10x
Genomics sample files scanpy ships are not copied (their terms are unknown): the tests
write small files of the same layout. ``test_read_10x`` (v2 and v3 files) is not ported:
``crates/cytoplex-store/tests/it/import_parity.rs`` compares both layouts, as ``.h5`` and
as directories, with scanpy. Skips where scanpy has no wheels.

What it does not: compare on the fixtures of task 1.5 (the parity tests do).
"""

# scanpy, anndata, pandas and h5py ship without complete type information; strict
# pyright cannot see their types, so the unknown-type checks are relaxed in this file.
# pyright: reportMissingTypeStubs=false, reportUnknownMemberType=false
# pyright: reportUnknownVariableType=false, reportUnknownArgumentType=false

import gzip
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import cytoplex
import numpy as np
import polars as pl
import pytest
from cytoplex import qc
from cytoplex._cytoplex import Atlas
from fixtures.registry import load_fixture
from numpy.typing import NDArray
from parity import tolerance

pytest.importorskip("scanpy")

STORED = Path(__file__).parent / "upstream" / "scanpy"
MAX_BYTES = 1 << 30


def _atlas(
    folder: Path,
    matrix: Any,
    cells: Mapping[str, Sequence[str | None]] | None = None,
    features: list[str] | None = None,
) -> Atlas:
    """``matrix`` (cells x features) through anndata's ``.h5ad`` and ``convert``, scanned
    with ``counts`` as its default layer; IDs are positions unless given."""
    import pandas as pd
    from anndata import AnnData

    n_cells, n_features = matrix.shape
    adata = AnnData(
        matrix,
        obs=pd.DataFrame(
            dict(cells or {}), index=[str(cell) for cell in range(n_cells)]
        ),
        var=pd.DataFrame(
            index=features or [str(feature) for feature in range(n_features)]
        ),
    )
    adata.write_h5ad(folder / "in.h5ad")
    cytoplex.convert(folder / "in.h5ad", folder / "in.cpx")
    return cytoplex.scan(folder / "in.cpx").with_default_layer("counts")


def _pbmc68k() -> tuple[Any, list[str], list[str]]:
    """``pbmc68k_reduced().raw`` (in the installed scanpy): the matrix, the gene names
    and each cell's ``bulk_labels``."""
    import warnings

    import scanpy as sc

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        adata: Any = sc.datasets.pbmc68k_reduced()
    labels = [str(label) for label in adata.obs["bulk_labels"]]
    return adata.raw.X.tocsr(), adata.raw.var_names.tolist(), labels


def _pbmc3k() -> Any:
    """The pbmc3k counts (2700 x 32738) as a scipy CSR matrix."""
    from scipy.sparse import csr_matrix

    data = load_fixture("pbmc3k")
    return csr_matrix(
        (data.data, data.indices, data.indptr), shape=(data.n_cells, data.n_genes)
    )


# ------------------------------------------------------- highly variable genes


@pytest.mark.parametrize(
    ("flavor", "n_top_genes"), [("seurat", None), ("cell_ranger", 100)]
)
def test_compare_to_upstream(
    tmp_path: Path, flavor: Literal["seurat", "cell_ranger"], n_top_genes: int | None
) -> None:
    """scanpy 1.12.5, ``tests/test_highly_variable_genes.py::test_compare_to_upstream``
    (``func="hvg"``): the output of R's Seurat and of Cell Ranger's R kit."""
    matrix, names, _ = _pbmc68k()
    stored = pl.read_csv(STORED / f"{flavor}_hvg.csv", null_values=["NA", ""])
    features = (
        _atlas(tmp_path, matrix, features=names)
        .filter(qc.total_counts() >= 1)
        .normalize_total(1e4)
        .log1p()
        .highly_variable_genes(flavor=flavor, n_top_genes=n_top_genes)
        .features.to_polars()
    )
    assert stored.columns[1:] == [
        "means",
        "dispersions",
        "dispersions_norm",
        "highly_variable",
    ]
    assert features["feature_id"].to_list() == stored.to_series(0).to_list()
    # Seurat's file says TRUE, Cell Ranger's True.
    selected = stored["highly_variable"].cast(pl.String).str.to_lowercase() == "true"
    assert features["highly_variable"].to_list() == selected.to_list()
    for name in ("means", "dispersions", "dispersions_norm"):
        assert features[name].is_null().to_list() == stored[name].is_null().to_list()
        np.testing.assert_allclose(
            features[name].drop_nulls().to_numpy(),
            stored[name].drop_nulls().to_numpy(),
            rtol=tolerance("hvg.r_packages"),
            atol=tolerance("hvg.r_packages"),
            err_msg=name,
        )


def test_compare_to_seurat_v3(tmp_path: Path) -> None:
    """scanpy 1.12.5, ``tests/test_highly_variable_genes.py::test_compare_to_seurat_v3``:
    the variances of R's Seurat v3 on pbmc3k.

    Its batch part needs the flavour ``seurat_v3_paper``, which cytoplex does not have
    (deviations.md), so it is left out; so is dense against sparse input, which
    ``convert`` stores the same way.
    """
    stored = pl.read_csv(
        gzip.decompress((STORED / "seurat_hvg_v3.csv.gz").read_bytes())
    )
    features = (
        _atlas(tmp_path, _pbmc3k())
        .filter(qc.features_detected() >= 200)
        .filter(qc.cells_detected() >= 3)
        .highly_variable_genes(flavor="seurat_v3", n_top_genes=1000)
        .features.to_polars()
    )
    assert features.height == stored.height == 13714
    for name, theirs in (
        ("variances", "variance"),
        ("variances_norm", "variance.standardized"),
    ):
        np.testing.assert_allclose(
            features[name].to_numpy(),
            stored[theirs].to_numpy(),
            rtol=tolerance("hvg.seurat_v3_r"),
            err_msg=name,
        )


# ----------------------------------------------- small cases with stored values


def _container(name: str, values: list[list[int]]) -> Any:
    """``values`` as a float32 dense array, CSR or CSC matrix."""
    from scipy.sparse import csc_matrix, csr_matrix

    dense = np.array(values, np.float32)
    return {"dense": np.asarray, "csr": csr_matrix, "csc": csc_matrix}[name](dense)


@pytest.mark.parametrize("container", ["dense", "csr", "csc"])
@pytest.mark.parametrize(
    ("zero_center", "max_value", "expected"),
    [
        (True, None, [[-1, 0, -1, 0], [1, 0, 1, 0], [0, 0, 0, 0]]),
        (False, None, [[-1, 2, 0, 0], [1, 2, 2, 0], [0, 2, 1, 0]]),
        (False, 1.0, [[-1, 1, 0, 0], [1, 1, 1, 0], [0, 1, 1, 0]]),
    ],
    ids=["center", "no_center", "no_center_clip"],
)
def test_scale(
    tmp_path: Path,
    container: str,
    zero_center: bool,
    max_value: float | None,
    expected: list[list[int]],
) -> None:
    """scanpy 1.12.5, ``tests/test_scaling.py::test_scale`` and ``test_scale_sparse``
    (``no_mask``): values small enough to check by hand.

    cytoplex's ``scale`` has no ``mask_obs``, and negative integers are no layer
    (deviations.md), so those cases are left out.
    """
    matrix = _container(container, [[-1, 2, 0, 0], [1, 2, 4, 0], [0, 2, 2, 0]])
    scaled = (
        _atlas(tmp_path, matrix)
        .scale(zero_center=zero_center, max_value=max_value, into="scaled")
        .layer("scaled")
        .to_dense(max_bytes=MAX_BYTES)
    )
    np.testing.assert_array_equal(scaled, expected)


@pytest.mark.parametrize("container", ["dense", "csr", "csc"])
def test_pca_transform(tmp_path: Path, container: str) -> None:
    """scanpy 1.12.5, ``tests/test_pca.py::test_pca_transform``: the stored embedding of
    a 6 x 5 matrix, signs aside."""
    values = [
        [0, 0, 7, 0, 0],
        [8, 5, 0, 2, 0],
        [6, 0, 0, 2, 5],
        [0, 0, 0, 1, 0],
        [8, 8, 2, 1, 0],
        [0, 0, 0, 4, 5],
    ]
    expected = np.array(
        [
            [-4.4783009, 5.55508466, 1.73111572, -0.06029139],
            [5.4855141, -0.42651191, -0.74776055, -0.74532146],
            [0.01161428, -4.0156662, 2.37252748, -1.33122372],
            [-3.61934397, 0.48525412, -2.96861931, -1.16312545],
            [7.14050048, 1.86330409, -0.05786325, 1.25045782],
            [-4.53998399, -3.46146476, -0.32940009, 2.04950419],
        ]
    )
    embedding = (
        _atlas(tmp_path, _container(container, values))
        .pca(n_components=4, seed=0, into="pca")
        .embedding("pca")
        .to_numpy()
    )
    error = np.linalg.norm(np.abs(expected) - np.abs(embedding))
    assert error < tolerance("pca.small_embedding")


def _neighbors(folder: Path) -> Atlas:
    """Three neighbours (each cell included) of scanpy's four points in the plane."""
    points = np.array([[1, 0], [3, 0], [5, 6], [0, 4]], np.float32)
    atlas = _atlas(folder, points).with_embedding("points", points)
    return atlas.neighbors("points", n_neighbors=3).collect()


def test_distances_euclidean(tmp_path: Path) -> None:
    """scanpy 1.12.5, ``tests/test_neighbors.py::test_distances_euclidean``."""
    expected = [
        [0.0, 2.0, 0.0, 4.123105525970459],
        [2.0, 0.0, 0.0, 5.0],
        [0.0, 6.324555397033691, 0.0, 5.385164737701416],
        [4.123105525970459, 5.0, 0.0, 0.0],
    ]
    distances = _neighbors(tmp_path).graph("distances").to_scipy().toarray()
    limit = tolerance("neighbors.small_distances")
    np.testing.assert_allclose(distances, expected, rtol=limit)


def test_connectivities_euclidean(tmp_path: Path) -> None:
    """scanpy 1.12.5, ``tests/test_neighbors.py::test_connectivities_euclidean[umap]``
    (the weights; cytoplex has no transition matrix)."""
    expected = [
        [0.0, 1.0, 0.0, 1.0],
        [1.0, 0.0, 0.5849691143165735, 0.8277419907567016],
        [0.0, 0.5849691143165735, 0.0, 1.0],
        [1.0, 0.8277419907567016, 1.0, 0.0],
    ]
    weights = _neighbors(tmp_path).graph("connectivities").to_scipy().toarray()
    limit = tolerance("connectivities.small_weights")
    np.testing.assert_allclose(weights, expected, rtol=limit)


def test_normalize_total_target_sum_ignores_zero_count_cells(tmp_path: Path) -> None:
    """scanpy 1.12.5, ``tests/test_normalization.py::
    test_normalize_total_target_sum_ignores_zero_count_cells``: the median of the
    non-zero totals (10, 20, 30) is 20, not 15."""
    counts = np.array([[0.0, 0.0], [4.0, 6.0], [8.0, 12.0], [12.0, 18.0]])
    normalized = (
        _atlas(tmp_path, counts)
        .normalize_total(into="normalized")
        .layer("normalized")
        .to_dense(max_bytes=MAX_BYTES)
    )
    np.testing.assert_array_equal(normalized.sum(axis=1), [0.0, 20.0, 20.0, 20.0])


# ---------------------------------------------------------------- marker genes


def _marker_counts() -> NDArray[np.int64]:
    """scanpy's ``get_example_data`` after ``seed(1234)``: 100 cells x 20 features."""
    draw = np.random.RandomState(1234)
    zeros = draw.binomial(1, 0.15, (100, 20))
    counts = np.multiply(zeros, draw.negative_binomial(2, 0.25, (100, 20)))
    zeros = draw.binomial(1, 0.9, (10, 5))
    counts[0:10, 0:5] = np.multiply(zeros, draw.negative_binomial(1, 0.5, (10, 5)))
    return counts


@pytest.mark.parametrize("method", ["t-test", "wilcoxon"])
def test_results(tmp_path: Path, method: Literal["t-test", "wilcoxon"]) -> None:
    """scanpy 1.12.5, ``tests/test_rank_genes_groups.py::test_results``: stored names
    and scores (the first 7 for Wilcoxon, as there)."""
    frame = (
        _atlas(tmp_path, _marker_counts(), {"group": ["0"] * 10 + ["1"] * 90})
        .rank_genes_groups("group", method=method, n_features=20, tie_correct=False)
        .collect()
    )
    n = 7 if method == "wilcoxon" else 20
    with np.load(STORED / f"objs-{method}.npz") as stored:
        names, scores = stored["names"], stored["scores"]
    assert scores.shape == (2, 20)
    for group in range(2):
        result = frame.filter(pl.col("group") == str(group))[:n]
        assert result["feature_id"].to_list() == names[group, :n].astype(str).tolist()
        np.testing.assert_allclose(
            result["statistic"].to_numpy(),
            scores[group, :n],
            rtol=tolerance("rank_genes.stored_scores"),
            atol=tolerance("rank_genes.stored_scores_floor"),
        )


@pytest.mark.parametrize("reference", ["Dendritic", None], ids=["ref", "rest"])
def test_wilcoxon_tie_correction(tmp_path: Path, reference: str | None) -> None:
    """scanpy 1.12.5, ``tests/test_rank_genes_groups.py::test_wilcoxon_tie_correction``:
    p-values against scipy's ``mannwhitneyu``, here on ``float64`` values (on
    ``float32`` ones scipy's p-values are ``float32`` too)."""
    from scipy.stats import mannwhitneyu

    group = "CD14+ Monocyte"
    matrix, _, labels = _pbmc68k()
    values = matrix.astype(np.float64)
    frame = (
        _atlas(tmp_path, matrix, {"label": labels})
        .rank_genes_groups(
            "label",
            method="wilcoxon",
            groups=[group],
            reference=reference,
            tie_correct=True,
        )
        .collect()
        .sort(pl.col("feature_id").cast(pl.Int64))
    )
    label = np.array(labels)
    rest = label != group if reference is None else label == reference
    with np.errstate(invalid="ignore"):
        expected: Any = mannwhitneyu(
            values[label == group].toarray(),
            values[rest].toarray(),
            use_continuity=False,
            alternative="two-sided",
        ).pvalue
    expected[np.isnan(expected)] = 1.0
    np.testing.assert_allclose(
        frame["p_value"].to_numpy(),
        expected,
        rtol=tolerance("rank_genes.scipy_p_values"),
    )


# --------------------------------------------------------- groups and doublets


def test_aggregate_nan(tmp_path: Path) -> None:
    """scanpy 1.12.5, ``tests/test_aggregated.py::test_nan``: cells without one of the
    labels join no group."""
    cells = {
        "cell_type": [None, None, "B", "C", "B", "B"],
        "sample_id": ["s1", "s1", "s1", "s2", "s2", "s2"],
        "patient_type": [*["responder"] * 3, *["control"] * 3],
    }
    values = np.arange(6) + np.arange(6)[:, None]
    atlas = _atlas(tmp_path, values, cells).aggregate(
        ["sample_id", "patient_type", "cell_type"]
    )
    frame = atlas.cells.to_polars()
    assert frame["cell_id"].to_list() == [
        "s1_responder_B",
        "s2_control_B",
        "s2_control_C",
    ]
    assert frame["n_cells"].to_list() == [1, 2, 1]


@pytest.mark.parametrize("batch_key", [None, "batch"], ids=["unbatched", "batched"])
def test_scrublet_filtered_cells(tmp_path: Path, batch_key: str | None) -> None:
    """scanpy 1.12.5, ``tests/test_scrublet.py::test_scrublet_filtered_cells``: cells
    Scrublet's own filter drops get a missing score, not an error. cytoplex always
    searches exactly, as ``use_approx_neighbors=False`` does there."""
    dropped = [5, 105]
    counts = _pbmc3k()[200:400].tolil()
    counts[dropped, :] = 0
    frame = (
        _atlas(tmp_path, counts.tocsr(), {"batch": [*["a"] * 100, *["b"] * 100]})
        .scrublet(batch_key=batch_key, seed=0)
        .cells.to_polars()
    )
    assert frame["doublet_score"].is_null().arg_true().to_list() == dropped
    assert frame["predicted_doublet"].is_null().arg_true().to_list() == dropped


# ------------------------------------------------------------------ 10x inputs


def _tenx_folder(folder: Path, features: list[tuple[str, str]], gzipped: bool) -> Path:
    """A Cell Ranger 3 matrix directory: 5 cells, entries from a fixed seed."""
    draw = np.random.default_rng(3)
    entries = [
        f"{feature + 1} {cell + 1} {draw.integers(1, 9)}"
        for cell in range(5)
        for feature in range(len(features))
        if draw.random() < 0.5
    ]
    banner = "%%MatrixMarket matrix coordinate integer general\n%\n"
    size = f"{len(features)} 5 {len(entries)}\n"
    texts = {
        "matrix.mtx": banner + size + "\n".join(entries) + "\n",
        "barcodes.tsv": "".join(f"AAAC{cell:012d}-1\n" for cell in range(5)),
        "features.tsv": "".join(
            f"{feature_id}\t{symbol}\tGene Expression\n"
            for feature_id, symbol in features
        ),
    }
    folder.mkdir()
    for name, text in texts.items():
        if gzipped:
            (folder / f"{name}.gz").write_bytes(gzip.compress(text.encode()))
        else:
            (folder / name).write_text(text)
    return folder


def _assert_reads_as_scanpy(source: Path, store: Path, compressed: bool) -> Atlas:
    """``convert(source)`` holds what ``scanpy.read_10x_mtx`` reads; returns it."""
    import scanpy as sc

    cytoplex.convert(source, store)
    atlas = cytoplex.scan(store)
    expected: Any = sc.read_10x_mtx(source, var_names="gene_ids", compressed=compressed)
    features = atlas.features.to_polars()
    assert features["feature_id"].to_list() == expected.var_names.tolist()
    assert features["symbol"].to_list() == expected.var["gene_symbols"].tolist()
    assert features["feature_type"].to_list() == expected.var["feature_types"].tolist()
    assert atlas.cell_ids().to_list() == expected.obs_names.tolist()
    stored = atlas.layer("counts").to_scipy()
    assert stored.nnz > 0
    np.testing.assert_array_equal(stored.toarray(), expected.X.toarray())
    return atlas


def test_read_10x_mtx_int(tmp_path: Path) -> None:
    """scanpy 1.12.5, ``tests/test_read_10x.py::test_read_10x_mtx_int``: IDs that look
    like numbers stay text (here with a leading zero, which a number would lose)."""
    features = [("007405", "1"), ("574404", "2"), ("100862323", "3e5")]
    source = _tenx_folder(tmp_path / "in", features, gzipped=False)
    atlas = _assert_reads_as_scanpy(source, tmp_path / "a.cpx", compressed=False)
    table = atlas.features.to_polars()
    assert table.select("feature_id", "symbol").rows() == features
    assert table["feature_id"].dtype == pl.String


def test_read_10x_mtx_gene_symbol_nan(tmp_path: Path) -> None:
    """scanpy 1.12.5, ``tests/test_read_10x.py::test_read_10x_mtx_gene_symbol_nan``: the
    fly feature named "nan" is not a missing value."""
    features = [("FBgn0036414", "nan"), ("FBgn0000001", "mt:ND1"), ("FBgn2", "NA")]
    source = _tenx_folder(tmp_path / "in", features, gzipped=False)
    atlas = _assert_reads_as_scanpy(source, tmp_path / "a.cpx", compressed=False)
    symbols = atlas.features.to_polars()["symbol"]
    assert symbols.null_count() == 0
    assert symbols.to_list() == ["nan", "mt:ND1", "NA"]


def test_read_10x_compressed_parameter(tmp_path: Path) -> None:
    """scanpy 1.12.5, ``tests/test_read_10x.py::test_read_10x_compressed_parameter``: a
    Cell Ranger 3 directory reads the same gzipped and not."""
    features = [(f"ENSG{feature:011d}", f"GENE{feature}") for feature in range(8)]
    for name, gzipped in (("zipped", True), ("plain", False)):
        source = _tenx_folder(tmp_path / name, features, gzipped)
        _assert_reads_as_scanpy(source, tmp_path / f"{name}.cpx", compressed=gzipped)


def _padded(values: list[str]) -> Any:
    """Strings as Cell Ranger pads them in a probe matrix (256 bytes each)."""
    return np.array([value.encode() for value in values], "S256")


def _probe_h5(path: Path) -> Path:
    """A ``raw_probe_bc_matrix.h5`` as Cell Ranger 7 writes it: 40 barcodes x 12 probes
    of 5 genes, the layout of scanpy's ``visium_data/2.1.0`` sample with made-up
    values."""
    import h5py
    from scipy.sparse import random as random_matrix

    n_cells, n_probes = 40, 12
    generator = np.random.default_rng(15)
    genes = [f"ENSMUSG{probe % 5:011d}" for probe in range(n_probes)]
    probes = [f"Gene{probe % 5}|{probe:07x}" for probe in range(n_probes)]
    counts: Any = random_matrix(
        n_cells, n_probes, density=0.2, format="csr", rng=generator
    )
    packed: dict[str, Any] = {"compression": "gzip"}
    with h5py.File(path, "w") as file:
        matrix = file.create_group("matrix")
        barcodes = np.array([f"AAAC{cell:012d}-1".encode() for cell in range(n_cells)])
        matrix.create_dataset("barcodes", data=barcodes.astype("S45"), **packed)
        matrix.create_dataset("data", data=np.ceil(counts.data * 9).astype("i8"))
        matrix.create_dataset("indices", data=counts.indices.astype("i4"))
        matrix.create_dataset("indptr", data=counts.indptr.astype("i4"))
        matrix.create_dataset("shape", data=np.array([n_probes, n_cells], "i4"))
        matrix.create_dataset("filtered_barcodes", data=np.arange(n_cells) % 3 == 0)
        features = matrix.create_group("features")
        for name, values in {
            "id": [f"{g}|{p}" for g, p in zip(genes, probes, strict=True)],
            "name": probes,
            "gene_id": genes,
            "gene_name": [probe.split("|")[0] for probe in probes],
            "feature_type": ["Gene Expression"] * n_probes,
            "genome": ["mm10"] * n_probes,
            "probe_region": [["spliced", "unspliced"][p % 2] for p in range(n_probes)],
        }.items():
            features.create_dataset(name, data=_padded(values), **packed)
        features.create_dataset("filtered_probes", data=np.arange(n_probes) % 4 != 0)
        targets = features.create_group("target_sets")
        targets.create_dataset("Probe Set", data=np.arange(0, n_probes, 2).astype("u4"))
    return path


def test_10x_probe_barcode_read(tmp_path: Path) -> None:
    """scanpy 1.12.5, ``tests/test_read_10x.py::test_10x_probe_barcode_read``.

    The file is a small one of the same layout. ``probe_gene_id`` is scanpy's
    ``gene_ids`` and ``feature_id`` its ``probe_ids`` (deviations.md).
    """
    import scanpy as sc

    source = _probe_h5(tmp_path / "raw_probe_bc_matrix.h5")
    cytoplex.convert(source, tmp_path / "probes.cpx")
    atlas = cytoplex.scan(tmp_path / "probes.cpx")
    features = atlas.features.to_polars()
    expected: Any = sc.read_10x_h5(source)
    columns = {
        "feature_id": "probe_ids",
        "probe_gene_id": "gene_ids",
        "feature_type": "feature_types",
        "filtered_probes": "filtered_probes",
        "gene_name": "gene_name",
        "genome": "genome",
        "probe_region": "probe_region",
    }
    assert set(expected.var.columns) == set(columns.values())
    assert set(features.columns) == {*columns, "symbol"}
    for ours, theirs in columns.items():
        assert features[ours].to_list() == expected.var[theirs].tolist(), ours
    assert features["symbol"].to_list() == expected.var_names.tolist()
    assert features["filtered_probes"].dtype == pl.Boolean
    assert features["probe_gene_id"].n_unique() == 5
    assert atlas.cell_ids().to_list() == expected.obs_names.tolist()
    stored = atlas.layer("counts").to_scipy()
    assert stored.shape == (40, 12)
    assert stored.nnz == expected.X.nnz > 0
    np.testing.assert_array_equal(stored.toarray(), expected.X.toarray())


def test_10x_probe_filtered_barcodes(tmp_path: Path) -> None:
    """scanpy 1.12.5, ``tests/test_read_10x.py::test_10x_probe_barcode_read``, its
    assertion that ``obs`` has ``filtered_barcodes`` (issue #67)."""
    import scanpy as sc

    source = _probe_h5(tmp_path / "raw_probe_bc_matrix.h5")
    cytoplex.convert(source, tmp_path / "probes.cpx")
    cells = cytoplex.scan(tmp_path / "probes.cpx").cells.to_polars()
    expected: Any = sc.read_10x_h5(source)
    assert cells.columns == ["cell_id", "filtered_barcodes"]
    assert cells["filtered_barcodes"].dtype == pl.Boolean
    flags = cells["filtered_barcodes"].to_list()
    assert flags == expected.obs["filtered_barcodes"].tolist()
    assert 0 < sum(flags) < len(flags)
