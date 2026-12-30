<div align="center">

<img src="https://raw.githubusercontent.com/datavil/cytoplex/main/docs/images/logo/cytoplex-logo-light.svg" alt="cytoplex logo" width="140">

# cytoplex

**Lazy, streaming single-cell analysis. A Rust engine, a Python API.**

[![PyPI](https://img.shields.io/pypi/v/cytoplex?color=ff7a59&label=pypi)](https://pypi.org/project/cytoplex/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-1b4d55)](https://pypi.org/project/cytoplex/)
[![License](https://img.shields.io/badge/license-MIT%20%2F%20Apache--2.0-1b4d55)](#license)
[![Docs](https://img.shields.io/badge/docs-cytoplex.datavil.org-1b4d55)](https://cytoplex.datavil.org)

[Docs](https://cytoplex.datavil.org) ·
[Get started](https://cytoplex.datavil.org/guide/getting-started/) ·
[From scanpy](https://cytoplex.datavil.org/migration/) ·
[Benchmarks](https://github.com/datavil/cytoplex/blob/main/performance.md)

<br>

<img src="https://raw.githubusercontent.com/datavil/cytoplex/main/docs/images/readme/benchmark.svg" alt="100,000 cells on 10 threads. Time: cytoplex 11.3 s, scanpy 52.7 s. Peak memory: cytoplex 2.4 GB, scanpy 6.8 GB." width="760">

<sub>100,000 cells, QC to UMAP, 10 threads, Apple M4 with 16 GB. <a href="#benchmarks">Details</a></sub>

</div>

## Install

```bash
pip install cytoplex
```

## Quick start

Scan an `.h5ad` file or AnnData `.zarr` folder directly, `cp.scan("pbmc3k.h5ad")`, or convert
your data once (`.h5ad`, `.h5mu`, `.zarr`, 10x `.h5` or Matrix Market):
`cp.convert("pbmc3k.h5ad", "pbmc3k.cpx", layer="counts")`. Then chain the steps:

```python
import cytoplex as cp
from cytoplex import col, cell_col, feature_col, qc

plan = (
    cp.scan("pbmc3k.cpx")
    .with_default_layer("counts")
    .with_cells(
        n_genes_by_counts=qc.features_detected(),
        pct_counts_mt=qc.percent_counts_in(
            feature_col("symbol").str.starts_with("MT-")
        ),
    )
    .filter(cell_col("n_genes_by_counts") >= 200)
    .filter(cell_col("n_genes_by_counts") < 2500)
    .filter(cell_col("pct_counts_mt") < 5)
    .normalize_total(1e4)
    .log1p()
    .hvg(n_top_genes=2000)
    .filter(feature_col("highly_variable"))
    .pca(n_components=50, seed=0)
    .neighbors(n_neighbors=15)
    .umap(seed=0)
    .leiden(seed=0)
)
print(plan.explain())  # the optimized plan; the matrix is still unread
print(plan.estimate())  # bytes, passes and peak memory, before you commit
plan.sink_zarr("pbmc3k_hvg.cpx", memory_limit="4GB")  # now it runs

# What sets NKG7+ cells apart? Comes back as a polars.DataFrame.
markers = (
    cp.scan("pbmc3k_hvg.cpx")
    .with_default_layer("log1p")
    .with_cells(nkg7_positive=col("NKG7", by="symbol") > 0)
    .rank_genes_groups("nkg7_positive", n_features=5)
    .collect()
)
```

<div align="center">

<img src="https://raw.githubusercontent.com/datavil/cytoplex/main/docs/images/readme/umap.png" alt="UMAP of the PBMC 3k cells, coloured by cell type" width="600">

<sub>The UMAP and Leiden clusters from this plan, named by their marker genes.</sub>

</div>

## How it works

<div align="center">

<img src="https://raw.githubusercontent.com/datavil/cytoplex/main/docs/images/layout/store-layout.svg" alt="A plan (scan, normalize_total, log1p, pca) runs at collect. The store holds layers of cells by features, cut into tiles and read block by block, with features and cells tables, cell and feature embeddings, graphs, and the plan that made it." width="760">

<sub>A plan, and the store it reads: one matrix per layer, in tiles, with its tables, embeddings and graphs.</sub>

</div>

```mermaid
flowchart LR
    A[Chained methods] --> B[Plan] --> C[Optimizer] --> D[Streaming engine]
    S[(Store on disk)] -- blocks of cells --> D
    D --> E[Polars · NumPy · SciPy · h5ad]
```

- **Lazy.** Nothing reads the matrix until `collect`, `sink_*`, `pull`, `select` or `to_*`.
- **Bounded.** With a `memory_limit`, a call adds at most that much to your process's
  memory, its result included, or refuses before it reads the matrix.
- **Reproducible.** The same seed gives the same result on any number of threads.
- **Multimodal.** One store can hold RNA and proteins, each an ordinary atlas, next to their
  joint results ([how to](https://cytoplex.datavil.org/guide/modalities/)).
- **Tissue images.** Images of spatial experiments are stored with the cells, and read whole or by
  crop ([how to](https://cytoplex.datavil.org/guide/how-to/#read-a-tissue-image)).
- **Helpful when it fails.** Every error has a code, a cause and a suggested fix.

## Coming from scanpy

| scanpy | cytoplex |
| :-- | :-- |
| `sc.read_h5ad("data.h5ad")` | `cp.scan("data.h5ad")`, or `cp.convert("data.h5ad", "data.cpx")` once, then `cp.scan("data.cpx")` |
| `adata[adata.obs["pct_counts_mt"] < 5]` | `atlas.filter(cell_col("pct_counts_mt") < 5)` |
| `sc.pp.filter_genes(adata, min_cells=3)` | `atlas.filter(qc.cells_detected() >= 3)` |
| `sc.pp.normalize_total(adata, target_sum=1e4)` | `atlas.normalize_total(1e4)` |
| `sc.pp.highly_variable_genes(adata, n_top_genes=2000)` | `atlas.hvg(n_top_genes=2000)` |
| `sc.pp.pca(adata, n_comps=50)` | `atlas.pca(n_components=50, seed=0)` |
| `sc.tl.leiden(adata)` | `atlas.leiden(seed=0)` |
| `sc.tl.rank_genes_groups(adata, "leiden", method="wilcoxon", tie_correct=True, mean_in_log_space=False)` | `atlas.rank_genes_groups("leiden")` |
| `adata.obs` | `atlas.cells.to_polars()` |
| `adata.obsm["X_umap"]` | `atlas.embedding("X_umap").to_numpy()` |

> [!TIP]
> Methods return a new plan and never change the old one, so write
> `atlas = atlas.log1p()`. Need AnnData for plotting or another tool?
> `atlas.to_anndata()` hands it over.

Where `obs`, `obsm`, `mod` and the other parts of AnnData and MuData are:
[a table](https://cytoplex.datavil.org/anndata_parts/).

The [migration guide](https://cytoplex.datavil.org/migration/) covers the rest,
[another one](https://cytoplex.datavil.org/seurat_migration/) is for Seurat, and
[deviations.md](https://github.com/datavil/cytoplex/blob/main/deviations.md) lists every
place where results differ from scanpy.

## Benchmarks

The whole workflow on 100,000 cells × 20,000 features, median of 5 runs:

| | cytoplex | scanpy | |
| :-- | --: | --: | :-- |
| Time, 10 threads | **11.3 s** | 52.7 s | 4.6× faster |
| Time, 1 thread | **29.6 s** | 54.3 s | 1.8× faster |
| Peak memory, 10 threads | **2.4 GB** | 6.8 GB | 2.8× less |

Both tools keep the same 99,758 cells and find the same 8 clusters (ARI 1.0).

<details>
<summary><b>Step by step</b></summary>
<br>

10 threads, median of 3 runs, scanpy warmed up first:

| Step | cytoplex | scanpy | Speedup |
| :-- | --: | --: | --: |
| Read | – | 0.33 s | |
| QC and filter | 0.35 s | 0.82 s | 2.3× |
| Normalize, log1p | 0.13 s | 0.34 s | 2.6× |
| Variable genes | 0.58 s | 1.06 s | 1.8× |
| PCA | 1.04 s | 3.84 s | 3.7× |
| Neighbors | 0.98 s | 9.69 s | 9.9× |
| Leiden | 0.40 s | 1.45 s | 3.6× |
| UMAP | 7.11 s | 27.87 s | 3.9× |
| Write `.h5ad` | 0.73 s | 0.26 s | 0.35× |
| **Total** | **11.32 s** | **45.60 s** | **4.0×** |

cytoplex writes two more layers than scanpy in the last step.

</details>

<details>
<summary><b>One million cells on a 16 GB laptop</b></summary>
<br>

cytoplex finishes in 4 min 15 s with a 4.8 GB peak, after a 41 s `convert`. scanpy was still loading the file
when it hit the benchmark's 4 GB swap cap, so there is no time to compare.

</details>

> [!NOTE]
> The data is synthetic, with clear clusters. cytoplex's times leave out the one-off
> `convert` (about 2 s here). On a few thousand cells scanpy is often faster, and on one
> thread QC, variable genes and PCA are about even.

[Full 100k report](https://github.com/datavil/cytoplex/blob/main/benchmarks/scanpy_workflow/profile_100k/REPORT.md) ·
[every measurement, losses included](https://github.com/datavil/cytoplex/blob/main/performance.md)

## License

[MIT](https://github.com/datavil/cytoplex/blob/main/LICENSE-MIT) or
[Apache 2.0](https://github.com/datavil/cytoplex/blob/main/LICENSE-APACHE), at your option.
