---
hide: [navigation, toc]
---

<div class="hero" markdown>

<div markdown>

<div class="hero-head">

<div class="hero-logo">
  <img src="images/logo/cytoplex-logo-light.svg#only-light" alt="cytoplex logo" width="112" height="112">
  <img src="images/logo/cytoplex-logo-dark.svg#only-dark" alt="cytoplex logo" width="112" height="112">
</div>

<h1>cytoplex</h1>

<p class="tagline">Lazy, streaming single-cell analysis. A Rust engine, a Python API.</p>

</div>

<div class="badges">
  <span>python</span><span>rust</span><span>single-cell</span>
  <span>lazy</span><span>streaming</span><span>polars</span><span>scanpy parity</span>
</div>

[:lucide-rocket: Get started](guide/getting-started.md){ .md-button .md-button--primary }
[:lucide-circle-help: How to](guide/how-to.md){ .md-button }
[:lucide-book-open: Tutorials](tutorials/clustering.md){ .md-button }

</div>

<div class="hero-code" markdown>

```python
import cytoplex as cp
from cytoplex import cell_col, qc

atlas = (
    cp.scan("pbmc3k.cpx")
    .with_default_layer("counts")
    .with_cells(n_features=qc.features_detected())
    .filter(cell_col("n_features") >= 200)
    .normalize_total(1e4)
    .log1p()
    .hvg(n_top_genes=2000)
)
atlas.explain()  # the plan: nothing read yet
atlas.estimate()  # bytes, passes, peak memory
atlas.sink_zarr("pbmc3k_hvg.cpx", memory_limit="4GB")
```

</div>

</div>

cytoplex is a single-cell RNA-seq library for Python. Chained methods build a plan
and read nothing; only `collect`, `sink_*`, `pull`, `select` and `to_*` run it.
Rust plans, optimises and streams the matrix block by block, within the memory limit you
give it, and the results match scanpy on the reference data.

## Fast and lean

The whole workflow, QC to UMAP, on 100,000 synthetic cells (Apple M4, 10 threads,
exact neighbours), against scanpy:

<div class="stats">
  <div><strong>4.6x</strong><span>faster (11.3 s vs 52.7 s)</span></div>
  <div><strong>2.8x</strong><span>less peak memory (2.4 GB vs 6.8 GB)</span></div>
  <div><strong>1.8x</strong><span>faster on one thread (29.6 s vs 54.3 s)</span></div>
</div>

Every number, including where cytoplex loses, is in
[performance.md](https://github.com/datavil/cytoplex/blob/main/performance.md).

## How it works

A plan reads a store: one matrix per layer, cut into tiles, with the tables, embeddings and
graphs of its cells and features.

![A plan (scan, normalize_total, log1p, pca) runs at collect. The store holds layers of cells by features, cut into tiles and read block by block, with features and cells tables, cell and feature embeddings, graphs, and the plan that made it.](images/layout/store-layout.svg){ width="822" }

## Why cytoplex

<div class="grid cards why" markdown>

-   :lucide-git-branch:{ .lg } **Lazy plans**

    ---

    Every method returns a new plan. `explain()` shows it, `estimate()` prices it in
    bytes and passes, and the optimiser fuses steps and pushes filters down before a
    single value is read.

    [:octicons-arrow-right-24: Getting started](guide/getting-started.md)

-   :lucide-waves:{ .lg } **Streaming, within a memory limit**

    ---

    The matrix lives on disk in a tiled sparse store and is read in cell blocks. A call
    adds at most your `memory_limit` to the process, or refuses before it reads the
    matrix.

    [:octicons-arrow-right-24: Store format](format.md)

-   :lucide-badge-check:{ .lg } **Matches scanpy**

    ---

    QC, normalisation, HVGs, PCA, neighbours, Leiden, UMAP, Scrublet, Harmony and
    rank tests are compared with scanpy on the fixtures, within one tolerance table.

    [:octicons-arrow-right-24: Clustering tutorial](tutorials/clustering.md)

-   :lucide-table:{ .lg } **Polars and NumPy out**

    ---

    Tables come back as `polars.DataFrame`, arrays as NumPy, matrices as SciPy.
    No `.X`, no `obs`, no views: named axes and copies you own.

    [:octicons-arrow-right-24: Moving from scanpy](migration.md)

-   :lucide-shield-alert:{ .lg } **Errors that say what to do**

    ---

    Every error has a stable `CP-Exxx` code, a message naming the culprit and a
    suggested fix. Plans fail when they are built, not halfway through a run.

    [:octicons-arrow-right-24: Error codes](errors.md)

-   :lucide-sparkles:{ .lg } **Plays well with the ecosystem**

    ---

    Scan `.h5ad` files and AnnData `.zarr` folders in place; import them, MuData `.h5mu`,
    10x `.h5` and Matrix Market; export `.h5ad`; hand embeddings to scvi-tools and back; plot with cellestial.

    [:octicons-arrow-right-24: scvi-tools and Harmony](tutorials/interop.md)

</div>

## Install

=== "pip"

    ```bash
    pip install cytoplex
    ```

=== "uv"

    ```bash
    uv add cytoplex
    ```

=== "poetry"

    ```bash
    poetry add cytoplex
    ```

Wheels are published for Linux, macOS and Windows, for CPython 3.10 and newer, with
HDF5 built in. Nothing else is needed. Plotting comes with `pip install "cytoplex[plot]"`
(anndata and [cellestial](https://github.com/datavil/cellestial)).
