# Getting started

Install cytoplex with `pip install cytoplex` (or `uv add cytoplex`). Wheels need no
system libraries.

cytoplex reads an `.h5ad` file in pieces, as it is: `cp.scan("pbmc3k.h5ad")`. Its own store
format, a folder of tiled sparse blocks, is smaller on disk and faster to read on few
threads. Convert once from `.h5ad`, 10x `.h5` or Matrix Market to work with the same data
often:

```python
import cytoplex as cp

cp.convert("pbmc3k.h5ad", "pbmc3k.cpx", layer="counts")
```

Both give the same results. [Which one to use](../migration.md#scanning-an-h5ad-file-or-converting-it)
has the details. Chained methods then build a plan and read nothing. Only the terminals (`collect`,
`sink_*`, `pull`, `select`, `to_*`) run it. Every method returns a new plan; layers,
seeds, devices and memory limits are arguments, never global settings.

## A first pipeline

The first steps of scanpy's PBMC 3k tutorial, on the store converted above
(`cp.scan("pbmc3k.h5ad")` works as well).

```python
import cytoplex as cp
from cytoplex import cell_column, gene_column, qc

atlas = cp.scan("pbmc3k.cpx").with_default_layer("counts")
mito = gene_column("symbol").str.starts_with("MT-")
hvg = (
    atlas.with_cells(
        n_genes_by_counts=qc.genes_detected(),
        total_counts=qc.total_counts(),
        pct_counts_mt=qc.percent_counts_in(mito),
    )
    .filter(
        (cell_column("n_genes_by_counts") >= 200)
        & (cell_column("n_genes_by_counts") < 2500)
        & (cell_column("pct_counts_mt") < 5)
    )
    .normalize_total(1e4)  # writes the layer "normalized"
    .log1p()  # reads "normalized", writes "log1p"
    .highly_variable_genes(n_top_genes=2000)  # reads "log1p"
    .filter(gene_column("highly_variable"))
)
print(hvg.explain())  # the logical and optimized plans; nothing is read yet
print(hvg.estimate())  # bytes read, peak memory and passes, before running
hvg.sink_zarr("pbmc3k_hvg.cpx", memory_limit="1GB")  # runs the plan

result = cp.scan("pbmc3k_hvg.cpx").with_default_layer("log1p")
markers = (
    result.with_cells(high_counts=cell_column("total_counts") > 2500)
    .rank_genes_groups("high_counts", method="wilcoxon", n_genes=5)
    .collect()  # a polars.DataFrame
)
print(markers)

# PCA and neighbours build lazily too (sinks write their outputs; reading them from Python arrives with 7.3).
graph = result.pca(
    n_components=50, seed=0
).neighbors()  # into "X_pca", then searches it
print(graph.estimate())
```

The full names above are canonical. The most-typed ones have short aliases that build
the same plan: `cytoplex.cell_col` and `cytoplex.gene_col` (as Polars' `pl.col`) for
`cell_column` and `gene_column`, `Atlas.hvg` for `highly_variable_genes` and
`Atlas.agg` (as Polars' `agg`) for `aggregate`.
`explain()`, plan JSON and error messages always show the full name.
