# Getting started

Install cytoplex with `pip install cytoplex` (or `uv add cytoplex`). Wheels need no
system libraries.

cytoplex reads an `.h5ad` file or AnnData `.zarr` folder in pieces, as it is: `cp.scan("pbmc3k.h5ad")`. Its own store
format, one `.cpx` file of tiled sparse blocks, is smaller on disk and faster to read on few
threads. Convert once from `.h5ad`, `.h5mu`, `.zarr`, 10x `.h5` or Matrix Market to work with the same data
often:

```python
import cytoplex as cp

cp.convert("pbmc3k.h5ad", "pbmc3k.cpx", layer="counts")
```

Both give the same results. [Which one to use](../migration.md#scanning-an-h5ad-file-or-converting-it)
has the details. Chained methods then build a plan and read nothing. Only the terminals (`collect`,
`sink_*`, `pull`, `select`, `to_*`) run it. Every method returns a new plan; layers,
seeds, devices and memory limits are arguments, never global settings.

For one small task, such as getting a column or filtering cells, see [How to](how-to.md): short
snippets to copy.

## A first pipeline

The first steps of scanpy's PBMC 3k tutorial, on the store converted above
(`cp.scan("pbmc3k.h5ad")` works as well).

```python
import cytoplex as cp
from cytoplex import cell_column, feature_column, qc

atlas = cp.scan("pbmc3k.cpx").with_default_layer("counts")
mito = feature_column("symbol").str.starts_with("MT-")
hvg = (
    atlas.with_cells(
        n_genes_by_counts=qc.features_detected(),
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
    .filter(feature_column("highly_variable"))
)
print(hvg.explain())  # the logical and optimized plans; nothing is read yet
print(hvg.estimate())  # bytes read, peak memory and passes, before running
hvg.sink_zarr("pbmc3k_hvg.cpx", memory_limit="4GB")  # runs the plan

result = cp.scan("pbmc3k_hvg.cpx").with_default_layer("log1p")
markers = (
    result.with_cells(high_counts=cell_column("total_counts") > 2500)
    .rank_genes_groups("high_counts", n_features=5)  # Wilcoxon, ties corrected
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
the same plan: `cytoplex.cell_col` and `cytoplex.feature_col` (as Polars' `pl.col`) for
`cell_column` and `feature_column`, `Atlas.hvg` for `highly_variable_genes` and
`Atlas.agg` (as Polars' `agg`) for `aggregate`.
`explain()`, plan JSON and error messages always show the full name.

## Memory limits

`memory_limit=` (`"4GB"`, `"16GiB"` or a number of bytes) is the most memory one call may
add to your process: the process's peak resident memory while the call runs, minus what it
held when the call began. What is counted:

- **Counted:** everything the run needs, the files it writes, and the result it hands back
  (`to_anndata()`, `to_scipy()`, `pull()`, ...).
- **Not counted:** Python and other libraries, your own data, memory an earlier call left
  behind, and a module the call has to import first (anndata, for `to_anndata()`).

A smaller limit means smaller blocks and a slower run, never another result. A call that
cannot fit raises `CP-E401` before it reads the matrix, and says how much it needs. Two things
cannot shrink: what a step holds whole (an embedding, a graph, PCA's working matrices), and
the group of cells a store writes at a time (4,096 cells of every layer). After a filter on
data, such as `total_counts > 500` or `highly_variable`, how many cells or features are left is
only known once it has run, so what follows is counted as if it kept them all: `pca()` after
such a filter can ask for several times what it ends up using.

`aggregate()` runs in two parts, its input first and the steps after it second, and the limit
holds for both. When cytoplex knows how many groups there can be (a categorical column, or
`metacells`), both parts are checked before anything runs. When only the run can count them
(an integer column, or labels such as `leiden` computes), `CP-E401` for the second part can
come after the first has run.

`estimate()` gives `peak_memory`, what `collect()` and `sink_zarr()` add without a limit, and
`result_memory`, what `to_anndata()` needs to return the output.
