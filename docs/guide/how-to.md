---
hide: [toc]
---

# How to

Short answers to everyday questions. Copy a snippet, change the names, run it. The box
under a snippet is what it shows, as in a notebook; in a script, put `print(...)` around
the last line.

[Look at an atlas](#look-at-an-atlas) ·
[Get data out](#get-data-out) ·
[Filter](#filter) ·
[Add and change](#add-and-change) ·
[Count and summarize](#count-and-summarize) ·
[Find gene sets](#find-gene-sets) ·
[Save, open and convert](#save-open-and-convert)

## Start here

An **atlas** is cytoplex's counterpart of scanpy's `adata`: cells (rows) by features
(columns, usually genes), with a table for each. To open your own file, see
[Save, open and convert](#save-open-and-convert).

Every snippet below uses this small atlas of 9 cells and 6 genes. Run it once; it needs
no download, only `pip install "cytoplex[plot]"`, which brings anndata (Python 3.11 or
newer).

```python
import anndata as ad
import cytoplex as cp
import numpy as np
import pandas as pd
import polars as pl

symbols = ["CD3E", "CST3", "LYZ", "MS4A1", "MT-CO1", "MT-ND1"]
counts = np.array(
    [
        [5, 0, 0, 0, 2, 1],
        [4, 0, 1, 0, 1, 0],
        [6, 1, 0, 0, 0, 1],
        [3, 0, 1, 0, 5, 4],
        [0, 8, 9, 0, 1, 1],
        [0, 6, 7, 0, 2, 0],
        [1, 9, 8, 0, 1, 1],
        [0, 1, 0, 7, 1, 0],
        [0, 0, 0, 5, 1, 1],
    ]
)
cells = pd.DataFrame(
    {
        "leiden": ["0", "0", "0", "0", "1", "1", "1", "2", "2"],
        "n_genes": (counts > 0).sum(axis=1),
        "total_counts": counts.sum(axis=1),
    },
    index=[f"cell{number}" for number in range(1, 10)],
)
genes = pd.DataFrame(
    {"symbol": symbols, "total_counts": counts.sum(axis=0)},
    index=[f"ENSG0{number}" for number in range(1, 7)],
)
umap = np.array(
    [[1, 5], [2, 5], [1, 6], [2, 6], [7, 1], [8, 1], [7, 2], [4, 9], [5, 9]],
    dtype=np.float32,
)
adata = ad.AnnData(counts, cells, genes)

atlas = (
    cp.from_anndata(adata, "small.cpx", overwrite=True)  # adata.X becomes "counts"
    .with_embedding("X_umap", umap)
    .normalize_total(1e4, layer="counts")
    .log1p()  # writes the layer "log1p"
    .with_default_layer("log1p")  # what a gene name reads
)
```

!!! tip "Two things to know"

    - **Nothing is computed until you ask for a result.** `filter`, `log1p` and the like
      only note down a step. `select`, `pull`, `count_cells`, `collect`, `to_...` and
      `sink_...` do the work.
    - **An atlas never changes.** Every step gives back a new one, so keep it:
      `atlas = atlas.filter(...)`. There is no `inplace` and no `.copy()`.

## Look at an atlas

<div class="grid cards how-to" markdown>

-   ### What is in my atlas?

    ```python
    atlas
    ```

    ```text
    Atlas  9 cells × 6 features
    ├─ cells
    │  ├─ cell_id       String
    │  ├─ leiden        Enum
    │  ├─ n_genes       Int64
    │  └─ total_counts  Int64
    ├─ features
    │  ├─ feature_id    String
    │  ├─ symbol        Enum
    │  └─ total_counts  Int64
    ├─ layers
    │  ├─ counts        uint32
    │  ├─ normalized    float32    planned
    │  └─ log1p         float32    default, planned
    ├─ embeddings
    │  └─ X_umap        2 columns  planned
    └─ plan  scan → with_embedding → normalize_total → log1p → with_default_layer
    ```

    Like showing `adata`. No data is read for this.

-   ### How many cells and features?

    ```python
    atlas.shape
    ```

    ```text
    (9, 6)
    ```

    Cells first, as `adata.shape`. After a filter use `count_cells()` and
    `count_features()`: the size is then only known by running it.

-   ### Which columns do the tables have?

    ```python
    atlas.cells.columns
    ```

    ```text
    ['cell_id', 'leiden', 'n_genes', 'total_counts']
    ```

    ```python
    atlas.features.columns
    ```

    ```text
    ['feature_id', 'symbol', 'total_counts']
    ```

    These are `adata.obs.columns` and `adata.var.columns`.

-   ### What do the first cells look like?

    ```python
    atlas.peek(3)
    ```

    ```text
    shape: (3, 4)
    ┌─────────┬────────┬─────────┬──────────────┐
    │ cell_id ┆ leiden ┆ n_genes ┆ total_counts │
    │ ---     ┆ ---    ┆ ---     ┆ ---          │
    │ str     ┆ enum   ┆ i64     ┆ i64          │
    ╞═════════╪════════╪═════════╪══════════════╡
    │ cell1   ┆ 0      ┆ 3       ┆ 8            │
    │ cell2   ┆ 0      ┆ 3       ┆ 6            │
    │ cell3   ┆ 0      ┆ 3       ┆ 8            │
    └─────────┴────────┴─────────┴──────────────┘
    ```

    Like `adata.obs.head(3)`.

-   ### Which layers and embeddings are there?

    ```python
    atlas.layers
    ```

    ```text
    ['counts', 'normalized', 'log1p']
    ```

    ```python
    atlas.embeddings
    ```

    ```text
    ['X_umap']
    ```

    A layer is one version of the matrix: raw counts, normalized, and so on. An
    embedding is a set of coordinates per cell, such as a UMAP.

-   ### Which names can I ask for?

    ```python
    atlas.names().filter(pl.col("symbol") == "CST3")
    ```

    ```text
    shape: (3, 3)
    ┌───────────────────┬─────────┬────────┐
    │ name              ┆ kind    ┆ symbol │
    │ ---               ┆ ---     ┆ ---    │
    │ str               ┆ str     ┆ str    │
    ╞═══════════════════╪═════════╪════════╡
    │ counts:ENSG02     ┆ feature ┆ CST3   │
    │ normalized:ENSG02 ┆ feature ┆ CST3   │
    │ log1p:ENSG02      ┆ feature ┆ CST3   │
    └───────────────────┴─────────┴────────┘
    ```

    `atlas.names()` lists every name that `pull` and `select` take, with its layer in
    front. For a gene you can type just the symbol, `CST3`.

</div>

## Get data out

Tables come back as [Polars](https://docs.pola.rs/) frames. If you prefer pandas, add
`.to_pandas()` (it needs pandas and pyarrow installed).

<div class="grid cards how-to" markdown>

-   ### Get a cell column

    ```python
    atlas.pull("leiden")
    ```

    ```text
    shape: (9,)
    Series: 'leiden' [enum]
    [
        "0"
        "0"
        "0"
        "0"
        "1"
        "1"
        "1"
        "2"
        "2"
    ]
    ```

    Like `adata.obs["leiden"]`.

-   ### Get a feature column

    ```python
    atlas.features.pull("symbol")
    ```

    ```text
    shape: (6,)
    Series: 'symbol' [enum]
    [
        "CD3E"
        "CST3"
        "LYZ"
        "MS4A1"
        "MT-CO1"
        "MT-ND1"
    ]
    ```

    Like `adata.var["symbol"]`. `atlas.pull("symbol")` would look among the cells.

-   ### Get the expression of one gene

    ```python
    atlas.pull("CST3")
    ```

    ```text
    shape: (9,)
    Series: 'CST3' [f32]
    [
        0.0
        0.0
        7.131699
        0.0
        8.34558
        8.2943
        8.412055
        7.014015
        0.0
    ]
    ```

    These are log-normalized values, because the atlas above has
    `with_default_layer("log1p")`. An unknown name gives an error with close matches.

-   ### Get several things as one table

    ```python
    atlas.select("leiden", "n_genes", "CST3", "LYZ")
    ```

    ```text
    shape: (9, 5)
    ┌─────────┬────────┬─────────┬──────────┬──────────┐
    │ cell_id ┆ leiden ┆ n_genes ┆ CST3     ┆ LYZ      │
    │ ---     ┆ ---    ┆ ---     ┆ ---      ┆ ---      │
    │ str     ┆ enum   ┆ i64     ┆ f32      ┆ f32      │
    ╞═════════╪════════╪═════════╪══════════╪══════════╡
    │ cell1   ┆ 0      ┆ 3       ┆ 0.0      ┆ 0.0      │
    │ cell2   ┆ 0      ┆ 3       ┆ 0.0      ┆ 7.419181 │
    │ cell3   ┆ 0      ┆ 3       ┆ 7.131699 ┆ 0.0      │
    │ cell4   ┆ 0      ┆ 4       ┆ 0.0      ┆ 6.64669  │
    │ cell5   ┆ 1      ┆ 4       ┆ 8.34558  ┆ 8.463337 │
    │ cell6   ┆ 1      ┆ 3       ┆ 8.2943   ┆ 8.448415 │
    │ cell7   ┆ 1      ┆ 5       ┆ 8.412055 ┆ 8.294299 │
    │ cell8   ┆ 2      ┆ 3       ┆ 7.014015 ┆ 0.0      │
    │ cell9   ┆ 2      ┆ 3       ┆ 0.0      ┆ 0.0      │
    └─────────┴────────┴─────────┴──────────┴──────────┘
    ```

    Mix cell columns and genes freely, as with `sc.get.obs_df`. `cell_id` always comes
    first.

-   ### Get a UMAP with a gene, ready to plot

    ```python
    atlas.select("CST3", x="X_umap:0", y="X_umap:1")
    ```

    ```text
    shape: (9, 4)
    ┌─────────┬──────────┬─────┬─────┐
    │ cell_id ┆ CST3     ┆ x   ┆ y   │
    │ ---     ┆ ---      ┆ --- ┆ --- │
    │ str     ┆ f32      ┆ f32 ┆ f32 │
    ╞═════════╪══════════╪═════╪═════╡
    │ cell1   ┆ 0.0      ┆ 1.0 ┆ 5.0 │
    │ cell2   ┆ 0.0      ┆ 2.0 ┆ 5.0 │
    │ cell3   ┆ 7.131699 ┆ 1.0 ┆ 6.0 │
    │ cell4   ┆ 0.0      ┆ 2.0 ┆ 6.0 │
    │ cell5   ┆ 8.34558  ┆ 7.0 ┆ 1.0 │
    │ cell6   ┆ 8.2943   ┆ 8.0 ┆ 1.0 │
    │ cell7   ┆ 8.412055 ┆ 7.0 ┆ 2.0 │
    │ cell8   ┆ 7.014015 ┆ 4.0 ┆ 9.0 │
    │ cell9   ┆ 0.0      ┆ 5.0 ┆ 9.0 │
    └─────────┴──────────┴─────┴─────┘
    ```

    `X_umap:0` is the first UMAP axis. Writing `x=` names the column. For finished plots
    see [Plotting](../plotting.md).

-   ### Get the raw counts of a gene

    ```python
    raw = cp.col("CST3", layer="counts")
    atlas.select("CST3", raw=raw)
    ```

    ```text
    shape: (9, 3)
    ┌─────────┬──────────┬─────┐
    │ cell_id ┆ CST3     ┆ raw │
    │ ---     ┆ ---      ┆ --- │
    │ str     ┆ f32      ┆ u32 │
    ╞═════════╪══════════╪═════╡
    │ cell1   ┆ 0.0      ┆ 0   │
    │ cell2   ┆ 0.0      ┆ 0   │
    │ cell3   ┆ 7.131699 ┆ 1   │
    │ cell4   ┆ 0.0      ┆ 0   │
    │ cell5   ┆ 8.34558  ┆ 8   │
    │ cell6   ┆ 8.2943   ┆ 6   │
    │ cell7   ┆ 8.412055 ┆ 9   │
    │ cell8   ┆ 7.014015 ┆ 1   │
    │ cell9   ┆ 0.0      ┆ 0   │
    └─────────┴──────────┴─────┘
    ```

    `layer=` picks the version of the matrix to read.

-   ### Get the cell or feature IDs

    ```python
    atlas.cell_ids().head(3).to_list()
    ```

    ```text
    ['cell1', 'cell2', 'cell3']
    ```

    ```python
    atlas.feature_ids().head(3).to_list()
    ```

    ```text
    ['ENSG01', 'ENSG02', 'ENSG03']
    ```

    Like `adata.obs_names` and `adata.var_names`.

-   ### Get a whole table

    ```python
    atlas.features.to_polars()
    ```

    ```text
    shape: (6, 3)
    ┌────────────┬────────┬──────────────┐
    │ feature_id ┆ symbol ┆ total_counts │
    │ ---        ┆ ---    ┆ ---          │
    │ str        ┆ enum   ┆ i64          │
    ╞════════════╪════════╪══════════════╡
    │ ENSG01     ┆ CD3E   ┆ 19           │
    │ ENSG02     ┆ CST3   ┆ 25           │
    │ ENSG03     ┆ LYZ    ┆ 26           │
    │ ENSG04     ┆ MS4A1  ┆ 12           │
    │ ENSG05     ┆ MT-CO1 ┆ 14           │
    │ ENSG06     ┆ MT-ND1 ┆ 9            │
    └────────────┴────────┴──────────────┘
    ```

    This is `adata.var`. Use `atlas.cells.to_polars()` for `adata.obs`.

-   ### Get a layer as a matrix

    ```python
    matrix = atlas.layer("counts").to_scipy()
    matrix[:3].toarray()
    ```

    ```text
    array([[5, 0, 0, 0, 2, 1],
           [4, 0, 1, 0, 1, 0],
           [6, 1, 0, 0, 0, 1]], dtype=uint32)
    ```

    A SciPy sparse matrix, like `adata.layers["counts"]`. It holds the whole layer in
    memory, so filter first if the data is large.

-   ### Get an embedding as an array

    ```python
    atlas.embedding("X_umap").to_numpy()[:3]
    ```

    ```text
    array([[1., 5.],
           [2., 5.],
           [1., 6.]], dtype=float32)
    ```

    Like `adata.obsm["X_umap"]`. Rows are in the order of `cell_ids()`.

</div>

## Filter

Say what to **keep**. `cp.col("name")` stands for a column or a gene, as `pl.col` does in
Polars.

<div class="grid cards how-to" markdown>

-   ### Keep cells by a column

    ```python
    kept = atlas.filter(cp.col("n_genes") >= 4)
    kept.cell_ids().to_list()
    ```

    ```text
    ['cell4', 'cell5', 'cell7']
    ```

    Like `adata[adata.obs["n_genes"] >= 4]`. `atlas` still has all its cells; the filtered
    one is `kept`.

-   ### Keep cells by several conditions

    ```python
    kept = atlas.filter(
        (cp.col("leiden") == "1")
        & (cp.col("n_genes") >= 4)
    )
    kept.cell_ids().to_list()
    ```

    ```text
    ['cell5', 'cell7']
    ```

    `&` is and, `|` is or, `~` is not. As in pandas, each condition needs its own
    parentheses.

-   ### Keep some clusters

    ```python
    kept = atlas.filter(cp.col("leiden").is_in(["1", "2"]))
    kept.count_cells()
    ```

    ```text
    5
    ```

    Cluster labels are text, so write `"1"` and not `1`.

-   ### Keep cells that express a gene

    ```python
    kept = atlas.filter(cp.col("MS4A1") > 0)
    kept.select("leiden", "MS4A1")
    ```

    ```text
    shape: (2, 3)
    ┌─────────┬────────┬──────────┐
    │ cell_id ┆ leiden ┆ MS4A1    │
    │ ---     ┆ ---    ┆ ---      │
    │ str     ┆ enum   ┆ f32      │
    ╞═════════╪════════╪══════════╡
    │ cell8   ┆ 2      ┆ 8.959154 │
    │ cell9   ┆ 2      ┆ 8.874008 │
    └─────────┴────────┴──────────┘
    ```

    A gene works like any column. These are the log-normalized values; write
    `cp.col("MS4A1", layer="counts")` for raw counts.

-   ### Keep a list of cells

    ```python
    kept = atlas.take_cells(["cell8", "cell2"])
    kept.cell_ids().to_list()
    ```

    ```text
    ['cell2', 'cell8']
    ```

    The cells stay in the order of the atlas, not of your list.

-   ### Keep a list of genes

    ```python
    kept = atlas.select_features(["LYZ", "CST3"], by="symbol")
    kept.features.pull("symbol").to_list()
    ```

    ```text
    ['LYZ', 'CST3']
    ```

    Leave out `by` to give feature IDs, like `adata[:, ["ENSG03", "ENSG02"]]`. Both keep the
    order of your list.

-   ### Remove genes by the start of their symbol

    ```python
    mito = cp.col("symbol").str.starts_with("MT-")
    kept = atlas.filter(~mito)
    kept.features.pull("symbol").to_list()
    ```

    ```text
    ['CD3E', 'CST3', 'LYZ', 'MS4A1']
    ```

    `symbol` is a feature column, so this filters features. Leave out `~` to keep only the
    mitochondrial genes.

-   ### Filter when both tables have the column

    ```python
    kept = atlas.filter(
        cp.col("total_counts") >= 14, axis="features"
    )
    kept.features.pull("symbol").to_list()
    ```

    ```text
    ['CD3E', 'CST3', 'LYZ', 'MT-CO1']
    ```

    Cells and features both have `total_counts` here, as after scanpy's QC. Without
    `axis=` you get an error that asks which one you mean; `axis="cells"` is the other.

</div>

## Add and change

<div class="grid cards how-to" markdown>

-   ### Add a computed column

    ```python
    ratio = cp.col("total_counts") / cp.col("n_genes")
    more = atlas.with_cells(mean_count=ratio)
    more.select("total_counts", "mean_count").head(3)
    ```

    ```text
    shape: (3, 3)
    ┌─────────┬──────────────┬────────────┐
    │ cell_id ┆ total_counts ┆ mean_count │
    │ ---     ┆ ---          ┆ ---        │
    │ str     ┆ i64          ┆ f64        │
    ╞═════════╪══════════════╪════════════╡
    │ cell1   ┆ 8            ┆ 2.666667   │
    │ cell2   ┆ 6            ┆ 2.0        │
    │ cell3   ┆ 8            ┆ 2.666667   │
    └─────────┴──────────────┴────────────┘
    ```

    Like `adata.obs["mean_count"] = ...`. For a feature column use `with_features`.

-   ### Add the percentage of mitochondrial counts

    ```python
    symbol = cp.feature_column("symbol")
    mito = symbol.str.starts_with("MT-")
    percent = cp.qc.percent_counts_in(mito, layer="counts")
    more = atlas.with_cells(pct_mt=percent)
    more.select("pct_mt").head(3)
    ```

    ```text
    shape: (3, 2)
    ┌─────────┬───────────┐
    │ cell_id ┆ pct_mt    │
    │ ---     ┆ ---       │
    │ str     ┆ f64       │
    ╞═════════╪═══════════╡
    │ cell1   ┆ 37.5      │
    │ cell2   ┆ 16.666667 │
    │ cell3   ┆ 12.5      │
    └─────────┴───────────┘
    ```

    `cp.qc` has the other quality measures too; see [QC metrics](../migration.md#quality-control-and-filtering).

-   ### Add columns from another table

    ```python
    table = pl.DataFrame(
        {"barcode": ["cell9"], "doublet": [True]}
    )
    more = atlas.join_cells(table, on="barcode")
    more.select("doublet").tail(3)
    ```

    ```text
    shape: (3, 2)
    ┌─────────┬─────────┐
    │ cell_id ┆ doublet │
    │ ---     ┆ ---     │
    │ str     ┆ bool    │
    ╞═════════╪═════════╡
    │ cell7   ┆ null    │
    │ cell8   ┆ null    │
    │ cell9   ┆ true    │
    └─────────┴─────────┘
    ```

    `on` is the column of your table that holds the cell IDs. Cells missing from the table
    get `null`. Read a CSV file with `pl.read_csv`.

-   ### Give the clusters names

    ```python
    names = {"0": "T cell", "1": "Mono", "2": "B cell"}
    named = atlas.with_cells(cell_type=cp.col("leiden").replace(names))
    named.select("leiden", "cell_type").tail(3)
    ```

    ```text
    shape: (3, 3)
    ┌─────────┬────────┬───────────┐
    │ cell_id ┆ leiden ┆ cell_type │
    │ ---     ┆ ---    ┆ ---       │
    │ str     ┆ enum   ┆ enum      │
    ╞═════════╪════════╪═══════════╡
    │ cell7   ┆ 1      ┆ Mono      │
    │ cell8   ┆ 2      ┆ B cell    │
    │ cell9   ┆ 2      ┆ B cell    │
    └─────────┴────────┴───────────┘
    ```

    Like `adata.obs["leiden"].map(names)`, but a label you leave out keeps its name. Give two
    clusters the same name to merge them.

-   ### Take labels from an annotated atlas

    ```python
    reference = atlas.pca(n_components=3, seed=0)
    reference.sink_zarr("reference.cpx", overwrite=True)

    new = atlas.transfer_labels(
        "reference.cpx", "leiden", n_neighbors=3, into="cluster"
    )
    new.select("cluster", "cluster_confidence").tail(3)
    ```

    ```text
    shape: (3, 3)
    ┌─────────┬─────────┬────────────────────┐
    │ cell_id ┆ cluster ┆ cluster_confidence │
    │ ---     ┆ ---     ┆ ---                │
    │ str     ┆ enum    ┆ f32                │
    ╞═════════╪═════════╪════════════════════╡
    │ cell7   ┆ 1       ┆ 1.0                │
    │ cell8   ┆ 2       ┆ 0.666667           │
    │ cell9   ┆ 2       ┆ 0.666667           │
    └─────────┴─────────┴────────────────────┘
    ```

    Like `sc.tl.ingest`: each cell gets the most common label of its nearest reference
    cells, and the share of them that have it. Save the reference with its labels and
    `pca()`, and normalize the new cells the same way. Here the new cells are the
    reference's own, to keep the example small.

</div>

## Count and summarize

Take out the columns you need with `select`, then summarize them with Polars. Inside a
Polars frame write `pl.col`; on an atlas write `cp.col`.

<div class="grid cards how-to" markdown>

-   ### Count the cells per cluster

    ```python
    atlas.pull("leiden").value_counts(sort=True)
    ```

    ```text
    shape: (3, 2)
    ┌────────┬───────┐
    │ leiden ┆ count │
    │ ---    ┆ ---   │
    │ enum   ┆ u32   │
    ╞════════╪═══════╡
    │ 0      ┆ 4     │
    │ 1      ┆ 3     │
    │ 2      ┆ 2     │
    └────────┴───────┘
    ```

    Like `adata.obs["leiden"].value_counts()`.

-   ### Mean expression of a gene per cluster

    ```python
    frame = atlas.select("leiden", "CST3", "LYZ")
    groups = frame.group_by("leiden")
    groups.agg(pl.mean("CST3", "LYZ")).sort("leiden")
    ```

    ```text
    shape: (3, 3)
    ┌────────┬──────────┬──────────┐
    │ leiden ┆ CST3     ┆ LYZ      │
    │ ---    ┆ ---      ┆ ---      │
    │ enum   ┆ f32      ┆ f32      │
    ╞════════╪══════════╪══════════╡
    │ 0      ┆ 1.782925 ┆ 3.516468 │
    │ 1      ┆ 8.350645 ┆ 8.402017 │
    │ 2      ┆ 3.507008 ┆ 0.0      │
    └────────┴──────────┴──────────┘
    ```

    As with `groupby` in pandas. Without `sort`, Polars gives the groups in any order.

-   ### Mean expression of every gene per cluster

    ```python
    means = atlas.aggregate("leiden", how="mean")
    means.select("n_cells", "CST3", "MS4A1")
    ```

    ```text
    shape: (3, 4)
    ┌─────────┬─────────┬──────────┬──────────┐
    │ cell_id ┆ n_cells ┆ CST3     ┆ MS4A1    │
    │ ---     ┆ ---     ┆ ---      ┆ ---      │
    │ str     ┆ i64     ┆ f32      ┆ f32      │
    ╞═════════╪═════════╪══════════╪══════════╡
    │ 0       ┆ 4       ┆ 1.782925 ┆ 0.0      │
    │ 1       ┆ 3       ┆ 8.350645 ┆ 0.0      │
    │ 2       ┆ 2       ┆ 3.507008 ┆ 8.916581 │
    └─────────┴─────────┴──────────┴──────────┘
    ```

    The result is a new atlas with one row per cluster. For pseudobulk, sum the counts:
    `how="sum", layer="counts"`.

-   ### Share of cells that express a gene

    ```python
    frame = atlas.select("leiden", "CST3")
    groups = frame.group_by("leiden")
    share = (pl.col("CST3") > 0).mean()
    groups.agg(share).sort("leiden")
    ```

    ```text
    shape: (3, 2)
    ┌────────┬──────┐
    │ leiden ┆ CST3 │
    │ ---    ┆ ---  │
    │ enum   ┆ f64  │
    ╞════════╪══════╡
    │ 0      ┆ 0.25 │
    │ 1      ┆ 1.0  │
    │ 2      ┆ 0.5  │
    └────────┴──────┘
    ```

    1.0 means every cell of the cluster has at least one count.

-   ### Compare the shares of cell types between conditions

    ```python
    donors = pd.DataFrame(
        {
            "condition": ["ctrl"] * 3 + ["stim"] * 3,
            "B": [50, 45, 55, 20, 25, 22],  # cells per donor
            "T": [30, 35, 28, 60, 70, 50],
            "Myeloid": [20, 25, 22, 25, 18, 30],
        },
        index=["d1", "d2", "d3", "d4", "d5", "d6"],
    )
    cells = donors.reset_index(names="donor").melt(
        ["donor", "condition"], var_name="cell_type", value_name="n"
    )
    cells = cells.loc[cells.index.repeat(cells["n"])]  # a row per cell
    cells.index = [f"cell{number}" for number in range(len(cells))]
    study = cp.from_anndata(
        ad.AnnData(np.ones((len(cells), 1)), cells), "study.cpx", overwrite=True
    )

    result = study.differential_abundance(
        "condition",
        groupby="cell_type",
        sample="donor",
        test="stim",
        reference="ctrl",
    )
    result.collect().select("group", "share_ratio", "statistic", "adjusted_p_value")
    ```

    ```text
    shape: (3, 4)
    ┌─────────┬─────────────┬───────────┬──────────────────┐
    │ group   ┆ share_ratio ┆ statistic ┆ adjusted_p_value │
    │ ---     ┆ ---         ┆ ---       ┆ ---              │
    │ str     ┆ f64         ┆ f64       ┆ f64              │
    ╞═════════╪═════════════╪═══════════╪══════════════════╡
    │ B       ┆ 0.431981    ┆ -6.751459 ┆ 0.000061         │
    │ Myeloid ┆ 1.067765    ┆ 0.309996  ┆ 0.761882         │
    │ T       ┆ 1.867882    ┆ 5.842557  ┆ 0.000119         │
    └─────────┴─────────────┴───────────┴──────────────────┘
    ```

    A ratio of 2 is a share twice as large under `stim`. The donors are the replicates, not the
    cells, so each condition needs two or more; with a single one there is an error. Add a
    batch with `covariates=["batch"]`. A donor seen under both conditions is two samples: name
    them apart in the `sample` column and pass `covariates=["donor"]`. Leave out `test` and
    `reference` to ask whether any of several conditions differ.

    **Shares add up to 1**: when one cell type grows, the others shrink. A small change beside a
    large one may be only that.

-   ### Genes that change along a pseudotime

    ```python
    time = np.linspace(0, 1, 200)  # one value per cell, as dpt() gives
    curves = {
        "rises": 1 + 2 * time,
        "falls": 3 - 2 * time,
        "peaks": 1 + 2 * np.exp(-(((time - 0.5) / 0.1) ** 2)),
        "steady": np.full(200, 2.0),
    }
    noise = np.random.RandomState(0).uniform(-0.5, 0.5, (200, 4))
    path = cp.from_anndata(
        ad.AnnData(
            (np.stack(list(curves.values()), axis=1) + noise).astype(np.float32),
            pd.DataFrame({"time": time}, index=[f"cell{i}" for i in range(200)]),
            pd.DataFrame(index=list(curves)),
        ),
        "path.cpx",
        overwrite=True,
    )

    result = path.differential_expression_along("time", layer="counts").collect()
    result.sort("statistic", descending=True, nulls_last=True)
    ```

    ```text
    shape: (4, 5)
    ┌────────────┬─────────────┬────────────┬────────────┬──────────────────┐
    │ feature_id ┆ correlation ┆ statistic  ┆ p_value    ┆ adjusted_p_value │
    │ ---        ┆ ---         ┆ ---        ┆ ---        ┆ ---              │
    │ str        ┆ f64         ┆ f64        ┆ f64        ┆ f64              │
    ╞════════════╪═════════════╪════════════╪════════════╪══════════════════╡
    │ falls      ┆ -0.906165   ┆ 178.976586 ┆ 1.1697e-70 ┆ 4.6787e-70       │
    │ rises      ┆ 0.896229    ┆ 158.838557 ┆ 1.3843e-66 ┆ 2.7686e-66       │
    │ peaks      ┆ 0.000003    ┆ 69.492232  ┆ 2.1893e-41 ┆ 2.9191e-41       │
    │ steady     ┆ 0.069344    ┆ 0.626792   ┆ 0.679513   ┆ 0.679513         │
    └────────────┴─────────────┴────────────┴────────────┴──────────────────┘
    ```

    On your data: `atlas.differential_expression_along("dpt_pseudotime", layer="log1p")`. Each
    gene is fitted with a smooth curve. A large `statistic` means that the gene follows it.
    `correlation` is above 0 for a gene that rises, below 0 for one that falls, and near 0 for one
    that peaks midway. A gene that never changes has nulls. Cells with an infinite pseudotime are
    left out. Add a batch with `covariates=["batch"]`.

    **Rank genes with this table, but do not trust its p-values as they are.** They are too
    small when the pseudotime was computed from the same genes, since the cells were ordered by how
    these genes change. Cells are also taken as independent, which cells of one donor are not. Drop
    genes seen in few cells first (30 or fewer): a handful of cells close together looks like a
    peak.

-   ### RNA velocity

    ```python
    rng = np.random.default_rng(0)
    gamma = np.array([0.4, 0.6, 1.5, 2.0])  # how fast four genes are degraded
    u, s = np.zeros((2, 800, 4))
    for i in range(1, 800):  # switched on in the first cell, off in the middle one
        u[i] = u[i - 1] + 0.02 * ((400 if i < 400 else 0) - u[i - 1])
        s[i] = s[i - 1] + 0.02 * (u[i - 1] - gamma * s[i - 1])
    steady = np.full((800, 6), 5000)  # six genes that do not change
    spliced = rng.poisson(np.hstack([s, steady])).astype(np.float32)
    unspliced = rng.poisson(np.hstack([u, steady])).astype(np.float32)
    cells = cp.from_anndata(
        ad.AnnData(spliced, layers={"spliced": spliced, "unspliced": unspliced}),
        "velocity.cpx",
        overwrite=True,
    )

    velocity = (
        cells.normalize_total(layer="spliced", into="spliced")
        .normalize_total(layer="unspliced", into="unspliced")
        .normalize_total(layer="counts")
        .log1p()
        .pca(n_components=2, seed=0)
        .neighbors(n_neighbors=30)
        .velocity_moments()  # the layers "Ms" and "Mu"
        .velocity()  # the layer "velocity"
    )
    fits = pl.col("velocity_gamma", "velocity_r2").round(2)
    velocity.features.to_polars().select("feature_id", fits, "velocity_genes").head(4)
    ```

    ```text
    shape: (4, 4)
    ┌────────────┬────────────────┬─────────────┬────────────────┐
    │ feature_id ┆ velocity_gamma ┆ velocity_r2 ┆ velocity_genes │
    │ ---        ┆ ---            ┆ ---         ┆ ---            │
    │ str        ┆ f64            ┆ f64         ┆ bool           │
    ╞════════════╪════════════════╪═════════════╪════════════════╡
    │ 0          ┆ 0.44           ┆ 0.43        ┆ true           │
    │ 1          ┆ 0.62           ┆ 0.67        ┆ true           │
    │ 2          ┆ 1.46           ┆ 0.92        ┆ true           │
    │ 3          ┆ 1.87           ┆ 0.95        ┆ true           │
    └────────────┴────────────────┴─────────────┴────────────────┘
    ```

    As scVelo's `pp.moments` and `tl.velocity(mode="deterministic")`. `velocity_gamma` is the
    degradation rate relative to that of splicing (here 0.4, 0.6, 1.5 and 2). In the layer
    `velocity`, a gene above 0 is being switched on in that cell, and one below 0 off. Use only
    the genes with `velocity_genes`: the line fits the others badly.

    On your data, the atlas needs the layers `spliced` and `unspliced`, as velocyto or
    alevin-fry count them. Normalize both **before** any filter. Then add `highly_variable_genes()`
    after `log1p()` and keep those genes with `filter(cp.feature_column("highly_variable"))` before
    `velocity_moments()`: `Ms` and `Mu` hold a number for nearly every cell and gene. To use the
    result again, save it with `sink_zarr`.

    **The model assumes** that some cells have reached a steady state for each gene. A gene still
    rising in every cell gets a rate that is too high. scVelo's own default is another model
    (`mode="stochastic"`), so its numbers differ from these.

</div>

## Find gene sets

cytoplex ships no gene sets. Bring your own as a frame with a row per set and gene: `source` is
the set, `target` the gene. A `.gmt` file or decoupler's `op.hallmark()` gives such a table.
Both cards start from the test of every gene in every cluster.

<div class="grid cards how-to" markdown>

-   ### Which gene sets are among the markers

    ```python
    sets = pl.DataFrame(
        {
            "source": ["Myeloid", "Myeloid", "Mitochondria", "Mitochondria"],
            "target": ["CST3", "LYZ", "MT-CO1", "MT-ND1"],
        }
    )
    symbols = atlas.features.to_polars().select("feature_id", "symbol")
    markers = atlas.rank_genes_groups("leiden").collect()
    markers = markers.join(symbols, on="feature_id", maintain_order="left")
    result = cp.over_representation(
        markers,
        sets,
        selected=pl.col("log_fold_change") > 1,
        feature="symbol",
        min_targets=2,  # 5 by default: these sets are tiny
    )
    result.select("group", "source", "p_value", "overlap")
    ```

    ```text
    shape: (6, 4)
    ┌───────┬──────────────┬──────────┬──────────────────────┐
    │ group ┆ source       ┆ p_value  ┆ overlap              │
    │ ---   ┆ ---          ┆ ---      ┆ ---                  │
    │ str   ┆ str          ┆ f64      ┆ list[str]            │
    ╞═══════╪══════════════╪══════════╪══════════════════════╡
    │ 0     ┆ Mitochondria ┆ 0.2      ┆ ["MT-CO1", "MT-ND1"] │
    │ 0     ┆ Myeloid      ┆ 1.0      ┆ []                   │
    │ 1     ┆ Myeloid      ┆ 0.066667 ┆ ["CST3", "LYZ"]      │
    │ 1     ┆ Mitochondria ┆ 1.0      ┆ []                   │
    │ 2     ┆ Mitochondria ┆ 1.0      ┆ []                   │
    │ 2     ┆ Myeloid      ┆ 1.0      ┆ []                   │
    └───────┴──────────────┴──────────┴──────────────────────┘
    ```

    One result per cluster. On real data, select with
    `(pl.col("adjusted_p_value") < 0.05) & (pl.col("log_fold_change") > 1)`.

    **Pass every gene that was tested, not only the markers.** The test asks whether the
    markers hold more of a set than the tested genes do. Against the whole genome, any set
    of genes that the tissue expresses would look enriched. If all you have is a list of
    markers, give the tested genes with `background=`.

-   ### Rank gene sets without a threshold

    ```python
    sets = pl.DataFrame(
        {
            "source": ["Myeloid", "Myeloid", "Mitochondria", "Mitochondria"],
            "target": ["CST3", "LYZ", "MT-CO1", "MT-ND1"],
        }
    )
    symbols = atlas.features.to_polars().select("feature_id", "symbol")
    markers = atlas.rank_genes_groups("leiden").collect()
    markers = markers.join(symbols, on="feature_id", maintain_order="left")
    result = cp.gsea(markers, sets, feature="symbol", min_targets=2)
    result.select("group", "source", "enrichment_score", "leading_edge")
    ```

    ```text
    shape: (6, 4)
    ┌───────┬──────────────┬──────────────────┬──────────────────────┐
    │ group ┆ source       ┆ enrichment_score ┆ leading_edge         │
    │ ---   ┆ ---          ┆ ---              ┆ ---                  │
    │ str   ┆ str          ┆ f64              ┆ list[str]            │
    ╞═══════╪══════════════╪══════════════════╪══════════════════════╡
    │ 0     ┆ Myeloid      ┆ -0.75            ┆ ["CST3", "LYZ"]      │
    │ 0     ┆ Mitochondria ┆ 0.75             ┆ ["MT-CO1", "MT-ND1"] │
    │ 1     ┆ Myeloid      ┆ 1.0              ┆ ["CST3", "LYZ"]      │
    │ 1     ┆ Mitochondria ┆ -0.5             ┆ ["MT-CO1", "MT-ND1"] │
    │ 2     ┆ Myeloid      ┆ -0.75            ┆ ["LYZ", "CST3"]      │
    │ 2     ┆ Mitochondria ┆ 0.0              ┆ []                   │
    └───────┴──────────────┴──────────────────┴──────────────────────┘
    ```

    Gene set enrichment analysis (GSEA) ranks all genes by `statistic`. A score near 1 is a set
    at the top of the ranking, near -1 at the bottom. `leading_edge` lists the genes that make the
    score. For the table of `differential_expression`, the call is the same.

    Compare sets of different sizes by `normalized_score`. With many sets, raise
    `n_permutations`: no p-value is below about 2 / `n_permutations`.

</div>

## Save, open and convert

<div class="grid cards how-to" markdown>

-   ### Keep the result instead of computing it again

    ```python
    done = atlas.collect()
    done.select("CST3").head(2)
    ```

    ```text
    shape: (2, 2)
    ┌─────────┬──────┐
    │ cell_id ┆ CST3 │
    │ ---     ┆ ---  │
    │ str     ┆ f32  │
    ╞═════════╪══════╡
    │ cell1   ┆ 0.0  │
    │ cell2   ┆ 0.0  │
    └─────────┴──────┘
    ```

    Each `select` or `pull` runs the steps again. After slow steps such as `pca` or `umap`,
    `collect()` runs them once and gives an atlas that holds the results.

-   ### Save an atlas and open it again

    ```python
    atlas.sink_zarr("result.cpx", overwrite=True)
    again = cp.scan("result.cpx")
    again.select("leiden", "CST3").head(2)
    ```

    ```text
    shape: (2, 3)
    ┌─────────┬────────┬──────┐
    │ cell_id ┆ leiden ┆ CST3 │
    │ ---     ┆ ---    ┆ ---  │
    │ str     ┆ enum   ┆ f32  │
    ╞═════════╪════════╪══════╡
    │ cell1   ┆ 0      ┆ 0.0  │
    │ cell2   ┆ 0      ┆ 0.0  │
    └─────────┴────────┴──────┘
    ```

    `.cpx` is cytoplex's own format. It keeps which layer gene names read, here `log1p`.

-   ### Save and open an `.h5ad` file

    ```python
    atlas.sink_h5ad("result.h5ad", overwrite=True)
    again = cp.scan("result.h5ad", layer="log1p")
    again.layers
    ```

    ```text
    ['counts', 'log1p', 'normalized']
    ```

    Like `adata.write_h5ad` and `sc.read_h5ad`. `layer=` is your name for what
    the file holds as `X`. `scan` reads tables and layers, not embeddings.

-   ### Open 10x data

    ```python
    folder = "filtered_feature_bc_matrix"
    cp.convert(folder, "sample.cpx", overwrite=True)
    sample = cp.scan("sample.cpx")
    sample = sample.with_default_layer("counts")
    ```

    Give `convert` the Cell Ranger folder or the `.h5` file. It writes one `.cpx` file; from
    then on, start with `scan`. `layout="folder"` writes a folder instead.

    With proteins in the file (CITE-seq), give each feature type its own modality, or split
    them before normalizing: [Several modalities](modalities.md#make-one-from-a-10x-file).

-   ### Go on in scanpy

    ```python
    result = atlas.to_anndata(var_names="symbol")
    result.var_names.to_list()
    ```

    ```text
    ['CD3E', 'CST3', 'LYZ', 'MS4A1', 'MT-CO1', 'MT-ND1']
    ```

    A normal `AnnData` in memory. `var_names="symbol"` names the genes by symbol, so that
    `sc.pl.umap(result, color="CST3")` works.

-   ### Come from scanpy

    ```python
    imported = cp.from_anndata(
        adata, "imported.cpx", overwrite=True
    )
    imported.layers
    ```

    ```text
    ['counts']
    ```

    What is in `adata.X` becomes the layer `counts`; `layer=` gives it another name. Add an
    embedding with `with_embedding`, as at the top of this page.

-   ### Read a tissue image

    ```python
    section = adata.copy()
    section.obsm["spatial"] = umap * 20
    section.uns["spatial"] = {
        "section_1": {
            "images": {"hires": np.zeros((100, 90, 3), np.uint8)},
            "scalefactors": {"tissue_hires_scalef": 0.5},
        }
    }
    tissue = cp.from_anndata(section, "tissue.cpx", overwrite=True)
    tissue.image("hires", crop=(10, 60, 0, 40))
    ```

    ```text
    <TissueImage 'hires' of 'section_1': 40 x 50 x 3, uint8>
    ```

    Images come along from `uns["spatial"]`, also with `convert` from a file. `crop` is
    `(left, right, top, bottom)`; only that part is read. `.pixels` is the NumPy array, and
    `.scale` times a cell's coordinates gives its pixel. `tissue.images` lists the names.
    `to_anndata()` puts everything back, so `cl.spatial` and `sq.pl.spatial_scatter` draw it.

</div>

## Next

- [Getting started](getting-started.md): a first pipeline, from counts to markers.
- [Moving from scanpy](../migration.md): every common scanpy call and its counterpart.
- [Names in expressions](../col_names.md): the full rules for what `cp.col("name")` can mean.
- [Several modalities](modalities.md): stores with RNA and proteins, or open chromatin.
- [Clustering tutorial](../tutorials/clustering.md): a whole analysis on real data.
