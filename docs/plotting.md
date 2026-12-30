# Plotting cytoplex results with cellestial

cytoplex draws no plots (decided by the user, Nov 13, 2026). Results go to
[cellestial](https://pypi.org/project/cellestial/), which reads an `Atlas` ([`atlas.pl`](#on-the-atlas-atlaspl))
or an `anndata.AnnData`.
`Atlas.to_anndata()` runs a plan and returns its output as one, under scanpy's names:

- cell embeddings in `obsm` as `X_<name>` (`pca` becomes `X_pca`, `umap` becomes
  `X_umap`), where scanpy and cellestial look for them; tissue coordinates stay `spatial`,
  where scanpy, squidpy and `cl.spatial` look, and tissue images go to `uns["spatial"]`;
- `X` is the layer a gene name reads: the default layer, else the one written last; the other
  layers are in `layers`;
- `var_names="symbol"` names the features by symbol, as scanpy's `read_10x_h5` does
  (repeated symbols made unique, feature IDs kept in the `feature_id` column), so features are
  plotted by symbol;
- `Enum` columns (`leiden` labels, `concat`'s `sample`) are categoricals in their
  category order (`"0"`, `"1"`, ..., `"10"` for clusters);
- `uns` holds only `cytoplex_x_layer`, the name of the layer in `X`: cytoplex stores have no
  `uns` (format v0), so plots that read it
  (`cl.elbow`, `dotplot(markers=True)`) need it filled first.

The `Atlas` itself keeps no `obs`/`var` (R4): the `AnnData` is a copy the caller
owns. Install the plotting extra with `pip install "cytoplex[plot]"` (anndata and
cellestial).

## On the atlas: `atlas.pl`

`atlas.pl` draws the same plots without an `AnnData`, close to scanpy's `sc.pl`. It needs
cellestial 1.1.1 or later.

```python
atlas.pl.umap(key="leiden")  # the same as cl.umap(atlas, key="leiden")
atlas.pl.dotplot(["CD14", "NKG7"], group_by="leiden")
```

Only the columns a plot needs are read, so the matrix never has to fit in memory. Features are
found by ID or by symbol. `dir(atlas.pl)` lists the plots, `help(atlas.pl.umap)` shows
cellestial's documentation. The tissue plots `cl.spatial` and `cl.spatials` do not read an atlas:
give them `atlas.to_anndata()`.

**Every plot runs the plan.** If the plan computes a UMAP, each plot computes it again. Run it
once first, and plot the result:

```python
result = atlas.pca(seed=0).neighbors().umap(seed=0).leiden(seed=0).collect()
result.pl.umap(key="leiden")
result.pl.umap(key="CD14")
```

`sink_zarr` and `scan` do the same, and keep the result.

## Through an `AnnData`

The examples below are one per plot of scanpy's
[clustering tutorial](https://scanpy.scverse.org/en/stable/tutorials/basics/clustering.html):
QC violins and scatter, UMAP coloured by sample, cluster and feature, and a marker
dotplot. `tests/test_plotting.py` runs them on two halves of the pbmc3k fixture and
builds every plot. Each plot is a ggrust plot: `.show()` draws it in a notebook,
`.to_svg(path)` or `.to_png(path)` saves it.

## Setup: two samples and their QC metrics

```python
>>> import cellestial as cl
>>> import cytoplex as cp
>>> from ggrust import aes
>>> from cytoplex import cell_column, feature_column, qc
>>> cp.concat(["s1d1.cpx", "s1d3.cpx"], "samples.cpx", keys=["s1d1", "s1d3"])
>>> symbol = feature_column("symbol")
>>> samples = (
...     cp.scan("samples.cpx")
...     .with_default_layer("counts")
...     .with_cells(
...         n_genes_by_counts=qc.features_detected(),
...         total_counts=qc.total_counts(),
...         pct_counts_mt=qc.percent_counts_in(symbol.str.starts_with("MT-")),
...         pct_counts_ribo=qc.percent_counts_in(
...             symbol.str.starts_with("RPS") | symbol.str.starts_with("RPL")
...         ),
...     )
... )
>>> qc_data = samples.to_anndata()
>>> qc_data.obs["sample"].cat.categories.tolist()
['s1d1', 's1d3']

```

## QC violins

scanpy: `sc.pl.violin(adata, ["n_genes_by_counts", "total_counts", "pct_counts_mt"],
jitter=0.4, multi_panel=True)`.

```python
>>> qc_violins = cl.violins(
...     qc_data, ["n_genes_by_counts", "total_counts", "pct_counts_mt"]
... )

```

## QC scatter

scanpy: `sc.pl.scatter(adata, "total_counts", "n_genes_by_counts",
color="pct_counts_mt")`.

```python
>>> qc_scatter = cl.xyplot(
...     qc_data,
...     "total_counts",
...     "n_genes_by_counts",
...     mapping=aes(color="pct_counts_mt"),
... )

```

## Clustering

Filter, normalize, embed and cluster; then hand the result over once, with features
named by symbol.

```python
>>> result = (
...     samples.filter(cell_column("n_genes_by_counts") >= 100)
...     .normalize_total()
...     .log1p()
...     .with_default_layer("log1p")
...     .pca(n_components=30, seed=0)
...     .neighbors()
...     .umap(seed=0)
...     .leiden(resolution=0.5, seed=0)
... )
>>> adata = result.to_anndata(var_names="symbol")
>>> sorted(adata.obsm)
['X_pca', 'X_umap']

```

## UMAP coloured by sample

scanpy: `sc.pl.umap(adata, color="sample")`.

```python
>>> umap_sample = cl.umap(adata, key="sample")

```

## UMAP coloured by cluster

scanpy: `sc.pl.umap(adata, color="leiden")`.

```python
>>> umap_cluster = cl.umap(adata, key="leiden")

```

## UMAP coloured by feature

scanpy: `sc.pl.umap(adata, color="CD14")`. The feature is named by symbol because of
`var_names="symbol"`; its values are `X`, the plan's default layer (`log1p`).

```python
>>> umap_feature = cl.umap(adata, key="CD14")

```

## Marker dotplot

scanpy: `sc.pl.dotplot(adata, marker_genes, groupby="leiden")`.

```python
>>> marker_genes = {
...     "CD14+ Mono": ["FCN1", "CD14"],
...     "CD16+ Mono": ["FCGR3A"],
...     "B cells": ["MS4A1", "CD79A"],
...     "NK": ["GNLY", "NKG7"],
...     "T cells": ["CD3E", "IL7R"],
... }
>>> markers_dotplot = cl.dotplot(adata, marker_genes, group_by="leiden")

```

## PAGA graph

scanpy: `sc.pl.paga(adata)`, which draws it here too: `atlas.paga` returns a table, and scanpy
wants it as two matrices in `uns`.

```python
>>> import scanpy as sc
>>> import scipy.sparse as sp
>>> edges = result.paga("leiden").collect()
>>> names = list(adata.obs["leiden"].cat.categories)
>>> pairs = (
...     [names.index(name) for name in edges["group"]],
...     [names.index(name) for name in edges["other_group"]],
... )
>>> def matrix(values):
...     half = sp.csr_matrix((values, pairs), shape=(len(names), len(names)))
...     return half + half.T
>>> connectivity = edges["connectivity"].to_numpy()
>>> adata.uns["paga"] = {
...     "connectivities": matrix(connectivity),
...     "connectivities_tree": matrix(connectivity * edges["in_tree"].to_numpy()),
...     "groups": "leiden",
... }
>>> adata.uns["leiden_sizes"] = adata.obs["leiden"].value_counts(sort=False).to_numpy()
>>> axes = sc.pl.paga(adata, show=False)

```
