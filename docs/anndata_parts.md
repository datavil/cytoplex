# AnnData and MuData parts in cytoplex

Where each part of an `AnnData` or `MuData` object is in an atlas. The scanpy calls are in
[From AnnData and scanpy to cytoplex](migration.md), and the ways to read single columns and genes
in [Reading features](anndata_migration.md).

## AnnData

| AnnData | cytoplex | What it is |
| --- | --- | --- |
| `adata.X` | `atlas.layer("log1p")` | A layer like any other. The default layer (`atlas.default_layer`) takes the place of `X` |
| `adata.layers["counts"]` | `atlas.layer("counts")` | One matrix, cells by features |
| `adata.obs` | `atlas.cells` | The cell table |
| `adata.var` | `atlas.features` | The table of genes, proteins or peaks |
| `adata.obs_names` | `atlas.cell_ids()` | The cell IDs |
| `adata.var_names` | `atlas.feature_ids()` | The feature IDs |
| `adata.obsm["X_pca"]` | `atlas.embedding("X_pca")` | One row per cell |
| `adata.varm["PCs"]` | `atlas.embedding("X_pca_loadings")` | One row per feature |
| `adata.obsp["connectivities"]` | `atlas.graph("connectivities")` | A graph between cells |
| `adata.varp` | none | Left out on import, with a warning that names it |
| `adata.raw` | a layer of its own | Only when asked for, with `raw_layer=` |
| `adata.obsm["spatial"]` | `atlas.embedding("spatial")` | Where each cell or spot lies on the tissue |
| `adata.uns["spatial"]` | `atlas.images` | The names of the tissue images, by section |
| `adata.uns["spatial"]["V1"]["images"]["hires"]` | `atlas.image("hires", library="V1").pixels` | The pixels, read only now. `library=` is needed only with several sections, `crop=` reads a part |
| `adata.uns["spatial"]["V1"]["scalefactors"]` | `atlas.scale_factors("V1")` | The scale of each image and the spot diameter |
| the rest of `adata.uns` | none | Results come back as tables; `atlas.provenance()` gives the steps that made a store |

Embeddings of cells and of features are in one list, `atlas.embeddings`, so `obsm` and `varm` are
not separate.

## MuData

A store with [several modalities](guide/modalities.md) is like a `MuData` object. `store` is what
`cp.scan` returns for it: the joint level, with what all modalities share.

| MuData | cytoplex | What it is |
| --- | --- | --- |
| `mdata.mod["rna"]` | `store.modality("rna")` | An ordinary atlas, with everything in the table above |
| `list(mdata.mod)` | `store.modalities` | The names, in order |
| `mdata.obs` | `store.cells` | The shared cell columns |
| `mdata.obsm["X_umap"]` | `store.embedding("X_umap")` | An embedding made from all modalities |
| `mdata.obsp["connectivities"]` | `store.graph("connectivities")` | A graph made from all modalities |
| `mdata.var`, `mdata.varm`, `mdata.varp` | none | Features belong to their modality |
| `mdata.obsmap`, `mdata.varmap` | none | Cells are matched by their ID. `sink_h5mu` works the maps out again |
| `mdata.uns["spatial"]` | `store.images` | Images that belong to all modalities. Those of one are in `store.modality("rna").images` |
| the rest of `mdata.uns` | none | As for AnnData |

`cp.convert("cite.h5mu", "cite.cpx")` reads such a file, and `store.sink_h5mu("out.h5mu")`
[writes one](guide/modalities.md#write-a-mudata-file).

## The main difference

An `AnnData` object holds its data, and scanpy changes it in place. An atlas is a plan over a
file: every step returns a new atlas, and nothing is computed until you ask for a result, for
example with `atlas.cells.to_polars()`, `atlas.collect()` or `atlas.sink_zarr("new.cpx")`.
