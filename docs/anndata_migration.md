# From AnnData to cytoplex: reading features

How the AnnData (and `scanpy.get`) ways of reading cells, features and values map to
cytoplex's feature access (task 7.4). The workflow calls (`sc.pp`, `sc.tl`, reading and
writing) are in [From AnnData and scanpy to cytoplex](migration.md). Every row of the table
below is run by `tests/test_feature_access.py` on the pbmc3k fixture, both sides, and
the results are compared value for value (`test_migration_row`): a row that stops
matching fails the full check.

cytoplex has no `obs`, `var`, `.X` or `__getitem__` (R4). Values come out through
terminals that run the plan and return Polars objects or ints (R1, R3), and every name
is resolved against the plan when the call is made (R6): a typo fails before anything
is read, with close matches (`CP-E210`).

## Setup

```python
import cytoplex as cp
import scanpy as sc
from cytoplex import col, cell_column, feature_column, qc

adata = sc.read_h5ad("pbmc3k.h5ad")
sc.pp.calculate_qc_metrics(adata, percent_top=None, log1p=False, inplace=True)

atlas = (
    cp.scan("pbmc3k.cpx")
    .with_default_layer("counts")
    .with_cells(
        total_counts=qc.total_counts(), n_genes_by_counts=qc.features_detected()
    )
)
```

`pbmc3k.cpx` is `cp.convert("pbmc3k.h5ad", "pbmc3k.cpx", layer="counts")`;
`cp.scan("pbmc3k.h5ad")` gives the same without converting. Its feature
IDs are Ensembl IDs, as `adata.var_names`, and the symbols are the feature table's `symbol`
column.

## Table

| AnnData | cytoplex | cytoplex returns |
| --- | --- | --- |
| `adata.n_obs` | `atlas.count_cells()` | `int` |
| `adata.n_vars` | `atlas.count_features()` | `int` |
| `adata.obs_names` | `atlas.cell_ids()` | `pl.Series` (`cell_id`) |
| `adata.var_names` | `atlas.feature_ids()` | `pl.Series` (`feature_id`) |
| `adata.obs["n_genes_by_counts"]` | `atlas.pull("n_genes_by_counts")` | `pl.Series` |
| `adata.obs[["total_counts", "n_genes_by_counts"]]` | `atlas.select("total_counts", "n_genes_by_counts")` | `pl.DataFrame`, `cell_id` first |
| `adata.var["symbol"]` | `atlas.features.pull("symbol")` | `pl.Series` |
| `adata[:, "ENSG00000105374"].X.toarray().ravel()` | `atlas.pull("ENSG00000105374")` | `pl.Series` |
| `sc.get.obs_df(adata, keys=["ENSG00000105374"])` | `atlas.pull_features(["ENSG00000105374"])` | `pl.DataFrame`, `cell_id` first |
| `sc.get.obs_df(adata, keys=["CD3E", "MS4A1"], gene_symbols="symbol")` | `atlas.pull_features(["CD3E", "MS4A1"], by="symbol")` | `pl.DataFrame`, `cell_id` first |
| `sc.get.obs_df(adata, keys=["CD3E"], gene_symbols="symbol")["CD3E"]` | `atlas.pull(col("CD3E", by="symbol"))` | `pl.Series` |
| `adata[adata.obs["total_counts"] > 5000].obs_names` | `atlas.filter(cell_column("total_counts") > 5000).cell_ids()` | `pl.Series` |
| `adata[:, adata.var["symbol"].str.startswith("MT-")].n_vars` | `atlas.filter(feature_column("symbol").str.starts_with("MT-")).count_features()` | `int` |

## Notes

- **One return type.** `pull` always gives a `pl.Series`, `select` and `pull_features`
  always a `pl.DataFrame` with `cell_id` first, even for one feature (R3). Rows are in
  `cell_ids()` order, as `adata.obs_names`.
- **Symbols.** A feature is keyed by its ID. Read one by symbol with `pull_features(...,
  by="symbol")` or `col(symbol, by="symbol")`: the symbol is resolved to its feature ID
  when the call is made, and a symbol carried by several features raises `CP-E204` with
  their IDs (scanpy's `obs_df` raises too). A bare short name such as `pull("CD3E")`
  matches cell columns and feature IDs first, then a unique symbol (docs/col_names.md).
- **Dtypes.** Values keep the layer's dtype (`Float32` here; a store converted from 10x
  keeps `UInt32` counts), and QC columns are `Float64` (`total_counts`) and `UInt32`
  (`n_genes_by_counts`); scanpy writes `float32` and `int32` for these.
- **There and back.** `atlas.to_anndata()` and `sink_h5ad()` record the name of the layer they
  write as `X` in `adata.uns["cytoplex_x_layer"]`. `cp.from_anndata`, `scan`, `convert` and
  `concat` give `X` that name again, so the layers come back under their own names and genes are
  read from the same one. scanpy and anndata ignore the entry. It is a record of the export:
  after changing `X` in scanpy (`sc.pp.scale`, for one), say what `X` holds now, as in
  `cp.from_anndata(adata, "scaled.cpx", layer="scaled")`. `layer=` always overrides the entry.
- **No equivalent.** The rest of `adata.uns` is not stored (format.md section 12, a v0 gap).
  `atlas.metadata()` returns the store's `provenance.json` instead (how the store was
  made). `atlas.names()` lists every full name the plan resolves for a cell, with no
  AnnData counterpart.
