# From AnnData and scanpy to cytoplex

The common AnnData and scanpy calls and their cytoplex counterparts. Reading single
values, columns and features (`adata.obs[...]`, `sc.get.obs_df`) has its own page,
[Reading features](anndata_migration.md), where every row is run on pbmc3k on both
sides and compared value for value. For Seurat, see [From Seurat to cytoplex](seurat_migration.md).

Three differences explain most rows:

- **Nothing runs until a terminal** (R1). The scanpy calls below change `adata` at
  once; the cytoplex ones add a step to a plan. `collect`, `sink_*`, `pull`, `select` and
  `to_*` run it.
- **No in-place changes** (R2, R4). Every method returns a new plan, so there is no
  `adata.copy()`. A step that makes a matrix writes a new layer instead of
  overwriting `.X`, named after the step (`normalized`, `log1p`, `scaled`) unless
  `into=` names it, and a step given no `layer=` reads the layer the step before it
  wrote (or the plan's default layer, `with_default_layer`). So scanpy's bare calls
  are bare cytoplex calls too. The names are fixed when the plan is built (R6), and
  `explain()` shows them.
- **No hidden settings** (R7). Seeds, threads, devices and memory limits are arguments
  of the call that uses them: `seed=` has no default where the result is random, and
  there is no `sc.settings`.

`tests/test_docs_site.py` checks every cytoplex cell of the tables: each name exists in
the package, on the class the step before it returns (as the stubs type it), and every
call binds to the signature of the function or method it names. It also builds the
plan at the end of this page.

## Reading and writing

| AnnData / scanpy | cytoplex | Notes |
| --- | --- | --- |
| `sc.read_h5ad("data.h5ad")` | `cp.scan("data.h5ad")` | Reads the file in place and lazily: `obs` and `var` at once, matrices when a terminal runs. |
| `sc.read_h5ad("data.h5ad")`, for repeated work | `cp.convert("data.h5ad", "data.cpx")`, then `cp.scan("data.cpx")` | Import once into a cytoplex store, then scan that; same results ([which one](#scanning-an-h5ad-file-or-converting-it)). |
| `sc.read_10x_h5("sample.h5")`, `sc.read_10x_mtx("folder")` | `cp.convert("sample.h5", "sample.cpx")` | `convert` reads `.h5ad`, `.h5mu`, 10x `.h5` and Matrix Market folders. It keeps every feature, also proteins, which `read_10x_h5` drops by default: [split them](guide/modalities.md#make-one-from-a-10x-file) before normalizing. |
| `mudata.read_h5mu("cite.h5mu")` | `cp.convert("cite.h5mu", "cite.cpx")`, then `cp.scan("cite.cpx")` | A store with the file's [modalities](guide/modalities.md#make-one-from-a-mudata-file). `mdata["rna"]` is `store.modality("rna")`; `mdata.obs`, `obsm` and `obsp` are the store's own cells, embeddings and graphs. |
| `ad.concat(adatas, label="sample")` | `cp.concat(["a.h5ad", "b.h5ad"], "all.cpx", label="sample")` | Writes one store with a `sample` cell column; `on_duplicate_ids="suffix"` makes repeated barcodes unique. |
| `mudata.concat([a, b], label="sample")` | `cp.concat(["a.cpx", "b.cpx"], "all.cpx", label="sample")` | Stores with the same [modalities](guide/modalities.md#combine-samples), joined one by one. A `.h5mu` file needs `cp.convert` first. |
| `adata.write_h5ad("out.h5ad")` | `atlas.sink_h5ad("out.h5ad")` | Runs the plan and writes its output. |
| `mdata.write_h5mu("out.h5mu")` | `atlas.sink_h5mu("out.h5mu", layer="counts")` | A store with [modalities](guide/modalities.md#write-a-mudata-file) as one MuData file. `layer` is what becomes `X` of each modality. |
| `adata.write_zarr("out.zarr")` | `atlas.sink_zarr("out.cpx")` | Writes a cytoplex store ([store format](format.md)), not AnnData's Zarr layout. |
| `adata` (for plotting or other tools) | `atlas.to_anndata(var_names="symbol")` | Runs the plan and returns a new `AnnData` ([plotting](plotting.md)). |
| `adata`, already in memory | `cp.from_anndata(adata, "data.cpx")` | Writes a store as `convert` does and returns `scan` of it; `X`, `layers`, `obs` and `var` are imported. |
| `adata.copy()` | `atlas` | Plans are immutable (R2); there is nothing to copy. |

### Scanning an `.h5ad` file or converting it

`cp.scan("data.h5ad")` gives what `cp.convert("data.h5ad", "data.cpx")` and then
`cp.scan("data.cpx")` give. `scan` takes `layer=`, `raw_layer=`, `on_duplicate_ids=` and
`symbol=` with `convert`'s meaning, for an AnnData only. Times are in
[performance.md](https://github.com/datavil/cytoplex/blob/main/performance.md).

Scan the file for a first look, or for one or two runs: nothing is converted first and no
copy is written. With many threads it runs about as fast as the store. Convert it when:

- you work with the same data often, above all on one thread: a compressed `.h5ad` then
  takes longer to read than a store, which is usually smaller on disk too;
- a matrix is dense: the file is then read by one thread at a time;
- a matrix is stored by feature (`csc_matrix`): `scan` refuses it (`CP-E120`), since one
  block of cells would need the whole matrix.

For a file, the `nnz` of a layer in `schema()` is the number of entries stored: an upper
bound if the matrix is dense or stores zeros or repeated entries. A store's is exact.

A plan remembers the length and modification time of the `.h5ad` it scanned, also when it
is saved with `to_json()`. If the file was edited or replaced since, a run is refused
(`CP-E127`): scan it again. A copy has another modification time; a moved file keeps it.

The Zarr folder `adata.write_zarr("data.zarr")` writes (Zarr v2 or v3) is read in the same way
by `scan`, `convert` and `concat`, with the same arguments and results. It is told by its
content, so its name does not matter. A few things differ:

- Blosc, Zstandard, gzip and zlib are read, and v3 shards. Another codec is refused
  (`CP-E120`), naming it and the array.
- A plan remembers the metadata files at the top of the folder, which every `write_zarr`
  replaces. An array changed in place inside the folder is not noticed.
- A chunk is decoded whole. A folder written with one chunk of hundreds of millions of values
  needs that much memory on each thread; anndata's own chunks are small.

Both read `obsm` and `varm` as embeddings and `obsp` as graphs, under their own names:
`adata.obsm["X_umap"]` is `atlas.embedding("X_umap")`. A dataframe or sparse matrix in `obsm`, and
all of `varp`, is left out with a warning that names it. Neither reads `uns` (but for the name
cytoplex recorded for `X`), and `raw` only with `raw_layer`. Neither reads an `.h5ad` file anndata wrote with zstd
(`CP-E120`): save it with `compression="gzip"` or `"lzf"`. Files anndata-rs wrote are read, with
its default Blosc compression too; `scan` decompresses that on one thread.

## Quality control and filtering

| AnnData / scanpy | cytoplex | Notes |
| --- | --- | --- |
| `sc.pp.calculate_qc_metrics(adata, qc_vars=["mt"])` | `atlas.with_cells(total_counts=qc.total_counts(), n_genes_by_counts=qc.features_detected(), pct_counts_mt=qc.percent_counts_in(feature_column("symbol").str.starts_with("MT-")))` | Each metric is an expression you name; the feature set is a feature predicate, not a `var` column. |
| `adata.var["n_cells_by_counts"]` from `calculate_qc_metrics` | `atlas.with_features(n_cells_by_counts=qc.cells_detected())` | The feature metrics: `qc.cells_detected`, `qc.feature_total_counts`, `qc.feature_mean_counts`, `qc.percent_dropout`. |
| `pct_counts_in_top_50_genes` from `calculate_qc_metrics(adata, percent_top=[50])` | `atlas.with_cells(pct_counts_in_top_50_genes=qc.percent_counts_in_top_features(50))` | One expression per `n`; an `n` beyond the features takes every feature (scanpy raises). |
| The book's `is_outlier(adata, "log1p_total_counts", 5)`, per sample | `atlas.filter(~qc.is_outlier(qc.total_counts().log1p(), 5, by="sample"))` | Median and MAD over the cells reaching the step, per `by` group; `constant=1.4826` gives scater's `isOutlier`. |
| `sc.pp.filter_cells(adata, min_genes=200)` | `atlas.filter(qc.features_detected() >= 200)` | A cell predicate keeps cells. |
| `sc.pp.filter_genes(adata, min_cells=3)` | `atlas.filter(qc.cells_detected() >= 3)` | A feature predicate keeps features. |
| `adata[adata.obs["pct_counts_mt"] < 5]` | `atlas.filter(cell_column("pct_counts_mt") < 5)` | No `__getitem__` (R4). `cell_col` and `feature_col` are short aliases of `cell_column` and `feature_column`. |
| `adata[:, ["ENSG01", "ENSG02"]]` | `atlas.select_features(["ENSG01", "ENSG02"])` | By feature ID, or by symbol with `by="symbol"`; `take_cells` does the same for cell IDs. |
| `adata[adata.obs["leiden"].isin(["1", "2"])]` | `atlas.filter(cell_column("leiden").is_in(["1", "2"]))` | A cell without a label is in neither the filter nor its opposite `~`. |
| `adata.obs["cell_type"] = adata.obs["leiden"].map({"0": "T cell"})` | `atlas.with_cells(cell_type=cell_column("leiden").replace({"0": "T cell"}))` | Labels the dict leaves out stay as they are; pandas gives them `NaN`. |
| `adata.obs = adata.obs.join(frame)` | `atlas.join_cells(frame, on="cell_id")` | A Polars frame with a column of cell IDs; cells not in it get null. `join_features` does the same for `var`. |
| `sc.pp.sample(adata, n=1000)`, `sc.pp.sample(adata, 0.1)` | `atlas.sample(1000, seed=0)`, `atlas.sample(fraction=0.1, seed=0)` | Without replacement, in the store's order; the seed is required. |
| 500 cells of each cell type, by a loop or `groupby("cell_type").sample(500)` on `obs` | `atlas.sample(500, by="cell_type", seed=0)` | A type with fewer cells keeps all of them. |
| `sc.pp.scrublet(adata, batch_key="sample")` | `atlas.scrublet(batch_key="sample", seed=0)` | Adds the doublet score and call as cell columns. |

## Preprocessing

| AnnData / scanpy | cytoplex | Notes |
| --- | --- | --- |
| `adata.layers["counts"] = adata.X.copy()` | `atlas.with_default_layer("counts")` | Layers are never overwritten; the default layer is the one steps read when given no `layer=`. |
| `sc.pp.normalize_total(adata, target_sum=1e4)` | `atlas.normalize_total(1e4)` | Writes the new layer `normalized` (`into=` names it otherwise). |
| `sc.pp.log1p(adata)` | `atlas.log1p()` | Reads the layer the step before wrote, writes `log1p`; `layer=` and `into=` pick others. |
| `sc.pp.highly_variable_genes(adata, n_top_genes=2000, batch_key="sample")` | `atlas.highly_variable_genes(n_top_genes=2000, batch_key="sample")` | Adds `highly_variable` and the flavour's statistics as feature columns. Short alias: `atlas.hvg(...)`. |
| `sc.experimental.pp.highly_variable_genes(adata, n_top_genes=2000)` | `atlas.highly_variable_genes(layer="counts", flavor="pearson_residuals", n_top_genes=2000)` | On raw counts; adds `residual_variances`. |
| `sc.experimental.pp.normalize_pearson_residuals(adata)` | `atlas.normalize_pearson_residuals(layer="counts")` | Writes the dense layer `pearson_residuals`; `filter(feature_column("highly_variable"))` first, as scanpy's recipe does. |
| `sc.pp.downsample_counts(adata, counts_per_cell=1000)` | `atlas.downsample_counts(1000, seed=0, layer="counts")` | Writes the `uint32` layer `downsampled`; `total_counts=` draws the whole matrix down. |
| `mu.atac.pp.tfidf(adata)` (muon) | `atlas.tfidf(layer="counts")` | Writes the sparse layer `tfidf`; the totals are those of the cells and features the step sees, so filter first. |
| `mu.prot.pp.clr(mdata["prot"], axis=1)` (muon) | `atlas.normalize_clr(layer="counts")` | For protein counts, on the proteins alone. Writes the sparse layer `clr`. muon's own default, `axis=0`, is `per="feature"`. muon's flavours `"stoeckius"` and `"standard"`, whose results are dense, are not there. |
| `mu.prot.pp.dsb(mdata, mdata_raw, isotype_controls=names)` (muon) | `protein.normalize_dsb(raw.dsb_background(protein, layer="counts"), isotype_controls=names, layer="counts")` | `raw` is a scan of the raw matrix, `protein` the cells; both the proteins alone. Writes the dense layer `dsb`. Follows the R package, so the values after the noise is removed differ from muon's: see [deviations](../deviations.md). Only droplets with 32 to 999 counts are empty by default, where muon takes every droplet that is no cell. |
| `adata[:, adata.var["highly_variable"]]` | `atlas.filter(feature_column("highly_variable"))` | |
| `sc.pp.scale(adata, max_value=10)` | `atlas.scale(max_value=10)` | Writes `scaled`. |
| `sc.pp.regress_out(adata, ["total_counts", "pct_counts_mt"])` | `atlas.regress_out(["total_counts", "pct_counts_mt"])` | Writes the dense layer `regressed`; `filter(feature_column("highly_variable"))` first. Before `scale`, as in scanpy. It also removes the biology that goes with the columns: for batches prefer `harmony_integrate`, for differential expression put the column in the design of `deseq2`. |

## Embeddings, graphs and clustering

| AnnData / scanpy | cytoplex | Notes |
| --- | --- | --- |
| `sc.pp.pca(adata, n_comps=50)` | `atlas.pca(n_components=50, seed=0)` | As scanpy's default `mask_var`, the default `features="auto"` uses `feature_column("highly_variable")` when the plan has that column, else every feature; `explain()` shows the features it chose. `features=None` is scanpy's `mask_var=None`. Without `n_components` both compute 50, or one less than the cells or features when there are 50 or fewer. |
| `mu.atac.tl.lsi(adata)` (muon) | `atlas.lsi(seed=0)` | Writes `X_lsi` and `X_lsi_loadings`; `drop_first=True` in place of slicing the first component off by hand. `uns["lsi"]["stdev"]` is the square root of `variance` in `embedding("X_lsi").variance_ratio()`. |
| `sc.external.pp.harmony_integrate(adata, "sample")` | `atlas.harmony_integrate("sample", seed=0)` | Native (no harmonypy needed): corrects the embedding the latest `pca` or `lsi` wrote, else `X_pca` (scanpy's `basis`), into `X_pca_harmony`; harmonypy's defaults, one batch column. `neighbors("X_pca_harmony")` then builds the graph on it. |
| `sc.pp.neighbors(adata, n_neighbors=15)` | `atlas.neighbors(n_neighbors=15)` | Searches the embedding the latest `pca` or `lsi` wrote, else `X_pca` (scanpy's `use_rep`; name another as the first argument); writes the `distances` and `connectivities` graphs. |
| `mu.pp.l2norm(mdata); mu.pp.neighbors(mdata)` (muon) | `atlas.weighted_neighbors({"rna": "rna_pca", "protein": "protein_pca"})` | One graph from two embeddings of the joint level, weighted per cell; writes `distances`, `connectivities`, `shared_neighbors` and the cell columns `rna_weight` and `protein_weight` (muon's `rna:mod_weight`). No graph per modality is needed first. Follows Seurat, so the results differ from muon's: see [deviations](../deviations.md). How to: [One graph from two modalities](guide/modalities.md#one-graph-from-two-modalities). |
| `sc.tl.umap(adata)` | `atlas.umap(seed=0)` | Writes `X_umap`. |
| `sc.tl.tsne(adata, perplexity=30)` | `atlas.tsne(perplexity=30, seed=0)` | Writes `X_tsne`, from the embedding the latest `pca` or `lsi` wrote, else `X_pca` (scanpy's `use_rep`; name another as the first argument). The learning rate follows the number of cells; `learning_rate=1000, n_epochs=1000` for scanpy's. |
| `sc.tl.diffmap(adata, n_comps=15)` | `atlas.diffmap(n_components=15, seed=0)` | Writes `X_diffmap`; column 0 is the steady state, as in scanpy. The eigenvalues (`uns["diffmap_evals"]`) are not kept: before running scanpy's own `diffmap` or `dpt` on a `to_anndata()` result, delete `obsm["X_diffmap"]`. |
| `adata.uns["iroot"] = 7; sc.tl.dpt(adata, n_dcs=10)` | `atlas.dpt("AAAC-1", n_components=10)` | The root by `cell_id`, not position. Writes the cell column `dpt_pseudotime`; no branchings (`dpt_groups`). |
| `scv.pp.moments(adata, n_neighbors=30)` (scVelo) | `atlas.velocity_moments()` | Writes `Ms` and `Mu`. Call `normalize_total` for the layers `spliced` and `unspliced` first, and `neighbors(n_neighbors=30)`; the graph decides which cells are averaged. |
| `scv.tl.velocity(adata, mode="deterministic")` (scVelo) | `atlas.velocity()` | Writes the layer `velocity` and the feature columns `velocity_gamma`, `velocity_r2` and `velocity_genes`. scVelo's default `mode="stochastic"`, `velocity_graph` and `velocity_embedding` are not there yet. |
| `sc.tl.leiden(adata, resolution=1.0)` | `atlas.leiden(resolution=1.0, seed=0)` | Writes the cell column `leiden`. cytoplex stops after 3 iterations; pass `n_iterations=-1` to repeat until no cell moves, scanpy's default. |
| `sc.tl.leiden(adata, restrict_to=("leiden", ["3"]))` | `atlas.leiden(restrict_to=("leiden", ["3"]), seed=0)` | Splits cluster `3` into `3,0`, `3,1`, ...; writes the cell column `leiden_R`, as scanpy. `louvain` takes it too. |
| `sc.tl.louvain(adata)` | `atlas.louvain(seed=0)` | Writes the cell column `louvain`. |
| `sc.pl.umap(adata, color="leiden")` | `atlas.pl.umap(key="leiden")` | Drawn by cellestial (`pip install "cytoplex[plot]"`). Every plot runs the plan: `collect()` or save first ([plotting](plotting.md#on-the-atlas-atlaspl)). |
| `sc.tl.paga(adata, "leiden")` | `atlas.paga("leiden")` | Returns a `pl.LazyFrame` (one row per two connected groups, with `connectivity` and `in_tree`) instead of filling `adata.uns["paga"]`. To draw it, see [Plotting](plotting.md#paga-graph). |
| `sc.get.aggregate(adata, by="leiden", func="sum")` | `atlas.aggregate("leiden", how="sum")` | Returns a new atlas whose cells are the groups (the summed layer sparse, keeping its name; `n_cells` per group), on which `neighbors`, `leiden` and the sinks run; after `metacells`, `aggregate("metacells")` carries the centroids. Unlike scanpy, feature columns computed from the cells (those of `highly_variable_genes`, and of `with_features` on a layer) are left out, since they describe the cells: run the step again on the groups for their own. A store written by cytoplex 0.3 or older does not mark them all, so there some are carried over, as in scanpy. Short alias: `atlas.agg(...)`. |
| SoupX (R) `SoupChannel(tod, toc)`, `setClusters`, `autoEstCont`, `adjustCounts` | `raw.ambient_profile()`, then `atlas.remove_ambient(profile, clusters="leiden", layer="counts")` | `raw` is a scan of the raw (unfiltered) matrix, `profile` the frame the first call gives. Writes the layer `corrected` and the cell column `contamination`; `contamination=0.1` sets the fraction instead of estimating it. |
| `sc.tl.score_genes(adata, ["CD3D", "CD3E"])` | `atlas.score_genes(["CD3D", "CD3E"], seed=0)` | Writes the cell column `score`; the seed draws the reference genes scanpy's `random_state` draws. |
| `sc.tl.score_genes_cell_cycle(adata, s_genes=s, g2m_genes=g2m)` | `atlas.score_genes_cell_cycle(s_genes=s, g2m_genes=g2m, seed=0)` | Writes `S_score`, `G2M_score` and `phase`, with scanpy's values; `into=("s", "g2m", "stage")` names them. Gene symbols with `by="symbol"`. |
| decoupler `mt.ulm(adata, network)`, `mt.aucell(adata, network)` | `atlas.score_gene_sets(network)`, `atlas.score_gene_sets(network, method="aucell")` | `network` is a Polars frame (`source`, `target`, `weight`), such as `pl.from_pandas(decoupler.op.collectri())`. One cell column per set (`ulm_STAT1`) instead of `obsm["score_ulm"]`; no p-values. |
| `sc.tl.ingest(adata, adata_ref, obs="cell_type")` | `atlas.transfer_labels("reference.cpx", "cell_type")` | Takes the path of a store with the labels and a PCA. Writes the cell columns `cell_type` and `cell_type_confidence` (the share of the nearest reference cells with that label) and the embedding `X_pca`. The features may differ: those only the reference has count as their mean, from `min_overlap=0.8` up. A scaled reference scales the new cells with its own means, so pass their layer before scaling. No UMAP placement; one label per call. |
| `celltypist.annotate(adata, model="Immune_All_Low.pkl", majority_voting=True, over_clustering="leiden")` | `atlas.annotate_cell_types("Immune_All_Low.pkl", by="symbol", clusters="leiden")` | Takes the path of a model file (celltypist keeps its own in `~/.celltypist/data/models`) and reads it without unpickling. Writes the cell columns `predicted_labels`, `majority_voting` and `conf_score`; `scores="probability"` adds one per cell type. It does not cluster by itself: run `leiden` first, with a resolution of 5 or more. |
| `sc.tl.rank_genes_groups(adata, "leiden", method="wilcoxon", tie_correct=True, mean_in_log_space=False)` | `atlas.rank_genes_groups("leiden")` | cytoplex's defaults are scanpy 2's (`mean_in_log_space` needs scanpy 1.13). Returns a `pl.LazyFrame` (one row per group and feature) instead of filling `adata.uns`; `sc.get.rank_genes_groups_df` is its `collect()`. |
| `sc.tl.rank_genes_groups(adata, "leiden")` in scanpy 1 | `atlas.rank_genes_groups("leiden", method="t-test", mean_in_log_space=True)` | scanpy 1's defaults. For its `method="wilcoxon"`, pass `tie_correct=False, mean_in_log_space=True`. |
| `sc.tl.rank_genes_groups(adata, "leiden", pts=True)` | `atlas.rank_genes_groups("leiden", pts=True)` | `pct_nz_group` and `pct_nz_reference` are `fraction_in_group` and `fraction_in_reference`. |
| `sc.get.aggregate(adata, by=["sample", "condition", "cell_type"], func="sum")` | `atlas.aggregate(["sample", "condition", "cell_type"], layer="counts")` | Groups by the combinations some cell has, named as scanpy names them (values joined with `_`); two combinations with one joined name raise `CP-E130` instead of merging. Drop small groups with `filter(cell_column("n_cells") >= 10)`. |
| decoupler `pp.filter_by_expr` + PyDESeq2 `DeseqDataSet(design="~condition").deseq2()`, `DeseqStats(contrast=["condition", "stim", "ctrl"]).summary()` | `atlas.differential_expression("condition", test="stim", reference="ctrl")` | On an atlas of pseudobulk samples (the aggregate above, one cell type kept). edgeR's `filterByExpr` is `filter_by_expression=True` (its `min.prop` is `min_proportion`); returns a `pl.LazyFrame` of `base_mean`, `log2_fold_change`, `log2_fold_change_se`, `statistic`, `p_value`, `adjusted_p_value`, null where PyDESeq2 gives `NaN`; no fold-change shrinkage. |
| decoupler `mt.ora(frame, network, n_up=100)` | `cp.over_representation(markers, network, selected=chosen)` | `markers` is the collected table of `rank_genes_groups` or `differential_expression`, all its genes included: they are the background, where decoupler assumes 20,000 genes (`n_bg`). `chosen` is an expression, such as `pl.col("adjusted_p_value") < 0.05`, instead of a number of genes. The p-value is one-sided (enriched only); decoupler's is two-sided. `log_odds_ratio` is decoupler's score. |
| decoupler `mt.gsea(frame, network, times=1000)` | `cp.gsea(markers, network)` | The same enrichment scores. Returns them with the normalized scores, both p-values and the leading-edge genes, one row per group and set. `times` is `n_permutations`; the random sets differ, so p-values agree only within their random error. |

## Reading results

| AnnData / scanpy | cytoplex | Notes |
| --- | --- | --- |
| `adata.obs` | `atlas.cells.to_polars()` | A `pl.DataFrame`; `adata.var` is `atlas.features.to_polars()`. |
| `adata.layers["counts"]` | `atlas.layer("counts").to_scipy()` | A new SciPy CSR matrix. |
| `adata.X.toarray()` | `atlas.layer("counts").to_dense(max_bytes=2**30)` | Dense only when asked, within a size you state (R8). |
| `adata.obsm["X_pca"]` | `atlas.embedding("X_pca").to_numpy()` | |
| `adata.obsp["connectivities"]` | `atlas.graph("connectivities").to_scipy()` | |
| `anndata.experimental.AnnLoader(adata, batch_size=1024, shuffle=True)` | `atlas.layer("log1p").to_shuffled_batches(n_cells=1024, seed=0)` | Batches as SciPy matrices with the numbers of their rows, read from the store. For PyTorch see [Training](guide/training.md). |
| `adata.n_obs`, `adata.n_vars` | `atlas.count_cells()`, `atlas.count_features()` | More in [Reading features](anndata_migration.md). |

## Running

| AnnData / scanpy | cytoplex | Notes |
| --- | --- | --- |
| `sc.settings.n_jobs = 8` | `atlas.collect(threads=8)` | Every terminal takes `threads=`, `memory_limit=` and `progress=`; results do not depend on the thread count (R11). |
| no counterpart | `atlas.collect(memory_limit="4GB")` | The run adds at most this much to the process's memory, or fails before it reads the matrix (`CP-E401`). See [Memory limits](guide/getting-started.md#memory-limits). |
| `rsc.get.anndata_to_GPU(adata)` (rapids-singlecell) | `atlas.on(device="auto")` | Places the following steps on a device; `explain()` shows where each runs. |
| no counterpart | `atlas.explain()`, `atlas.estimate()` | Show the plan, and its cost and peak memory, without reading the matrix. |

## A whole workflow

scanpy's preprocessing and clustering as one cytoplex plan. Nothing is read until
`collect`; [the clustering tutorial](tutorials/clustering.md) runs the full version on
two samples and compares it with scanpy.

```python
import cytoplex as cp
from cytoplex import cell_column, feature_column, qc

mito = feature_column("symbol").str.starts_with("MT-")
plan = (
    cp.scan("pbmc3k.cpx")
    .with_default_layer("counts")
    .with_cells(
        n_genes_by_counts=qc.features_detected(),
        pct_counts_mt=qc.percent_counts_in(mito),
    )
    .filter(cell_column("n_genes_by_counts") >= 1)
    .filter(qc.cells_detected() >= 1)
    .normalize_total(1e4)
    .log1p()
    .highly_variable_genes(n_top_genes=2)
    .pca(n_components=1, seed=0, features=feature_column("highly_variable"))
    .neighbors(n_neighbors=2)
    .umap(seed=0)
    .leiden(seed=0)
)
print(plan.explain())
```

The thresholds and sizes here fit the tiny store the test builds the plan on; on real
data use scanpy's (`min_genes=200`, `min_cells=3`, `n_top_genes=2000`,
`n_components=50`, `n_neighbors=15`).
