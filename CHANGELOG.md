# Changelog

All notable changes to cytoplex are listed here, newest first. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and cytoplex uses
[semantic versioning](https://semver.org/spec/v2.0.0.html) as stated in
[docs/release.md](docs/release.md): the version covers the Python API, the error codes
and the store `format_version` cytoplex reads. Every release section names the store
format versions it reads and writes.

A release turns `## [Unreleased]` into `## [X.Y.Z] - YYYY-MM-DD` (the release
workflow refuses a tag without that section, `scripts/release_version.py`).

## [Unreleased]

Store format: writes `format_version` "0.4", reads "0.1", "0.2", "0.3", "0.4", as 0.6.0 does.

### Added

- `leiden(n_iterations=...)` limits how often the clustering is improved from start to end; `-1` repeats until no
  cell moves, as scanpy's default does. (#115)

### Changed

- **`leiden` gives other labels by default.** It now stops after 3 iterations instead of repeating until no
  cell moves. `n_iterations=-1` gives the labels of 0.6.0, and so does a plan saved by an older version.
  The clusters score slightly lower than with `-1` and about the same as scanpy's with two iterations;
  1.2M cells take 3 s, scanpy's 26 s. (#115)
- `leiden` and `louvain` use every thread, without changing a label. With `n_iterations=-1`, on 12 cores
  `leiden` takes 1.5 s instead of 5.1 s on 200,000 blood cells, and 48 s instead of 271 s on 1.2M. (#115)

## [0.6.0] - 2026-12-30

Store format: writes `format_version` "0.4", reads "0.1", "0.2", "0.3", "0.4". Only a store with tissue
images is 0.4. Any other is still written as "0.3", with the same bytes as by 0.5.0, which can open it.

### Added

- Tissue images. `convert`, `scan`, `from_anndata` and `concat` take the images and scale factors of
  `uns["spatial"]` along, every step but `aggregate` keeps them, and `to_anndata`, `sink_h5ad` and
  `sink_h5mu` write them back where scanpy, squidpy and cellestial look. `atlas.images` lists them,
  `atlas.image("hires", crop=(0, 500, 0, 500))` reads one or a part of it, and `atlas.scale_factors()`
  gives the scales. `concat` keeps sections of the same name apart and says in the cell column
  `library_id` where each cell lies. How to:
  [Read a tissue image](docs/guide/how-to.md#read-a-tissue-image). (#97)
- `convert("cite.h5mu", "cite.cpx")` reads a MuData file into a store with the same modalities, which
  may have different cells. The shared `obs`, `obsm` and `obsp` become the store's joint level. What it has no
  place for is named in a warning, and so is a copied column (`rna:n_genes`) that differs from the
  modality's own. Files with `axis` 1 or -1, nested MuData and `.zarr` folders are refused (`CP-E120`).
  `scan` on such a file says to convert it. How to:
  [Several modalities](docs/guide/modalities.md#make-one-from-a-mudata-file). An `X` stored as
  "none" (encoding `null`) now counts as absent, in `.h5ad` files too. (#58)
- `normalize_clr()` normalizes protein counts (CITE-seq) by their centred log-ratio, as muon's
  `prot.pp.clr` and Seurat's `NormalizeData(normalization.method = "CLR")`, into the sparse layer
  `clr`. `per="cell"`, the default, takes the mean over each cell's proteins and evens out the depth
  of the cells; `per="feature"` takes it over each protein's cells, which is the default of muon and
  Seurat. How to: [Several modalities](docs/guide/modalities.md#normalize-the-proteins). (#60)
- `normalize_dsb()` normalizes protein counts by the background of the empty droplets and removes the
  noise of each cell, as the R package `dsb` and muon's `prot.pp.dsb`, into the dense layer `dsb`.
  `dsb_background()` on the raw matrix gives that background: the mean and standard deviation of each
  protein over the droplets that hold no cell. Isotype controls are optional. Values are standard deviations
  above the empty droplets and may be negative. How to:
  [Several modalities](docs/guide/modalities.md#with-the-empty-droplets-dsb). (#61)
- `weighted_neighbors()` builds one neighbour graph from two modalities, weighted for each cell by how well
  each modality describes it: Seurat's `FindMultiModalNeighbors`, muon's `mu.pp.neighbors`. It adds the
  graphs `distances`, `connectivities` and `shared_neighbors` (Seurat's `wsnn`), which `umap` and `leiden`
  run on, and a weight column per modality, all saved at the joint level of a store. How to:
  [Several modalities](docs/guide/modalities.md#one-graph-from-two-modalities). (#62)
- `sink_h5mu("clean.h5mu")` writes a store with modalities as a MuData file for `mudata` and `muon`:
  each modality as `sink_h5ad` writes it, and the joint cells, embeddings and graphs, those computed in the plan
  included. `layer=` names the matrix that becomes `X`, for all modalities or for each. Memory is about
  that of the largest modality. Feature names that two modalities share are named in a warning.
  An atlas without modalities is refused (`CP-E135`), and `sink_h5ad` on a store with some now
  points here. How to: [Several modalities](docs/guide/modalities.md#write-a-mudata-file). (#59)
- `concat()` joins samples with several modalities: each modality as it would be joined alone, and the shared cell
  columns. A cell keeps one ID in all its modalities, with `on_duplicate_ids="suffix"` too. Samples with
  different modalities are refused (`CP-E104`), and so is one with modalities beside one with a single matrix
  (`CP-E131`). Joint embeddings and graphs are left out, as those of one matrix are. How to:
  [Several modalities](docs/guide/modalities.md#combine-samples). (#63)
- Gene set enrichment of the collected tables of `rank_genes_groups` and `differential_expression`, one
  result per group in one call, for a network of gene sets as `score_gene_sets` takes it. You bring the
  sets; cytoplex ships none and downloads nothing. How to: [Find gene
  sets](docs/guide/how-to.md#find-gene-sets). (#92)
  - `over_representation(markers, network, selected=pl.col("adjusted_p_value") < 0.05)` is the one-sided
    Fisher's exact test. The background is the genes in the table, or those of `background=`.
  - `gsea(markers, network)` ranks the genes by `statistic` and gives enrichment scores, normalized
    scores, p-values from seeded permutations and the leading-edge genes.
- `differential_abundance("condition", groupby="cell_type", sample="donor", test="stim", reference="ctrl")`
  tests whether a cell type takes a larger or smaller share of the cells under a condition, with the
  samples as the replicates: `propeller` of the R package speckle. Without `test` and `reference` it
  compares all conditions at once. Covariates, both transforms and the robust variances are there. A condition with a
  single sample is refused (`CP-E136`). How to: [Compare the shares of cell types between
  conditions](docs/guide/how-to.md#count-and-summarize). (#93)
- `differential_expression_along("dpt_pseudotime")` tests which genes change along a numeric cell column: a
  smooth curve (natural cubic spline, `degrees_of_freedom=5`) fitted to each gene and an F-test, so
  genes that peak on the way are found beside those that rise or fall. `correlation` gives the direction.
  Categorical `covariates` are taken out first, and cells with a missing or infinite value are left out.
  The p-values are too small for a pseudotime computed from the same genes. How to: [Genes that change
  along a pseudotime](docs/guide/how-to.md#count-and-summarize). (#91)
- RNA velocity with the steady-state model (scVelo's `mode="deterministic"`), the first two steps of #90. How
  to: [RNA velocity](docs/guide/how-to.md#count-and-summarize). (#90)
  - `velocity_moments()` averages the layers `spliced` and `unspliced` over each cell's neighbours, into the
    layers `Ms` and `Mu`.
  - `velocity()` fits each gene's steady state on the cells with the highest moments and writes the layer
    `velocity` and the feature columns `velocity_gamma`, `velocity_r2` and `velocity_genes`.
  - scVelo's default, the stochastic model, and the arrows on a UMAP are not there yet.
- The docs site has a page [How accurate it is](docs/accuracy.md): each analysis with the tool it is compared
  with, the data, the limit of the test and the measured difference, made from the table the tests read. (#95)

### Changed

- `normalize_total`, `log1p`, `scale`, `highly_variable_genes`, `regress_out`, `scrublet`, `remove_ambient`,
  `aggregate` and `rank_genes_groups` refuse a layer with a `NaN` or infinite value (`CP-E215`), as PCA
  and the gene set scores did already, and `log1p` refuses values of -1 or less. Before, they went on
  and gave a result computed with it. Filter such cells out before the step. (#95)
- `normalize_total` refuses a cell whose values add up to more than a `float32` holds (`CP-E215`). As in
  scanpy, all its values became 0. (#95)
- `ambient_profile` refuses negative values (`CP-E215`), as `remove_ambient` does. (#95)

### Fixed

- `to_anndata()` keeps tissue coordinates as `obsm["spatial"]`, where scanpy, squidpy and
  cellestial look for them. They came back as `X_spatial`, so `cl.spatial(atlas.to_anndata())`
  failed. (#100)
- `remove_ambient` after a filter by a feature column, such as `feature_type == "Gene Expression"` on a CITE-seq
  file, asked for a profile of the features already filtered out (`CP-E215`). It now checks the features that
  reach the step, when the plan runs. (#95)
- `concat` of many samples no longer fails with "Too many open files": the layers of a store are open only while
  that sample is written. (#63)
- `scrublet` scored cells although a negative value had no `log1p` after its normalization. It now refuses the
  layer (`CP-E215`), as scanpy raises. (#95)
- `ambient_profile` left out a droplet with a `NaN` or infinite value without a word, and `dsb_background` one with
  minus infinity. Both now refuse the layer (`CP-E215`). (#95)
- `pca` and `lsi` gave infinite or `NaN` coordinates for finite values that add up to more than the largest
  `float32`. They now name the cell (`CP-E215`). (#95)

## [0.5.0] - 2026-12-28

Store format: writes `format_version` "0.3", reads "0.1", "0.2", "0.3", as 0.4.0 does.

### Added

- `sink_modalities({"rna": rna, "protein": protein}, "clean.cpx", cells="shared")` runs several
  atlases and saves them as one store, for example after quality control of each modality.
  `cells="shared"` keeps the cells they all have, in one order; `cells="all"` keeps each one's own.
  Shared cell columns, embeddings and graphs of the store they come from are kept. Memory is about that of the
  largest modality. How to: [Several modalities](docs/guide/modalities.md). (#56)
- `sink_zarr` on a store with modalities saves joint results, such as a clustering on a joint
  embedding, together with an exact copy of every modality. Steps that change the cells are refused
  there (`CP-E134`). After `collect()`, `modality("rna")` still works. (#56)
- `convert(modalities={"rna": "Gene Expression", "protein": "Antibody Capture"})` splits a 10x
  `.h5` file or Matrix Market folder by feature type into a store with modalities. A feature type
  that is not named is an error (`CP-E120`), so nothing is dropped unseen, and so is one the file
  lacks (`CP-E104`). Without `modalities` the result is one matrix, as before. (#55)
- Work on one modality of a store with several, such as RNA and proteins: `scan` opens the store,
  `modalities` lists them and `modality("rna")` gives an ordinary atlas of one. The atlas of the
  store itself has the shared cell columns, embeddings and graphs, for example to cluster on a joint
  embedding. Steps that need a matrix are refused there (`CP-E131`), and so is an export to `.h5ad` or
  `AnnData`, which has no place for the modalities (`CP-E133`); an unknown modality is `CP-E132`. How to:
  [Several modalities](docs/guide/modalities.md). (#54)
- The docs show how to split a CITE-seq atlas loaded as one matrix by `feature_type` before
  normalizing, and why: [Several modalities](docs/guide/modalities.md#split-an-atlas-loaded-as-one-matrix).
  (#52)
- `transfer_labels("reference.cpx", "cell_type")` takes over a label from an annotated store, as
  scanpy's `tl.ingest`: projects the new cells into the reference's PCA, gives each the most frequent
  label of its 15 nearest reference cells, and writes the share that agrees as
  `cell_type_confidence`. A scaled reference and features only one side has are handled; a reference
  or a layer that does not fit is refused (`CP-E224`, `CP-E225`). (#88)
- [From Seurat to cytoplex](docs/seurat_migration.md): the calls closest to Seurat's defaults, and what
  cannot be matched. (#82)
- `rank_genes_groups(mean_in_log_space=False)`, as scanpy 1.13's: the log fold change compares the
  averaged expression, as Seurat does, instead of the averaged logs. (#82)
- `rank_genes_groups(pts=True)` adds the columns `fraction_in_group` and `fraction_in_reference`: the
  share of cells (0 to 1) that express each gene, in the group and in what it is compared with.
  (#82)

### Changed

- **Breaking: `rank_genes_groups` has other defaults, so the same call gives other results.** They are
  scanpy 2's and closest to Seurat's: `method="wilcoxon"` (was `"t-test"`), `tie_correct=True` (was
  `False`) and `mean_in_log_space=False` (new; the old results averaged the logs). For the old results:
  (#82)

  | Before | The same results now |
  | --- | --- |
  | `rank_genes_groups("leiden")` | `rank_genes_groups("leiden", method="t-test", mean_in_log_space=True)` |
  | `rank_genes_groups("leiden", method="wilcoxon")` | `rank_genes_groups("leiden", tie_correct=False, mean_in_log_space=True)` |

  On pbmc3k the tie correction finds 18,071 significant rows instead of 4,849, and averaging the
  expression turns the sign of 191 of their fold changes. Wilcoxon is slower than the t-test and holds more
  memory: 2.3 s and 1.3 GB instead of 0.25 s and 0.36 GB on 53,000 cells (performance.md).
- `cytoplex.Modality` is gone, and `Atlas.modality(name)` returns an `Atlas`: no store had
  modalities so far, so the method always raised. The type `ModalitySchema` now has the keys `name`
  and `same_cells`. (#54)

### Fixed

- A run with the least `memory_limit` that `CP-E401` names could take up to 90 times as long as with a
  little more: `aggregate()` of 40,000 cells in a `.cpx` file took 90 s, now 2.5 s. It was read one cell at a
  time, and on macOS 15 went over the limit. A limit now splits the data into blocks of 64 cells at
  the least, so the least limit of some plans rises: by 0 to 21 MB on 40,000 cells that get denser, 48 for
  `pearson_residuals` with a PCA, and by at most 2 on even ones. Results are the same bits.
- When several programs wrote the same new `.cpx` at the same moment, one could fail with `CP-E110` (its
  temporary file was gone) instead of `CP-E118` (the store exists now). No finished store was lost.

## [0.4.0] - 2026-12-27

Store format: writes `format_version` "0.3", reads "0.1", "0.2", "0.3". cytoplex 0.3.x and older
cannot read a store this version writes (`CP-E115`), a plain RNA store included.

**Plots:** plotting an `Atlas` of this version needs cellestial 1.1.1 or later
(`pip install --upgrade "cytoplex[plot]"`), as genes are now called features.

### Added

- `atlas.pl`: cellestial's plots as methods of an atlas, such as `atlas.pl.umap(key="leiden")` or
  `atlas.pl.dotplot(genes, group_by="leiden")`, close to scanpy's `sc.pl`. cytoplex passes the call
  on and draws nothing itself. Needs cellestial 1.1.1 or later
  (`CP-E702`); a name that is no plot of an atlas is `CP-E701`. (#50)
- Random subsets, as scanpy's `pp.sample` and `pp.downsample_counts`. Both need a `seed` and give
  the same result on any number of threads (#86):
  - `sample(500, by="cell_type", seed=0)` keeps 500 cells of every cell type;
    `sample(fraction=0.1, seed=0)` keeps a tenth of all cells.
  - `downsample_counts(1000, seed=0)` draws every cell down to at most 1,000 counts, and
    `downsample_counts(total_counts=..., seed=0)` the whole matrix to a total, into the `uint32`
    layer `downsampled`.
- `leiden(restrict_to=("leiden", ["3"]), seed=...)` clusters the cells of some labels again, on
  the part of the neighbour graph between them, as scanpy's `restrict_to`; `louvain` takes it
  too. Those cells are labelled `3,0`, `3,1`, ..., the others keep their label. The new column is
  `leiden_R` (`louvain_R`) unless `into` names it. (#84)
- TF-IDF and LSI for chromatin accessibility (ATAC), as muon's `atac.pp.tfidf` and
  `atac.tl.lsi` (#46):
  - `tfidf(scale_factor=1e4, log_tf=True, log_idf=True, log_tfidf=False)` weights the counts into
    the sparse layer `tfidf`.
  - `lsi(n_components=None, seed=..., scale_embeddings=True, drop_first=False)` writes `X_lsi` and
    `X_lsi_loadings`; `neighbors()` takes it by default and
    `embedding("X_lsi").variance_ratio()` gives each component's share. `drop_first=True` leaves
    out the first component, which mostly follows the depth of the cells.
- `tsne(seed=...)`: the t-SNE layout of the PCA (or of another embedding), as scanpy's `tl.tsne`,
  into the embedding `X_tsne`, in two or three dimensions. The learning rate follows the number of
  cells and 750 epochs run, as in openTSNE; scanpy's fixed values are arguments. (#43)
- `diffmap(seed=...)` and `dpt(root)`: the diffusion map of the neighbour graph and the
  pseudotime of every cell from a root cell, as scanpy's `tl.diffmap` and `tl.dpt`. They write
  the embedding `X_diffmap` and the cell column `dpt_pseudotime`. The root is named by its
  `cell_id`. Branchings are not computed. (#41)
- `paga("leiden")`: how strongly the groups of cells are connected in the neighbour graph, with
  scanpy's `tl.paga` values. It returns a `pl.LazyFrame` with one row for each two connected groups;
  nothing is stored. (#44)
- `Matrix.to_shuffled_batches(n_cells=..., seed=..., epoch=0, mix_blocks=16)` returns an iterator
  over the cells of a layer in random batches, for training a model on data larger than memory.
  Each item is a SciPy CSR matrix and the numbers of its rows, which find the labels. Every
  cell comes once per epoch, and the same arguments give the same batches. The new page
  "Training on shuffled batches" shows it with PyTorch, which stays optional. (#36)
- Analytic Pearson residuals, as scanpy's `experimental.pp`, on raw counts (#40):
  - `highly_variable_genes(flavor="pearson_residuals", n_top_genes=2000)`, with `theta`, `clip` and
    `batch_key`, ranks the features by the variance of their residuals (`residual_variances`).
  - `normalize_pearson_residuals(theta=100, clip=None)` writes the residuals to a layer, in place of
    `normalize_total` and `log1p` before `pca`. The layer is dense: select the features first.
- Gene set scores of each cell, as cell columns (#37):
  - `score_genes(gene_list, seed=0)` is scanpy's `tl.score_genes`, with the same reference genes for
    the same seed.
  - `score_genes_cell_cycle(s_genes=..., g2m_genes=..., seed=0)` is scanpy's
    `tl.score_genes_cell_cycle`: the cell columns `S_score`, `G2M_score` and `phase`. (#83)
  - `score_gene_sets(network)` scores every set of a network of sources, targets and weights, such as
    CollecTRI, PROGENy or MSigDB, as decoupler's `mt.ulm`, or `mt.aucell` with `method="aucell"`.
- `annotate_cell_types("Immune_All_Low.pkl", by="symbol")` labels each cell with a pretrained
  CellTypist model, as `celltypist.annotate`; `clusters="leiden"` gives each cluster its most
  frequent label (`majority_voting`). The model file is read without unpickling it, so it cannot run
  code. (#38)
- `regress_out(keys, layer=None, into=None)` removes what cell columns explain of each feature, as
  scanpy's `pp.regress_out`: numeric columns fitted together, or the mean of each category of one
  column. It writes the dense layer `regressed`, so select the features first. The docstring says
  when not to use it: it also removes the biology that goes with the columns. (#87)
- Ambient RNA removal, the method of SoupX (#39):
  - `ambient_profile(max_counts=100)`, on a scan of the raw matrix, sums what the empty droplets
    hold into a frame with a row per feature.
  - `remove_ambient(profile, clusters="leiden")` estimates the contamination, or takes yours
    (`contamination=0.1`), and writes the corrected counts to the layer `corrected` and the fraction
    to the cell column `contamination`.
- `convert()`, `scan()` and `from_anndata()` read the embeddings and graphs of an AnnData: the arrays
  of `obsm` and `varm` and the matrices of `obsp`, under their own names. A PCA, UMAP or
  neighbour graph in a file no longer has to be computed again. What an atlas cannot hold, such
  as a table in `obsm` or anything in `varp`, is left out and named in one `UserWarning`. (#57)
- Files anndata-rs writes are read: an `.h5ad` file or `.zarr` folder whose root has no
  `encoding-type` is an AnnData if its `obs` and `var` are the dataframes anndata >= 0.8 writes.
  Blosc, which anndata-rs compresses with, is read in `.h5ad` files. (#70)
- `scan()`, `convert()` and `concat()` read the Zarr folders `AnnData.write_zarr` writes (Zarr v2
  and v3, sharded or not) as they read `.h5ad` files: same arguments, same results. The folder
  is told by its content, not its name. A folder that is no known input is `CP-E120` with the
  three kinds that are, and a codec cytoplex does not read is `CP-E120` naming it and the
  array. (#76)
- `cytoplex.pack(folder, file)` and `cytoplex.unpack(file, folder)` turn a store folder into one
  `.cpx` file and back, every file inside with the same bytes. (#75)
- `sink_zarr()`, `convert()`, `concat()` and `from_anndata()` take `layout`: `"file"` or
  `"folder"`. (#75)
- `scan()` and `concat()` read a store that is one file, over the network too. A zip that is
  compressed, cut off or holds the store in one more folder is refused (`CP-E116`) with what to
  do. (#75)
- Shortcut properties that read only the plan, like anndata's: `atlas.cells.columns` and
  `atlas.features.columns` (as Polars' `DataFrame.columns`), `atlas.layers`,
  `atlas.embeddings`, `atlas.graphs` and `atlas.shape`. After a filter, `shape` is
  `CP-E221`, since only an upper bound is known before the plan runs; `count_cells()` and
  `count_features()` count.
- `repr(atlas)` is an indented tree of what the atlas holds: its sizes, the columns of both
  tables, layers, embeddings, graphs and the steps, with `planned` on what a step has yet to
  compute. Jupyter shows it with the groups and the ID columns in color. It replaces the
  line `<Atlas plan: ...>`; as before, nothing is read or computed, and `print(atlas)` still
  gives the plan step by step.
- Store format 0.3 can hold several modalities, such as RNA and surface proteins, with
  different cells and a joint level (docs/format.md, section 2.2). The Rust store crate writes
  them (`StoreWriter::modality`) and reads them (`MultimodalStore`). In Python, scan one
  modality's folder, `cytoplex.scan("cite.cpx/modalities/rna")`; the store itself is refused with
  the new `CP-E131`, by `concat` too, until `Atlas.modality()` can open it (#54). (#53)

- `Atlas.filter(expression, axis=None)` and `Atlas.resolve(expression, axis=None)`. A
  `cytoplex.col(...)` expression works on the axis its names are found on; `axis="cells"`
  (or `0`) and `axis="features"` (or `1`) name it. A name found on both axes is refused with
  the new `CP-E222`, which shows both matches; an `axis` that does not fit the expression is
  the new `CP-E223`. (#74)
- Four short ways for everyday steps (#81):
  - `cp.col("leiden").is_in(["1", "2"])`: the same as `==` with each value, joined by `|`.
  - `cp.col("leiden").replace({"0": "T cells"})`: text with some values renamed; the others
    stay, and two values given one name are merged. Of a categorical column it is an
    unordered categorical, its categories in the order of the first label of each.
  - `atlas.select_features(["CST3"], by="symbol")`: a symbol of several features is refused
    (`CP-E204`), as in `col(..., by="symbol")`.
  - `atlas.features.pull("symbol")`, and the same on `atlas.cells`: one column of a table as a
    Polars `Series` named after it.

- The layer in use is kept by `collect()` and by a saved store: `select("CST3")`
  reads the same layer after `collect()`, or after `sink_zarr` and `scan`, as before. It is the
  default layer, else the one written last. A store records it as the optional `default_layer`
  in `schema.json`; `atlas.default_layer` and `repr(atlas)` show it. `with_default_layer` still
  wins, names follow a step that writes a layer, and after `collect()` or `scan` steps and QC
  metrics still ask for `layer=`. `concat` keeps it when every source records the same layer.
  Older stores have none. (#80)

- An AnnData or `.h5ad` file written by cytoplex reads back with the same layer names:
  `from_anndata`, `scan`, `convert` and `concat` give `X` the name the export recorded when no
  `layer=` is given, and genes are read from it again. Before, `X` came back as `counts`,
  whatever it held. `layer=` always wins; other files read as before. (#80)

### Changed

- `differential_expression(method="deseq2")` gives a feature left with no count, once its outliers
  are replaced, a p-value of 1 as R's DESeq2 does; it was null. Only without the gene filter and
  with 7 or more samples a condition. (#65)
- `differential_expression(method="deseq2")` fits the dispersion trend to the features R's DESeq2
  uses, no longer to those PyDESeq2 0.7 does. A few calls near the threshold can change: 858 to
  857 on the pasilla data with the gene filter, 841 to 832 without it. (#65)
- `differential_expression(method="deseq2")` with 3 or fewer residual degrees of freedom, such as
  2 against 2 samples, estimates the prior of the dispersions as R's DESeq2 does. Calls can change
  where dispersions vary much between features: 587 to 638 with 2 against 3 pasilla samples. (#65)
- `pca()` on small inputs is about a fifth faster: on pbmc3k's 2,000 highly variable genes 0.14 s
  instead of 0.18 s scaled (scanpy: 0.09 s) and 0.10 s instead of 0.12 s on log values. The last
  digits of a PCA may differ from 0.3.0's. (#29)
- A scanned `.h5ad` file now has its embeddings and graphs, so a step that would write one of the
  same name needs another: `pca` on a file with `X_pca` takes `into=`, as on a store. (#57)
- `to_anndata()` keeps the name of `pca` next to `X_pca`; it refused the two (`CP-E103`). (#57)
- An `.h5ad` file compressed with an HDF5 filter cytoplex does not read, such as anndata's zstd, is
  `CP-E120` naming the filter and the array; it was `CP-E110` about a folder of plugins. (#70)
- `to_anndata()` and `sink_h5ad()` write the layer in use as `X`. A plan without
  `with_default_layer`, such as `scan(path).normalize_total(1e4, layer="counts").log1p()`,
  gave an object with no `X`; now `log1p` is its `X` and is no longer in `layers`.
  Its name is recorded in `uns["cytoplex_x_layer"]`. (#80)
- **A new store is one `.cpx` file, not a folder.** The file is an uncompressed zip of what the
  folder held, so it can be copied, sent and uploaded like any file, and it is read in place:
  nothing is unpacked. Existing folders are read as before. Code that only passes the path to
  cytoplex needs no change. For a script that looks inside the folder
  (`store / "cells.parquet"`), or deletes it with `shutil.rmtree`, either write with
  `layout="folder"`, or read through `scan()` (`atlas.cells.to_polars()`), or `unpack()` the file
  first. Programs of another make that read the Zarr folder need `layout="folder"` too. See
  [docs/format.md, section 14](docs/format.md#14-a-store-in-one-file). (#75)
- **The second axis is named `features`, not `genes`**, since a store may hold proteins or
  peaks. The old names are gone, with no aliases; results are the same. (#74)

  | Before | Now |
  | --- | --- |
  | `atlas.genes` | `atlas.features` |
  | `atlas.features()`, its column `feature` | `atlas.names()`, its column `name` |
  | `atlas.gene_ids()`, `atlas.count_genes()` | `atlas.feature_ids()`, `atlas.count_features()` |
  | `select_genes`, `with_genes`, `join_genes`, `pull_genes` | `select_features`, `with_features`, `join_features`, `pull_features` |
  | `gene_column` (`gene_col`), `gene_embedding` | `feature_column` (`feature_col`), `feature_embedding` |
  | `feature("log1p:CD3E")` | `col("log1p:CD3E")` |
  | `gene_expression("CD3E", layer="log1p")` | `col("CD3E", layer="log1p")` |
  | `gene_expression("CD3E", by="symbol")` | `col("CD3E", by="symbol")` |
  | `cell_profile("AAAC-1", layer="counts")` | `col("AAAC-1", layer="counts")`, with `axis="features"` in `filter` |
  | `qc.genes_detected()`, `qc.percent_counts_in_top_genes(n)` | `qc.features_detected()`, `qc.percent_counts_in_top_features(n)` |
  | `qc.gene_mean_counts()`, `qc.gene_total_counts()` | `qc.feature_mean_counts()`, `qc.feature_total_counts()` |
  | the parameters `genes=`, `n_genes=`, `gene_ids=` | `features=`, `n_features=`, `feature_ids=` |
  | the column `gene_id`, in tables and results | `feature_id` |

  Names of methods and of biology stay: `highly_variable_genes`, `hvg`, `n_top_genes`,
  `rank_genes_groups`, gene symbols.
- `cytoplex.col(name)` replaces `feature`, `gene_expression` and `cell_profile`. It means a
  cell column, a feature or a component of a cell embedding where one value per cell is
  needed, and a feature column, a cell or a component of a feature embedding where one per
  feature is. `layer=` makes it a value of that layer always. A plan holds no cell IDs, so a
  short name that is no feature column is looked up as a cell when the plan runs. See
  [docs/col_names.md](docs/col_names.md). (#74)
- Format 0.3 stores name the axis `features` too: `features.parquet`, `feature_id`,
  `n_features`. Stores of 0.1 and 0.2 are read under the new names; an own column named
  `feature_id` in one of them is read as `gene_id`. What `provenance()` returns and
  `.recompute()` need from such a store is refused (`CP-E304`, `CP-E303`). (#74)
- The plan JSON has version 2. A plan saved by an older cytoplex is refused with
  `CP-E218`: build it again. (#74)
- A short name, as `select()` and `pull()` take it, also matches a gene symbol
  when it is no cell column or feature ID and exactly one feature has the symbol, so
  `atlas.select("leiden", "X_umap:0", "X_umap:1", "CST3")` works. A feature read without a
  layer uses the default layer, or without one the layer the
  latest `normalize_total`, `log1p` or `scale` wrote, as `pca()` does; until now it was
  `CP-E211`. Each is fixed when the plan is built and shown by `explain()`.
- A sink refuses, with `CP-E118` (`CP-E123` for `.h5ad`), to replace a store that holds the store
  its plan reads, and nothing is written into a store's `modalities/` folder. A layer, embedding or graph named
  `zarr.json` is refused by name (`CP-E102`); before, writing the store failed at the end.
  (#53)
- Every new store has format 0.3. Stores of 0.1 and 0.2 are read as before and never
  rewritten. (#16)
- `aggregate()` leaves out every feature column computed from the cells. New: a column that
  `with_features()` computes in the same plan from a layer, a feature embedding or another such
  column is left out too; until now it was kept, with the values of the cells. Compute it
  again after `aggregate()` for the groups' own. (#16)
- cytoplex installs beside older packages: it needs `numpy>=1.23.2`, `polars>=1.30` and
  `scipy>=1.9.2` instead of 2.2, 1.34 and 1.15. So anndata-rs, which needs `polars<1.32`, fits in
  the same environment. These are the lowest versions the tests pass with, and CI installs exactly
  them. On Polars before 1.32, categorical columns are copied once when a table is handed
  over. (#71)

- `Matrix.to_scipy()` reads a whole layer about twice as fast, as fast as
  `anndata.read_h5ad(path).X` on several cores, from a store, an `.h5ad` file and an AnnData
  `.zarr` folder, and takes 1.0 to 1.6 times the matrix's memory where a store or `.h5ad`
  file took 2.0 to 2.6. `to_dense()` and
  `to_torch()` read the layer the same way. The matrix is the same, bit for bit. See
  [performance.md](performance.md#reading-a-whole-layer-against-anndata-issue-72). (#72)
- `select_features()` with many IDs starts faster: the features table of 2,000 of 60,000 features
  takes 16 ms of CPU instead of 148, one of all 60,000 in another order 0.05 s instead of 4.1 s.

### Fixed

- `estimate()` and `explain()` count every pass over the store that a run makes. A cell filter, a
  gene's column or a gene set score that reads a layer was missed when the output held no layer, so
  `estimate()` said half the passes and bytes, or none; and with one statistics pass before it, such
  as `scale()`, the run read the store twice where the plan holds it in memory.
- A NUL character in the name of a computed column is refused (`CP-E215`). It ended the Python
  process when the column was read. (#37)
- `to_batches()` keeps to the `memory_limit` it accepts, on macOS too. Batches of more cells than a
  cell block (4,096) took more memory with every batch, up to twice the limit; they no longer do. On
  cells with many values smaller batches added up to 1.5 times the limit, because macOS keeps part
  of the memory of each block read: this is counted now, so the smallest limit accepted is higher
  there.
- `select()`, `pull()` and `with_cells()` of an embedding's column, such as `select("X_pca:0")` after
  a `pca()`, no longer hold every scanned layer in memory for a pass that reads none: a peak of
  0.7 GB instead of 2.2 GB on 102,750 cells and 2,000 scaled genes. (#29)
- On Windows, a finished store or `.h5ad` is no longer lost when a virus scanner or indexer
  has the new file open for a moment: cytoplex waits up to 2.5 seconds for it.
- A store that is replaced while an atlas reads it is refused (`CP-E127`), whatever the new one
  holds. A new store with the same schema went unnoticed: one result could hold the cells of the
  old store and the matrix of the new one, or lack entries. `scan()` the path again after
  overwriting it. (#77)
- `aggregate()` on a store that was written and scanned again no longer carries over the
  columns of `highly_variable_genes()`, or those `with_features()` computed from several layers,
  with the values of the cells the groups replace. New stores mark them (`from_cells` in
  `schema.json`); in a store written by an older cytoplex they stay until the step runs again.
  (#16)
- An `AnnData` or `.h5ad` file that `to_anndata(var_names="symbol")` made is read back by
  `from_anndata`, `convert`, `concat` and `scan`, with its original feature IDs. It was refused
  (`CP-E121`). The rule: a text column named `feature_id` in `var`, or `cell_id` in `obs`, holds
  the IDs; an index with a name of its own is kept as a column, one without a name is dropped
  (docs/format.md §5.2). Errors of `from_anndata` name `<AnnData>` and the member instead of a
  temporary file that is gone. (#79)
- `memory_limit` no longer refuses plans with a `pca()` that fit: the PCA's working memory was
  counted at five times what a run lets it reach. For 10,000 cells x 20,000 features, from
  `normalize_total()` to `leiden()` on 2 threads, the least limit accepted falls from 1.4 GB to
  0.7 GB, and `memory_limit="1GB"` works. A larger share of a limit is also used, so limited runs are
  faster (40,000 cells within 2 GB: 8.5 s instead of 13 s, one run each). Results are the same bits. (#69)
- `estimate()` is closer to what a run takes: for the same plans 1.4 to 2.5 times the measured
  peak instead of 1.4 to 3.3 times. Reading a matrix takes less memory too, 802 to 640 MB for
  the `normalize_total()` of those 10,000 cells. (#69)
- A `memory_limit` holds on stores whose cells get denser along the store for
  `highly_variable_genes()`, `sink_zarr()` and small limits on `.h5ad` input too. With a limit of
  455 MB, `flavor="seurat_v3"` added up to 499 MB, now 292; `sink_zarr()` 630 MB with 450, now 320.
  Results are the same bits. (#69)
- `aggregate()` keeps to its `memory_limit` on such stores too. It runs in stages, and what one
  leaves with the system is now counted beside the next, also when a recorded `collect()` is run
  again: a limit of 430 MB was accepted and up to 614 MB added. **Small limits that were accepted
  are now refused** (`CP-E401`): the least one is 748 MB instead of 430 there, and 325 MB
  instead of 130 on pbmc3k. `estimate()` adds the stages up as well. (#69)
- An error found when a `rank_genes_groups()` or `differential_expression()` frame is collected,
  such as a group that does not exist, is cytoplex's own on Polars 1 too (`ResolutionError`,
  `CP-E214`). Polars 1 raised its `ComputeError` with the text of ours. (#71)

## [0.3.0] - 2026-12-21

Store format: writes `format_version` "0.2", reads "0.1", "0.2", as 0.2.1 does. A minor
version because `pca()` uses other genes by default (Changed, below).

### Changed

- `pca()` uses the highly variable genes by default, as scanpy's does: its new default
  `genes="auto"` is `gene_column("highly_variable")` when the plan has that gene column at
  that step, such as after `highly_variable_genes()`, and every gene otherwise. Code that
  ran `pca()` after `highly_variable_genes()` without a gene filter now gets other, faster
  components (10k cells x 20,000 genes: the PCA of 2,000 genes instead of all of them, about
  10 times less work); pass `genes=None` for the PCA of every gene as before. The choice is
  made when the plan is built, so `explain()` and `to_json()` show the genes, and a saved
  plan replays the same genes. (#73)
- `pca()` on the output of a centred `scale()` is much faster and needs less memory: 0.9 s
  instead of 8.2 s on 102,000 cells and 2,000 genes (scanpy: 2.2 s), with a peak of 0.4 GB
  instead of 1.8 GB, and 0.2 s instead of 0.7 s on pbmc3k (scanpy: 0.1 s). On log
  values it is as fast as before or a little faster. Results agree with the exact PCA as before, but the last digits of every
  `pca()` may differ from 0.2.1's, and a UMAP computed from one can then be laid out
  differently. (#29)

### Fixed

- A store that lost a file of a layer's values, such as in an interrupted copy, is refused
  with an error naming the file (`CP-E107`). Its values were read as 0, so sums and every
  later step were silently wrong. Lost files of embeddings and graphs are refused too
  (`CP-E126`) in stores this version writes: they list the blocks left out because all
  their values are 0 (format.md §4.4). Earlier versions read these stores as before; in
  stores they wrote, a lost embedding or graph weight file still reads as 0. (#68)
- `pca()` without `n_components` works on data with fewer than 50 cells or genes, such as
  pseudobulk profiles: it computes one component less than the smaller of the two, as scanpy
  does. It was refused (`CP-E215`). `explain()` now says `n_components=auto` for the default.
  cytoplex 0.2.1 refuses a saved plan that leaves the number out (`CP-E217`). (#66)
- `aggregate()` leaves out the gene columns of a `highly_variable_genes()` step of the same
  plan, also one before a `collect()` in the same session: they describe the cells the groups
  replace. They were carried over with the cells' values. A store scanned later does not mark
  these columns yet, so there they are still carried over; run `highly_variable_genes()`
  again on the groups. (part of #16)
- `convert` reads `filtered_barcodes` of a 10x probe matrix (`raw_probe_bc_matrix.h5`), whether
  Cell Ranger called each barcode a cell, into a Boolean cell column. It was dropped. (#67)

## [0.2.1] - 2026-12-19

Store format: writes `format_version` "0.2", reads "0.1", "0.2", as 0.2.0 does. A PCA's embedding
may now hold its variances too (format.md §6).

### Added

- `Embedding.variance_ratio()` gives the variance and variance ratio of each component of a
  `pca`, for an elbow plot. Stores keep them with the embedding; cytoplex 0.2.0 reads such
  stores and leaves the values out. Stores saved before have none. (#47)
- `convert`, `scan` (for `.h5ad` files) and `from_anndata` take `raw_layer=`, the layer name of
  `raw.X`. CELLxGENE files keep the counts there: `layer="lognorm", raw_layer="counts"`. A
  `raw` with other genes than `X`, or in another order, is refused (`CP-E120`). cytoplex 0.2.0
  refuses a saved plan that scans a file with it (`CP-E217`). (#34)
- `convert`, `scan` (for `.h5ad` files), `from_anndata` and `concat` take `symbol=`, the gene
  column that holds the gene symbols, such as `symbol="feature_name"` for CELLxGENE files. A
  copy of it becomes the `symbol` column, so `by="symbol"` works. cytoplex 0.2.0 refuses a
  saved plan that scans a file with it (`CP-E217`). (#32)
- `Atlas.default_layer`, the name of the layer `with_default_layer` set or `None`, also the
  key `default_layer` of `schema()`. (#48)

### Fixed

- `pull_genes`, gene values in `select`, `pull` and cell filters, and `select_genes` read only
  the gene blocks of a stored layer that hold those genes, not the whole layer. Layers computed
  in the plan, and `.h5ad` files, are still read whole. (#35)
- A text column with a different value in every cell (`observation_joinid` in CELLxGENE
  files) no longer makes a store's cell table, and the time to read it, grow with the square
  of the number of cells. Reading one at 400,000 cells takes 0.1 s instead of 5.8 s, and
  0.6 s from a store written before; `pull` of the column no longer takes longer still. The
  file is still format 0.2 and reads in cytoplex 0.1.0 and 0.2.0. (#33)
- Runs that return no cell columns, such as `genes.to_polars()` after `with_genes` or
  `select_genes(...).layer(...).to_scipy()`, no longer read all of them. (#49)

## [0.2.0] - 2026-12-18

Store format: writes `format_version` "0.2", reads "0.1", "0.2", as 0.1.0 does.

### Known issue

- `aggregate()` carries stored `highly_variable_genes()` columns over to its output, where
  they still describe the cells and not the groups. Run `highly_variable_genes()` again on
  the groups. (#16)

### Added

- `Matrix.to_batches(n_cells=...)` returns an iterator over the cells of a layer, as SciPy CSR
  matrices of `n_cells` cells that stack to `to_scipy()`, so a custom statistic or a training
  loop needs memory for one batch instead of the matrix. A plan with steps is first run into a
  temporary store, which needs disk space for the layer. (#22)
- `Atlas.pipe(function, *args, **kwargs)` calls `function(atlas, *args, **kwargs)` and returns
  its result, so a function from another package fits in a method chain. It adds no step to
  the plan. (#23)
- `cytoplex.from_anndata(adata, "store.cpx")` writes an `AnnData` that is in memory to a new
  store and returns `scan` of it, with `convert`'s `layer=`, `on_duplicate_ids=` and
  `overwrite=`. It imports what `convert` imports (`X`, `layers`, `obs`, `var`) and goes through
  a temporary `.h5ad` file, so it needs disk space for one more copy. (#24)
- `cytoplex.Atlas`, the type `cytoplex.scan` returns, for annotations
  (`data: AnnData | Atlas`) and `isinstance`. It still cannot be constructed directly.
- `cytoplex.scan` takes an `.h5ad` file and reads it in place, without a conversion, with
  the results of the store `convert` writes. `layer=` and `on_duplicate_ids=` are
  `convert`'s, for `.h5ad` files only. Matrices stored by gene (`csc_matrix`) still need
  `convert`. The plan remembers the file's length and modification time, and a run on a
  file edited or replaced since the scan is refused (`CP-E127`). cytoplex 0.1.0 refuses a
  saved plan that scans an `.h5ad` file (`CP-E217`), and cannot give the `provenance()` of a store written from one (`CP-E304`); it reads
  such a store, and every plan on a store, as before.
- `cytoplex.convert` reads 10x probe matrices (`raw_probe_bc_matrix.h5`): the probe is
  `gene_id`, and the file's own gene ID column is stored as `probe_gene_id`. Extra feature
  columns of a 10x `.h5` keep their type (boolean, integer, float).
- `cytoplex.convert` reads boolean matrices, as `uint32` 0 and 1.
- `Atlas.join_cells(frame, on=...)` and `Atlas.join_genes(frame, on=...)` add the columns of
  a Polars frame (cell type labels, doublet scores, gene annotations) to the cell or gene
  table, matched by ID: a left join, so a cell that is not in the frame gets null. A column
  of the same name is replaced, and a frame none of whose IDs the store has is refused
  (`CP-E215`). The plan holds the frame, so `provenance()` replays it. cytoplex 0.1.0 refuses
  a saved plan with such a step (`CP-E217`), and cannot give the `provenance()` of a store
  written by one (`CP-E304`); it reads the store's data as before. (#21)

### Changed

- `select`, `pull`, `pull_genes` and other runs read only the cell columns their steps
  use. On 200,000 cells with one text value per cell, `select` takes 26 ms instead of
  793 ms. A column a run does not read is no longer checked by it.
- `==` and `!=` between categorical columns with different categories compare by label. An
  ordering (`<`, `<=`, `>`, `>=`) against a label the column does not have, or between
  ordered columns with different categories, is `CP-E205` naming the column and the label
  instead of `CP-E113`.
- `aggregate` leaves out stored gene columns that `with_genes` derived from the cells the
  groups replace.
- The message of `CP-E127` names the path alone, since it can be a store or a file.
- The text columns a plan computes (`leiden`, `louvain` and `metacells` labels, and copies
  of `cell_id` or `gene_id`) cannot be ordered with `<`, `<=`, `>` or `>=` any more:
  `CP-E205` when the plan is built. Before, such a plan ran, and was refused only after
  `collect()`. Select clusters with `==`. A saved plan that orders one no longer loads, and
  `provenance()` and `.recompute()` cannot use such a plan recorded in a store; the store's
  data reads as before. (#4)
- `schema()` calls cluster and metacell labels `Enum` before the plan runs, as after it
  (was `String`), without `n_categories`, which only the run finds. `pull` and `select` of
  such labels when no cell is left give an `Enum` without categories (was `String`). (#4)
- `pca` gives other numbers, and so do the steps built on it (`neighbors`, `leiden`,
  `umap`): see Fixed. On scaled data it takes longer than before. `explain()` shows its
  passes as an upper limit (`passes<=32`, and `stops_early` in `format="json"`), and
  `estimate()` counts that limit, so a small `memory_limit` that fitted before can now be
  refused, or make the plan stream its input. (#1)
- `memory_limit` now bounds what a call adds to the process's memory: its peak resident
  memory during the call minus what the process held when the call began. Before, it covered
  only part of a run, and a call could take several times the limit. The result a call
  returns (`to_anndata()`, `to_scipy()`, `pull()`, ...) and the files it writes are counted
  too, so a limit that was accepted before can now be refused with `CP-E401`, before the
  matrix is read; the error says what the call needs. See
  [Memory limits](docs/guide/getting-started.md#memory-limits). (#2)
- `estimate()`: `peak_memory` is what `collect()` and `sink_zarr()` add to the process, the
  store writer and the memory allocator's share included, so it is higher than before. The
  new key `result_memory` is the most `to_anndata()` takes to return the output. (#2)

### Fixed

- A run with a `memory_limit` stays within it, whatever the terminal, the number of threads
  and how unevenly the store is filled, embeddings and graphs included. (#2)
- A step after `aggregate()` that asks for a GPU this machine does not have raises `CP-E504`
  before anything is read, not after the steps before the `aggregate()` have run. (#30)
- `aggregate()` keeps to the `memory_limit` too, and checks the steps after it before anything
  runs when the number of groups has a known bound. `explain()` and `estimate()` now take that
  bound from a categorical column's categories. (#2)
- Writing a store takes less memory: the writer holds the entries of one group of 4,096 cells
  and one shard per layer, not several copies of them. The files are the same, byte for
  byte. (#2)
- A store written after `aggregate()` records the whole plan that made it, from the store
  or file you scanned, so `provenance()` gives a plan that runs, and identical runs write
  the same `provenance.json`. Before, it recorded only the steps after the aggregate, over
  a temporary store that no longer existed. Stores written by 0.1.0 keep that partial
  record: their `.recompute()` works, their `provenance()` cannot run. (#3)
- A store written after `collect()` records every step that made it, the ones before the
  `collect()` too, so `provenance()` gives a plan that runs and writes the same store again.
  Before, it recorded only the steps after the `collect()`, over a temporary store that no
  longer existed. `.recompute()` now also works on such a store for a column computed before
  the `collect()`. The record has a new `collect` step ([docs/format.md](docs/format.md)
  section 9): cytoplex 0.1.0 reads the data of these stores, but their `provenance()` raises
  `CP-E304` there and their `.recompute()` `CP-E303`. Stores written by 0.1.0 keep their
  partial record. (#26)
- `pca` runs until its components have settled (every residual at most 1e-4 of the
  component's variance, at most 32 passes) instead of a fixed 11 passes. On scaled data,
  and on log data over every gene, its last components were wrong: 50 components of
  pbmc3k's scaled variable genes shared 95% of each cell's neighbours with the exact PCA,
  and now share over 99.9%. A PCA that has not settled at the last pass gives its result
  with a `UserWarning`. (#1)
- The last `on(device=...)` of a plan decides for every step around an `aggregate()`, as
  `explain()` shows. Before, the steps after the aggregate ignored an `on()` before it and
  ran on the CPU, and the steps before it ignored one after it. A plan that asks for a GPU
  this way now runs on it, or raises `CP-E504` where there is none. (#27)
- `cells.lazy()` and `genes.lazy()` of a scanned store or a collected `Atlas` read only the
  columns the query on the lazy frame uses, so a text column with a value per cell no longer
  slows down a `.select(...)` without it. The columns are now read when the lazy frame is
  collected, from the store: if the store was replaced since the scan, that raises
  `CP-E127`, and the store must still be there. Such a lazy frame cannot be serialized or
  pickled; `to_polars().lazy()` gives one that holds the data, as before. (#18)
- After `collect()` or `aggregate()`, `sink_zarr` and `sink_h5ad` refuse to write over the
  store or `.h5ad` file the chain started from, or inside that store, with `overwrite=True`
  too (`CP-E118`, for `sink_h5ad` `CP-E123`), as they do without those steps. Before, the
  original data was replaced. After `aggregate()`, a target that exists is now refused
  before anything runs. (#31)
- The store format page shows a column's lineage node as stores hold it: `"3"`, not `"n3"`.
  (#28)
- Writing an `.h5ad` file (`sink_h5ad`) works on Windows. In 0.1.0 it always ended in
  `CP-E110`, "access denied". (#25)
- `rank_genes_groups` with an unknown label in `groups` or `reference` lists the column's
  groups in its hint (the first 5), not only those asked for. With `groups` given, a
  column without any label is `CP-E215`, as without it. (#17)
- `harmony_integrate` no longer loops forever with as many clusters as cells.
- `scale` gives 0, not `NaN` or a tiny deviation's values, for a gene with one value in
  every cell (a deviation from scanpy, `deviations.md`).
- `select`, `pull` and `peek` keep an `Enum` column's type when the plan keeps no cells.
- A stored graph whose offsets pass its edges is `CP-E126`, not a panic.
- `metadata()` of a store whose `provenance.json` is not JSON is `CP-E304`, and
  `percent_counts_in_top_genes(n)` with `n` outside 64 bits is `CP-E215`; both raised a
  plain Python error.

## [0.1.0] - 2026-12-11

The first release, 0.1.0. Store format: writes `format_version` "0.2", reads "0.1", "0.2".
Wheels: abi3 for CPython 3.10 and later on Linux (x86_64, aarch64), macOS (x86_64,
arm64) and Windows (x86_64, ARM64); the GPU features are not in the wheels.

### Added

- Storage: the tiled sparse store format v0 (`docs/format.md`), a streaming writer,
  importers for `.h5ad`, 10x `.h5` and Matrix Market (`cytoplex.convert`), `.h5ad`
  export (`sink_h5ad`), and `cytoplex.concat` for samples. The Rust reader also reads
  stores over S3, GCS and HTTP; `cytoplex.scan` does not take URLs yet.
- Store format 0.2: a layer's gene indices are stored as 16-bit integers when the gene
  blocks are at most 65,536 wide. Reads decode faster and stores are smaller. Stores of
  format 0.1 still read. Tile defaults (4,096 cells x 1,024 genes) were benchmarked
  and kept (`docs/format.md` §4.1, §11.1).
- A lazy plan: `cytoplex.scan` returns an `Atlas` whose chained methods build a typed,
  validated plan; `explain()`, `estimate()`, `schema()`, `peek()` and `features()`
  inspect it without reading the matrix; plans round-trip as JSON (`to_json`,
  `from_json`, `validate_plan`, `plan_json_schema`).
- Short aliases of the most-typed names: `cytoplex.cell_col` and `cytoplex.gene_col` for
  `cell_column` and `gene_column` (as Polars' `pl.col`), `Atlas.hvg` for
  `highly_variable_genes` and `Atlas.agg` for `aggregate`. Each is a thin delegate
  with the original's signature; `explain()`, plan JSON, `repr` and errors show the
  full name.
- A streaming CPU executor with a memory limit, deterministic reductions at any
  thread count, progress, and Ctrl-C.
- Analysis: QC metrics per cell and per gene, `normalize_total`, `log1p`,
  `highly_variable_genes`, `scale`, PCA (on a gene subset too), exact and
  approximate neighbours, connectivities, Leiden and Louvain, UMAP,
  `rank_genes_groups`, Scrublet, and `with_embedding` for scvi-tools and Harmony
  outputs. Results match scanpy on the reference fixtures within
  `tests/parity/tolerances.toml`; the differences are in `deviations.md`.
- Native Harmony batch integration, `harmony_integrate(key, embedding)` (task 6.21):
  harmonypy 2.1's algorithm with its defaults, no extra package; the same corrected
  embedding as harmonypy's macOS wheels to float32 rounding, the same bits at any
  thread count.
- QC outliers by MADs: `qc.is_outlier(expr, n_mads, by=, side=, constant=)` flags
  cells against the median and MAD of a metric, per sample with `by` (scater's
  `isOutlier` with `constant=1.4826`, the best-practices book's with the default 1), and
  `qc.percent_counts_in_top_genes(n)` matches scanpy's `pct_counts_in_top_N_genes`.
- Pseudobulk differential expression: `aggregate` takes a list of `by` columns (sample
  x cell type, groups named as scanpy's; two groups with one name raise `CP-E130`), and
  `Atlas.differential_expression(condition, method="deseq2", test=, reference=)` runs
  edgeR's `filterByExpr` and DESeq2's negative-binomial Wald test as PyDESeq2 0.7 does,
  returning a lazy Polars frame of fold changes and p-values (`CP-E129` when the
  samples cannot be fitted).
- Data hand-off: Polars frames, NumPy arrays, SciPy matrices, `to_anndata`, and
  DLPack (`to_torch`, `__dlpack__`), each docstring stating its copies.
- Coded errors (`CP-Exxx`, `docs/errors.md`) with a fix and close-match suggestions;
  provenance in every store; `llms.txt` for agents; typed stubs.
- GPU placement rules and kernels behind the opt-in `wgpu` and `cuda` features
  (build from source to use them).
