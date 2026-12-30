# Feature gaps against the single-cell best practices book

Dec 1, 2026. Research only: what cytoplex lacks compared with the methods that
[Single-cell best practices](https://www.sc-best-practices.org/) (Heumos et al.)
recommends or demonstrates. Every row links the book page it comes from. Wording is
ours; the book is summarized, not quoted.

**Status** uses cytoplex's own documents (`llms.txt`, `_cytoplex.pyi`, `docs/`, both plan
files, `deviations.md`) as of commit `514becb`:

- **present**: a cytoplex API does it (named in the cell);
- **partial**: cytoplex does part of it, or does it only through a hand-off (6.11's
  `to_anndata` / `with_embedding` interop), or the user must write it by hand;
- **planned**: an open plan task covers it (none of the gaps below has one: the open
  tasks are all speed, GPU or release work);
- **missing**: nothing in cytoplex.

**Significance /10** is how much cytoplex's users (people moving from scanpy or Seurat, and
atlas-scale analyses on a laptop) would miss it: 9-10 core and in most analyses, 6-8
common, 3-5 niche or specialist, 1-2 rare.

## 1. Gaps by significance

Missing and partial features, highest first. Rows rated 7 or more carry a suggested plan
task; the IDs are proposals for the maestro (next free numbers in workstream 6).

| # | feature | status | sig. | suggested plan task |
| --- | --- | --- | --- | --- |
| 1 | Pseudobulk differential expression (PyDESeq2 / edgeR on sample x cell-type sums) | present (`aggregate` over several columns, with cell counts; `differential_expression`, DESeq2's test with edgeR's `filterByExpr`; task 6.20) | 9 | **6.20 Pseudobulk DE.** `aggregate` over several `by` columns (sample x cell type) with a cell count per group and edgeR-style `filter_by_expr`; then either a native negative-binomial GLM with Wald tests (DESeq2 method, parity with PyDESeq2) or a documented hand-off to PyDESeq2. The sums stream; the fit is on a small matrix. |
| 2 | Batch integration of the embedding (Harmony, scVI, scANVI, Scanorama) | Harmony native (6.21: `harmony_integrate`, harmonypy's results); scVI and scANVI through interop (6.11) | 9 | **6.21 Native Harmony** (done). Harmony on a cytoplex PCA embedding (cells x 50, fits in memory at 1M cells), parity with harmonypy, so the default integration needs no extra package; scVI/scANVI stay interop. |
| 3 | MAD-based outlier QC (counts, genes, top-20 share, mito) | partial (QC columns via `cytoplex.qc.*`; thresholds computed by hand in Polars, then `filter`) | 8 | **6.22 Outlier QC.** A cell expression such as `qc.is_outlier(expr, n_mads=5, by="sample")` (median and MAD over cells, per sample), plus `pct_counts_in_top_N_genes` (deviations.md row "QC outputs not provided"). |
| 4 | Analytic Pearson residuals (normalization and HVG flavor) | `flavor="pearson_residuals"` and `normalize_pearson_residuals` (issue #40) | 7 | **6.23 Pearson residuals.** `normalize_pearson_residuals(theta, clip)` as a lazy per-block map from gene and cell totals (two statistics passes), and `highly_variable_genes(flavor="pearson_residuals")`; parity with `sc.experimental.pp`. |
| 5 | Deviance-based feature selection (scry) | missing | 7 | **6.24 Deviance gene selection.** `highly_variable_genes(flavor="deviance")` (binomial deviance per gene on counts, optional `batch_key`), parity with scry's `devianceFeatureSelection`. One streamed pass. |
| 6 | Ambient RNA removal (SoupX) | `ambient_profile` and `remove_ambient` (issue #39) | 7 | **6.25 Ambient RNA.** Import the raw (unfiltered) 10x matrix as a second source, estimate the soup profile from empty droplets, correct counts per cluster (SoupX method), parity with SoupX on a fixture. Soup sum and correction both stream. |
| 8 | Automated annotation with a pretrained classifier (CellTypist) | `annotate_cell_types` (issue #38) | 7 | **6.27 CellTypist models.** Apply a CellTypist logistic-regression model (its JSON/pkl weights) as a per-cell streamed score with majority voting over clusters; parity with `celltypist.annotate`. |
| 7 | Gene set and TF activity scoring (decoupler ULM / AUCell, PROGENy, CollecTRI; `score_genes`) | `score_genes` and `score_gene_sets` (`ulm`, `aucell`; issue #37), `score_genes_cell_cycle` (issue #83) | 7 | **6.26 Gene set scores.** A per-cell scoring step for a weighted gene set network (ULM, then AUCell), taking the network as a Polars frame (user supplies CollecTRI, PROGENy or MSigDB from decoupler); parity with decoupler. |
| 9 | Marker-gene helpers (`pts` fractions, `filter_rank_genes_groups`) | partial (`rank_genes_groups` t-test and Wilcoxon, with `pts`; no filter helper) | 6 | |
| 10 | Doublet detection by scDblFinder | partial (`scrublet` present) | 6 | |
| 11 | scran pooling size factors | missing | 6 | |
| 12 | Integration metrics (scIB / scib-metrics) | missing | 6 | |
| 13 | Diffusion map and diffusion pseudotime | present (`diffmap`, `dpt`, #41; genes along the pseudotime with `differential_expression_along`, #91); no branchings | 6 | |
| 14 | Compositional analysis (scCODA, tascCODA, Milo) | partial (`differential_abundance`, the shares of groups per sample as speckle's propeller, issue #93; no scCODA, tascCODA or Milo) | 6 | |
| 15 | Reference mapping (scArches / scVI query, label transfer) | label transfer in the reference's PCA: `transfer_labels` (issue #88); scArches and scVI queries through interop (6.11) | 6 | |
| 16 | Multiple modalities in one store (CITE-seq ADT, Multiome) | partial (10x import keeps antibody features as genes; `modality()` handle exists, but format v0 reserves `modalities` and writes none) | 6 | |
| 17 | t-SNE | present (`tsne`, #43) | 5 | |
| 18 | PAGA | present (`paga`, #44); no RNA velocity, no start for `umap` | 5 | |
| 19 | Sub-clustering (`restrict_to`) | present (`leiden(restrict_to=)`, #84) | 5 | |
| 20 | BBKNN (batch-balanced kNN graph) | missing | 5 | |
| 21 | RNA velocity (scVelo) | partial (`velocity_moments` and `velocity`, the steady-state model, #90; no stochastic or dynamical model, velocity graph or projection) | 5 | |
| 22 | Cell-cell communication (LIANA, CellPhoneDB) | partial (`aggregate(how="mean")` gives cluster means; no fractions or LR scoring) | 5 | |
| 23 | CLR / dsb protein normalization | present (`normalize_clr`, `dsb_background` and `normalize_dsb`; issues #60, #61) | 5 | |
| 24 | Weighted nearest neighbours (WNN) | present (`weighted_neighbors`, two modalities; issue #62) | 5 | |
| 25 | MuData import and export | have: `convert` reads `.h5mu` (issue #58), `sink_h5mu` writes it (issue #59) | 5 | |
| 26 | Spatial graph and statistics (squidpy neighbours, nhood enrichment, Moran's I) | partial (coordinates in with `with_embedding`, kNN graph via `neighbors("spatial")`; no statistics) | 4 | |
| 27 | Perturbation analysis (guide assignment, Mixscape, E-distance) | missing | 4 | |
| 28 | Empty droplet detection (emptyDrops) | missing | 4 | |
| 29 | Palantir pseudotime and fate probabilities | missing (interop) | 4 | |
| 30 | CellRank | missing (interop) | 4 | |
| 31 | totalVI, MultiVI, GLUE, MOFA+ | missing (interop) | 3-4 | |
| 32 | ATAC stack (fragments, TSS enrichment, tile matrix, spectral embedding, peaks, motifs) | missing (interop, SnapATAC2) | 3 | |
| 33 | Spatial domains, SVGs, deconvolution, imputation (SpaGCN, SpatialDE, cell2location, Tangram) | missing (interop) | 3 | |
| 34 | Dendrogram of groups | missing | 3 | |
| 35 | Immune repertoire (scirpy) | missing (interop) | 2 | |
| 36 | Lineage tracing trees (Cassiopeia) | missing (interop) | 2 | |
| 37 | Bulk deconvolution (MuSiC) | missing (interop) | 2 | |
| 38 | Cell-level mixed models (MAST, glmmTMB) | missing | 2 | |
| 39 | Regressing out cell columns (`regress_out`) | present (`regress_out`, issue #87) | 4 | |

## 2. Native or interop?

cytoplex's strength is one or two streamed passes over a matrix that need not fit in
memory, with a small state per gene or per cell. Gaps whose heavy part has that shape
fit cytoplex natively, and atlas users gain most from them:

- **Fits the streaming design well:** Pearson residuals (gene and cell totals, then a
  per-block map), deviance selection (one pass per gene), outlier QC (medians over a
  per-cell column), ambient RNA (a summed soup profile, then a per-block correction),
  gene set and TF scores and CellTypist (a per-cell weighted sum against a small
  network), pseudobulk sums (`aggregate` already streams), scran size factors (pooled
  sums), CLR (per-cell geometric mean), and t-SNE, diffusion maps, PAGA, Harmony,
  BBKNN and WNN, which work on an embedding or a graph that already fits in memory
  at 1M cells.
- **Better served by interop** (hand an `AnnData` from `to_anndata`, or an embedding
  through DLPack, and take results back with `with_embedding`): the deep generative
  models (scVI, scANVI, totalVI, MultiVI, GLUE, scArches), probabilistic models with
  their own inference (scCODA, Milo's GLM, cell2location, Tangram, scVelo's dynamical
  model, CellRank, Palantir), and whole other assays with their own file types (ATAC
  fragments in SnapATAC2, immune receptors in scirpy, lineage trees in Cassiopeia,
  SpatialData folders). The pseudobulk GLM is small enough to hand to PyDESeq2 once
  cytoplex has produced the sums. What these hand-offs need from cytoplex is MuData export and
  modalities in the store (row 16 and 25), so a multimodal atlas can leave cytoplex in one
  piece.

## 3. Tables by chapter

Each table lists every tool the chapter recommends or demonstrates (tools only named in
passing are left out unless the chapter recommends them). Ecosystem: Py = Python, R = R.

### 3.1 Data, interoperability and GPU

| feature | origin (package) | ecosystem | purpose | cytoplex status | sig. |
| --- | --- | --- | --- | --- | --- |
| [AnnData container and `.h5ad` I/O](https://www.sc-best-practices.org/introduction/fundamental-data-structures-and-frameworks) | anndata | Py | annotated matrix with cell and gene tables, read and written as `.h5ad` | present (`convert` from `.h5ad`, 10x, Matrix Market; `sink_h5ad`; `to_anndata`) | 10 |
| [Backed / out-of-core reads](https://www.sc-best-practices.org/introduction/rapids-singlecell) | anndata, dask | Py | work on data bigger than memory | present (the design: lazy plans over a tiled Zarr store, `memory_limit`) | 9 |
| [h5ad route to R (zellkonverter, SeuratDisk, sceasy)](https://www.sc-best-practices.org/introduction/interoperability) | zellkonverter, SeuratDisk, sceasy | R | move AnnData into SingleCellExperiment or Seurat | present (through `sink_h5ad`, then those tools) | 6 |
| [In-memory R bridge (rpy2, anndata2ri)](https://www.sc-best-practices.org/introduction/interoperability) | rpy2, anndata2ri | Py | call R methods on an AnnData without a file | partial (`to_anndata`, then anndata2ri) | 4 |
| [MuData (`.h5mu`)](https://www.sc-best-practices.org/introduction/interoperability) | mudata, muon | Py | one container for several modalities | have (`convert`, `sink_h5mu`; issues #58, #59) | 5 |
| [GPU port of scanpy (rapids-singlecell)](https://www.sc-best-practices.org/introduction/rapids-singlecell) | rapids-singlecell | Py | QC, HVG, PCA, neighbours, UMAP, Leiden on a GPU | present (`on(device=...)`: Metal and wgpu, CUDA kernels; 9.x) | 6 |

### 3.2 Raw data and quality control

| feature | origin (package) | ecosystem | purpose | cytoplex status | sig. |
| --- | --- | --- | --- | --- | --- |
| [Read-level QC and alignment (FastQC, Cell Ranger, STARsolo, alevin-fry, kallisto-bustools)](https://www.sc-best-practices.org/introduction/raw-data-processing) | various | other | turn FASTQ files into a count matrix | missing (out of scope: cytoplex starts from the matrix; 10x `.h5` import present) | 2 |
| [Empty droplet detection](https://www.sc-best-practices.org/introduction/raw-data-processing) | DropletUtils (emptyDrops) | R | tell cell barcodes from empty ones | missing | 4 |
| [Per-cell QC metrics (`calculate_qc_metrics`)](https://www.sc-best-practices.org/preprocessing-visualization/quality-control) | scanpy | Py | counts, genes, mito/ribo/hb percentages per cell | present (`cytoplex.qc.total_counts`, `features_detected`, `percent_counts_in`, with `with_cells`) | 10 |
| [Top-20 genes share (`percent_top`)](https://www.sc-best-practices.org/preprocessing-visualization/quality-control) | scanpy | Py | share of counts in the most expressed genes, an outlier signal | missing (deviations.md "QC outputs not provided") | 5 |
| [MAD outlier filtering](https://www.sc-best-practices.org/preprocessing-visualization/quality-control) | scipy (book's own helper) | Py | drop cells several MADs from the median, per QC metric | partial (pull the columns, compute in Polars, `filter`) | 8 |
| [Gene filter by detected cells](https://www.sc-best-practices.org/preprocessing-visualization/quality-control) | scanpy (`filter_genes`) | Py | drop genes seen in too few cells | present (`filter(qc.cells_detected() >= n)`, 6.13) | 8 |
| [Ambient RNA correction (SoupX)](https://www.sc-best-practices.org/preprocessing-visualization/quality-control) | SoupX | R | estimate the soup from empty droplets and subtract it | present (`ambient_profile`, `remove_ambient`) | 7 |
| [Doublet detection (scDblFinder)](https://www.sc-best-practices.org/preprocessing-visualization/quality-control) | scDblFinder | R | simulated doublets scored by neighbourhood; the book's choice | partial (`scrublet`, same idea, scanpy's method) | 6 |
| Random subsets (`pp.sample`, `pp.downsample_counts`) | scanpy | Py | as many cells of each type, or as many counts in each cell | present (`sample`, `downsample_counts`; issue #86) | 5 |
| [Doublets by co-expressed exclusive markers (ADT)](https://www.sc-best-practices.org/surface-protein/doublet-detection) | book's own rule | Py | flag cells positive for two lineages | present (a `filter` on `col(...)` thresholds) | 3 |

### 3.3 Normalization, feature selection, dimensionality reduction

| feature | origin (package) | ecosystem | purpose | cytoplex status | sig. |
| --- | --- | --- | --- | --- | --- |
| [Shifted logarithm](https://www.sc-best-practices.org/preprocessing-visualization/normalization) | scanpy (`normalize_total`, `log1p`) | Py | depth scaling then log, default for PCA and DE | present (`normalize_total`, `log1p`) | 10 |
| [scran pooling size factors](https://www.sc-best-practices.org/preprocessing-visualization/normalization) | scran | R | size factors from pooled cells, good for batch work | missing | 6 |
| [Analytic Pearson residuals](https://www.sc-best-practices.org/preprocessing-visualization/normalization) | scanpy (`experimental.pp`) | Py | residuals of a negative-binomial null; good for HVG and rare types | `flavor="pearson_residuals"` and `normalize_pearson_residuals` (issue #40) | 7 |
| [Deviance feature selection](https://www.sc-best-practices.org/preprocessing-visualization/feature-selection) | scry | R | rank genes by binomial deviance on counts; the book's default | missing | 7 |
| [Dispersion HVG (`highly_variable_genes`)](https://www.sc-best-practices.org/preprocessing-visualization/feature-selection) | scanpy | Py | classic variable genes, also batch-aware | present (`highly_variable_genes`, `seurat`/`cell_ranger`/`seurat_v3`, `batch_key`) | 9 |
| [PCA](https://www.sc-best-practices.org/preprocessing-visualization/dimensionality-reduction) | scanpy | Py | linear embedding on selected genes | present (`pca(features=...)`) | 10 |
| [t-SNE](https://www.sc-best-practices.org/preprocessing-visualization/dimensionality-reduction) | scanpy (`tl.tsne`) | Py | 2D layout initialised from PCA | present (`tsne`) | 5 |
| [UMAP](https://www.sc-best-practices.org/preprocessing-visualization/dimensionality-reduction) | scanpy, umap-learn | Py | 2D layout from the kNN graph | present (`umap`) | 10 |

### 3.4 Clustering, annotation, integration

| feature | origin (package) | ecosystem | purpose | cytoplex status | sig. |
| --- | --- | --- | --- | --- | --- |
| [kNN graph](https://www.sc-best-practices.org/cellular-structure/clustering) | scanpy (`pp.neighbors`) | Py | graph on PCs for clustering and UMAP | present (`neighbors`, exact or approximate) | 10 |
| [Leiden at several resolutions](https://www.sc-best-practices.org/cellular-structure/clustering) | scanpy, igraph | Py | community detection; keep several resolutions | present (`leiden(resolution=, into=)`) | 10 |
| [Louvain](https://www.sc-best-practices.org/cellular-structure/clustering) | scanpy | Py | older clustering, superseded by Leiden | present (`louvain`) | 3 |
| [Sub-clustering](https://www.sc-best-practices.org/cellular-structure/clustering) | scanpy (`restrict_to`) | Py | re-cluster one cluster | present (`leiden(restrict_to=)`, #84) | 5 |
| [Cluster markers (`rank_genes_groups`, Wilcoxon)](https://www.sc-best-practices.org/cellular-structure/annotation) | scanpy | Py | genes that set a cluster apart | present (`rank_genes_groups`, t-test and Wilcoxon) | 9 |
| [Marker filtering and fractions (`filter_rank_genes_groups`, `pts`)](https://www.sc-best-practices.org/cellular-structure/annotation) | scanpy | Py | keep markers expressed in the group and rare outside it | partial (`rank_genes_groups(pts=True)`, then a Polars `filter`) | 6 |
| [Dendrogram of groups](https://www.sc-best-practices.org/cellular-structure/annotation) | scanpy (`tl.dendrogram`) | Py | order clusters by similarity, check labels | missing | 3 |
| [Marker dotplot and UMAP colouring](https://www.sc-best-practices.org/cellular-structure/annotation) | scanpy plotting | Py | manual annotation by markers | present (through cellestial, `docs/plotting.md`, 7.8) | 8 |
| [CellTypist](https://www.sc-best-practices.org/cellular-structure/annotation) | celltypist | Py | pretrained logistic-regression labels with majority voting | present (`annotate_cell_types`) | 7 |
| [Reference mapping (scArches / scVI query, CellMapper)](https://www.sc-best-practices.org/cellular-structure/annotation) | scvi-tools, cellmapper | Py | map a query onto a labelled reference | partial (`transfer_labels` in the reference's PCA, as scanpy's `ingest`, issue #88; the models through interop, 6.11) | 6 |
| [scVI](https://www.sc-best-practices.org/cellular-structure/integration) | scvi-tools | Py | VAE latent space corrected for batch | partial (interop: `to_anndata`, result back with `with_embedding`; tested in 6.11) | 8 |
| [scANVI](https://www.sc-best-practices.org/cellular-structure/integration) | scvi-tools | Py | scVI using known labels | partial (interop, as scVI) | 6 |
| [Harmony](https://www.sc-best-practices.org/cellular-structure/integration) | harmonypy / harmony | Py, R | linear correction of the PCA embedding; good on simple tasks | partial (interop, tested in 6.11) | 9 |
| [Scanorama](https://www.sc-best-practices.org/cellular-structure/integration) | scanorama | Py | panoramic stitching of batches; strong on complex tasks | partial (any embedding imports with `with_embedding`) | 5 |
| [BBKNN](https://www.sc-best-practices.org/cellular-structure/integration) | bbknn | Py | kNN graph balanced across batches | missing | 5 |
| [Seurat anchor integration](https://www.sc-best-practices.org/cellular-structure/integration) | Seurat | R | anchors between batches, corrected expression out | partial (`sink_h5ad` to R, no way back for a corrected matrix except a new import) | 4 |
| [Integration metrics (scIB)](https://www.sc-best-practices.org/cellular-structure/integration) | scib, scib-metrics | Py | score batch removal and biology kept | missing | 6 |

### 3.5 Trajectories

| feature | origin (package) | ecosystem | purpose | cytoplex status | sig. |
| --- | --- | --- | --- | --- | --- |
| [Diffusion map and DPT](https://www.sc-best-practices.org/trajectories/pseudotemporal) | scanpy (`tl.diffmap`, `tl.dpt`) | Py | pseudotime from diffusion components | present (`diffmap`, `dpt`); no branchings | 6 |
| [Palantir](https://www.sc-best-practices.org/trajectories/pseudotemporal) | palantir | Py | pseudotime and fate probabilities; the book's pick | missing (interop) | 4 |
| [PAGA](https://www.sc-best-practices.org/trajectories/pseudotemporal) | scanpy (`tl.paga`) | Py | coarse graph of cluster connectivity | present (`paga`) | 5 |
| [RNA velocity (scVelo)](https://www.sc-best-practices.org/trajectories/rna-velocity) | scvelo | Py | direction of change from spliced and unspliced counts | partial (`velocity_moments` and `velocity`: moments and the steady-state model, #90; no other model, graph or projection) | 5 |
| [CellRank](https://www.sc-best-practices.org/trajectories/rna-velocity) | cellrank | Py | fates from velocity or other kernels | missing (interop) | 4 |
| [Lineage trees (Cassiopeia)](https://www.sc-best-practices.org/trajectories/lineage-tracing) | cassiopeia | Py | reconstruct trees from CRISPR lineage barcodes | missing (interop) | 2 |

### 3.6 Conditions

| feature | origin (package) | ecosystem | purpose | cytoplex status | sig. |
| --- | --- | --- | --- | --- | --- |
| [Pseudobulk sums per sample and cell type](https://www.sc-best-practices.org/conditions/differential-gene-expression) | decoupler (`pp.pseudobulk`) | Py | avoid pseudoreplication | present (`aggregate`, one or several columns, with the column `n_cells`) | 9 |
| [Pseudobulk filtering (`filter_by_expr`, `filter_samples`)](https://www.sc-best-practices.org/conditions/differential-gene-expression) | decoupler, edgeR | Py, R | drop low-count samples and genes | present (genes: `differential_expression(filter_by_expression=True)`; samples: `filter(cell_column("n_cells") >= 10)` on the aggregate) | 6 |
| [PyDESeq2 / edgeR / limma](https://www.sc-best-practices.org/conditions/differential-gene-expression) | pydeseq2 (via pertpy), edgeR, limma | Py, R | GLM tests with covariates on pseudobulks | present for DESeq2 (`differential_expression`, categorical `covariates`); edgeR and limma missing | 9 |
| [MAST, glmmTMB](https://www.sc-best-practices.org/conditions/differential-gene-expression) | MAST, glmmTMB | R | cell-level mixed models; not the default | missing | 2 |
| [scCODA / tascCODA](https://www.sc-best-practices.org/conditions/compositional) | pertpy | Py | Bayesian test of cell-type proportions | partial (`differential_abundance`, propeller's test of the shares; no Bayesian model) | 6 |
| [Milo](https://www.sc-best-practices.org/conditions/compositional) | pertpy, miloR | Py, R | differential abundance in kNN neighbourhoods | missing | 5 |
| [GSEA on ranked statistics](https://www.sc-best-practices.org/conditions/gsea-pathway) | decoupler (fgsea method) | Py | enrichment of gene sets in a contrast | present (`gsea`, and `over_representation` for a list of genes; issue #92); no multilevel p-values | 6 |
| [ULM / AUCell per-cell scores](https://www.sc-best-practices.org/conditions/gsea-pathway) | decoupler | Py | per-cell activity of a gene set | present (`score_gene_sets`) | 7 |
| [PROGENy, MSigDB resources](https://www.sc-best-practices.org/conditions/gsea-pathway) | decoupler (OmniPath) | Py | pathway footprints and gene sets | partial (`score_gene_sets` takes them as a frame; no download) | 5 |
| [Guide assignment](https://www.sc-best-practices.org/conditions/perturbation-modeling) | pertpy | Py | give each cell its CRISPR guide | missing | 3 |
| [Mixscape](https://www.sc-best-practices.org/conditions/perturbation-modeling) | pertpy | Py | split perturbed from escaping cells | missing | 4 |
| [E-distance and E-test](https://www.sc-best-practices.org/conditions/perturbation-modeling) | pertpy | Py | size and test of a perturbation's effect | missing | 4 |

### 3.7 Mechanisms

| feature | origin (package) | ecosystem | purpose | cytoplex status | sig. |
| --- | --- | --- | --- | --- | --- |
| [LIANA consensus, CellPhoneDB](https://www.sc-best-practices.org/mechanisms/cell-cell-communication) | liana | Py | ligand-receptor scores between clusters | partial (`aggregate(how="mean")` gives cluster means; no fractions or scoring) | 5 |
| [TF activity from CollecTRI (ULM)](https://www.sc-best-practices.org/mechanisms/gene-regulatory-networks) | decoupler | Py | TF activity from its targets' expression | present (`score_gene_sets`) | 6 |
| [SCENIC / SCENIC+](https://www.sc-best-practices.org/mechanisms/gene-regulatory-networks) | pySCENIC, scenicplus | Py | GRN inference; the book prefers prior networks | missing (interop) | 2 |

### 3.8 Spatial

| feature | origin (package) | ecosystem | purpose | cytoplex status | sig. |
| --- | --- | --- | --- | --- | --- |
| [SpatialData container](https://www.sc-best-practices.org/spatial/data-structures) | spatialdata | Py | images, shapes, points and tables in Zarr | partial (images with their scales from `uns["spatial"]`, `Atlas.image`; no shapes, points or SpatialData folders) | 3 |
| [Spatial neighbours graph](https://www.sc-best-practices.org/spatial/neighborhood) | squidpy | Py | graph from coordinates | partial (`with_embedding("spatial", xy)` then `neighbors("spatial")`, kNN only) | 4 |
| [Neighbourhood enrichment, co-occurrence](https://www.sc-best-practices.org/spatial/neighborhood) | squidpy | Py | which clusters sit next to each other | missing | 4 |
| [Spatial domains (SpaGCN)](https://www.sc-best-practices.org/spatial/domains) | SpaGCN | Py | regions from expression, position and histology | missing (interop) | 3 |
| [Spatially variable genes (Moran's I, SpatialDE)](https://www.sc-best-practices.org/spatial/spatially-variable-genes) | squidpy, SpatialDE | Py | genes with spatial pattern | missing | 4 |
| [Deconvolution (cell2location)](https://www.sc-best-practices.org/spatial/deconvolution) | cell2location | Py | cell-type mix of each spot | missing (interop) | 3 |
| [Imputation (Tangram)](https://www.sc-best-practices.org/spatial/imputation) | tangram-sc | Py | map a reference onto targeted spatial data | missing (interop) | 3 |

### 3.9 Surface protein (CITE-seq)

| feature | origin (package) | ecosystem | purpose | cytoplex status | sig. |
| --- | --- | --- | --- | --- | --- |
| [ADT and RNA in one object](https://www.sc-best-practices.org/surface-protein/quality-control) | muon, mudata | Py | keep protein and RNA side by side | partial (10x import keeps antibody features as genes; no modalities in format v0) | 6 |
| [Protein QC (proteins detected, MAD per donor)](https://www.sc-best-practices.org/surface-protein/quality-control) | scanpy, muon | Py | drop cells with few proteins | partial (`qc.features_detected` on a gene subset; MAD by hand) | 4 |
| [dsb](https://www.sc-best-practices.org/surface-protein/normalization) | muon (`prot.pp.dsb`) | Py | denoise ADT with empty droplets and isotypes | present (`dsb_background`, `normalize_dsb`; issue #61) | 4 |
| [CLR](https://www.sc-best-practices.org/surface-protein/normalization) | muon (`prot.pp.clr`) | Py | per-cell centred log-ratio of ADT | present (`normalize_clr`; issue #60) | 5 |
| [PCA, neighbours, UMAP on ADT](https://www.sc-best-practices.org/surface-protein/dimensionality-reduction) | scanpy | Py | embed protein data | present (same steps on a gene subset) | 5 |
| [Harmony on ADT](https://www.sc-best-practices.org/surface-protein/batch-correction) | harmonypy (scanpy external) | Py | correct donor effects in protein | partial (interop, as 3.4) | 4 |
| [Clustering and markers on ADT](https://www.sc-best-practices.org/surface-protein/annotation) | scanpy | Py | label immune types by protein | present (`leiden`, `rank_genes_groups`) | 5 |

### 3.10 Chromatin accessibility (ATAC)

| feature | origin (package) | ecosystem | purpose | cytoplex status | sig. |
| --- | --- | --- | --- | --- | --- |
| [Fragment import, TSS enrichment, fragment-size QC](https://www.sc-best-practices.org/chromatin-accessibility/quality-control) | snapatac2 | Py | ATAC QC from the fragment file | missing (interop) | 3 |
| [Tile matrix and ATAC doublets (scrublet, AMULET)](https://www.sc-best-practices.org/chromatin-accessibility/quality-control) | snapatac2 | Py | counts in 500 bp tiles; doublet removal | missing (a tile matrix converted to `.h5ad` imports and runs `scrublet`) | 3 |
| [Spectral embedding (vs LSI)](https://www.sc-best-practices.org/chromatin-accessibility/dimensionality-reduction-clustering) | snapatac2 | Py | ATAC embedding for kNN, Leiden, UMAP | missing | 3 |
| [Gene activity matrix](https://www.sc-best-practices.org/chromatin-accessibility/dimensionality-reduction-clustering) | snapatac2 | Py | accessibility summed over gene bodies, for annotation | missing | 3 |
| [Peak calling (MACS3), marker regions, motif enrichment](https://www.sc-best-practices.org/chromatin-accessibility/peaks-motifs) | snapatac2, macs3 | Py | peaks per cell type and their motifs | missing (interop) | 2 |
| [Region-gene-TF networks](https://www.sc-best-practices.org/chromatin-accessibility/gene-regulatory-networks-atac) | snapatac2 | Py | multiome regulatory links | missing (interop) | 2 |

### 3.11 Multimodal integration

| feature | origin (package) | ecosystem | purpose | cytoplex status | sig. |
| --- | --- | --- | --- | --- | --- |
| [WNN](https://www.sc-best-practices.org/multimodal-integration/paired-integration) | muon (`pp.neighbors`) | Py | one graph weighting each modality per cell | present (`weighted_neighbors`; issue #62) | 5 |
| [totalVI](https://www.sc-best-practices.org/multimodal-integration/paired-integration) | scvi-tools | Py | joint RNA and protein latent space | missing (interop) | 4 |
| [MultiVI](https://www.sc-best-practices.org/multimodal-integration/paired-integration) | scvi-tools | Py | joint RNA and ATAC, also mosaic data | missing (interop) | 3 |
| [MOFA+](https://www.sc-best-practices.org/multimodal-integration/paired-integration) | mofapy2 (muon) | Py | linear factors shared across modalities | missing (interop) | 3 |
| [TF-IDF and LSI for ATAC](https://www.sc-best-practices.org/multimodal-integration/paired-integration) | muon | Py | ATAC normalization and embedding | `tfidf()` and `lsi()` (issue #46) | 3 |
| [GLUE](https://www.sc-best-practices.org/multimodal-integration/advanced-integration) | scglue | Py | integrate unpaired RNA and ATAC | missing (interop) | 3 |
| [scib-metrics Benchmarker](https://www.sc-best-practices.org/multimodal-integration/paired-integration) | scib-metrics | Py | score joint embeddings | missing (as 3.4's scIB) | 4 |

### 3.12 Immune receptors and bulk deconvolution

| feature | origin (package) | ecosystem | purpose | cytoplex status | sig. |
| --- | --- | --- | --- | --- | --- |
| [Receptor QC and chain indexing](https://www.sc-best-practices.org/air-repertoire/ir-profiling) | scirpy | Py | load and QC TCR/BCR contigs | missing (interop) | 2 |
| [Clonotype definition, expansion, diversity](https://www.sc-best-practices.org/air-repertoire/clonotype) | scirpy | Py | group cells by receptor and measure clonality | missing (interop) | 2 |
| [Specificity lookup (VDJdb, TCRdist)](https://www.sc-best-practices.org/air-repertoire/specificity) | scirpy | Py | match receptors to known epitopes | missing (interop) | 1 |
| [Clonotype modularity](https://www.sc-best-practices.org/air-repertoire/multimodal-integration) | scirpy | Py | do clones share expression neighbourhoods | missing (interop) | 1 |
| [Bulk deconvolution (MuSiC)](https://www.sc-best-practices.org/deconvolution/bulk-deconvolution) | MuSiC | R | cell-type mix of bulk RNA-seq from a single-cell reference | missing (interop) | 2 |

## 4. Method and limits

- Read Dec 1, 2026: every page of the RNA chapters (introduction, preprocessing,
  cellular structure, trajectories, conditions, mechanisms), spatial, surface protein,
  chromatin accessibility, multimodal integration, immune receptors, bulk
  deconvolution, interoperability, the GPU page and the outlook. The book has no
  separate reproducibility page in its sidebar; the outlook has no methods.
- A few long pages (annotation, integration, lineage tracing, DE, compositional, GSEA)
  were read partly through summaries of their last part. Rows from those parts
  (scIB score weighting, CellMapper's inner calls, some tools named in passing) are the
  least certain.
- Significance is a judgement for cytoplex's users, not a measure of the method's merit.
