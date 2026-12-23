# Seurat and scanpy: where they disagree, and what cytoplex should do

Status: research and proposal, Dec 23, 2026. Nothing here is decided, no library behaviour
changed, and nothing here holds up 0.4.0. Public API, defaults and accuracy are the user's
decision; the rows that need one are marked.

This file is in `design/` and not in `docs/`, because `scripts/docs_hooks.py` puts every page
under `docs/` on the docs site.

## 1. Summary

The question comes from Rich et al., from Lior Pachter's group: Seurat and scanpy, run on the same
cells, give different results (§2). Ranked by how much each difference changes a user's
conclusions:

| # | Step | Difference | Effect | cytoplex today | Recommendation |
|---|---|---|---|---|---|
| 1 | Markers: tie correction | Seurat always corrects Wilcoxon's test for ties; scanpy 1.x does not by default | without it, 73% of the significant rows on pbmc3k are lost (18,071 to 4,849) | scanpy 1.x: off; `tie_correct=True` exists | statistically better one: **make `True` the default** (**user decides**) |
| 2 | Markers: log fold change | Seurat averages the expression, then takes the log; scanpy 1.x averages the logs | on pbmc3k 1.3 times as many significant genes reach log2 fold change 1; 191 significant rows change sign | scanpy 1.x's formula, no option | statistically better one: **add `mean_in_log_space=False`**, then make it the default (**user decides**) |
| 3 | Markers: genes absent from one group | scanpy adds `1e-9`, Seurat 5 adds 1 divided by the group's size | about ±25 in scanpy where Seurat gives ordinary values; 25% of pbmc3k's rows | as scanpy | keep and document; **add the detected fractions** (`pts=True`) to filter on (**user decides**) |
| 4 | Markers: filters, test, adjustment | Seurat: Wilcoxon, filtered table, Bonferroni; scanpy 1.x: t-test, every gene, Benjamini-Hochberg | another table from the same data; 17,894 rows against 109,712 | as scanpy; `method="wilcoxon"`, `correction="bonferroni"` exist | keep the full table and Benjamini-Hochberg; **`"wilcoxon"` as the default** (**user decides**) |
| 5 | Variable genes | Seurat `vst`, 2,000 genes; scanpy `seurat`, cutoffs | overlap (Jaccard) 0.22 in the paper, 0.62 on pbmc3k | as scanpy; `flavor="seurat_v3"` is Seurat's | nothing to build; document |
| 6 | Neighbour graph | Seurat: shared neighbours, k=20, first 10 PCs; scanpy: UMAP weights, k=15, 50 PCs | median overlap of a cell's neighbours 0.11 in the paper | as scanpy, no shared-neighbour graph | keep and document |
| 7 | Clustering | Seurat: Louvain, resolution 0.8; scanpy: Leiden usual, resolution 1 | ARI 0.53 in the paper; part of it is chance | as scanpy: Leiden, resolution 1 | keep and document |
| 8 | Scaling before PCA | Seurat's workflow scales and clips at 10; `sc.pp.scale` is optional and does not clip | other PCs | as scanpy; `scale(max_value=10)` | nothing to build; document |
| 9 | UMAP | Seurat: own cosine kNN graph, k=30, `min_dist` 0.3; scanpy: the clustering graph, `min_dist` 0.5 | the picture, not the clusters | as scanpy | keep and document |
| 10 | Normalization | same formula; target 10,000 in Seurat, the median in `sc.pp.normalize_total` | small, but it moves row 2's fold changes | as scanpy; `normalize_total(1e4)` | document; once row 2 is done it stops mattering there |
| 11 | PCA, filtering | same method and same cells once inputs match; signs are arbitrary | none | as scanpy | nothing to do |

**In one sentence:** the serious contradictions are both in the marker table, scanpy has already
accepted Seurat's side of both for its version 2, and cytoplex still has scanpy 1.x's defaults.

## 2. Sources

- **The paper.** Rich, Moses, Einarsson, ..., Melsted, Pachter, "The impact of package selection
  and versioning on single-cell RNA-seq analysis". Preprint:
  [bioRxiv 2024.04.04.588111](https://www.biorxiv.org/content/10.1101/2024.04.04.588111v2), April
  2024 ([full text](https://pmc.ncbi.nlm.nih.gov/articles/PMC11014608/)). Published:
  [Cell Systems 17(4), 101560](https://doi.org/10.1016/j.cels.2026.101560), April 15, 2026
  ([record and abstract](https://authors.library.caltech.edu/records/vpd73-2gy79)). Code:
  [pachterlab/RMEJLBASBMP_2024](https://github.com/pachterlab/RMEJLBASBMP_2024). It compares Seurat
  5.0.2 with scanpy 1.9.5 on 10x's 10k PBMC data. **The journal text is behind a paywall: every
  number of the paper below is from the preprint**, and may differ in print.
- **Pachter's threads:** on [the paper](https://threadreaderapp.com/thread/1776280345098494025.html)
  (April 2024), and on
  [the fold change](https://threadreaderapp.com/thread/1694387749967847874.html) (August 2023; only
  its start could be read). The second points to the supplement of
  [Voyager](https://www.biorxiv.org/content/10.1101/2023.07.20.549945v2), not read here.
- **An independent finding of the fold change difference:** Pullin and McCarthy,
  [Genome Biology 2024](https://pmc.ncbi.nlm.nih.gov/articles/PMC10895860/).
- **Pachter's group on normalization:** Booeshaghi et al.,
  [bioRxiv 2022.05.06.490859](https://www.biorxiv.org/content/10.1101/2022.05.06.490859v3), rewritten
  in June 2026 (§4.2).
- **Seurat's developers:** Satija called the paper important and agreed that such details matter
  ([thread](https://threadreaderapp.com/thread/1778781753382990294.html), only its start could be
  read). Seurat 5 [changed its pseudocount](https://satijalab.org/seurat/articles/announcements),
  crediting the McCarthy and Pachter labs.
- **scanpy's developers:** see §4.9. No written reply to the paper itself was found.
- **Current source:** [Seurat 6.0.1](https://github.com/satijalab/seurat/tree/v6.0.1) (November 30,
  2026), [SeuratObject 5.4.0](https://github.com/satijalab/seurat-object/tree/v5.4.0) and
  [scanpy 1.13.1](https://github.com/scverse/scanpy/tree/1.13.1) (December 14, 2026). "Today" below
  means these versions, read in the source.

**The paper's overall claim.** The gap between the two packages is about as large as what comes from
sequencing under 5% of the reads or keeping under 20% of the cells
([abstract](https://authors.library.caltech.edu/records/vpd73-2gy79)).

**Read the paper with care on four points** (our reading of the source, not the authors'):

- It gives the default resolutions as 1.0 for Seurat and 0.8 for scanpy. They are the other way
  round: [Seurat 0.8](https://github.com/satijalab/seurat/blob/v6.0.1/R/clustering.R#L308),
  [scanpy 1](https://github.com/scverse/scanpy/blob/1.13.1/src/scanpy/tools/_leiden.py#L84).
- It says scanpy regresses out total counts and mitochondrial share "by default". No scanpy function
  does; the paper follows an old tutorial. Part of its PCA difference comes from that.
- It describes scanpy's target of 10,000 as fixed. It is an argument, and its default is the median.
- Its comparison of clusterings includes chance. The paper reports that itself for some steps (§4.7).

## 3. What was measured

**Seurat was not run.** R 4.5.2 is installed, Seurat is not. Seurat's formulas were rewritten in
Python from the 6.0.1 source. Two checks in base R, on 200 genes: the fold change agrees to 2e-15,
and `wilcox.test` without continuity correction gives the same p-values as scanpy with
`tie_correct=True` (within 2e-6 in log10).

Data: pbmc3k, filtered as both tutorials do (200 to 2,499 genes, under 5% mitochondrial, genes in
3 or more cells): 2,638 cells and 13,714 genes, `log1p` of 10,000 per cell. Groups: 8 Leiden
clusters (12 to 1,090 cells), so 109,712 rows of cluster and gene. scanpy 1.12.5, whose defaults and
formulas here are those of 1.13.1; the clusterings use `leidenalg` directly on an undirected graph.
cytoplex's own table equals scanpy's in both tie settings (statistic within 1.8e-6, log fold change
within 1.9e-6, scanpy's `float32` rounding).

This is one small dataset. The direction of each effect should carry over; the sizes will not.
"Significant" means Wilcoxon with ties corrected and Benjamini-Hochberg below 0.05, unless it says
otherwise.

## 4. Step by step

### 4.1 Cell and gene filtering

- **Both:** no filter unless asked. Limits are inclusive in both `CreateSeuratObject(min.cells,
  min.features)`
  ([source](https://github.com/satijalab/seurat-object/blob/v5.4.0/R/assay5.R#L344)) and
  `sc.pp.filter_cells`/`filter_genes`. Seurat filters cells first, then genes.
- **Effect:** none; the paper finds the same cells and genes. **Still true.**
- **cytoplex:** thresholds are the user's own expressions. **Nothing to do.**

### 4.2 Normalization

- **Seurat:** `log1p(x / total * 10000)`
  ([source](https://github.com/satijalab/seurat/blob/v6.0.1/R/preprocessing5.R#L188)). **scanpy:**
  the same two steps, but `normalize_total` without `target_sum` uses the median total
  ([source](https://github.com/scverse/scanpy/blob/1.13.1/src/scanpy/preprocessing/_normalization.py#L198)).
- **Cause:** a different default. **Effect:** none in the paper, which used 10,000 in both. On pbmc3k
  the median is 2,213; using it moves scanpy's fold changes (4.9) by 0.10 at the median and up to
  1.36, for genes detected in at least 10% of the group. The averaged-expression formula would not
  move, since a common factor cancels. **Still true.**
- **cytoplex:** as scanpy, median by default; `normalize_total(1e4)` is Seurat's.
- **Recommendation:** document it.

**A related dispute, not between the two packages.** Pachter's group argues that `log1p` of scaled
counts should be followed by centring each cell (a shifted centred log-ratio, "PFlog"), with much
better neighbours in their benchmarks
([preprint](https://www.biorxiv.org/content/10.1101/2022.05.06.490859v3)). They also say that Seurat's
`CLR` is not the real centred log-ratio. Seurat's team
[agreed it is a modified one](https://github.com/satijalab/seurat/issues/2624), made to avoid negative
values. scanpy 1.13 added `sc.pp.normalize_shifted_clr`
([pull request](https://github.com/scverse/scanpy/pull/4160)), not as a default. For cytoplex this
matters to the open issue [#60](https://github.com/datavil/cytoplex/issues/60), which names Seurat as
a possible reference for CLR: **it should name muon or the preprint instead, or say which of the two
formulas it means.**

### 4.3 Highly variable genes

- **Seurat:** `vst` on counts, 2,000 genes
  ([source](https://github.com/satijalab/seurat/blob/v6.0.1/R/preprocessing5.R#L66)). **scanpy 1.x:**
  `flavor="seurat"` on log data, every gene past the cutoffs
  ([source](https://github.com/scverse/scanpy/blob/1.13.1/src/scanpy/preprocessing/_highly_variable_genes.py#L774)).
- **Cause:** a different default. Each package has the other's method.
- **Effect:** Jaccard 0.22 in the paper, gone when the methods match. On pbmc3k 0.62.
- **Still true** for scanpy's default, but its version 2 preview switches to `seurat_v3_paper`
  ([source](https://github.com/scverse/scanpy/blob/1.13.1/src/scanpy/_settings/presets.py#L211)).
- Two smaller differences: Seurat's `mean.var.plot` has other cutoffs (mean 0.1 to 8, dispersion over
  1, against 0.0125 to 3 and 0.5), and with batches `seurat_v3` ranks genes by median rank first
  while Seurat counts batches first, which is what `seurat_v3_paper` does.
- **cytoplex:** both, by option: `highly_variable_genes(flavor="seurat_v3", n_top_genes=2000,
  layer="counts")` is Seurat's default. It is already tested against stored output of R's Seurat
  (`hvg.seurat_v3_r` and `hvg.r_packages` in `tests/parity/tolerances.toml`).
- **Recommendation:** nothing to build now; document the line above. A `seurat_v3_paper` flavor is
  worth a small issue. Changing the default would need a counts layer, so wait for scanpy 2.

### 4.4 Scaling and clipping

- **Seurat:** `ScaleData` centres, divides by the standard deviation (n - 1) and clips at 10, **above
  only** ([source](https://github.com/satijalab/seurat/blob/v6.0.1/src/data_manipulation.cpp#L329)).
  `RunPCA` reads the scaled layer, so scaling is part of the workflow. **scanpy:** `sc.pp.scale` is
  optional, does not clip unless `max_value` is given, and then clips on **both sides** when centring
  ([source](https://github.com/scverse/scanpy/blob/1.13.1/src/scanpy/preprocessing/_scale.py#L206)).
- **Cause:** a different default. **Effect:** the paper counts it in PCA (4.5). On pbmc3k the first
  component explains 8.4% of the variance scanpy's way and 2.9% Seurat's way. **Still true.**
- **cytoplex:** as scanpy; `scale(max_value=10)`. The lower clip is the one part that cannot be
  matched; values under -10 need a gene that nearly every cell expresses.
- **Recommendation:** nothing to build. Neither choice is established as better.

### 4.5 PCA

- **Method:** the same, 50 components each. The paper's differences (first components about 6 degrees
  apart, second 30, later ones unrelated) vanish once genes, scaling and clipping match.
- **Signs and loadings:** the sign of a component carries no meaning. scanpy fixes it by
  scikit-learn's rule. No such rule was found in Seurat's `RunPCA`
  ([source](https://github.com/satijalab/seurat/blob/v6.0.1/R/dimensional_reduction.R#L944)), whose
  default solver also changed in 5.6.0
  ([news](https://github.com/satijalab/seurat/blob/v6.0.1/NEWS.md)). Our inference: signs can differ
  between Seurat versions as well.
- **Cause:** inputs, not PCA. **Still true.**
- **cytoplex:** scikit-learn's signs, as scanpy. **Nothing to do.** Compare PCs by absolute value.

### 4.6 Neighbour graph

| | Seurat 6.0.1 | scanpy 1.13.1 and cytoplex |
|---|---|---|
| Neighbours, the cell included | 20 | 15 |
| PCs used | the first 10 | all (50) |
| Search | Annoy, approximate | scanpy: exact on small data, then approximate; cytoplex: exact by default |
| Edge weight | shared neighbours: Jaccard, dropped under 1/15 | UMAP's weights |

([Seurat's arguments](https://github.com/satijalab/seurat/blob/v6.0.1/R/clustering.R#L789),
[its weights](https://github.com/satijalab/seurat/blob/v6.0.1/src/snn.cpp#L59),
[scanpy](https://github.com/scverse/scanpy/blob/1.13.1/src/scanpy/neighbors/__init__.py#L82))

- **Cause:** a different formula and different defaults, and random numbers in the approximate
  search. The paper calls it impossible to align.
- **Effect:** the median overlap of a cell's neighbours is 0.11, and nearly every cell has
  more neighbours in Seurat's graph. Seeds alone move it far less. On pbmc3k the median cell has 117 neighbours in Seurat's graph and 18 in scanpy's, on the
  same PCs.
- **Still true.** scanpy 1.12 added `method="jaccard"`, a similar graph but without Seurat's 1/15 cut.
- **cytoplex:** as scanpy; `neighbors(n_neighbors=20, n_components=10)` gives Seurat's k and PCs, not
  its weights.
- **Recommendation:** keep and document. No source shows one graph to be better, and on pbmc3k
  changing only the weights moved the clusters no more than a new seed did (4.7). If users ask, the
  name is ready: `neighbors(method="jaccard")`, scanpy's spelling.

### 4.7 Clustering

- **Seurat:** its own Louvain, resolution 0.8, best of 10 starts; Leiden is `algorithm = 4`
  ([source](https://github.com/satijalab/seurat/blob/v6.0.1/R/clustering.R#L308)). **scanpy:** a
  function for each, resolution 1.
- **Cause:** different algorithm, default and random numbers. **Effect:** ARI 0.53 in the paper. With
  the same graph and arguments Louvain still gives 0.85, against 0.96 between seeds of one
  implementation, and Leiden is identical. **Still true.**
- **Measured,** four seeds each, ARI against scanpy's settings on pbmc3k:

| Changed from scanpy's settings | ARI, mean (range) | Clusters |
|---|---|---|
| nothing, only the seed | 0.79 (0.71 to 1.00) | 8 to 9 |
| Seurat's variable genes | 0.71 (0.68 to 0.76) | 9 |
| scaling, clipped at 10 | 0.63 (0.62 to 0.64) | 8 |
| the first 10 PCs | 0.57 (0.46 to 0.68) | 11 to 13 |
| Seurat's graph | 0.81 (0.69 to 0.93) | 8 |
| resolution 0.8 | 0.84 (0.71 to 0.98) | 7 to 8 |
| all of them | 0.58 (0.55 to 0.61) | 11 |

  The seed alone moves the clusters a lot here. The number of PCs and scaling go beyond that;
  the graph and the resolution do not.
- **cytoplex:** as scanpy, with its own random numbers (see [deviations.md](../deviations.md)).
- **Recommendation:** keep and document: number of PCs and scaling matter more than the package.

### 4.8 UMAP

- **Seurat:** `uwot`, on a new kNN graph of 30 neighbours by cosine distance, `min.dist` 0.3
  ([source](https://github.com/satijalab/seurat/blob/v6.0.1/R/dimensional_reduction.R#L1417)).
  **scanpy:** `umap-learn`, on the graph used for clustering, `min_dist` 0.5
  ([source](https://github.com/scverse/scanpy/blob/1.13.1/src/scanpy/tools/_umap.py#L69)).
- **Cause:** design, defaults, random numbers. **Effect:** neighbours in the picture overlap by 0.21
  between packages with the same input, and by 0.41 to 0.47 between seeds. Pachter adds that scanpy's
  clusters look cleaner on a UMAP because clusters and picture share a graph
  ([thread](https://threadreaderapp.com/thread/1776280345098494025.html)): looks, not evidence.
- **Still true.** scanpy 2 will change its layout again (`compatibility_layout=False`).
- **cytoplex:** as scanpy. A second `neighbors(n_neighbors=30, metric="cosine", into="umap_graph")`
  and `umap(graph="umap_graph_connectivities", min_dist=0.3)` come close to Seurat's settings.
- **Recommendation:** keep and document.

### 4.9 Marker genes

#### Log fold change: the formula

With `Y` the `log1p` values and `x = expm1(Y)` the normalized expression, each side of the ratio is:

| | One group's side | A constant added |
|---|---|---|
| Seurat 5 and 6 ([source](https://github.com/satijalab/seurat/blob/v6.0.1/R/differential_expression.R#L1250)) | (sum of x + 1) / n | 1 / n, which depends on the group's size |
| Seurat 4 ([source](https://github.com/satijalab/seurat/blob/v4.4.0/R/differential_expression.R#L764)) | mean of x, + 1 | 1, which shrinks every value |
| scanpy 1.x and cytoplex ([source](https://github.com/scverse/scanpy/blob/1.13.1/src/scanpy/tools/_rank_genes_groups.py#L840)) | expm1(mean of Y) + 1e-9 | 1e-9 |
| scanpy with `mean_in_log_space=False` | mean of x + 1e-9 | 1e-9 |

- **Cause:** a different formula. The paper calls scanpy's an error. scanpy's author
  [chose it on purpose](https://github.com/scverse/scanpy/pull/519#issuecomment-471321720), as a cheap
  approximation that outliers move less.
- **Why it matters:** averaging logs favours genes expressed evenly over genes expressed in bursts.
  One group with counts of 10 in one cell of ten, and one with 1 in every cell, have the same average.
  Seurat gives 0. scanpy gives -1.88.
- **Effect in the paper:** a concordance of 0.98 overall, but 4,109 of 135,185 rows near ±30 in
  scanpy and near 0 in Seurat.

Measured on pbmc3k, for rows that are significant:

| | scanpy 1.x and cytoplex | averaged expression, + 1e-9 | Seurat 4 |
|---|---|---|---|
| Median distance from Seurat 5 | 0.22 | 0.01 | 0.93 |
| 95th percentile | 1.17 | 0.46 | 4.76 |
| Opposite sign to Seurat 5 | 191 of 18,071 | 27 | 27 |
| Rows with log2 fold change of 1 or more (Seurat 5: 6,710) | 8,547 | 6,520 | 928 |
| ... their overlap with Seurat 5's (Jaccard) | 0.76 | 0.97 | 0.14 |
| Ten largest per cluster, shared with Seurat 5 | 74% | 88% | 4% |

Known markers, each in the cluster where its statistic is highest:

| Gene | scanpy 1.x and cytoplex | averaged expression | Seurat 5 | Seurat 4 |
|---|---|---|---|---|
| CD3E | 2.47 | 1.56 | 1.56 | 1.26 |
| MS4A1 | 6.38 | 5.66 | 5.66 | 3.36 |
| LYZ | 6.25 | 4.74 | 4.74 | 4.55 |
| NKG7 | 4.90 | 2.28 | 2.28 | 2.16 |
| GNLY | 8.13 | 6.27 | 6.27 | 5.54 |
| CST3 | 5.69 | 3.15 | 3.15 | 2.97 |

**The clearest contradiction** is in cluster 4, the one where FCGR3A scores highest. LYZ has a
log2 fold change of **+2.21** in scanpy and cytoplex, and **-0.42** in Seurat. Average expression
really is lower there than in the rest (we think because cluster 1 has so much of it), yet more of
its cells express it (99% against 58%). S100A9 does the same (+2.00 and -1.08). scanpy's number
follows how common the gene is; Seurat's is what "fold change" says it is.

- **Today:** Seurat has kept its formula since 5.0 and
  [will not change it soon](https://github.com/satijalab/seurat/issues/9426). scanpy 1.13.0 added
  `mean_in_log_space`, whose documentation calls `False` the accurate one, and its version 2 preview
  uses `False`
  ([source](https://github.com/scverse/scanpy/blob/1.13.1/src/scanpy/_settings/presets.py#L261),
  [discussion](https://github.com/scverse/scanpy/issues/864)). The default is still `True` in 1.13.1.
- **cytoplex:** scanpy 1.x's formula only (`crates/cytoplex-algo/src/rank_genes.rs`), with no option,
  no row in `deviations.md` and no word in the docstring or in `docs/migration.md`.
  `differential_expression` (DESeq2 on samples) is a different calculation and is not affected.
- **Recommendation: the statistically better one, under scanpy's own name.** Add
  `rank_genes_groups(..., mean_in_log_space=False)`. It changes only the fold change, never the test.
  Our inference on cost: one more sum per group and gene in a pass that already runs. Then make
  `False` the default, in the release after 0.4.0 and with a changelog entry.

#### Log fold change: genes absent from one group

- When a gene is absent from one side, scanpy's 1e-9 gives about ±25. That is 27,892 of pbmc3k's
  rows (25%), and **averaging the expression does not fix it** (27,959 rows). Seurat 5's largest value
  is 13.5.
- Seurat's constant has its own fault, which the paper names too: the group's size changes the answer.
  With every value at 0.01 and groups of 50 and 2,500 cells, the averages are equal and Seurat gives
  1.53. In [a user's example](https://github.com/satijalab/seurat/issues/9346) the group with the
  higher average gets a negative value. Seurat's team
  [looked at it and kept it](https://github.com/satijalab/seurat/issues/9346).
- **Recommendation:** do not copy Seurat's constant; no source offers a clean answer. Keep scanpy's
  1e-9, say so in the docstring, and add the detected fractions as columns with scanpy's name,
  `rank_genes_groups(..., pts=True)`, so that a user can filter such rows as Seurat does. Seurat's
  lead also [advises against ranking genes by fold change alone](https://github.com/satijalab/seurat/issues/8168).

#### Tie correction

- Most cells have a zero for most genes, so most ranks are ties. **Seurat** always corrects for them:
  the test runs in presto ([source](https://github.com/immunogenomics/presto/blob/master/R/utils.R#L41))
  or, without it, in limma or `wilcox.test`. **scanpy 1.x** has `tie_correct=False`.
- **Cause:** a different default. Leaving it out overstates the variance, so p-values are too large.
- **Effect in the paper:** 20% of the rows cross 0.05, together with the other defaults (genes under
  1e-50 in Seurat and near 1 in scanpy are among them), and matching the settings removes virtually
  all of it.

| pbmc3k, adjusted p below 0.05 | Benjamini-Hochberg | Bonferroni |
|---|---|---|
| ties not corrected | **4,849** (scanpy's and cytoplex's setting for Wilcoxon) | 2,688 |
| ties corrected | 18,071 | **6,815** (Seurat's) |

  It changes the ranking too, because each gene has its own share of ties: of a cluster's top 10 genes
  by statistic, the two settings share 9, 7, 7, 7, 3, 5, 0 and 1. The last two clusters are small
  (49 and 12 cells).
- **Today:** still off in 1.13.1; on in the version 2 preview
  ([pull request](https://github.com/scverse/scanpy/pull/4504)).
- presto also applies a continuity correction and scanpy does not. It moves 3 of 109,712 rows across
  0.05: ignore it.
- **cytoplex:** as scanpy 1.x; `rank_genes_groups("leiden", method="wilcoxon", tie_correct=True)` is
  Seurat's test.
- **Recommendation: the statistically better one.** Make `tie_correct=True` the default. This is the
  standard form of the test, and what base R gives. Until then, use it in the README and the tutorial.

#### Test, p-value adjustment, filters and order

| | Seurat 6.0.1 | scanpy 1.13.1 and cytoplex |
|---|---|---|
| Test | Wilcoxon | t-test (Wilcoxon in scanpy 2's preview) |
| Adjustment | [Bonferroni](https://github.com/satijalab/seurat/blob/v6.0.1/R/differential_expression.R#L764), over every gene, also those not tested | Benjamini-Hochberg |
| Filter | detected in 1% of either side, log2 fold change of 0.1 or more, p below 0.01 | none |
| Order | p-value, then difference in detection | statistic, so lower genes come last |

- **Cause:** different defaults. Seurat's own filter changed between versions: 4.4.0 had 10% and 0.25.
- **Effect:** in the paper Jaccard 0.62 for the significant genes, 0.99 once settings and clusters
  match. On pbmc3k Seurat's defaults keep 17,894 rows, cytoplex and scanpy 109,712. **Still true.**
- **Recommendation:**
  - *Adjustment:* keep Benjamini-Hochberg. It controls the share of false genes in a list, which is
    what a marker list needs. Seurat's is `correction="bonferroni"`.
  - *Filter:* keep every row. A hidden filter removes genes the user may look for, and the paper traces
    part of the change between Seurat 4 and 5 to it. Show the filter in the docs:

    ```python
    markers = atlas.rank_genes_groups("leiden", method="wilcoxon", tie_correct=True)
    markers.filter(pl.col("adjusted_p_value") < 0.05, pl.col("log_fold_change") >= 1)
    ```

  - *Test:* make `method="wilcoxon"` the default together with scanpy 2. In Pullin and McCarthy's
    benchmark both tests do well, so this is about agreement, not about a wrong result.
- **A limit both share:** cells are not independent samples and clusters are chosen from the same data,
  so these p-values are far too small in any case. scanpy's documentation says so, and points to
  pseudobulk, which cytoplex has (`aggregate` and `differential_expression`).

## 5. Decisions for the user

In order of effect on conclusions. All are for after 0.4.0.

1. **Tie correction on by default?** Recommended: yes. It gives other p-values and rankings than
   scanpy 1.x, and scanpy 2's.
2. **Fold change from averaged expression:** add `mean_in_log_space` (recommended: yes), and make
   `False` the default (recommended: yes, in the same release as decision 1, so results change once).
3. **Detected fractions** as an option, `pts=True`? Recommended: yes.
4. **`method="wilcoxon"` as the default?** Recommended: yes, in the same release.
5. **Compatibility:** if the defaults change, scanpy 1.x's table is
   `rank_genes_groups("leiden", method="t-test", mean_in_log_space=True)`, and each changed default gets
   a row in `deviations.md`. A preset such as scanpy's is not recommended: it would be a hidden global
   setting (R7).

No decision is needed for the rest: keep scanpy's way and document it.

## 6. What could not be verified

- The Cell Systems text and both papers' supplements. The published numbers may differ.
- Seurat was not run, nor scanpy 1.13.1: both were read, and scanpy 1.12.5 was run.
- The end of the 2023 thread and of Satija's reply (they need an account).
- Seurat's Annoy search, Louvain and `uwot` were not reproduced: the clusterings of 4.7 use exact
  neighbours and Leiden throughout.
- One dataset of 2,638 cells. No timing was done.

## 7. Issues to open

Not opened. Each is one commit unless it says otherwise.

1. **`rank_genes_groups`: fold change from averaged expression (`mean_in_log_space`).** Add the
   argument with today's formula as its default; sum `expm1` per group beside the existing moments;
   parity with scanpy 1.13's `mean_in_log_space=False`; plan, stubs and docs. Medium.
2. **`rank_genes_groups`: fraction of cells detected per group (`pts`).** Two optional columns, scanpy's
   `pct_nz_group` and `pct_nz_reference` under full names. Small.
3. **`rank_genes_groups`: scanpy 2's defaults.** `method="wilcoxon"`, `tie_correct=True`,
   `mean_in_log_space=False` in one breaking change: rows in `deviations.md`, changelog, README and
   tutorial output. Needs decisions 1, 2 and 4, and issue 1 first. Small.
4. **Docs: "Coming from Seurat".** A page or a section of `docs/migration.md` with the calls closest to
   Seurat's defaults for each step, what cannot be matched (shared-neighbour graph, Louvain, `uwot`,
   the fold change's constant), and the marker filter above. Say in the docstring of
   `rank_genes_groups` how the fold change is computed and what ±25 means. No decision needed. Small.
5. **`highly_variable_genes(flavor="seurat_v3_paper")`.** The batch order of Seurat's
   `SelectIntegrationFeatures`; the statistics exist already. Small.
6. **Comment on #60 (CLR):** Seurat's `CLR` is not the centred log-ratio; name the formula and the
   reference. No code.
7. **Shifted centred log-ratio normalization (scanpy 1.13's `normalize_shifted_clr`).** Look into it
   first: its output is dense, while the centring could stay implicit inside PCA, as the mean's does.
   The evidence is one preprint by the method's authors. Research, low priority.
8. **`neighbors(method="jaccard")`.** Only if users ask. Medium, low priority.
