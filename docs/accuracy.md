# How accurate it is

cytoplex computes the same analyses as scanpy and other tools, with code of its own. Automatic
tests compare the two. This page says what is compared, on which data, and how far apart the
results are.

## The comparisons

- **Data**: the data the comparison runs on. *pbmc3k* is 2,700 human blood cells. *synthetic* is a small
  made data set with cell types and batches. *Mouse brain* is 1,301 cells of one sample, and *pancreas* 16,382
  human cells measured with nine techniques, every fourth gene of them. *Made matrices* have awkward shapes: very sparse, nearly
  dense, strong batch effects, values that are not whole numbers.
- **Limit**: the test fails above this difference (or below it, for "at least").
- **Measured**: the largest difference seen. "Within the limit" means that only the test's answer is
  recorded, not the number.
- *Relative* is a share of the reference value: `1e-6, relative` is one part in a million. Results are
  stored as `float32`, which rounds at `6e-8`.

<!-- accuracy-table -->

The table is on [the docs site](https://cytoplex.datavil.org/accuracy/). It is made from
[tolerances.toml](../tests/parity/tolerances.toml), the file the tests read their limits from.

<!-- /accuracy-table -->

## Methods that use random numbers

Clustering, UMAP, t-SNE, doublet scores and sampling start from random numbers. cytoplex draws other
numbers than scanpy, so single results differ, as they do between two seeds of scanpy. The tests
compare what should stay the same:

- **Clusters**: the quality score that Leiden and Louvain optimise may be at most slightly lower than the
  reference's. The adjusted Rand index (ARI, 1 for equal clusters) says how well the labels agree.
- **UMAP and t-SNE**: *trustworthiness*, the degree to which cells that are close in the plot are close in the data.
  UMAP is compared with the range that umap-learn gives over five seeds.
- **Doublets**: the scores with the same simulated doublets, then the calls with cytoplex's own.
- **Sampling**: how many cells and counts are kept, and the mean and spread over thousands of draws.

The same seed gives the same result on any number of threads.

## Awkward data

Every analysis also runs on small awkward data: no cells, one cell, no counts, constant or repeated
cells, negative and very large values, missing labels. Each gives a finite result, an empty value (null or
`NaN`) where there is no answer, or an error that names the problem. The results are
compared with scanpy where it gives one.

## Known differences

Some results differ from scanpy on purpose, or because scanpy's steps cannot be repeated exactly. Each is a
row in [deviations.md](../deviations.md), with the reason.

## What is not covered

- **R**: dsb, Seurat's CLR and joint neighbours, DESeq2, SoupX and fgsea ran in R once, as did scater's outlier flags
  and the variable genes of Seurat and Cell Ranger. The tests compare with the stored results. Every other
  method is compared with Python tools only, edgeR's `filterByExpr` with its Python version.
- **propeller**: `differential_abundance` is compared with limma's own functions, called as the R package speckle
  calls them. speckle itself was not run.
- **Genes along a pseudotime**: `differential_expression_along` is compared with R's `lm` and `anova` and with
  numpy, which compute the same test. It was not compared with tradeSeq, which fits another model.
- **RNA velocity**: `velocity_moments` and `velocity` are compared with scVelo's formulas written in numpy and with
  simulated cells whose rates are known. scVelo itself was not run, and no real sample was used.
- **DESeq2**: R stops its search for a gene's dispersion a little before the best value, so the numbers differ
  slightly from cytoplex's. The same genes are significant in all five comparisons.
- **Kinds of data**: most real data here is one sample of human blood, pbmc3k. There are also two
  bone marrow samples (Harmony, the clustering tutorial and the dsb proteins), a blood sample with proteins
  and all its droplets (dsb, ambient RNA), a small blood data set of scanpy's, mouse brain and human
  pancreas. The last two cover the usual steps, from quality control to marker genes. The tests on
  the larger samples run only where these have been downloaded, not on GitHub.
- **Made data only**: DESeq2 and `differential_abundance` are compared on simulated samples, `tfidf` and `lsi` on simulated peaks and on
  gene counts, not on a real ATAC sample.
- **Large data**: the comparisons run on thousands of cells, not millions. Only the approximate search for
  neighbours was measured on more, once.
- **Biology**: the tests show that cytoplex gives the reference's answer, not that the answer is right for
  your data.
