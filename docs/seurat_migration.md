# From Seurat to cytoplex

The cytoplex calls closest to Seurat's defaults, step by step, and what they cannot match.
cytoplex follows scanpy, so [Moving from scanpy](migration.md) has every other call. Seurat's side
is Seurat 6.0.1, read in its source, not run; the reasons and measurements are in
[Where Seurat and scanpy disagree](https://github.com/datavil/cytoplex/blob/main/design/seurat-vs-scanpy.md).

`atlas` starts from raw counts: `cp.scan("data.h5ad").with_default_layer("counts")`, with
`import cytoplex as cp` and `from cytoplex import qc`. The rows are the steps in order.

| Seurat | cytoplex | Notes |
| --- | --- | --- |
| `CreateSeuratObject(counts, min.cells = 3, min.features = 200)` | `atlas.filter(qc.features_detected() >= 200).filter(qc.cells_detected() >= 3)` | The same cells and genes: cells first, then genes. |
| `NormalizeData(object)` | `atlas.normalize_total(1e4).log1p()` | Without a number, `normalize_total` uses the median total, as scanpy does. |
| `NormalizeData(object, assay = "ADT", normalization.method = "CLR", margin = 2)` | `atlas.normalize_clr(layer="counts")` | For protein counts, on an atlas of the proteins alone: see [Normalize the proteins](guide/modalities.md#normalize-the-proteins). Without `margin`, Seurat uses 1, which is `per="feature"`. |
| `dsb::DSBNormalizeProtein(cells, empty, isotype.control.name.vec = names)` | `background = raw.dsb_background(protein, layer="counts")`, then `protein.normalize_dsb(background, isotype_controls=names, layer="counts")` | The same values. `dsb_background` picks the empty droplets from the raw matrix: see [With the empty droplets](guide/modalities.md#with-the-empty-droplets-dsb). `use.isotype.control = FALSE` is to leave `isotype_controls` out, `denoise.counts = FALSE` is `denoise=False`. |
| `FindVariableFeatures(object)` | `atlas.highly_variable_genes(flavor="seurat_v3", n_top_genes=2000, layer="counts")` | On raw counts. With `batch_key`, genes are ordered by median rank first, where Seurat counts batches first. |
| `ScaleData(object)` | `atlas.scale(max_value=10)` | Values are clipped at -10 too, where Seurat clips only at 10. Optional in cytoplex: `pca` reads the layer the step before it wrote. |
| `RunPCA(object)` | `atlas.pca(n_components=50, seed=0)` | On the variable genes, as Seurat. The sign of a component has no meaning: compare absolute values. |
| `FindNeighbors(object, dims = 1:10)` | `atlas.neighbors(n_neighbors=20, n_components=10)` | Seurat's number of neighbours and components, not its edge weights. |
| `FindClusters(object)` | `atlas.louvain(resolution=0.8, seed=0)` | Resolution 0.8 is Seurat's default, 1 is cytoplex's. |
| `FindClusters(object, algorithm = 4)` | `atlas.leiden(resolution=0.8, seed=0)` | |
| `RunUMAP(object, dims = 1:10)` | `atlas.neighbors(n_neighbors=30, n_components=10, metric="cosine", into="umap_graph").umap(graph="umap_graph_connectivities", min_dist=0.3, seed=0)` | Seurat builds a graph for the UMAP alone; `atlas.umap(seed=0)` draws the graph that was clustered. |
| `FindMultiModalNeighbors(object, reduction.list = list("pca", "apca"), dims.list = list(1:30, 1:18))` | `atlas.weighted_neighbors({"rna": "rna_pca", "protein": "protein_pca"})` | The same weights and neighbours, but for the few neighbours Seurat's approximate search misses. Embeddings are used whole: compute them with 30 and 18 components. See [One graph from two modalities](guide/modalities.md#one-graph-from-two-modalities). |
| `FindClusters(object, graph.name = "wsnn", algorithm = 3)` | `atlas.leiden(graph="shared_neighbors", resolution=0.8, seed=0)` | Leiden in place of the smart local moving algorithm. |
| `RunUMAP(object, nn.name = "weighted.nn")` | `atlas.umap(min_dist=0.3, seed=0)` | On the `connectivities` of the same neighbours. |
| `FindAllMarkers(object)` | `atlas.rank_genes_groups("louvain", layer="log1p", correction="bonferroni", pts=True)` | See [Marker genes](#marker-genes). |
| `FindMarkers(object, ident.1 = "1", ident.2 = "2")` | `atlas.rank_genes_groups("louvain", layer="log1p", groups=["1"], reference="2", correction="bonferroni", pts=True)` | |
| `AggregateExpression(object, group.by = "sample")` | `atlas.aggregate("sample", layer="counts")` | Then `differential_expression`, which is DESeq2's test. |
| `speckle::propeller(clusters = object$cell_type, sample = object$donor, group = object$condition)` | `atlas.differential_abundance("condition", groupby="cell_type", sample="donor", test="stim", reference="ctrl")` | propeller compares the first condition with the second, or three and more at once; here you name them, or leave both out to compare all. `transform = "asin"` is `transform="arcsine"`. |
| `DEenrichRPlot(object, ident.1 = "1", enrich.database = ...)`, or clusterProfiler's `enricher` and `GSEA` on the markers | `cp.over_representation(markers, network, selected=...)`, `cp.gsea(markers, network)` | On the whole table of markers. You bring the gene sets as a frame; nothing is sent to a server. See [Find gene sets](guide/how-to.md#find-gene-sets). |

## Marker genes

The defaults of `rank_genes_groups` are Seurat's test and its idea of a fold change: Wilcoxon with
ties corrected, and the ratio of the averaged expression.

| Seurat | cytoplex | Notes |
| --- | --- | --- |
| column `avg_log2FC` | column `log_fold_change` | Also log2. The same but for genes nearly absent from one side, see below. |
| columns `pct.1`, `pct.2` | columns `fraction_in_group`, `fraction_in_reference` | With `pts=True`; from 0 to 1, not rounded. |
| column `p_val` | column `p_value` | Seurat also applies a continuity correction, which hardly moves them. |
| column `p_val_adj` | column `adjusted_p_value` | Bonferroni with `correction="bonferroni"`; the default is Benjamini-Hochberg. |

Name the layer if the plan has a `scale` step: without `layer="log1p"` the test reads the scaled
values, whose fold changes mean nothing.

cytoplex returns every gene of every group, ordered by the statistic. `FindAllMarkers` drops most of
them. Its filter and order, written out:

```python
import polars as pl

markers = atlas.rank_genes_groups(
    "louvain", layer="log1p", correction="bonferroni", pts=True
).collect()
seurat_like = markers.filter(
    pl.max_horizontal("fraction_in_group", "fraction_in_reference") >= 0.01,
    pl.col("log_fold_change").abs() >= 0.1,
    pl.col("p_value") < 0.01,
).sort("group", "p_value", maintain_order=True)
```

A filter for a short list of genes that are higher in the group and seen in a quarter of its cells:

```python
top = markers.filter(
    pl.col("adjusted_p_value") < 0.05,
    pl.col("log_fold_change") >= 1,
    pl.col("fraction_in_group") >= 0.25,
)
```

**Fold changes of about 25 or more, up or down.** The gene is absent from one side. cytoplex, as
scanpy, adds 1e-9 to both averages, so such a ratio is huge but says only "absent"; Seurat adds 1
to each side's sum, which gives smaller numbers that depend on the size of the group. Filter on the
fractions, and do not rank genes by fold change alone.

**P-values.** Clusters are found in the same data they are tested on, and cells of one sample are not
independent, so these p-values are far too small in both packages. Use them to order genes. To compare
conditions, sum the cells per sample (`aggregate`) and use `differential_expression`.

## What cannot be matched

- **The neighbour graph's weights.** Seurat weighs an edge by the neighbours two cells share; cytoplex
  uses UMAP's weights, as scanpy.
- **Clusters, cell by cell.** The graph and the random numbers differ. On pbmc3k, changing only the
  seed already moves clusters about as much as Seurat's graph does; the number of components and
  scaling move them more.
- **The UMAP picture.** Seurat draws it with `uwot`, cytoplex with its own version of `umap-learn`'s
  method.
- **The constant in the fold change**, above.
