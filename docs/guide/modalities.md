# Several modalities

CITE-seq measures RNA and surface proteins in the same cells, a multiome kit RNA and open
chromatin. A cytoplex store can hold several such **modalities**, each with its own features
and layers, next to what belongs to the cells as a whole: shared cell columns, and embeddings
and graphs made from all modalities together.

## Make one from a 10x file

Cell Ranger writes RNA and proteins into one matrix and gives every feature a type. Name a
modality for each type:

```python
import cytoplex as cp

cp.convert(
    "cite.h5",
    "cite.cpx",
    modalities={"rna": "Gene Expression", "protein": "Antibody Capture"},
)
```

This works for the `.h5` file and for the folder with `matrix.mtx`. Every feature type in the
file needs a name: one you leave out is an error that lists it
([`CP-E120`](../errors.md#cp-e120)), so no data goes missing unseen. Both modalities have all
cells of the file.

Without `modalities=`, all features end up in one matrix. That needs care before normalizing:
see [below](#split-an-atlas-loaded-as-one-matrix).

## Make one from a MuData file

```python
cp.convert("cite.h5mu", "cite.cpx")
```

An `.h5mu` file, as `mudata` and `muon` write it, has its modalities already, so there is nothing to
name. They keep their names and their order, and each has the layers, columns, embeddings and graphs that
`convert` reads from an `.h5ad` file. What the file holds for all of them together, `obs`, `obsm` and
`obsp`, becomes what the store's modalities share.

Good to know:

- **Different cells are fine.** Cells are matched by their name. The store as a whole lists the cells
  of the file's `obs`, in that order.
- **Columns such as `rna:n_genes`** in the shared `obs` are MuData's copies of a modality's column. A
  copy is dropped, and a column that only the shared table has is moved to its modality.
  If the copy and the original differ, you keep the original and a warning tells you.
- **What a store has no place for** is named in a warning: `uns`, and `var`, `varm` and `varp` of all
  modalities together.
- **The options** of `convert` count for each modality. `layer="counts"` names the matrix `X` of
  each, `raw_layer=` is for those that have a `raw`, and `symbol=` for those that have the column.
- **Refused** ([`CP-E120`](../errors.md#cp-e120)): files whose modalities share genes instead of cells
  (`axis=1` or `-1`), a MuData inside another one, and MuData `.zarr` folders. The message says what to
  do.

`scan` does not open an `.h5mu` file directly; convert it first. The way back is
[`sink_h5mu`](#write-a-mudata-file).

## Open the store and take one modality

```python
import cytoplex as cp

store = cp.scan("cite.cpx")
store.modalities  # ["rna", "protein"]

rna = store.modality("rna")
protein = store.modality("protein")
```

`rna` is an ordinary atlas, so everything else in these docs works on it. The two may have
different cells, as quality control drops other cells in each.

```python
rna = (
    rna.normalize_total(1e4, layer="counts")
    .log1p()
    .pca(n_components=2, seed=0)
    .neighbors(n_neighbors=5)
    .leiden(seed=0)
)
rna.sink_zarr("rna.cpx")
```

This writes an ordinary store with the RNA alone. Saving over `cite.cpx` is refused, since that
would delete the protein data.

Take the modality first and add steps after: `modality()` on an atlas that has steps already
is an error, as the modality would not have them.

## Clean each modality and save them together

Filter each modality by its own measures, then save both as one new store with
`sink_modalities`:

```python
rna = store.modality("rna").filter(cp.qc.features_detected(layer="counts") >= 5)
protein = store.modality("protein").filter(cp.qc.total_counts(layer="counts") >= 3)

cp.sink_modalities({"rna": rna, "protein": protein}, "clean.cpx", cells="shared")

clean = cp.scan("clean.cpx")
```

`cells` says which cells to keep, and has no default because the choice changes your data:

- `"shared"` keeps the cells that passed in every modality, in one order. Row 10 is then the same
  cell in both, which joint work needs. A cell that only the protein filter drops is gone from
  the RNA too.
- `"all"` keeps each modality's own cells. The store as a whole lists every cell that at least one
  of them has.

Every step you added is saved with its modality: layers, columns, embeddings and graphs. The
shared cell columns, embeddings and graphs of `cite.cpx` come along, cut to the cells kept.

The atlases can also come from ordinary stores, for example one for RNA and one for proteins.
Their cells are matched by ID, so both must name a cell alike. The new store then has no shared
columns yet; if one of the atlases is a modality of a store that has some, a warning names what is
left behind.

The modalities are written one after another, so memory is about what the largest one needs, not the
sum.

## Combine samples

`concat` joins stores that have the same modalities, as it joins stores with one matrix:

```python
cp.concat(["s1.cpx", "s2.cpx"], "samples.cpx")

samples = cp.scan("samples.cpx")
samples.modalities  # ["rna", "protein"]
samples.modality("rna").cells.to_polars()["sample"]  # "s1" or "s2"
```

Each modality becomes what `concat` makes of that modality alone, with the same options: `join="inner"`
keeps the features every sample has, `join="outer"` those of any. The shared cell columns are joined
too, and the column `sample` is in both places.

Good to know:

- **Different cells are fine.** A cell that a sample has in the RNA only is in the RNA only
  afterwards.
- **The same `cell_id` in two samples** is an error
  ([`CP-E101`](../errors.md#cp-e101)), also if one has it in the RNA and the other in the proteins, as they
  are different cells. `on_duplicate_ids="suffix"` gives the later one a new ID, the same in all its modalities.
- **Samples with other modalities** are refused ([`CP-E104`](../errors.md#cp-e104)), so that none goes
  missing unseen. Modalities are matched by name, in any order. If one sample calls its proteins `adt`,
  save it under the other name first:

    ```text
    s2 = cp.scan("s2.cpx")
    modalities = {"rna": s2.modality("rna"), "protein": s2.modality("adt")}
    cp.sink_modalities(modalities, "s2_renamed.cpx", cells="all")
    ```

- **To join what they share**, pass one modality of each by its path, such as
  `"s1.cpx/modalities/rna"`. This is also the way to combine it with a store that has only RNA.
- **Embeddings and graphs are left out**, the joint ones too, as they were made from one sample. Compute
  them on the combined store.
- **MuData files** need `convert` first.

Run `normalize_dsb` on each sample before this step: it needs the empty droplets of that sample.

## Work on all modalities together

`store` itself holds what the modalities share. It has no features and no layers, and what needs
neither works on it:

```python
store.cells.to_polars()
store.embedding("X_totalVI").to_numpy()

joint = (
    store.neighbors("X_totalVI", n_neighbors=5).leiden(seed=0).umap(seed=0).collect()
)
```

An embedding made elsewhere, such as totalVI's, is added with `with_embedding`.

A step that needs genes or a layer, such as `log1p`, is refused there with
[`CP-E131`](../errors.md#cp-e131), which lists the modalities.

To make a joint graph from the RNA and the proteins themselves, see
[One graph from two modalities](#one-graph-from-two-modalities).

Save the result with `sink_zarr`. The new store has the joint results and an exact copy of every
modality:

```python
joint.sink_zarr("joint.cpx")

saved = cp.scan("joint.cpx")
saved.modalities  # ["rna", "protein"]
saved.modality("rna")
```

This works as long as the steps keep all cells. After a `filter`, `take_cells` or `sample`
`sink_zarr` is refused ([`CP-E134`](../errors.md#cp-e134)), since the modalities would still have the
cells you removed: filter the modalities and use `sink_modalities` instead. `sink_h5ad` and
`to_anndata` hold one matrix, so they take one modality at a time
([`CP-E133`](../errors.md#cp-e133)). For one file with all of them, write a MuData file.

## Write a MuData file

`sink_h5mu` writes the store as an `.h5mu` file, for `muon` and other tools that read MuData:

```python
cp.scan("clean.cpx").sink_h5mu("clean.h5mu", layer="counts")
```

Each modality is written as `sink_h5ad` would write it alone, with its layers, columns, embeddings and
graphs. What the store has for all modalities together becomes the global `obs`, `obsm` and `obsp`.
Steps on the joint level are computed and written too, so `store.neighbors("X_totalVI").leiden()`
can end in `sink_h5mu` as well as in `sink_zarr`. Steps that change the cells are refused
([`CP-E134`](../errors.md#cp-e134)), as there.

`layer` names the matrix that becomes `X`: one name for every modality, or one for each, such as
`{"rna": "log1p", "protein": "clr"}`. Without it, a modality's default layer is `X`. A modality that
has no default layer gets no `X`, and all its matrices are under `layers`.

Good to know:

- **The same feature name in two modalities**, such as a gene and a protein both called `CD4`, is
  reported in one warning. The data are right, but `mudata` warns too, and `mdata[:, "CD4"]` does not
  say which one is meant. `mdata.var_names_make_unique()` in Python tells them apart.
- **A cell that no modality has** is in the file, but `mudata` leaves it out when it reads one.
- **Memory** is about what the largest modality needs, as they are written one after another. A
  `memory_limit` has to be larger: the needs of all modalities are added up, as the system may keep
  what an earlier one freed.
- **An atlas without modalities** is refused ([`CP-E135`](../errors.md#cp-e135)): use `sink_h5ad`.
- **A joint embedding named like a modality** is refused ([`CP-E124`](../errors.md#cp-e124)), since
  MuData keeps something else under that name.

`cp.convert("clean.h5mu", "again.cpx")` gives the store back.

## Move columns between the two

Cells are matched by their ID, so `join_cells` brings a joint clustering to a modality:

```python
labels = joint.cells.to_polars().select("cell_id", "leiden")
protein = protein.join_cells(labels, on="cell_id")
protein.rank_genes_groups("leiden", layer="counts").collect()
```

## Normalize the proteins

Protein counts are not like RNA counts: a panel has few features, each is seen in most cells, and a
few abundant proteins would decide a cell's total. `normalize_clr` takes the place of
`normalize_total` and `log1p` for them:

```python
protein = store.modality("protein").normalize_clr(layer="counts")
protein = protein.pca(n_components=2, seed=0).neighbors(n_neighbors=5).leiden(seed=0)
protein.sink_zarr("protein.cpx")
```

A count `x` becomes `log1p(x / g)`, where `g` is a geometric mean, `exp(mean(log1p(x)))` with the
zeros counted in. Zeros stay zeros. What the mean is over is your choice:

| | `g` is over | Evens out | Same as |
| --- | --- | --- | --- |
| `per="cell"` (default) | the proteins of one cell | how many counts the cells have | Seurat `margin = 2`, muon `axis=1` |
| `per="feature"` | the cells of one protein | how strongly the antibodies stain | Seurat `margin = 1`, muon `axis=0` |

The default differs from the one in Seurat and muon, which is per protein. Per cell is what Seurat's
own guide to weighted nearest neighbours uses, and what the
[single-cell best practices](https://www.sc-best-practices.org/surface-protein/normalization)
recommend: without it, cells with more counts look different for that reason alone. With
`per="feature"` a value depends on which other cells are in the data, so filter first.

The means are over the cells and features that reach the step. Give it the proteins alone, never a
matrix with the genes in it, and remove proteins that did not work before it. Seurat's and muon's
formula, which this is, never gives a negative value; it is not the centred log-ratio of the
textbook, whose values sum to 0 in every cell.

### With the empty droplets: dsb

Antibodies that float free in the sample give every droplet some counts, also those without a cell.
If you have the raw matrix of the same sample, the one with every barcode (`raw_feature_bc_matrix`
of Cell Ranger), `normalize_dsb` uses its empty droplets to tell a bound protein from this background,
as the R package `dsb` does. Convert the raw matrix like the filtered one, then:

```python
raw = cp.scan("raw.cpx").modality("protein")
protein = store.modality("protein")

background = raw.dsb_background(protein, layer="counts")
protein = protein.normalize_dsb(background, layer="counts")
protein.sink_zarr("protein_dsb.cpx")
```

1. **`dsb_background` reads the raw matrix now** and gives a small table: the mean and the standard
   deviation of `log(count + 10)` of each protein, over the empty droplets. A droplet is empty if it is
   none of the cells you pass and has 32 to 999 protein counts (`min_counts`, `max_counts`). The best range
   depends on how deep the proteins were sequenced, so look at the totals of the raw matrix. The column
   `n_droplets` says how many were found: there should be thousands.
2. **`normalize_dsb` subtracts that mean and divides by that standard deviation.** It then removes
   the noise of each cell, estimated from the proteins the cell does not bind. If your panel has isotype
   controls, name them, as they make this estimate better:
   `isotype_controls=["Mouse-IgG1", "Rat-IgG2b"]`. `denoise=False` leaves this second step out.

**What the values mean.** 0 is the level of an empty droplet, and 5 is five standard deviations above
it. That makes a threshold such as 3 or 4 meaningful for each protein. Values can be negative, and
the layer is dense: every protein has a value in every cell. So:

- Use the layer as it is for `pca`, `neighbors`, plots and thresholds. Do not run `normalize_total`,
  `log1p` or `normalize_clr` on it; they are for counts.
- `scale` is not needed. The values share a unit already.
- `rank_genes_groups` ranks proteins by it well, but the fold changes it reports assume logarithms of
  counts and mean nothing here.
- Give it the proteins alone. On a matrix with all the genes the layer would be huge.

**What can go wrong:**

- *Fewer than 2 droplets are empty*: the store is the filtered matrix, or the range does not fit.
- *No cell_id of it is in the raw store*: the cells were renamed, for example by `concat`. Run dsb on each
  sample before you combine them. Each sample has its own background anyway.
- *No background variation*: a protein has the same count in every empty droplet, often 0. Take it out
  before the step, or let more droplets in.
- *Hardly varies* (a warning): the standard deviation of a protein is below 0.05, so its values become very
  large. Check that protein.

No raw matrix? Use `normalize_clr`.

## One graph from two modalities

RNA tells some cell types apart, surface proteins others: CD4 and CD8 T cells have nearly the same RNA
but different proteins. `weighted_neighbors` builds one neighbour graph from both and decides **for each
cell** how much each modality counts. It is the method of Seurat's `FindMultiModalNeighbors`
(weighted nearest neighbours, Hao et al. 2021).

Start from a store saved with `cells="shared"`, so that row 10 is the same cell in both modalities.
Compute an embedding of each, add both to the joint level, and build the graph:

```python
clean = cp.scan("clean.cpx")

rna = clean.modality("rna").normalize_total(1e4, layer="counts").log1p()
rna = rna.pca(n_components=3, seed=0)
protein = clean.modality("protein").normalize_clr(layer="counts")
protein = protein.pca(n_components=2, seed=0)

joint = (
    clean.with_embedding("rna_pca", rna.embedding("X_pca").to_numpy())
    .with_embedding("protein_pca", protein.embedding("X_pca").to_numpy())
    .weighted_neighbors({"rna": "rna_pca", "protein": "protein_pca"}, n_neighbors=5)
    .leiden(graph="shared_neighbors", seed=0)
    .umap(seed=0)
)
joint.sink_zarr("weighted.cpx")
```

This data is tiny. For real data, leave `n_neighbors` at its default of 20 and use more components: Seurat's
guide takes 30 of the RNA and 18 of a panel of 25 proteins.

The names in the mapping are yours; the weight columns take them. The step adds:

| | What it is | Seurat's name |
| --- | --- | --- |
| graph `connectivities` | what `umap`, `leiden` and `diffmap` read by default | - |
| graph `distances` | each cell's 20 neighbours | `weighted.nn` |
| graph `shared_neighbors` | how many of their neighbours two cells share, from 0 to 1 | `wsnn`, which Seurat clusters |
| cell columns `rna_weight`, `protein_weight` | how much each modality counted for the cell; they add up to 1 | `RNA.weight`, `ADT.weight` |

`leiden` runs on `connectivities` or on `shared_neighbors`. Take the second to follow Seurat.
`into="wnn"` puts `wnn_` before all names, to keep the graph of a `neighbors` step beside them.

**Look at the weights.** A weight near 1 means that this modality alone describes the cell well. If one
modality wins nearly everywhere, the graph is close to a graph of that modality alone: check the
other's normalization and its number of components.

Good to know:

- **Every row is scaled to length 1**, as in Seurat, so only the direction of a cell in an
  embedding counts. Leave out components that hold noise when you compute the PCA.
- **The rows must match.** `with_embedding` takes the rows in the order of the cells. With
  `cells="all"` the modalities may have different cells, and the shapes do not fit or, worse, fit by chance.
- **Any two embeddings work**, also LSI of chromatin or one made elsewhere, and also in a store without
  modalities.
- **The neighbours are exact.** Seurat searches approximately and misses some, so its results on the
  same embeddings differ a little for most cells and much for a few.
  The time grows faster than the number of cells: 10 seconds for 100,000 on an Apple M4 Pro, so expect
  minutes for several hundred thousand.
- **Remove cells without counts first.** In an embedding where their rows are all zeros, such as an LSI,
  they come out as near neighbours of every other cell. If thousands of cells then share the same
  neighbours, the step is refused.

## Split an atlas loaded as one matrix

A 10x file converted without `modalities=` gives one atlas with genes and proteins side by side.
Split it by `feature_type` **before** normalizing:

```python
import cytoplex as cp

atlas = cp.scan("one_matrix.cpx")
kind = cp.feature_column("feature_type")
rna = atlas.filter(kind == "Gene Expression")
protein = atlas.filter(kind == "Antibody Capture")

rna = rna.normalize_total(1e4, layer="counts").log1p()
```

`normalize_total` divides each cell by its total count. On the whole matrix that total includes
the proteins, and they are few features with many counts: in the two bone marrow samples of the
[clustering tutorial](../tutorials/clustering.md), 140 proteins hold about half of a cell's
counts, and in one cell in ten less than about 20% or more than about 80%. A cell with much protein would then get
lower values for all its genes, though its RNA is the same. Proteins also need a normalization
of their own: see [Normalize the proteins](#normalize-the-proteins).

`convert(..., modalities=)` is the easier way: the split is done once, in the file, and cannot be
forgotten.

## Everywhere a path is asked for

A modality is a complete store inside the other one, at `modalities/<name>`. That path works
wherever cytoplex reads a store, also when `cite.cpx` is a single file:

```python
cp.scan("cite.cpx/modalities/rna")
```

It is how `explain()`, a plan saved with `to_json()` and the record in a written store name a
modality.
