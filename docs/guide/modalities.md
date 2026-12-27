# Several modalities

CITE-seq measures RNA and surface proteins in the same cells, a multiome kit RNA and open
chromatin. A cytoplex store can hold several such **modalities**, each with its own features
and layers, next to what belongs to the cells as a whole: shared cell columns, and embeddings
and graphs made from all modalities together.

!!! note "Not yet"

    `convert` writes such a store from a 10x file, with the cells and nothing else at the joint
    level. Saving several atlases as one store, for example after quality control of each, and
    storing joint embeddings such as `X_totalVI` below are still being made
    ([issue 56](https://github.com/datavil/cytoplex/issues/56)).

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

A step that needs genes or a layer, such as `log1p`, is refused there with
[`CP-E131`](../errors.md#cp-e131), which lists the modalities.

Writing `joint` is refused as well ([`CP-E133`](../errors.md#cp-e133)): the new store would not
have the modalities. Keep the results by moving them to a modality, as below.

## Move columns between the two

Cells are matched by their ID, so `join_cells` brings a joint clustering to a modality:

```python
labels = joint.cells.to_polars().select("cell_id", "leiden")
protein = protein.join_cells(labels, on="cell_id")
protein.rank_genes_groups("leiden", layer="counts").collect()
```

## Everywhere a path is asked for

A modality is a complete store inside the other one, at `modalities/<name>`. That path works
wherever cytoplex reads a store, also when `cite.cpx` is a single file:

```python
cp.scan("cite.cpx/modalities/rna")
```

It is how `explain()`, a plan saved with `to_json()` and the record in a written store name a
modality.
