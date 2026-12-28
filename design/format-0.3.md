# Store format 0.3: a proposal

Status: decisions 1 to 4 were accepted by the user on Dec 19, 2026, and 8 on Dec 21, 2026; 5
to 7 are still recommendations. Steps 1 and 5 to 8 of §9 are built. It covers
[#16](https://github.com/datavil/cytoplex/issues/16) and
[#42](https://github.com/datavil/cytoplex/issues/42) in one format change, and splits the work
for [#51](https://github.com/datavil/cytoplex/issues/51). The rules move to
[format.md](../docs/format.md), which stays the contract, as each step lands.

This file is in `design/` and not in `docs/`, because `scripts/docs_hooks.py` puts every page
under `docs/` on the docs site.

**In short:** a store of one modality keeps the layout it has today. A store of several
modalities is a folder of such stores, plus a joint level for what belongs to the cells as a
whole. Each modality is a complete store, so the existing readers, plans and algorithms can
work on it.

## 1. Decisions

| # | Question | Recommendation | Why |
| --- | --- | --- | --- |
| 1 | How do several modalities sit in one store (§4)? | **Equal modalities under `modalities/<name>/`**, each a complete store, with a joint level at the root | Most of the code is reused, no modality is special, and it matches MuData |
| 2 | May modalities hold different cells (§4.3)? | **Yes.** Each keeps its own cell table; cells are matched by `cell_id` | Quality control drops different cells per modality. Filling the gaps with empty rows would make "not measured" look like zero |
| 3 | What marks a gene column as computed from the cells (§3)? | **`"from_cells": true`** on the column in `schema.json`, read only by `aggregate()` | Fixes #16 and changes nothing else. Using `lineage` instead would make stored `highly_variable` columns unreadable after a cell filter |
| 4 | Does every new store become 0.3, plain RNA too (§6)? | **Yes** | Keeps the rule "one release writes one version". The cost: cytoplex 0.3.x and older cannot read any store the new release writes |
| 5 | Does a 10x file with proteins split by itself on `convert` (§7.2)? | **No, only when asked** with `modalities=` | Existing scripts keep their result. The default can change later without a format change |
| 6 | What does `Atlas.modality(name)` return (§7.1)? | **An `Atlas`**, not today's placeholder `Modality` handle | Every existing method then works on a modality. `modality()` always raises today, so no working code breaks, though the public `Modality` class goes away |
| 7 | Do proteins and peaks keep the names `genes` and `gene_id`? | **No**: the axis is `features`, its key `feature_id` and its file `features.parquet` (#74) | `genes` was wrong for proteins and peaks, and renaming before 0.3 is released costs one format change instead of two. Stores of 0.1 and 0.2 keep their names and are still read |
| 8 | What else goes into this change (§8)? | **Three small rules, nothing more** | Each is nearly free now and would cost a version later |

Decisions 1 to 4 and 8 are accepted. Decisions 5 to 7 wait for the step that uses them.

## 2. What is there today

Verified by reading the code at `30e236e`. Nothing was run.

- **Version check.** `open_atlas_schema` checks `format_version` before it reads `schema.json`.
  An unknown version is `CP-E115`, which names the versions that can be read
  (`store_version.rs`, `store_schema.rs`).
- **Strict `schema.json`.** Unknown keys are refused (`deny_unknown_fields` in `schema.rs`,
  `schema_column.rs`), so any new key needs a new version.
- **Reserved names.** `modalities` is reserved at the root (format.md §2). A provisional
  `ModalitySchema` exists, and both the store reader and the plan JSON refuse a list that is not
  empty.
- **One input per plan.** A plan is a chain from one scan of one path. Layers, tables,
  embeddings and graphs are all found relative to that path.
- **CITE-seq files today.** The 10x importer keeps every feature in one gene table, with
  `feature_type` as a column.
- **`.h5ad` import** leaves out `varp` and `uns` (`obsm`, `varm` and `obsp` too until issue 57), and reads `raw` only
  with `raw_layer`.

## 3. Issue 16: gene columns that describe the cells

`aggregate()` keeps the gene columns that have no `lineage` (`kept_gene_columns`). Columns from
`highly_variable_genes()` have none, so in `schema.json` they look like imported ones.

**The smallest change** is one optional key on a gene column:

```json
{"name": "highly_variable", "dtype": "Boolean", "from_cells": true}
```

- It means: these values were computed from the cells of this store. It is written only when
  true.
- `highly_variable_genes()` sets it on all its columns, in the plan as well as in the store. The
  issue also happens in a lazy plan, before anything is saved.
- `with_features()` sets it when the expression reads a layer, or a gene column that has
  `from_cells` or `lineage`. `feature_column("chromosome") == "MT"` reads neither and is kept.
- A column with `lineage` does not need the key. The sink drops `lineage` in some cases (for
  example when the layer it names is not written), and must then write `from_cells` instead.
- A later store that carries the column copies the key. An import or a `join_features` never sets
  it.
- Only `aggregate()` reads it. Cell filters, `CP-E301` and `.recompute()` stay as they are.

Limits: stores already written have no mark, so they keep today's behaviour until
`highly_variable_genes()` runs again. The mark is also lost through `.h5ad`.

The second rule (`with_features()`) goes a little beyond the issue. It closes the same gap: a column
computed from two layers has no `lineage` either (`single_layer` in `sink.rs`).

## 4. Several modalities in one store

### 4.1 Three layouts

| | A. Main modality at the root | **B. Equal modalities (recommended)** | C. One gene table for all |
| --- | --- | --- | --- |
| Idea | RNA sits at the root as today, the others in `modalities/` | Every modality in `modalities/`, joint data at the root | All features in one matrix, with a `modality` column |
| Reuse of existing code | High | High | Highest for reading, low for the steps |
| `cp.scan(store)` gives | RNA | The joint level; `.modality("rna")` gives RNA | Everything mixed |
| Cells measured in one modality only | Protein-only cells have no place, or become empty RNA rows | Natural | Empty rows |
| RNA's own `X_umap` next to a joint `X_umap` | Clash | Both fit | Clash |
| Separate layers and tile sizes | Yes | Yes | No: every layer spans all features |
| MuData round trip | Loses the split between RNA and joint data | Direct | Needs rebuilding |
| Main risk | Every rule has an exception for the main modality | One extra step to reach RNA | Forgetting a filter normalizes RNA and protein together |

A is more convenient if RNA is always the main data. B costs one `.modality("rna")` and has no
special cases. C is what a CITE-seq import gives today, and is the problem #42 describes.

### 4.2 Layout B on disk

```
cite.cpx/
  zarr.json              format_version "0.3"
  schema.json            n_features 0, no layers, "modalities": [...]
  provenance.json        how the joint level was made
  cells.parquet          every cell of any modality, with the shared columns
  features.parquet       0 rows
  layers/                empty
  embeddings/            joint embeddings (totalVI, MOFA, a joint UMAP)
  graphs/                joint graphs (weighted nearest neighbours)
  modalities/
    zarr.json
    rna/                 a complete store: tables, layers, embeddings, graphs, provenance
    protein/             a complete store
```

New in the root's `schema.json`, after `graphs`:

```json
"modalities": [
  {"name": "rna", "same_cells": true},
  {"name": "protein", "same_cells": false}
]
```

| Part | Where it lives |
| --- | --- |
| Layers, gene table | Only in a modality. Gene IDs are unique within a modality, not across them |
| Embeddings and graphs of one modality | In that modality, over its own cells |
| Joint embeddings and graphs | At the root, over the root's cells |
| Cell columns of one modality (`n_features`, QC) | In that modality's `cells.parquet` |
| Shared cell columns (`donor`, `cell_type`) | In the root's `cells.parquet` |
| Provenance | Each modality records its own plan. The root records its own, or `null` for both `plan` and `source` when it was only assembled from modalities |

Rules:

1. A modality follows every rule of a store. Its `zarr.json` repeats the root's
   `format_version`, and the two must agree. This changes §3, which says the version lives only
   at the root.
2. A modality cannot contain modalities.
3. A root with modalities has no features and no layers. A root without them is an ordinary store
   and has no `modalities` key.
4. Modality names follow §2.1. The list keeps the order it was given in, unlike the other member
   lists, because MuData records an order too.
5. The whole tree is written in one temporary folder and renamed once, so a store never holds
   half of its modalities. The root `zarr.json` is still written last.
6. A modality is never replaced in place. Changing one means writing a new store.

### 4.3 Shared and separate cells

- Every cell of a modality must be in the root's cell table. Order: the first modality's cells,
  then the cells that each later modality adds. An imported MuData file keeps its own order.
- `cell_id` is the link, so there is no separate index to keep in step.
- `same_cells` is `true` when a modality has exactly the root's cells in the same order. Joint
  steps can then read blocks side by side without matching IDs. The writer works it out.
- All modalities of a store use the same cell block size `C`. Each has its own gene block size
  `G`, because 150 proteins and 200,000 peaks need different tiles.

The cost is that cell IDs are stored once per modality and once at the root. I expect that to be
small next to the matrices, but have not measured it.

## 5. A store with one modality

It is today's layout, with no `modalities` folder or key. The differences from 0.2 are the
version string and `from_cells` on the columns that need it. There are no extra files, no extra
reads and no extra step in the API.

`convert` of a file with one feature type always writes this form. A one-modality `.h5mu` file
keeps its modality folder, so its name and joint data survive.

## 6. Reading and compatibility

| Store | New version | cytoplex 0.1.x to 0.3.x |
| --- | --- | --- |
| 0.1, 0.2 | Read as today, never rewritten | Read as today |
| 0.3, one modality | Read | Refused with `CP-E115` |
| 0.3, several modalities | Read | Refused with `CP-E115`, also when a modality's folder is opened directly |

- The refusal is clean: the version is checked first, and the message names the store's version
  and the versions that can be read.
- Plan JSON contains the scanned schema, so older versions also refuse a saved plan that has the
  new keys.
- The release should be 0.4.0, since its stores cannot be read by 0.3.x (package 0.3.0 went
  out on Dec 21, 2026 with store format 0.2).
- **No release between steps 5 and 6 of §9.** Otherwise two different formats would both be
  called 0.3.

The alternative to decision 4 is to write 0.2 whenever nothing new is used. Older versions could
then read plain stores. But any store with `highly_variable_genes()` columns would be 0.3 anyway,
so users would see the version change for no clear reason.

## 7. Python API

All names are proposals.

### 7.1 Reading

```python
store = cp.scan("cite.cpx")
store.modalities  # ["rna", "protein"]
rna = store.modality("rna")  # an Atlas: every existing method works
protein = store.modality("protein")

store.cells.to_polars()  # shared columns
store.embedding("X_totalVI")  # a joint embedding
```

- `scan` returns an `Atlas` in every case (R3). On a root with modalities, a step that needs a
  layer raises an error that lists them.
- `modality(name)` starts a new plan on the stored modality. If the atlas already has steps, it
  raises instead of silently ignoring them.
- Columns move between levels with the existing `join_cells`:

```python
shared = store.cells.to_polars().select("cell_id", "cell_type")
rna = rna.join_cells(shared, on="cell_id")
```

### 7.2 Converting

```python
# 10x: name the modalities by feature type
cp.convert(
    "cite.h5",
    "cite.cpx",
    modalities={"rna": "Gene Expression", "protein": "Antibody Capture"},
)

cp.convert("cite.h5", "cite.cpx")  # as today: one matrix
cp.convert("cite.h5mu", "cite.cpx")  # modalities come from the file
```

A feature type that is in the file but not in `modalities` is an error that lists it, so nothing
is dropped unseen.

Built in #55 with the option recommended in decision 5: without `modalities=` a 10x file stays one
matrix, so existing scripts keep their result. The user confirms this when #55 is merged. Also:

- Every modality has all cells of the file and its whole cell table (a probe matrix has a column
  there), which the joint level has too.
- A file with a single feature type is refused with `modalities=`, as §5 makes it an ordinary store,
  where the name asked for would be lost. Allowing it later breaks nobody.
- The matrix is read once: each cell block is divided among the modalities' writers.

### 7.3 Writing

```python
cp.sink_modalities(
    {"rna": rna.filter(...), "protein": protein.filter(...)},
    "clean.cpx",
    cells="shared",  # only cells kept in every modality; "all" keeps each one's own
)
```

- Built in #56. `cells` has no default. Atlases that are all modalities of one store keep its joint
  level, cut to the kept cells; others start with a table of cell IDs.
- The modalities are written one after the other, so peak memory is about that of the largest
  one (measured, see `performance.md`).
- The joint level is then worked on like any atlas, because neighbours, clustering and UMAP need
  an embedding and not a layer:

```python
joint = (
    cp.scan("clean.cpx")
    .with_embedding("X_totalVI", latent)
    .neighbors("X_totalVI")
    .leiden(seed=0)
)
joint.sink_zarr("joint.cpx")  # the modalities are copied along
```

If such a plan filters cells, the first version refuses to write it (`CP-E134`) and points to
`sink_modalities`. It must never drop modalities silently.

### 7.4 MuData

```python
cp.scan("clean.cpx").sink_h5mu("clean.h5mu")
```

| `.h5mu` | cytoplex 0.3 |
| --- | --- |
| `mod/<name>` (an AnnData) and the `mod-order` attribute | `modalities/<name>/` and the list order |
| `obs` | Root `cells.parquet` |
| `obsm`, `obsp` | Root `embeddings/`, `graphs/` |
| `obsmap`, `varmap` (1-based positions, 0 for absent) | Not stored; rebuilt from the IDs on export |
| `var`, `varm`, `varp`, `uns` | Not stored; `var` is rebuilt on export |
| `axis` 0 (shared cells) | Supported. Files with axis 1 or -1 are refused |

Points to handle:

- MuData copies modality columns into the global `obs` as `rna:n_genes`. cytoplex forbids `:` in
  column names. The import leaves out such a column if the modality has it, and otherwise moves
  it to the modality.
- MuData warns when two modalities share a feature name. Export should name those features.
- `obsm` can hold a true/false column per modality. It says nothing the IDs do not, so the import
  skips it.
- A `.h5mu` file starts with a 512-byte header that names its format. `mudata` reads a file
  without it, but warns, so the export writes it.

The import was built in #58, which settled what this section left open:

- The global copy of a column can differ from the modality's. The modality's is kept, as `mudata`
  does when it reads the file, and a warning names the other one.
- Only the index gives the cell IDs. With `on_duplicate_ids="suffix"` repeated cells are told
  apart by `obsmap`.
- The warning also names a global `uns`, and `var`, `varm` and `varp` where they hold more than copies.
- A file with one modality keeps it as a modality.

The export was built in #59 and settled the rest (format.md §12.2):

- The global `var` holds the feature names alone. `mudata` tells repeated names apart by `varmap`, so
  it needs nothing else; it warns about them whatever the file holds.
- Cells that no modality has are written, though `mudata` drops them when it reads.
- An atlas without modalities is refused (`CP-E135`), and so is a joint embedding named like a
  modality (`CP-E124`), since `mudata` replaces what `obsm` has under that name.

Sources: MuData's
[format specification](https://github.com/scverse/mudata/blob/main/docs/io/spec.md),
[data model](https://github.com/scverse/mudata/blob/main/docs/io/mudata.md),
[axes notebook](https://github.com/scverse/mudata/blob/main/docs/notebooks/axes.ipynb) and
[reader and writer](https://github.com/scverse/mudata/blob/main/src/mudata/_core/io.py), read at
commit `ba8154e9d6` (Dec 18, 2026). The specification calls itself a request for comments. The
header, `obsp`, `varp` and the encoding attributes are from the code, not the specification.

## 8. What else belongs in this change

Included:

1. **Extra attributes on embeddings and graphs are ignored by readers.** The code already does
   this. Writing it down makes the PCA variances (#47) a normal part of the format instead of an
   exception, and lets LSI (#46) store its own values without a new version.
2. **An optional `member` in `provenance.json`'s `source`**, such as `mod/rna` or
   `Antibody Capture`: which part of the input file a modality came from.
3. **The same `C` for all modalities of a store** (§4.3). Loosening this later is easy.
   Requiring it later is not.

Left out, because nothing planned needs them:

| Idea | Why not now |
| --- | --- |
| Dense layers | CLR and dsb values fit a sparse layer; protein panels are small |
| `varp`, `uns` | No step reads them |
| A type per modality (`rna`, `protein`, `atac`) | The name is enough, and MuData has none |
| Chromosome positions for peaks | Ordinary gene columns hold them |
| A new default `G` (task 12.14) | A writer setting, not a format change |

## 9. Work split

Sizes: S is a local change, M a feature in one or two crates, L a feature across crates. Each
step can land alone.

**Without the new format**, in any order, before or after it:

| Step | Size | Notes |
| --- | --- | --- |
| 1. Docs: split a CITE-seq file by `feature_type` before normalizing | S | Useful now; listed in #51 |
| 2. TF-IDF and LSI (#46) | M | Works on a store that holds only peaks |
| 3. CLR for protein counts; dsb as its own issue | M each | dsb also needs the empty droplets |
| 4. Import `obsm` and `obsp` from `.h5ad` (done, issue 57) | M | Step 10 needs it for joint embeddings |

**The format**, in this order:

| Step | Size | Needs | Notes |
| --- | --- | --- | --- |
| 5. Format 0.3 in `format.md`, the version bump and `from_cells` (#16) | M | Decisions 1 to 4 | First save a test store written by the 0.2 writer, as was done for 0.1. Update the plan JSON schema |
| 6. Read and write modalities in the store crate | M | 5 | One atomic write for the tree. The checksum rule must cover every `provenance.json` |
| 7. `Atlas.modality(name)`, `modalities`, `schema()` | M | 6 | Includes the overwrite check below |
| 8. `convert(..., modalities=)` for 10x files and folders | M | 7 | First visible result for CITE-seq users |
| 9. `sink_modalities`, and `sink_zarr` and `collect` on a joint atlas | L | 7 | |
| 10. `.h5mu` import | L | 4, 6 | Reads each `mod/<name>` with the `.h5ad` importer, which must learn to start at a group |
| 11. `.h5mu` export | M | 7 | Check by opening the file with `mudata` |

**After the format:**

| Step | Size | Needs | Notes |
| --- | --- | --- | --- |
| 12. Weighted nearest neighbours | L | 9 to store the result | The algorithm needs two embeddings of the same cells, so it can be built earlier on one atlas with `with_embedding`. Built in #62 (`weighted_neighbors`): graphs and weights are ordinary members of the joint level, no format change |
| 13. `concat` of stores with modalities | M | 9 | Built in #63: each modality as alone, the joint level gives the cell IDs. Stores with different modalities are refused; no format change |

**Suggested order:** 1, 5, 6, 7, 8, 9, then 4, 10, 11, with 2, 3 and 12 as wanted. Step 5 alone
closes #16. Steps 6 to 11 close #42. A release makes sense after step 9: CITE-seq then works from
file to saved result.

**Step 8** is done (#55), and step 1 (#52): see §7.2.

**Step 7** is done (#54). `sink_zarr`, `sink_h5ad` and `to_anndata` on a joint atlas are refused
with `CP-E133` until step 9, `collect` runs, and `schema()` lists only the name and `same_cells`
of each modality: the rest is in `modality(name).schema()`.

**Overwrite check for step 7.** Done with step 6. A sink refused a target inside its input, but
not a target that contains its input (`sink.rs`). With modalities, a plan on
`cite.cpx/modalities/rna` could overwrite `cite.cpx` and delete the protein data. Both that and
writing into a `modalities/` folder are now `CP-E118`.

## 10. Assumptions to check while building

- The steps that need only cells (`neighbors`, `leiden`, `umap`, the sinks) work on an atlas with
  no features and no layers. The tiling code allows zero features, and the block stream has a path
  without layers. I found no test of the whole chain.
- Matching cells by ID is fast enough at 200,000 cells.
- The `.h5ad` importer can be pointed at a group inside a file. Its functions take member names,
  but some read the file's root.
- The HDF5 library can write the 512-byte header space. It has the setting; cytoplex does not use
  it yet.
