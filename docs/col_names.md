# Names in expressions

How cytoplex turns the names in an expression into the data they read (task 3.5, R6).
The resolver is `cytoplex_core::Resolver`; Python reaches it through `Atlas.resolve`.

## 1. When names resolve

A plan resolves every name once, when the expression is given to it, against what the
plan saw when it was built: the store's `schema.json`, the `feature_id` column of
`features.parquet` (both read by the scan) and the plan's default layer
(`with_default_layer`). The resolved expression names everything in full and is what
the plan stores. Adding a column, a layer or a feature to the store, or setting another
default layer downstream, never changes an expression that is already resolved.

## 2. The axis

`col(name)` names a column of a table, values of the matrix or a component of an
embedding. It has no axis of its own: it takes the one it is used on.

| Used where one value is needed per | `col(name)` can mean |
| --- | --- |
| cell | a column of the cell table, a feature (its values in a layer), a component of a cell embedding |
| feature | a column of the feature table, a cell (its values in a layer), a component of a feature embedding |

- `with_cells`, `select` and `pull` need cells; `with_features` and the `features=` of
  `pca` and the QC metrics need features.
- Combined with an expression of a known axis (`cell_column`, `feature_column`, an
  embedding, a QC metric), a name takes that axis.
- `Atlas.filter` and `Atlas.resolve` take either. They look every name up on both axes
  (`Resolver::infer_axis`):

| The names are found on | Result |
| --- | --- |
| one axis | that axis |
| both axes, for any one of them | `CP-E222`, naming both matches: pass `axis="cells"` or `axis="features"` |
| the cells for one name, the features for another | `CP-E202` |
| neither axis | `CP-E210` |

`axis` takes `"cells"` or `0` and `"features"` or `1`, nothing else (`CP-E215`); one that
does not fit an expression whose axis is known is `CP-E223`. A name found on an axis but
not readable there (removed upstream, out of date, a symbol two features share) counts as
found, so the error about it is the one shown. The plan holds no cell IDs, so without
`axis` a name is never taken for one: the error says to pass `axis="features"` for it. The axis is decided when the step is added and is
part of the plan (`FILTER_CELLS`, `FILTER_FEATURES`).

## 3. Full names

`col(name)` takes a short or a full name. A full name is `<prefix>:<rest>`, split
at the **first** `:` (so an ID may contain `:`). There are three forms, each read on the
axis the expression has:

| Form | On the cells | On the features |
| --- | --- | --- |
| `meta:<column>` | `cell_column(column)` | `feature_column(column)` |
| `<layer>:<id>` | `col(feature_id, layer=layer)` | `col(cell_id, layer=layer)` |
| `<embedding>:<component>` | `cell_embedding(embedding, component)` | `feature_embedding(embedding, component)` |

- `<component>` is 0-based and written in decimal, without a sign or leading zeros (`0`,
  `12`).
- Column names never contain `:` (format.md §5.6); member names match
  `[A-Za-z0-9_.-]+` (format.md §2.1).

**Decided by kind, not by syntax.** No prefix is reserved and no layer or embedding
name is forbidden: a layer may be named `meta`, and a layer and an embedding may share a
name (format.md §2.1). The resolver tries every form against the schema and keeps
those that exist:

- `meta:<column>` matches if the table of the axis has that column.
- `<layer>:<id>` matches if `layer` is a layer and, on the cells, `id` is a feature ID. On
  the features `id` is a cell ID; whether the cell exists is checked when the plan runs.
- `<embedding>:<component>` matches if `embedding` is an embedding of the axis and
  `component` is below its width.

**With `layer=`** the name is always the ID of matrix values, never a column or a
component, and it is not split at `:`. On the cells it is a feature ID, or, when no
feature has that ID, a gene symbol (§4.1); on the features it is a cell ID.

## 4. Short names

A short name has no `:`.

**On the features** it is the feature table column of that name. When there is none it is
taken for a cell ID, read from the feature layer (below). **This is checked late:** the plan
holds no cell IDs (there may be millions, and building a plan reads no table of cells), so an
ID the store does not have is `CP-E210` only when the plan runs, and so is a misspelled
column name; that error says the name is neither. (Used as text or as true or false, it is `CP-E205`
when the plan is built: the values of a cell are numbers.) `feature_column(name)` checks a column when
the plan is built. When a column and a cell share a name, the short name reads the column;
`col(name, layer=...)` reads the cell. Without a feature layer a name that is no column is
`CP-E210` when the plan is built.

**On the cells** it matches:

- the cell table column of that name, and
- the feature of that ID, read from the feature layer (below);
- only when it matches neither: the feature with that symbol (§4.1), read from the feature
  layer. A symbol that two or more kept features share is `CP-E204`, listing their IDs.

The feature layer is the plan's default layer, or without one the layer the latest
`normalize_total`, `log1p` or `scale` wrote (as `pca()` reads, task 7.10), so after
`log1p()` a feature is read log-normalized, as scanpy reads `X`. `collect()` and a store keep
that layer for names: they read the one the store records (format.md §8), until a step writes
another or `with_default_layer` sets one. With none of these, the name of a feature is
`CP-E211`. After `collect()` or `scan`, a step that reads a matrix needs `layer=` or
`with_default_layer`, as a QC metric always does.

A short name never names an embedding (it needs a component). Full names hold feature IDs,
never symbols: the resolved expression is `<layer>:<feature_id>`, which `explain()` shows.

## 4.1 Gene symbols

`col(symbol, by="symbol")` names a feature by its symbol, also when a cell column or
another feature's ID has that name. The symbol is looked up in the `symbol` column
of `features.parquet` (format.md §5.2) and matched exactly (case included; nulls match
nothing). A file that keeps symbols in another column, as CELLxGENE files do, names it when
it is read: `convert(..., symbol="feature_name")`, and the same for `scan` of an `.h5ad`
file, `from_anndata` and `concat`. `select_features(..., by="symbol")` and `pull_features(...,
by="symbol")` follow the same rules. The resolver turns it into the feature's ID once, when the plan is built (R6):
the stored expression is `col(<feature_id>, layer=...)`, so its full name is
`<layer>:<feature_id>`. Symbols need not be unique, so:

| Features with this symbol | Result |
| --- | --- |
| exactly one | that feature's ID |
| none, or no string `symbol` column | `CP-E210` (kind `gene symbol`) |
| two or more | `CP-E204`, listing their IDs in table order |

## 5. One match or an error

There is no priority order.

| Matches | Result |
| --- | --- |
| exactly one | what it names |
| none | `CP-E210`, saying why for each form that could apply |
| two or more | `CP-E201`, listing every full name it matches |
| a feature, no feature layer, and no column | `CP-E211`, listing the layers |

Where two matches have the same full name (a layer `meta` with a feature `cluster`, and a
column `cluster`), `CP-E201` adds the kind to each (`meta:cluster (cell column)`,
`meta:cluster (feature)`); name the column with its constructor and the feature with
`layer=` instead. The short name of a feature that also names a column is `CP-E201`
without a feature layer too, and lists the feature in every layer.

## 6. The other constructors

The resolver checks the names given to every constructor too. With `layer=`, `col` needs
a layer of the store (`CP-E109`).

- `cell_column` / `feature_column`: the column must exist in the cell / feature table
  (`CP-E210`); its stored dtype sets the expression's kind, and every operation on it
  is checked again (`CP-E205`). Ordering (`<`, `<=`, `>`, `>=`) an unordered
  categorical column is `CP-E205`, as pandas raises for unordered categoricals; an
  ordered one compares in category order. The text columns a plan computes (cluster and
  metacell labels, copies of the IDs) are unordered categoricals too, also before they
  are stored, and so are the labels `replace` gives; select clusters with `==` or `is_in`.
  The categories of a replaced column follow the column's. A copy of the IDs has none until
  it is stored, so replaced before that, its new names are sorted as text. The plan holds no categories, so
  ordering an ordered column against a label it does not have, or an ordered column with
  other categories, is `CP-E205` when the plan runs. `==` and `!=` compare labels,
  whatever the categories.
- `cell_embedding` / `feature_embedding`: the embedding must exist (`CP-E109`), be of the
  expression's axis and have the component (`CP-E210`).

Names are compared exactly, case included. Suggestions for close matches are task 8.2.
