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

## 2. Full names

`feature(name)` takes a short or a full name. A full name is `<prefix>:<rest>`, split
at the **first** `:` (so a feature ID may contain `:`). There are three forms:

| Form | Means | Built by |
| --- | --- | --- |
| `meta:<column>` | a column of the cell table | `cell_column(column)` |
| `<layer>:<feature_id>` | feature `feature_id` read from layer `layer` | `gene_expression(feature_id, layer=layer)` |
| `<embedding>:<component>` | component `component` (0-based) of a cell embedding | `cell_embedding(embedding, component)` |

- `<component>` is written in decimal, without a sign or leading zeros (`0`, `12`).
- Column names never contain `:` (format.md §5.6); member names match
  `[A-Za-z0-9_.-]+` (format.md §2.1).

**Decided by kind, not by syntax.** No prefix is reserved and no layer or embedding
name is forbidden: a layer may be named `meta`, and a layer and an embedding may share a
name (format.md §2.1). The resolver tries every form against the schema and keeps
those that exist:

- `meta:<column>` matches if the cell table has that column.
- `<layer>:<feature_id>` matches if `layer` is a layer and `feature_id` is a feature ID.
- `<embedding>:<component>` matches if `embedding` is a cell embedding and
  `component` is below its width.

## 3. Short names

A short name has no `:`. It matches:

- the cell table column of that name, and
- the feature of that ID, read from the feature layer (below);
- only when it matches neither: the feature with that symbol (§3.1), read from the feature
  layer. A symbol that two or more kept features share is `CP-E204`, listing their IDs.

The feature layer is the plan's default layer, or without one the layer the latest
`normalize_total`, `log1p` or `scale` wrote (as `pca()` reads, task 7.10), so after
`log1p()` a feature is read log-normalized, as scanpy reads `X`. With neither, a gene name
is `CP-E211`.

A short name never names an embedding (it needs a component). Full names hold feature IDs,
never symbols: the resolved expression is `<layer>:<feature_id>`, which `explain()` shows.

## 3.1 Gene symbols

`gene_expression(symbol, by="symbol")` names a feature by its symbol, the `symbol` column
of `features.parquet` (format.md §5.2), matched exactly (case included; nulls match
nothing). A file that keeps symbols in another column, as CELLxGENE files do, names it when
it is read: `convert(..., symbol="feature_name")`, and the same for `scan` of an `.h5ad`
file, `from_anndata` and `concat`. The resolver turns it into the feature's ID once, when the plan is built (R6):
the stored expression is `gene_expression(<feature_id>, layer=...)`, so its full name is
`<layer>:<feature_id>`. Symbols need not be unique, so:

| Features with this symbol | Result |
| --- | --- |
| exactly one | that feature's ID |
| none, or no string `symbol` column | `CP-E210` (kind `gene symbol`) |
| two or more | `CP-E204`, listing their IDs in table order |

## 4. One match or an error

There is no priority order.

| Matches | Result |
| --- | --- |
| exactly one | that feature |
| none | `CP-E210`, saying why for each form that could apply |
| two or more | `CP-E201`, listing every full name it matches |
| a feature, no feature layer, and no column | `CP-E211`, listing the layers |

Where two matches have the same full name (a layer `meta` with a feature `cluster`, and a
column `cluster`), `CP-E201` adds the kind to each (`meta:cluster (cell column)`,
`meta:cluster (feature)`); name the one you mean with its constructor instead. A short
gene name with no feature layer that also names a column is `CP-E201` and lists the
feature in every layer.

## 5. The other constructors

The resolver checks the names given to every constructor too:

- `cell_column` / `feature_column`: the column must exist in the cell / feature table
  (`CP-E210`); its stored dtype sets the expression's kind, and every operation on it
  is checked again (`CP-E205`). Ordering (`<`, `<=`, `>`, `>=`) an unordered
  categorical column is `CP-E205`, as pandas raises for unordered categoricals; an
  ordered one compares in category order. The text columns a plan computes (cluster and
  metacell labels, copies of the IDs) are unordered categoricals too, also before they
  are stored; select clusters with `==`, joined by `|`. The plan holds no categories, so
  ordering an ordered column against a label it does not have, or an ordered column with
  other categories, is `CP-E205` when the plan runs. `==` and `!=` compare labels,
  whatever the categories.
- `gene_expression`: the feature ID must exist (`CP-E210`); a named layer must exist
  (`CP-E109`); without one the feature layer (§3) is written in, or `CP-E211`. The same
  for `by="symbol"`.
- `cell_profile`: the cell ID must not be empty (`CP-E210`); the layer as above. The
  plan holds no cell IDs, so whether the cell exists is checked when the plan runs.
- `cell_embedding` / `feature_embedding`: the embedding must exist (`CP-E109`), be of the
  expression's axis and have the component (`CP-E210`).

Names are compared exactly, case included. Suggestions for close matches are task 8.2.
