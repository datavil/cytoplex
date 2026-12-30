<!-- GENERATED from errors.toml by scripts/error_registry.py. Do not edit. -->

# Error codes

Every cytoplex error has a stable `CP-Exxx` code (R10). Its message says what was
wrong and where, its hint how to fix it, and its `docs_url` links to its
entry on this page. Codes are never reused or renumbered.

Every error is a `cytoplex.CytoplexError` and an instance of a builtin exception, so
`except ValueError` still catches a `ResolutionError`. Catch one code with
`except cytoplex.CytoplexError as error` and test `error.code`; the structured fields
below are attributes of the error.

```text
CP-E101: the features table has 2 IDs that occur more than once, first: 'A', 'B'
hint: IDs on the features axis must be unique (exact byte comparison); ...
docs: https://github.com/datavil/cytoplex/blob/main/docs/errors.md#cp-e101
```

Ranges:

- `CP-E1xx`: storage
- `CP-E2xx`: names, axes and expressions (plan build)
- `CP-E3xx`: lineage
- `CP-E4xx`: memory
- `CP-E5xx`: devices
- `CP-E6xx`: not implemented yet (a documented method whose task is not done)
- `CP-E7xx`: plots and optional packages

## Exception classes

| Class | Builtin base | Raised when | Codes |
| --- | --- | --- | --- |
| `DuplicateIdError` | `ValueError` | Cell or feature IDs that must be unique are not. | [CP-E101](#cp-e101), [CP-E130](#cp-e130) |
| `ResolutionError` | `ValueError` | A name or symbol does not resolve to exactly one thing the plan holds. | [CP-E201](#cp-e201), [CP-E204](#cp-e204), [CP-E208](#cp-e208), [CP-E210](#cp-e210), [CP-E211](#cp-e211), [CP-E214](#cp-e214), [CP-E222](#cp-e222) |
| `AxisError` | `TypeError` | An expression mixes the cells and features axes (R5). | [CP-E202](#cp-e202), [CP-E223](#cp-e223) |
| `RemovedFeatureError` | `ValueError` | A feature removed earlier in the plan is read again (R9). | [CP-E203](#cp-e203) |
| `StaleColumnError` | `ValueError` | A derived column is read after its inputs changed upstream. | [CP-E301](#cp-e301) |
| `LineageError` | `ValueError` | A column is asked to be recomputed but records no lineage to recompute it from. | [CP-E302](#cp-e302), [CP-E303](#cp-e303), [CP-E304](#cp-e304) |
| `MemoryLimitError` | `MemoryError` | A plan cannot run within its memory limit. | [CP-E401](#cp-e401), [CP-E402](#cp-e402) |
| `DeviceError` | `RuntimeError` | The requested device cannot run part of the plan. | [CP-E501](#cp-e501), [CP-E502](#cp-e502), [CP-E504](#cp-e504), [CP-E505](#cp-e505) |
| `StoreInputError` | `ValueError` | Data, names, parameters or selections given to a store writer or reader break the store format (docs/format.md). | [CP-E102](#cp-e102), [CP-E103](#cp-e103), [CP-E104](#cp-e104), [CP-E105](#cp-e105), [CP-E106](#cp-e106), [CP-E111](#cp-e111), [CP-E112](#cp-e112), [CP-E114](#cp-e114), [CP-E117](#cp-e117), [CP-E118](#cp-e118), [CP-E119](#cp-e119), [CP-E123](#cp-e123), [CP-E124](#cp-e124), [CP-E125](#cp-e125), [CP-E128](#cp-e128), [CP-E131](#cp-e131) |
| `CorruptStoreError` | `ValueError` | A store on disk breaks the store format (docs/format.md). | [CP-E107](#cp-e107), [CP-E113](#cp-e113), [CP-E116](#cp-e116), [CP-E122](#cp-e122), [CP-E126](#cp-e126), [CP-E127](#cp-e127) |
| `FormatVersionError` | `ValueError` | A store has a format_version this cytoplex does not read (format.md section 11). | [CP-E115](#cp-e115) |
| `StoreIOError` | `RuntimeError` | The file system or the Zarr layer failed while reading or writing a store. | [CP-E110](#cp-e110) |
| `MissingMemberError` | `LookupError` | A layer, embedding, graph or modality is not in the store. | [CP-E109](#cp-e109), [CP-E132](#cp-e132) |
| `LayerDtypeError` | `TypeError` | A layer is read with a value dtype other than the one it stores. | [CP-E108](#cp-e108) |
| `ExpressionError` | `TypeError` | An expression is given an operand, or used in a context, that it does not support. | [CP-E205](#cp-e205), [CP-E206](#cp-e206), [CP-E207](#cp-e207), [CP-E209](#cp-e209), [CP-E212](#cp-e212), [CP-E213](#cp-e213) |
| `InputFileError` | `ValueError` | An input file given to convert has a format, encoding or value cytoplex cannot import. | [CP-E120](#cp-e120), [CP-E121](#cp-e121) |
| `PlanError` | `ValueError` | A plan method is given an argument outside what it accepts, or cannot extend this plan. | [CP-E129](#cp-e129), [CP-E133](#cp-e133), [CP-E134](#cp-e134), [CP-E135](#cp-e135), [CP-E136](#cp-e136), [CP-E137](#cp-e137), [CP-E215](#cp-e215), [CP-E216](#cp-e216), [CP-E217](#cp-e217), [CP-E218](#cp-e218), [CP-E219](#cp-e219), [CP-E220](#cp-e220), [CP-E221](#cp-e221), [CP-E224](#cp-e224), [CP-E225](#cp-e225) |
| `RunCancelledError` | `RuntimeError` | A run was cancelled before it finished (Ctrl-C, or its progress callback raised). | [CP-E503](#cp-e503) |
| `PlotNotFoundError` | `AttributeError` | `Atlas.pl` has no plot of that name for an atlas. | [CP-E701](#cp-e701) |
| `PackageVersionError` | `ImportError` | An optional package is installed in a version this cytoplex cannot use. | [CP-E702](#cp-e702) |
| `NotImplementedYetError` | `NotImplementedError` | A documented method is not implemented yet in this cytoplex version; its task in the implementation plan adds it. | [CP-E601](#cp-e601) |

## CP-E101

IDs written to a store are not unique.

- Class: `DuplicateIdError`
- Message: `the {axis} table has {n_duplicated} IDs that occur more than once, first: {ids}`
- Hint: `IDs on the {axis} axis must be unique (exact byte comparison); drop or rename the duplicates before writing, or import with on_duplicate_ids='suffix' to make them unique`
- Fields:
    - `axis` (str): The axis, `cells` or `features`. Example: `features`.
    - `n_duplicated` (int): How many distinct IDs occur more than once. Example: `12`.
    - `ids` (list[str]): The first duplicated IDs, in the order they repeat (at most 5). Example: `'ENSG01', 'ENSG02'`.

## CP-E102

A layer, embedding, graph or modality name breaks the naming rules of format.md section 2.1.

- Class: `StoreInputError`
- Message: `invalid {kind} name '{name}': {rule}`
- Hint: `use 1 to 64 characters from A-Z a-z 0-9 _ . - that do not start with . or __, do not end with . and are neither zarr.json nor a Windows device name such as CON`
- Fields:
    - `kind` (str): The member kind: `layer`, `embedding`, `graph` or `modality`. Example: `layer`.
    - `name` (str): The name as given. Example: `log1p/counts`.
    - `rule` (str): The rule it breaks. Example: `character '/' is not allowed`.

## CP-E103

A member with the same name, compared case-insensitively, is already in the store.

- Class: `StoreInputError`
- Message: `{kind} '{name}' already exists in the store as '{existing}'`
- Hint: `choose another name (for X of an AnnData or .h5ad file, with layer=); names are compared case-insensitively because macOS and Windows file systems are`
- Fields:
    - `kind` (str): The member kind: `layer`, `embedding`, `graph` or `modality`; `concat` puts the modality it is in before it. Example: `layer`.
    - `name` (str): The name as given. Example: `Counts`.
    - `existing` (str): The name already in the store. Example: `counts`.

## CP-E104

A store writer parameter (tile or chunk size, compression level) is out of range.

- Class: `StoreInputError`
- Message: `invalid {parameter} = {value}`
- Hint: `{parameter} must be {accepted}`
- Fields:
    - `parameter` (str): The parameter name. Example: `nnz_shard_size`.
    - `value` (str): The value given. Example: `1000`.
    - `accepted` (str): What the parameter accepts. Example: `a positive multiple of nnz_chunk_size (256)`.

## CP-E105

A size is above a limit of the store format (format.md section 4.5).

- Class: `StoreInputError`
- Message: `{quantity} is {value}, above the format limit of {limit}`
- Hint: `{advice} to stay within the limits of format.md section 4.5`
- Fields:
    - `quantity` (str): What is too large. Example: `cell_block_size * feature_block_size`.
    - `value` (int): Its value. Example: `8589934592`.
    - `limit` (int): The largest value allowed. Example: `4294967295`.
    - `advice` (str): How to get under the limit. Example: `use smaller cell_block_size or feature_block_size`.

## CP-E106

A sparse matrix given to a store writer is not valid CSR of the stated shape.

- Class: `StoreInputError`
- Message: `invalid sparse matrix for layer '{layer}': {problem}`
- Hint: `pass CSR with indptr of length n_cells + 1 starting at 0 and non-decreasing, and sorted, unique feature indices below n_features in each row (format.md section 4.3)`
- Fields:
    - `layer` (str): The layer being written. Example: `counts`.
    - `problem` (str): What is wrong and where. Example: `row 4: feature index 7 follows 9; indices must be strictly increasing`.

## CP-E107

A stored layer breaks the tiled sparse format (format.md section 4).

- Class: `CorruptStoreError`
- Message: `layer '{layer}' is corrupt: {problem}`
- Hint: `the store breaks docs/format.md section 4; rewrite the layer with cytoplex, or report a bug if cytoplex wrote it`
- Fields:
    - `layer` (str): The layer being read. Example: `counts`.
    - `problem` (str): The invariant that fails and where. Example: `tile (0, 2): indptr ends at 5 but tile_offsets gives 7 entries`.

## CP-E108

A layer is read with a value dtype other than the one it stores.

- Class: `LayerDtypeError`
- Message: `layer '{layer}' stores {stored} values, not {requested}`
- Hint: `read layer '{layer}' as {stored}`
- Fields:
    - `layer` (str): The layer being read. Example: `counts`.
    - `stored` (str): The Zarr dtype of its data array. Example: `uint32`.
    - `requested` (str): The dtype asked for. Example: `float32`.

## CP-E109

A layer, embedding, graph or modality is not in the store.

- Class: `MissingMemberError`
- Message: `no {kind} named '{name}' in the store at '{store}'{suggestions}`
- Hint: `check the name against the store's schema; names are case-sensitive when read`
- Fields:
    - `kind` (str): The member kind: `layer`, `embedding`, `graph` or `modality`. Example: `layer`.
    - `name` (str): The name asked for. Example: `count`.
    - `store` (str): The store path. Example: `pbmc.cpx`.
    - `suggestions` (suggestions): Up to three members of that kind whose names are closest to `name` (Jaro-Winkler, task 8.2), best first; empty when none is close. Example: `'counts'`.

## CP-E110

The file system or the Zarr layer failed while reading or writing a store.

- Class: `StoreIOError`
- Message: `could not {operation} '{path}': {detail}`
- Hint: `check that the path exists, that you may read and write it, and that the disk is not full`
- Fields:
    - `operation` (str): What was being done. Example: `write array`.
    - `path` (str): The store path or node. Example: `pbmc.cpx/layers/counts/data`.
    - `detail` (str): The underlying error. Example: `No space left on device (os error 28)`.

## CP-E111

The ID column of a cell or feature table holds null or empty IDs.

- Class: `StoreInputError`
- Message: `the {axis} table has {n_invalid} {problem} IDs, first at rows {rows}`
- Hint: `every {axis} ID must be a non-null, non-empty string; fill or drop those rows before writing`
- Fields:
    - `axis` (str): The axis, `cells` or `features`. Example: `cells`.
    - `n_invalid` (int): How many IDs are invalid. Example: `2`.
    - `problem` (str): What is wrong with them: `null` or `empty`. Example: `null`.
    - `rows` (list[str]): The first rows (0-based) with such an ID (at most 5). Example: `'3', '17'`.

## CP-E112

A column of a cell or feature table breaks format.md section 5 (name, dtype or position).

- Class: `StoreInputError`
- Message: `column '{column}' of the {axis} table {problem}`
- Hint: `{accepted} (format.md section 5)`
- Fields:
    - `axis` (str): The axis, `cells` or `features`. Example: `cells`.
    - `column` (str): The column name. Example: `sample`.
    - `problem` (str): What is wrong. Example: `has dtype Categorical, which v0 stores do not allow`.
    - `accepted` (str): What would be accepted. Example: `cast it to String or to an Enum with fixed categories`.

## CP-E113

A stored cell or feature table breaks format.md section 5.

- Class: `CorruptStoreError`
- Message: `table '{path}' is corrupt: {problem}`
- Hint: `the store breaks docs/format.md section 5; rewrite the table with cytoplex, or report a bug if cytoplex wrote it`
- Fields:
    - `path` (str): The table file. Example: `pbmc.cpx/cells.parquet`.
    - `problem` (str): The invariant that fails. Example: `the first column is 'barcode', not 'cell_id'`.

## CP-E114

A cell or feature selection given to the tile reader is out of range, unsorted or repeats a position.

- Class: `StoreInputError`
- Message: `invalid {axis} selection: {problem}`
- Hint: `select {axis} by sorted, unique table positions below {n_axis}; the plan canonicalises other orders and repeats (format.md section 4.8)`
- Fields:
    - `axis` (str): The axis, `cells` or `features`. Example: `features`.
    - `problem` (str): What is wrong and where in the selection. Example: `position 2 is feature 7, which does not follow feature 9`.
    - `n_axis` (int): The axis length of the store. Example: `2000`.

## CP-E115

A store has a format_version this cytoplex does not read (format.md section 11).

- Class: `FormatVersionError`
- Message: `the store at '{store}' has format_version '{found}', but this cytoplex reads only {supported}`
- Hint: `open the store with the cytoplex version that wrote it, or rewrite it with this one`
- Fields:
    - `store` (str): The store path. Example: `pbmc.cpx`.
    - `found` (str): The store's format_version. Example: `0.5`.
    - `supported` (list[str]): The format versions this cytoplex reads. Example: `'0.1', '0.2', '0.3', '0.4'`.

## CP-E116

A path is not a cytoplex store: its root zarr.json is missing or has no format_version (format.md section 3).

- Class: `CorruptStoreError`
- Message: `'{store}' is not a cytoplex store: {problem}`
- Hint: `check the path; a cytoplex store has a root zarr.json with attributes.cytoplex.format_version, written last, so an interrupted write leaves none. scan also reads .h5ad files and the .zarr folders anndata >= 0.8 writes (their root has encoding-type 'anndata')`
- Fields:
    - `store` (str): The store path. Example: `pbmc.cpx`.
    - `problem` (str): What is missing or wrong. Example: `no root zarr.json`.

## CP-E117

A CellBlock is not valid CSR, or does not fit the store or layer it is written to (format.md sections 4.8 and 10.2).

- Class: `StoreInputError`
- Message: `invalid CellBlock ({context}): {problem}`
- Hint: `build CellBlocks with indptr starting at 0, non-decreasing and ending at nnz, and sorted, unique feature positions below n_features in each row; a store writer also needs one block per layer, in layer order, over all features of the store, with the layer's dtype and the same rows in every layer`
- Fields:
    - `context` (str): Where the block was given: the constructor, or the writer layer. Example: `StoreWriter.push, layer 'counts'`.
    - `problem` (str): What is wrong and where (row, position). Example: `the block has 2000 features but the store has 32738`.

## CP-E118

A store writer's target path already exists (format.md section 10.1).

- Class: `StoreInputError`
- Message: `cannot write a store to '{path}': {problem}`
- Hint: `choose another path, remove the existing one first, or write with overwrite=True to replace an existing cytoplex store that is not an input (it is replaced only after the new store is complete)`
- Fields:
    - `path` (str): The target path. Example: `pbmc.cpx`.
    - `problem` (str): What is there. Example: `a cytoplex store already exists there`.

## CP-E119

A cell or feature table given to a store writer does not have one row per matrix row or column (format.md section 5.1).

- Class: `StoreInputError`
- Message: `the {axis} table has {n_rows} rows, but the matrix has {n_axis} {axis}`
- Hint: `pass one {axis} table row per matrix {axis} entry, in matrix order`
- Fields:
    - `axis` (str): The axis, `cells` or `features`. Example: `cells`.
    - `n_rows` (int): Rows in the table. Example: `2699`.
    - `n_axis` (int): Length of the matrix axis. Example: `2700`.

## CP-E120

An input file given to convert has a format or an encoding cytoplex does not import.

- Class: `InputFileError`
- Message: `cannot import '{path}': {problem}`
- Hint: `{accepted} (see the cytoplex.convert docstring for the inputs it reads)`
- Fields:
    - `path` (str): The input path, or the member inside it. Example: `pbmc.h5ad:/X`.
    - `problem` (str): What is not supported. Example: `encoding-type 'awkward-array' is not supported`.
    - `accepted` (str): What would be imported, and how to get there. Example: `store X as an array, csr_matrix or csc_matrix (anndata >= 0.8 writes these)`.

## CP-E121

An input file given to convert holds a value or a structure that breaks its own format or cannot be stored.

- Class: `InputFileError`
- Message: `invalid input '{path}' at {location}: {problem}`
- Hint: `{advice}, then convert again`
- Fields:
    - `path` (str): The input path, or the member inside it. Example: `pbmc.h5ad:/X`.
    - `location` (str): Where in the input: row, column, line or entry. Example: `cell 4, feature 17`.
    - `problem` (str): What is wrong. Example: `integer value -3 is negative`.
    - `advice` (str): How to fix it. Example: `integer matrices become uint32 layers; cast X to float32 in anndata before converting to keep negative values`.

## CP-E122

A store's schema.json is missing, is not JSON, or breaks format.md section 8.

- Class: `CorruptStoreError`
- Message: `schema.json of the store at '{store}' is invalid: {problem}`
- Hint: `the store breaks docs/format.md section 8; write the store again with cytoplex, or report a bug if cytoplex wrote it`
- Fields:
    - `store` (str): The store path. Example: `pbmc.cpx`.
    - `problem` (str): What is wrong, with the line and column of the key. Example: ``it does not match the format (unknown variant `int64`, expected `float32` or `uint32` at line 7 column 40)``.

## CP-E123

An export's target path already exists (sink_h5ad, task 2.7).

- Class: `StoreInputError`
- Message: `cannot write '{path}': {problem}`
- Hint: `choose another path, remove the existing one first, or pass overwrite=True to replace an existing file that is not an input (it is replaced only after the new file is complete; a directory is never replaced)`
- Fields:
    - `path` (str): The target path. Example: `pbmc.h5ad`.
    - `problem` (str): What is there. Example: `a file already exists there`.

## CP-E124

A store holds a name or value the export format cannot hold (sink_h5ad, task 2.7).

- Class: `StoreInputError`
- Message: `cannot export {location} to '{path}': {problem}`
- Hint: `{advice}, then export again`
- Fields:
    - `location` (str): What cannot be exported: column, layer or value. Example: `cells column 'a/b'`.
    - `path` (str): The target path. Example: `pbmc.h5ad`.
    - `problem` (str): Why the format cannot hold it. Example: `h5ad names cannot contain '/'`.
    - `advice` (str): How to fix it. Example: `rename the column without '/'`.

## CP-E125

A remote store URL or one of its storage options cannot be used to open an object store (task 2.8).

- Class: `StoreInputError`
- Message: `cannot open remote store '{url}': {problem}`
- Hint: `{advice}, then open the store again`
- Fields:
    - `url` (str): The store URL, with any password removed. Example: `s3://bucket/pbmc.cpx`.
    - `problem` (str): What is wrong with the URL or the options. Example: `unknown storage option 'aws_acess_key_id'`.
    - `advice` (str): How to fix it. Example: `use an option key object_store accepts for s3, such as aws_access_key_id, aws_secret_access_key, aws_region, aws_endpoint or allow_http`.

## CP-E126

A stored embedding or graph breaks the store format (format.md sections 6 and 7), or disagrees with schema.json.

- Class: `CorruptStoreError`
- Message: `{kind} '{name}' is corrupt: {problem}`
- Hint: `the store breaks docs/format.md sections 6 and 7; write the {kind} again with cytoplex, or report a bug if cytoplex wrote it`
- Fields:
    - `kind` (str): `embedding` or `graph`. Example: `graph`.
    - `name` (str): The member being read. Example: `connectivities`.
    - `problem` (str): The invariant that fails and where. Example: `row 4: index 7 follows 9; indices must be strictly increasing`.

## CP-E127

A store or .h5ad file was changed on disk after a plan scanned it.

- Class: `CorruptStoreError`
- Message: `'{store}' changed since it was scanned: {problem}`
- Hint: `scan it again and rebuild the plan; a plan answers from the data as it was when scanned`
- Fields:
    - `store` (str): The path of the store or .h5ad file. Example: `pbmc.cpx`.
    - `problem` (str): What differs from the scan's snapshot. Example: `the file was written to or replaced (its modification time is another)`.

## CP-E128

The groups of an aggregate step cannot become the cells of the aggregated atlas.

- Class: `StoreInputError`
- Message: `aggregate(by='{by}') cannot make its groups into cells: {problem}`
- Hint: `change those values before aggregate (with_cells(...) to rename or recode them, filter(...) to drop their cells), or group by another column`
- Fields:
    - `by` (str): The cell column grouped by. Example: `metacells`.
    - `problem` (str): Which group, and why it cannot be a cell. Example: `a group is named '' and a cell ID is never empty (format.md section 5.2)`.

## CP-E129

The samples of a pseudobulk test cannot be fitted (found when the plan runs).

- Class: `PlanError`
- Message: `differential_expression(condition='{condition}') cannot fit its samples: {problem}`
- Hint: `to fit, {fix}`
- Fields:
    - `condition` (str): The cell column holding each sample's condition. Example: `condition`.
    - `problem` (str): What in the samples or counts prevents the fit. Example: `2 samples for 2 coefficients leave no replicate to estimate a dispersion`.
    - `fix` (str): How to change the samples or arguments. Example: `aggregate more samples per condition, or drop a covariate`.

## CP-E130

Two groups of a multi-column aggregate step have one name (their values joined with `_`).

- Class: `DuplicateIdError`
- Message: `aggregate(by=[{by}]) names two groups '{name}': the values ({first}) and ({second}) both join to it with '_'`
- Hint: `the groups become cells, and cell IDs are unique: recode one of the columns before aggregate so no two combinations join to one name (with_cells(...) to replace '_' in its values, for example), or group by fewer columns`
- Fields:
    - `by` (str): The cell columns grouped by, quoted and joined with `, `. Example: `'sample', 'cell_type'`.
    - `name` (str): The name both groups would take. Example: `s_1_T`.
    - `first` (str): The first group's values, in `by` order. Example: `'s_1', 'T'`.
    - `second` (str): The second group's values, in `by` order. Example: `'s', '1_T'`.

## CP-E131

A store with modalities is given where a store with one matrix is needed (format.md section 2.2).

- Class: `StoreInputError`
- Message: `the store at '{store}' keeps its data in modalities ({modalities}), so there is no single matrix to read`
- Hint: `work on one modality, for example cytoplex.scan('{store}').modality('{modality}'); a call that takes the path of a store takes the modality's own, '{folder}'`
- Fields:
    - `store` (str): The store path. Example: `cite.cpx`.
    - `modalities` (list[str]): Its modalities, in the store's order. Example: `'rna', 'protein'`.
    - `modality` (str): The first one. Example: `rna`.
    - `folder` (str): The path of the first one, a complete store. Example: `cite.cpx/modalities/rna`.

## CP-E132

A store with modalities has none of the name asked for.

- Class: `MissingMemberError`
- Message: `no modality named '{name}' in the store at '{store}'; it has {modalities}`
- Hint: `pass one of these names: {modalities}; they are case-sensitive`
- Fields:
    - `name` (str): The name asked for. Example: `adt`.
    - `store` (str): The store path. Example: `cite.cpx`.
    - `modalities` (list[str]): Its modalities, in the store's order. Example: `'rna', 'protein'`.

## CP-E133

The joint level of a store with modalities is written in a form that has no place for them.

- Class: `PlanError`
- Message: `{method} cannot write a plan on the store at '{store}': its modalities ({modalities}) would be left out`
- Hint: `write one modality on its own, starting from modality('{modality}'), save them all together with sink_h5mu (a MuData file) or sink_zarr, or take the joint results out: cells.to_polars(), embedding(...).to_numpy()`
- Fields:
    - `method` (str): The method that writes. Example: `sink_h5ad`.
    - `store` (str): The store path. Example: `cite.cpx`.
    - `modalities` (list[str]): Its modalities, in the store's order. Example: `'rna', 'protein'`.
    - `modality` (str): The first one. Example: `rna`.

## CP-E134

A plan that changed the cells of the joint level is written, whose modalities still have all of theirs.

- Class: `PlanError`
- Message: `sink_zarr and sink_h5mu cannot write this plan on the store at '{store}': {step} changed its cells, which its modalities ({modalities}) would not follow`
- Hint: `filter each modality instead, starting from modality('{modality}'), and save them together with cytoplex.sink_modalities; steps that keep the cells, such as neighbors and leiden, can then follow on the new store`
- Fields:
    - `store` (str): The store path. Example: `cite.cpx`.
    - `step` (str): The first step that changed the cells. Example: `filter`.
    - `modalities` (list[str]): The store's modalities, in its order. Example: `'rna', 'protein'`.
    - `modality` (str): The first one. Example: `rna`.

## CP-E135

A plan with one matrix is written in a form for several modalities.

- Class: `PlanError`
- Message: `{method} writes a store with modalities, and the plan on '{store}' has one matrix`
- Hint: `write it with sink_h5ad; to put several atlases in one file, save them as one store with cytoplex.sink_modalities first`
- Fields:
    - `method` (str): The method that writes. Example: `sink_h5mu`.
    - `store` (str): The path of the store or file scanned. Example: `pbmc.cpx`.

## CP-E136

The samples of a differential abundance test cannot be compared (found when the plan runs).

- Class: `PlanError`
- Message: `differential_abundance(condition='{condition}') cannot compare its samples: {problem}`
- Hint: `to compare them, {fix}`
- Fields:
    - `condition` (str): The cell column holding the condition of each cell's sample. Example: `condition`.
    - `problem` (str): What in the samples, groups or covariates prevents the test. Example: `condition 'stim' has a single sample, which does not show how much samples of one condition differ`.
    - `fix` (str): How to change the samples or arguments. Example: `add a sample of that condition, or drop the condition with a filter`.

## CP-E137

The cells of a test along a numeric column cannot be fitted (found when the plan runs).

- Class: `PlanError`
- Message: `differential_expression_along(column='{column}') cannot fit its cells: {problem}`
- Hint: `to fit them, {fix}`
- Fields:
    - `column` (str): The numeric cell column. Example: `dpt_pseudotime`.
    - `problem` (str): What in the cells prevents the fit. Example: `every cell has the same value, 0`.
    - `fix` (str): How to change the cells or arguments. Example: `pass a column that varies over the cells`.

## CP-E201

A name matches more than one thing on its axis.

- Class: `ResolutionError`
- Message: `ambiguous name '{name}': it matches {candidates}`
- Hint: `pass one full name instead, one of {candidates}; where two share a full name, use cell_column(...) or feature_column(...), col(..., layer=...), or cell_embedding(...) or feature_embedding(...)`
- Fields:
    - `name` (str): The name as written to col(...). Example: `CD3E`.
    - `candidates` (list[str]): The full names it matches (docs/col_names.md), each followed by its kind when two are written alike. Example: `'meta:CD3E', 'log1p:CD3E'`.

## CP-E202

A cell expression and a feature expression are combined.

- Class: `AxisError`
- Message: `'{operation}' mixes a cell expression ({cell_expression}) with a feature expression ({feature_expression})`
- Hint: `combine expressions of one axis only: cell_column(...) with cell_column(...), feature_column(...) with feature_column(...)`
- Fields:
    - `operation` (str): The operator or method that combined them. Example: `&`.
    - `cell_expression` (str): The cell expression. Example: `cell_column('n_features') > 200`.
    - `feature_expression` (str): The feature expression. Example: `feature_column('highly_variable')`.

## CP-E203

A feature removed by a filter is read later in the plan.

- Class: `RemovedFeatureError`
- Message: `feature '{feature}' was removed by '{removed_by}' earlier in the plan`
- Hint: `read '{feature}' before '{removed_by}', or change the filter to keep it`
- Fields:
    - `feature` (str): The feature that was read. Example: `MALAT1`.
    - `removed_by` (str): The plan node that removed it. Example: `filter_features`.

## CP-E204

A gene symbol matches more than one feature ID.

- Class: `ResolutionError`
- Message: `symbol '{symbol}' matches more than one feature: {feature_ids}`
- Hint: `name the feature by its ID, one of {feature_ids}`
- Fields:
    - `symbol` (str): The symbol as written. Example: `TBCE`.
    - `feature_ids` (list[str]): The feature IDs that carry this symbol. Example: `'ENSG00000284770', 'ENSG00000285053'`.

## CP-E205

An expression operation is given an operand of a dtype or type it does not accept.

- Class: `ExpressionError`
- Message: `'{operation}' needs {accepted}, got {got}: {operand}`
- Hint: `pass {accepted} to '{operation}', or use an operation that accepts {got}`
- Fields:
    - `operation` (str): The operator or method, such as `+`, `&` or `str.starts_with`. Example: `str.starts_with`.
    - `accepted` (str): What the operation accepts. Example: `a string expression`.
    - `got` (str): What it was given. Example: `a numeric expression`.
    - `operand` (str): The operand, written as code. Example: `cell_column('n_features') + 1`.

## CP-E206

An expression is used where Python needs True or False.

- Class: `ExpressionError`
- Message: `the truth value of an expression is ambiguous: {expression}`
- Hint: `combine conditions with &, | and ~ instead of and, or and not, and write a < b < c as (a < b) & (b < c); an expression is evaluated only when the plan runs`
- Fields:
    - `expression` (str): The expression, written as code. Example: `cell_column('n_features') > 200`.

## CP-E207

An expression tree is deeper than cytoplex builds.

- Class: `ExpressionError`
- Message: `'{operation}' would make an expression {depth} levels deep; the limit is {limit}`
- Hint: `build long chains as a balanced tree, combining pairs and then pairs of pairs, instead of adding one term at a time`
- Fields:
    - `operation` (str): The operator or method that would exceed the limit. Example: `+`.
    - `depth` (int): The depth the result would have. Example: `1001`.
    - `limit` (int): The deepest expression cytoplex builds. Example: `1000`.

## CP-E208

A name given to col(...) cannot name anything.

- Class: `ResolutionError`
- Message: `invalid name '{name}' in col(...): {problem}`
- Hint: `write a short name such as 'CD3E' or 'cluster', or a full name '<prefix>:<name>' such as 'log1p:CD3E' or 'meta:cluster'`
- Fields:
    - `name` (str): The name as written. Example: `log1p:`.
    - `problem` (str): What is wrong with it. Example: `nothing follows 'log1p:'`.

## CP-E209

An embedding component is not a non-negative int.

- Class: `ExpressionError`
- Message: `'{constructor}' needs a non-negative int component (0-based), got {got}: {component}`
- Hint: `pass the component as an int from 0, such as {constructor}('{name}', 0) for the first one`
- Fields:
    - `constructor` (str): The constructor called. Example: `cell_embedding`.
    - `name` (str): The embedding name passed. Example: `pca`.
    - `got` (str): What the component was. Example: `a negative int`.
    - `component` (str): The component, written as code. Example: `-1`.

## CP-E210

A name does not match any column, feature, cell or embedding component of the plan.

- Class: `ResolutionError`
- Message: `unknown {kind} '{name}' in {expression}: {problem}{suggestions}`
- Hint: `names are matched exactly, case included; check '{name}' against the store's schema, and name a feature by its symbol alone with col(symbol, by='symbol')`
- Fields:
    - `kind` (str): What the name should name: `cell column`, `feature column`, `feature`, `gene symbol`, `cell`, `cell embedding`, `feature embedding`, `embedding component`, or `name` for a name given to col(...), which can be any of them. Example: `name`.
    - `name` (str): The name as written. Example: `CD3`.
    - `expression` (str): The expression it was written in, as code. Example: `col('CD3')`.
    - `problem` (str): Why nothing matches. Example: `it is not a column of the cell table, a feature ID or a gene symbol`.
    - `suggestions` (suggestions): Up to three names of the same kind closest to `name` (Jaro-Winkler, task 8.2), best first, written as `name` was; a gene symbol offered for a feature ID or a col(...) name reads `CD3E (gene symbol)`. Empty when none is close. Example: `'CD3E (gene symbol)', 'CD3D (gene symbol)', 'CD3G (gene symbol)'`.

## CP-E211

A feature or cell is read from the default layer, but no step of the plan sets one.

- Class: `ResolutionError`
- Message: `{expression} reads the default layer, but no step of the plan sets one`
- Hint: `set one with .with_default_layer(...) before resolving, or name the layer; the store has {layers}`
- Fields:
    - `expression` (str): The expression that reads it, as code. Example: `col('CD3E')`.
    - `layers` (list[str]): The store's layers. Example: `'counts', 'log1p'`.

## CP-E212

An expression is compared with None, which is not a test for missing values.

- Class: `ExpressionError`
- Message: `'{operation}' with None does not test for missing values: {expression}`
- Hint: `write {suggestion} instead; missing values are null (R9)`
- Fields:
    - `operation` (str): The comparison, `==` or `!=`. Example: `==`.
    - `expression` (str): The comparison as written, as code. Example: `cell_column('cell_type') == None`.
    - `suggestion` (str): The null test to write instead, as code. Example: `cell_column('cell_type').is_null()`.

## CP-E213

`.recompute()` is called on an expression that is not a plain column read.

- Class: `ExpressionError`
- Message: `'.recompute()' needs a plain column read such as {example}, got {expression}`
- Hint: `call .recompute() on the column read itself, then build on the result: write {example} first`
- Fields:
    - `expression` (str): The expression it was called on, as code. Example: `cell_column('n_features') + 1`.
    - `example` (str): A plain column read of the same axis, as code. Example: `cell_column('n_features').recompute()`.

## CP-E214

An argument that picks how a name is looked up is given a value it does not accept.

- Class: `ResolutionError`
- Message: `{function}(..., {parameter}={value}) is not accepted`
- Hint: `{parameter} takes one of {accepted}`
- Fields:
    - `function` (str): The function or method called. Example: `col`.
    - `parameter` (str): The argument name. Example: `by`.
    - `value` (str): The value given, as code. Example: `'name'`.
    - `accepted` (list[str]): The values it accepts; of more than 5 groups of a column, the first 5 and '...'. Example: `'id', 'symbol'`.

## CP-E215

A plan method is given an argument value outside what it accepts.

- Class: `PlanError`
- Message: `{function}(..., {parameter}={value}) is invalid: {problem}`
- Hint: `pass {accepted} as {parameter}`
- Fields:
    - `function` (str): The plan method called. Example: `pca`.
    - `parameter` (str): The argument name. Example: `n_components`.
    - `value` (str): The value given, as code. Example: `0`.
    - `problem` (str): What is wrong with it. Example: `a PCA needs at least one component`.
    - `accepted` (str): What the argument accepts. Example: `an int from 1 to 2000`.

## CP-E216

A plan that ends in a sink is extended with another step.

- Class: `PlanError`
- Message: `'{method}' cannot follow '{sink}': a plan ends at its sink`
- Hint: `add '{method}' before '{sink}', or build a new plan from the store that '{sink}' writes`
- Fields:
    - `method` (str): The plan method called. Example: `log1p`.
    - `sink` (str): The sink that ends the plan. Example: `sink_zarr`.

## CP-E217

Text given to from_json is not a plan JSON, or breaks its format.

- Class: `PlanError`
- Message: `the plan JSON is invalid at {location}: {problem}`
- Hint: `pass the text Atlas.to_json() wrote, unchanged; to change a plan, build it with plan methods and write it again`
- Fields:
    - `location` (str): Where: the line and column, or the node and expression entry. Example: `node 2 (filter_cells), predicate entry 3`.
    - `problem` (str): What is wrong there. Example: `entry 3 reads entry 5, which is not written before it`.

## CP-E218

A plan JSON has a version this cytoplex does not read.

- Class: `PlanError`
- Message: `the plan JSON has version {found}, but this cytoplex reads only version {supported}`
- Hint: `load it with the cytoplex version that wrote it, or build the plan again with this one and write it with Atlas.to_json()`
- Fields:
    - `found` (int): The version in the text. Example: `1`.
    - `supported` (int): The version this cytoplex reads and writes. Example: `2`.

## CP-E219

peek() is called on a plan whose cell table cannot be read from metadata alone.

- Class: `PlanError`
- Message: `peek() reads metadata only, but this plan's cell table needs '{member}', which '{step}' reads`
- Hint: `run the plan for its cell table with cells.to_polars() or select(...), or call peek() on the plan before '{step}'`
- Fields:
    - `step` (str): The plan method whose step reads data. Example: `with_cells`.
    - `member` (str): What it reads, as kind:name. Example: `layer:counts`.

## CP-E220

A step called without into= would write its default name, which the plan already has.

- Class: `PlanError`
- Message: `{method}() without into= writes the {kind} '{name}', but the plan already has a {kind} '{existing}'`
- Hint: `pass into= with a new name (such as into='{name}_2'), or into='{existing}' to replace it`
- Fields:
    - `method` (str): The plan method called without into=. Example: `log1p`.
    - `kind` (str): What the step writes: layer, embedding or cell column. Example: `layer`.
    - `name` (str): The default name the step would write. Example: `log1p`.
    - `existing` (str): The plan's member of that name (compared ignoring case). Example: `log1p`.

## CP-E221

Atlas.shape is read after a filter, when only an upper bound of a size is known.

- Class: `PlanError`
- Message: `shape reads no data, but this plan filters its {axis}, so only an upper bound of {bound} {axis} is known before it runs`
- Hint: `count them with {counter}(), which runs the plan, or read shape before the filter`
- Fields:
    - `axis` (str): The axis whose size is not known: cells or features. Example: `cells`.
    - `bound` (int): The upper bound the plan knows. Example: `2700`.
    - `counter` (str): The method that counts them. Example: `count_cells`.

## CP-E222

A name given to col(...) means something on the cells and on the features.

- Class: `ResolutionError`
- Message: `'{name}' in {operation}() names something on both axes: {cell_match} and {feature_match}`
- Hint: `say which with axis='cells' or axis='features', or write the one you mean, such as {cell_match} or {feature_match}`
- Fields:
    - `name` (str): The name as written to col(...). Example: `label`.
    - `operation` (str): The method the expression is given to. Example: `filter`.
    - `cell_match` (str): What the name means on the cells, as code. Example: `cell_column('label')`.
    - `feature_match` (str): What the name means on the features, as code. Example: `feature_column('label')`.

## CP-E223

The axis= argument does not fit the axis of the expression.

- Class: `AxisError`
- Message: `{operation}(..., axis='{axis}') does not fit {expression}, an expression of the {expected}`
- Hint: `leave axis out, or pass axis='{expected}'; to work on the {axis}, write an expression of the {axis}`
- Fields:
    - `operation` (str): The method called. Example: `filter`.
    - `axis` (str): The axis given: cells or features. Example: `features`.
    - `expression` (str): The expression, as code. Example: `cell_column('n_features') > 200`.
    - `expected` (str): The expression's axis: cells or features. Example: `cells`.

## CP-E224

An atlas has too few of the features the reference's PCA uses (transfer_labels).

- Class: `PlanError`
- Message: `the atlas has {found} of the {features} features the PCA of the reference '{reference}' uses, fewer than min_overlap={min_overlap} asks for; missing: {missing}`
- Hint: `check that both have the same feature IDs (Ensembl IDs or symbols) and genome, and that no earlier step dropped the reference's features; a lower min_overlap accepts it, and each missing feature then counts as its mean in the reference`
- Fields:
    - `reference` (str): The path of the reference store. Example: `reference.cpx`.
    - `found` (int): The reference's PCA features that the atlas has. Example: `312`.
    - `features` (int): The features the reference's PCA uses: those with a loading other than 0. Example: `2000`.
    - `min_overlap` (str): The least share accepted. Example: `0.8`.
    - `missing` (str): The first missing features, quoted. Example: `'ENSG00000187634', 'ENSG00000188976', ...`.

## CP-E225

New cells cannot be projected into a reference store's PCA (transfer_labels).

- Class: `PlanError`
- Message: `transfer_labels cannot project cells into the reference '{reference}': {problem}`
- Hint: `to use it, {fix}`
- Fields:
    - `reference` (str): The path of the reference store. Example: `reference.cpx`.
    - `problem` (str): What is missing in the reference, or does not fit the new cells. Example: `it has no layer 'log1p', which its pca read`.
    - `fix` (str): How to change the reference or the plan. Example: `write the reference with that layer in it`.

## CP-E301

A derived column is read after an upstream step changed its inputs.

- Class: `StaleColumnError`
- Message: `column '{column}' was computed before '{changed_by}' changed its inputs`
- Hint: `call .recompute() on '{column}' after '{changed_by}', or read it before that step`
- Fields:
    - `column` (str): The derived column. Example: `n_features`.
    - `changed_by` (str): The plan node that changed its inputs. Example: `filter_features`.

## CP-E302

A column without lineage is asked to be recomputed.

- Class: `LineageError`
- Message: `{expression} asks to recompute {kind} '{column}', but the store records no lineage for it`
- Hint: `only derived columns written by cytoplex record their lineage (schema.json); read '{column}' as stored, or compute it again from the matrix`
- Fields:
    - `expression` (str): The expression, as code. Example: `cell_column('n_features').recompute()`.
    - `kind` (str): `cell column` or `feature column`. Example: `cell column`.
    - `column` (str): The column. Example: `n_features`.

## CP-E303

A column with lineage is asked to be recomputed, but the store does not hold the plan that computed it.

- Class: `LineageError`
- Message: `{expression} asks to recompute {kind} '{column}', but {problem}`
- Hint: `only stores written by a cytoplex sink hold the plan that computed a column (provenance.json); read '{column}' as stored, or compute it again from the matrix`
- Fields:
    - `expression` (str): The expression, as code. Example: `cell_column('n_features').recompute()`.
    - `kind` (str): `cell column` or `feature column`. Example: `cell column`.
    - `column` (str): The column. Example: `n_features`.
    - `problem` (str): Why the recipe is missing. Example: `provenance.json records no plan (lineage names node 3)`.

## CP-E304

A store's provenance is asked for the plan that wrote it, but the store holds no such plan.

- Class: `LineageError`
- Message: `provenance() cannot rebuild the plan that wrote store '{store}': {problem}`
- Hint: `only stores written by sink_zarr hold the plan that made them; a store from convert records its input file instead (metadata()['source']), and in one from sink_modalities each modality holds its own plan`
- Fields:
    - `store` (str): The store's path. Example: `pbmc.cpx`.
    - `problem` (str): Why there is no plan. Example: `provenance.json records no plan (it was not written by one plan)`.

## CP-E401

A plan needs more memory than its limit, even with the smallest blocks.

- Class: `MemoryLimitError`
- Message: `the plan needs at least {required_bytes} bytes but memory_limit is {limit_bytes} bytes`
- Hint: `raise memory_limit to at least {required_bytes} bytes, or select fewer cells or features before this step`
- Fields:
    - `required_bytes` (int): The smallest peak memory the plan can run in, in bytes. Example: `6000000000`.
    - `limit_bytes` (int): The memory limit given, in bytes. Example: `4000000000`.

## CP-E402

A dense array is larger than the max_bytes its caller accepts (R8), or cannot be allocated.

- Class: `MemoryLimitError`
- Message: `'{method}' cannot allocate a dense {n_rows} x {n_columns} array of {required_bytes} bytes: {problem}`
- Hint: `select fewer cells or features first, take a sparse copy with to_scipy(), or raise max_bytes if the memory is there`
- Fields:
    - `method` (str): The terminal called, as Class.method. Example: `Matrix.to_dense`.
    - `n_rows` (int): Rows of the dense array. Example: `2700`.
    - `n_columns` (int): Columns of the dense array. Example: `32738`.
    - `required_bytes` (int): Bytes of the dense array. Example: `353570400`.
    - `problem` (str): Why: max_bytes is smaller, or the system has no memory for it. Example: `max_bytes is 1000000`.

## CP-E501

The requested device has no kernel for an operation.

- Class: `DeviceError`
- Message: `no {device} kernel for '{operation}'`
- Hint: `pass device='auto' to fall back to the CPU for this step, or device='cpu'`
- Fields:
    - `operation` (str): The operation without a kernel. Example: `leiden`.
    - `device` (str): The device requested. Example: `cuda`.

## CP-E502

The CPU executor cannot start the threads it was asked for.

- Class: `DeviceError`
- Message: `could not start {threads} executor threads: {problem}`
- Hint: `pass fewer threads, or raise the process's limit on threads`
- Fields:
    - `threads` (int): The number of threads asked for. Example: `64`.
    - `problem` (str): What the operating system said. Example: `Resource temporarily unavailable (os error 35)`.

## CP-E503

A run was cancelled before it finished.

- Class: `RunCancelledError`
- Message: `the run was cancelled after {done} of {total} cell rows were streamed`
- Hint: `run the plan again to compute it; a cancelled run returns and writes nothing`
- Fields:
    - `done` (int): Cell rows streamed before the cancel, summed over the run's passes. Example: `4096`.
    - `total` (int): Cell rows the whole run streams, summed over its passes. Example: `16384`.

## CP-E504

The device a plan asks for is not on this machine, or not in this build.

- Class: `DeviceError`
- Message: `the plan asks for device '{device}', but {problem} (found: {found})`
- Hint: `pass on(device='auto') to use the GPU found, if any, and the CPU for the rest, or on(device='cpu'); explain() shows each step's device`
- Fields:
    - `device` (str): The device asked for with on(device=...). Example: `cuda`.
    - `problem` (str): Why it is missing: no such GPU or driver, or a build without its feature. Example: `this cytoplex was built without the 'cuda' feature`.
    - `found` (str): The devices found, as explain() names them. Example: `cpu, metal`.

## CP-E505

A GPU kernel or a copy to or from the GPU failed while a plan ran.

- Class: `DeviceError`
- Message: `the {device} kernel for '{operation}' failed: {problem}`
- Hint: `run the plan with on(device='cpu'); if the GPU ran out of memory, pass a smaller memory_limit so blocks are smaller`
- Fields:
    - `device` (str): The device the step ran on, as explain() names it. Example: `metal`.
    - `operation` (str): The plan method whose kernel failed. Example: `log1p`.
    - `problem` (str): What the GPU runtime said. Example: `out of memory`.

## CP-E601

A documented method is called before the task that implements it is done.

- Class: `NotImplementedYetError`
- Message: `'{method}' is not implemented yet: it arrives with task {task} of the implementation plan`
- Hint: `inspect the data without reading it through names(), schema() and estimate() until then`
- Fields:
    - `method` (str): The method called, as Class.method. Example: `Matrix.to_scipy`.
    - `task` (str): The task of the implementation plan that implements it. Example: `7.5`.

## CP-E701

A name asked of `Atlas.pl` is not a plot of an atlas.

- Class: `PlotNotFoundError`
- Message: `atlas.pl has no plot '{name}': {problem}{suggestions}`
- Hint: `{solution}; dir(atlas.pl) lists the plots`
- Fields:
    - `name` (str): The name asked for. Example: `umpa`.
    - `problem` (str): Why it is not one. Example: `cellestial has no such plot of an atlas`.
    - `suggestions` (suggestions): Up to three plots whose names are closest to `name`, best first; empty when none is close. Example: `'umap'`.
    - `solution` (str): What to call instead. Example: `check the spelling`.

## CP-E702

An optional package is older than this cytoplex needs.

- Class: `PackageVersionError`
- Message: `{feature} needs {package} {least} or later, and {version} is installed`
- Hint: `upgrade it: pip install --upgrade 'cytoplex[plot]'`
- Fields:
    - `feature` (str): What needs the package. Example: `atlas.pl`.
    - `package` (str): The package. Example: `cellestial`.
    - `least` (str): The first version that works. Example: `1.1.1`.
    - `version` (str): The version installed. Example: `1.1.0`.
