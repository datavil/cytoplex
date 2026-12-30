# cytoplex store format, v0 (`format_version` "0.3", with images "0.4")

Status: v0, task 2.1. This document is the contract between every cytoplex writer and
reader. Cite it by section number, for example `format.md §4.3`. Section numbers are
stable: new sections are appended, removed ones stay as "withdrawn". Inside this
document `§4.3` means a section here, and a bare number such as `5.1` or `plan 5.1`
means a task in [Implementation Plan.md](../Implementation%20Plan.md).

Design goal (plan section 2): reading a few features costs about the same as reading a
few cells. The matrix is cut into tiles of cell block x feature block, so a feature
selection reads one feature block per cell block and a cell selection reads only the
cell blocks it touches.

## 1. Conventions

### 1.1 Terms

| Term | Meaning |
| --- | --- |
| store | The files of §2: a Zarr v3 hierarchy plus a few non-Zarr files. They lie in a folder (or under an object-store prefix), or in one file, an uncompressed zip (§14). Both are named `<name>.cpx` and hold the same files with the same bytes. |
| cell, feature | The two named axes (R4). Cells are rows of every layer, features are columns. |
| `n_cells`, `n_features` | Axis lengths, recorded in `schema.json` (§8). |
| `C`, `G` | `cell_block_size` and `feature_block_size` (§4.1). Same for every layer of a store. |
| modality | One kind of measurement (RNA, surface proteins, open chromatin) with its own features and layers, in a store that holds several (§2.2). |
| cell block `b`, feature block `g` | Consecutive runs of `C` cells and `G` features (§4.1). |
| tile `(b, g)` | The submatrix of one layer at cell block `b` and feature block `g`. |
| tile number `t` | `t = b * n_feature_blocks + g` (cell-block major). |
| nnz | Number of stored entries. |
| CellBlock | The executor's in-memory batch of CSR rows (plan 5.1). Not a storage unit. |

### 1.2 Requirement words

MUST, MUST NOT, SHOULD and MAY are used as in RFC 2119. A store that breaks a MUST is
invalid. Readers are not required to validate everything, but they MUST check the
cheap invariants: `format_version` (§11), `schema.json` against member shapes and
dtypes on open (§8), `tile_offsets[n_tiles] == nnz` on open, and
`indptr[b, g, C] == tile_offsets[t+1] - tile_offsets[t]` for every tile they read. A
reader that detects a violation raises a coded `CP-E1xx` storage error (R10). The codes
are registered by the task that implements the check, not by this spec.

### 1.3 Numbers and bytes

- Integers are written `u32`, `u64` (unsigned) and `i64`. Zarr data types use their
  Zarr v3 names (`uint32`, `uint64`, `float32`, `float64`).
- All binary data is **little endian**. Every Zarr array uses the `bytes` codec with
  `"endian": "little"`. A reader MAY reject any other endianness.
- All arithmetic on sizes and offsets (`C + 1`, `C * G`, `b * C`, `t`) MUST be done in
  `u64`. Doing it in `u32` overflows at the limits of §4.5.
- JSON files are UTF-8, with no byte order mark.

## 2. Directory tree

```
<store>/
  zarr.json                  root Zarr group; holds format_version (§3)       required
  schema.json                axis lengths, tiling, tables, members (§8)        required
  provenance.json            how the store was made (§9)                       required
  cells.parquet              cell table, one row per cell (§5)                 required
  features.parquet           feature table, one row per feature (§5)           required
  layers/                    Zarr group                                        required
    zarr.json
    <layer>/                 Zarr group, one tiled sparse matrix (§4)          zero or more
      zarr.json
      indptr/                uint32 [n_cell_blocks, n_feature_blocks, C + 1]
      tile_offsets/          uint64 [n_tiles + 1]
      indices/               uint16 or uint32 [nnz] (§4.2)
      data/                  float32 or uint32 [nnz]
  embeddings/                Zarr group                                        required
    zarr.json
    <embedding>/             Zarr array, dense [n_axis, width] (§6)            zero or more
  graphs/                    Zarr group                                        required
    zarr.json
    <graph>/                 Zarr group, CSR cell x cell (§7)                  zero or more
      zarr.json
      indptr/                uint64 [n_cells + 1]
      indices/               uint32 [nnz]
      data/                  float32 or float64 [nnz]
  images/                    Zarr group, only in a store with images (§6.1)    optional
    zarr.json
    <library>/               Zarr group, one tissue section                    one or more
      zarr.json
      <image>/               Zarr array, [rows, columns] or [rows, columns, channels]  zero or more
  modalities/                Zarr group, only in a store with modalities (§2.2) optional
    zarr.json
    <modality>/              a complete store, laid out as this one            one or more
```

- In a one-file store these are the names of the zip's entries (§14).
- Each Zarr array directory holds its own `zarr.json` and its chunk keys (`c/...`) as
  the Zarr v3 spec defines. They are not repeated above.
- The three groups `layers`, `embeddings` and `graphs` MUST exist, even when empty.
  Zarr v3 has no implicit groups, so each has a `zarr.json`.
- `cells.parquet`, `features.parquet`, `schema.json` and `provenance.json` are plain
  files. Zarr readers ignore them; they are not Zarr nodes.
- `modalities/` exists exactly when `schema.json` lists modalities (§8). Before 0.3 the name
  was reserved, and those writers do not create it.
- `images/` exists exactly when `schema.json` lists images (§8), and only from 0.4.
- Readers MUST ignore entries this section does not name, at the root and inside
  member groups (for example `.DS_Store`). Writers MUST NOT create any.

### 2.1 Member names

Names of layers, embeddings, graphs, images and modalities are Zarr node names and also appear in
resolved feature names (`log1p:CD3E`, R6). They MUST:

- match `[A-Za-z0-9_.-]+` and be at most 64 bytes,
- not start with `.` or `__` (Zarr reserves `__`), and not end with `.`,
- not be a Windows reserved device name (`CON`, `PRN`, `AUX`, `NUL`, `COM1`-`COM9`,
  `LPT1`-`LPT9`, in any case, with or without an extension),
- not be `zarr.json`, in any case: the group's own metadata file has that name, so no store
  could ever hold such a member.

Names MUST be unique within their group, compared case-insensitively (macOS and
Windows file systems are case-insensitive). A layer, an embedding and a graph MAY share a
name; the feature resolver (3.5) tells them apart by kind
([col_names.md](col_names.md)). Column names follow §5.6.

### 2.2 Several modalities

A store of one matrix, such as plain RNA, has no `modalities/` folder and no `modalities`
key (a MuData file with one modality keeps it as one, §12.1). A store of several (issue 42,
from 0.3) is a folder of such stores and a joint level at the root for what belongs to the cells as a whole. No modality is special.

| Part | Where it lives |
| --- | --- |
| Layers and the feature table | Only in a modality. Feature IDs are unique within a modality, not across them |
| Embeddings and graphs of one modality | In that modality, over its own cells |
| Joint embeddings and graphs | At the root, over the root's cells |
| Cell columns of one modality (such as `n_features`) | In that modality's `cells.parquet` |
| Shared cell columns (such as `donor`) | In the root's `cells.parquet` |
| Tissue images (§6.1) | Where the coordinates they go with are: in that modality, or at the root for joint coordinates |

1. A modality `modalities/<modality>/` follows every rule of a store, so any reader of a store
   can open its folder. Its `format_version` MUST be the root's, except that a root of 0.4 has
   modalities of 0.3 where they hold no images (§11.1).
2. A modality MUST NOT have modalities.
3. A root with modalities has no features and no layers: `n_features` is 0, `features.parquet` has 0
   rows and `layers/` is empty.
4. Modality names follow §2.1.
5. Modalities may hold different cells. `cell_id` links them: every cell of a modality MUST be
   in the root's `cells.parquet`. cytoplex writes there the first modality's cells, then the
   cells each later one adds, unless its input gives an order. The root MAY hold cells that no
   modality has.
6. Every modality has the root's `C`. `G` is each modality's own.
7. The whole tree is written and renamed as one store (§10.1). A modality is never added,
   changed or replaced in place: a writer MUST refuse a target inside `modalities/`.

Reading what needs one matrix (such as the `.h5ad` export) from the root of such a store is an
error (`CP-E131`), never the joint level alone. `concat` joins such stores modality by modality;
one beside a source with a single matrix is the same error.

## 3. Root group and `format_version`

The root `zarr.json` is a Zarr v3 group whose attributes carry the version under the
`cytoplex` key:

```json
{
  "zarr_format": 3,
  "node_type": "group",
  "attributes": {
    "cytoplex": {
      "format_version": "0.3"
    }
  }
}
```

- `format_version` is a string `"MAJOR.MINOR"`, both parts decimal integers without
  leading zeros. This document defines `"0.3"`, `"0.4"` for stores with images and, where they differ, `"0.2"`
  and `"0.1"` (§11.1). Compatibility rules are in §11.
- A directory is a cytoplex store only if the root `zarr.json` exists and has
  `attributes.cytoplex.format_version`. Writers write the root `zarr.json` **last** (§10.2),
  so it doubles as the commit marker.
- `format_version` lives only here. No other member repeats it, except that each modality has
  a root `zarr.json` of its own (§2.2).

## 4. Tiled sparse layers

A layer is one `n_cells x n_features` sparse matrix. Every layer of a store has the same
shape and the same tiling, so tiles of two layers line up.

### 4.1 Tiling

- `C = cell_block_size` and `G = feature_block_size` are positive integers recorded once
  per store in `schema.json` `tiling` (§8). They are writer parameters (plan 2.2).
- `n_cell_blocks = ceil(n_cells / C)`, `n_feature_blocks = ceil(n_features / G)`,
  `n_tiles = n_cell_blocks * n_feature_blocks`.
- The modalities of a store share its `C`; each has its own `G` (§2.2).
- Cell block `b` holds cells `[b*C, min((b+1)*C, n_cells))`; its row count
  `rows(b)` is `C` except possibly for the last block.
- Feature block `g` holds features `[g*G, min((g+1)*G, n_features))`; its width `width(g)` is
  `G` except possibly for the last block.
- **Features are tiled in table order** (decided by the user, Nov 7, 2026): matrix column
  `j` is row `j` of `features.parquet`, and feature `j` lives in feature block `floor(j / G)`.
  There is no permutation. Likewise matrix row `i` is row `i` of `cells.parquet`.
- Every cell block except the last has exactly `C` rows, in every layer. A writer whose
  input arrives in other batch sizes re-blocks it (§10.2).

**Defaults.** The format has no default tile sizes; any valid `C` and `G` are
readable. cytoplex's writers use `C = 4096` and `G = 1024`, with `K = 65,536`,
`S = 1,048,576` and zstd level 3 (§4.4), chosen by task 10.4 (Dec 1, 2026).

The study converted the same data into each candidate store. 50k cells x 20,000 features,
7% nonzero, Apple M4, 10 cores. Arms were timed interleaved, 5 rounds each. Ratios are
to the chosen default; below 1 is faster. Full tables, 200k cells and method:
`performance.md`, "Tile size study".

| `C` x `G`, `K`, level | One store pass, 1 / 10 threads | QC to PCA, 1 / 10 | `rank_genes_groups`, 1 / 10 | 1 feature / 20 features read, 1 thread | Store size |
| --- | --- | --- | --- | --- | --- |
| **4096 x 1024, 64 Ki, 3** | 0.721 / 0.205 s | 3.48 / 1.12 s | 0.093 / 0.038 s | 0.035 / 0.590 s | 117 MB |
| 1024 x 1024 | 1.03 / 1.06 | 1.00 / 0.98 | 1.13 / 1.34 | 1.51 / 1.06 | 117 MB |
| 2048 x 1024 | 1.02 / 0.99 | 1.01 / 0.97 | 1.05 / 1.06 | 1.17 / 1.02 | 117 MB |
| 8192 x 1024 | 1.00 / 1.01 | 1.00 / 1.01 | 0.99 / 0.94 | 0.93 / 1.00 | 117 MB |
| 16384 x 1024 | 1.02 / 1.07 | 1.02 / 1.09 | 0.97 / 0.91 | 0.97 / 0.99 | 117 MB |
| 4096 x 256, 16 Ki | 1.29 / 1.44 | 1.06 / 1.07 | 1.31 / 1.36 | 0.36 / 0.38 | 115 MB |
| 4096 x 512, 32 Ki | 1.10 / 1.14 | 1.02 / 1.03 | 1.06 / 1.09 | 0.53 / 0.67 | 115 MB |
| 4096 x 2048 | 0.96 / 0.92 | 0.99 / 0.99 | 0.96 / 0.95 | 1.93 / 0.99 | 122 MB |
| 4096 x 4096 | 0.91 / 0.88 | 0.98 / 0.98 | 0.95 / 0.97 | 3.83 / 1.01 | 128 MB |
| `K` 16 Ki | 1.04 / 1.04 | 1.01 / 1.00 | 1.13 / 1.10 | 1.08 / 1.05 | 119 MB |
| `K` 256 Ki | 0.99 / 1.00 | 1.00 / 1.00 | 1.13 / 1.16 | 1.33 / 0.99 | 113 MB |
| level 6 | 0.86 / 0.91 | 0.97 / 0.98 | 0.92 / 0.94 | 0.83 / 0.83 | 102 MB |
| level 9 | 0.82 / 0.89 | 1.00 / 0.98 | 0.88 / 0.95 | 0.79 / 0.78 | 99 MB |

- Peak memory follows `C`. On 1 thread a store pass peaks at 155, 212, 354, 731 and
  1,020 MB for `C` = 1,024 to 16,384. `G`, `K` and the level barely move it.
- Smaller `G` pays only when a feature selection limits the read; the lookups above
  push it into the tile reader. The executor reads only the feature blocks a run on a stored
  layer uses (issue 35); plan task 12.14 will revisit `G`.
- Higher zstd levels read faster but write much slower: writing a workflow's output on
  1 thread takes 1.9x as long at level 6 and 3.8x at level 9.
- Format 0.2's `uint16` `indices` (§4.2) were measured on top of this choice (task
  10.4).

### 4.2 Arrays of a layer

Layer `<layer>` is a Zarr group `layers/<layer>/` with attributes
`{"cytoplex": {"kind": "tiled_csr"}}` and exactly these four arrays:

| Array | Shape | Dtype | `dimension_names` | Meaning |
| --- | --- | --- | --- | --- |
| `indptr` | `[n_cell_blocks, n_feature_blocks, C + 1]` | `uint32` | `["cell_block", "feature_block", "row"]` | Per-tile row pointers, local to the tile (§4.3) |
| `tile_offsets` | `[n_tiles + 1]` | `uint64` | `["tile"]` | Start of tile `t` in `indices` and `data` |
| `indices` | `[nnz]` | `uint16` if `G <= 65536`, else `uint32` (0.1: always `uint32`) | `["entry"]` | Feature index local to the feature block |
| `data` | `[nnz]` | `float32` or `uint32` | `["entry"]` | Stored values |

- The value dtype of a layer is the dtype of its `data` array: `float32` or `uint32`,
  matching the CellBlock (plan 5.1). No other dtype is valid in v0. `schema.json`
  repeats it (§8) and the two MUST agree.
- The `indices` dtype is fixed by `format_version` and `G`. From 0.2 it is `uint16`
  when `G <= 65536` (every local index fits), else `uint32`. In 0.1 it is always
  `uint32`. A reader MUST reject any other dtype. Readers widen `indices` to the
  CellBlock's `u32` (plan 5.1).
- `fill_value` is `0` for all four arrays.
- `nnz` is the layer's total stored entries; `tile_offsets[n_tiles] == nnz`.

### 4.3 Tile encoding (CSR inside each tile)

Tile `t = (b, g)` is a CSR matrix of `rows(b)` rows and `width(g)` columns:

- Its entries occupy positions `[tile_offsets[t], tile_offsets[t+1])` of `indices` and
  `data`. Tiles are stored back to back in tile-number order (cell-block major), so
  `tile_offsets` is non-decreasing, `tile_offsets[0] == 0`, and
  `tile_offsets[t+1] - tile_offsets[t]` is the tile's nnz.
- `indptr[b, g, r]` is the number of entries of the tile in local rows `0..r`, so
  `indptr[b, g, 0] == 0` and row `r` holds entries
  `tile_offsets[t] + indptr[b, g, r] .. tile_offsets[t] + indptr[b, g, r+1]`.
- For `r > rows(b)` (padding of the last cell block), `indptr[b, g, r] ==
  indptr[b, g, rows(b)]`. Hence `indptr[b, g, C]` is always the tile's nnz and MUST
  equal `tile_offsets[t+1] - tile_offsets[t]`.
- Within a row, `indices` are **strictly increasing** (sorted, no duplicates) and each
  is `< width(g)`. The global feature index is `g*G + indices[k]`; the global cell index
  is `b*C + r`.
- An empty tile has all-zero `indptr` and `tile_offsets[t] == tile_offsets[t+1]`.

`tile_offsets` is redundant with `indptr` (it is the prefix sum of the tiles' nnz). It
is stored so a reader finds a tile's byte range without reading every `indptr` chunk;
the two MUST agree.

### 4.4 Chunks, shards and codecs

All four arrays use the `regular` chunk grid. `indptr`, `indices` and `data` use the
Zarr v3 `sharding_indexed` codec; `tile_offsets` does not.

| Array | Chunk (shard) shape | Inner chunk shape |
| --- | --- | --- |
| `indptr` | `[1, max(1, n_feature_blocks), C + 1]`: one shard per cell block | `[1, 1, C + 1]`: one tile |
| `indices`, `data` | `[S]` | `[K]` |
| `tile_offsets` | `[65536]`, not sharded | none |

- `K` (`nnz_chunk_size`) and `S` (`nnz_shard_size`) are writer parameters with
  `1 <= K`, `S` a multiple of `K`, and the same values for `indices` and `data` of one
  layer. Readers take them from `zarr.json`. cytoplex's writers default to `K = 65,536`
  and `S = 1,048,576` (10.4, §4.1): a default tile holds about 300,000 entries at 7%
  density, so `K` sits well below a tile and a tile read decodes few neighbouring
  entries.
- Codec chain of a sharded array:

  ```json
  {
    "name": "sharding_indexed",
    "configuration": {
      "chunk_shape": ["<inner chunk shape>"],
      "codecs": [
        {"name": "bytes", "configuration": {"endian": "little"}},
        {"name": "zstd", "configuration": {"level": "<L>", "checksum": false}}
      ],
      "index_codecs": [
        {"name": "bytes", "configuration": {"endian": "little"}},
        {"name": "crc32c"}
      ],
      "index_location": "end"
    }
  }
  ```

  `tile_offsets` uses `[bytes(little), zstd(L)]` directly. The zstd level `L` is a
  writer parameter recorded in each `zarr.json`. cytoplex's writers default to 3 (10.4,
  §4.1).
- Writers MUST NOT store a chunk or inner chunk whose values all equal the fill value
  (Zarr reads a missing chunk as fill values). This keeps empty tiles free and makes
  stores byte-reproducible (§10.3). Readers MUST treat a missing chunk as all fill
  values, as Zarr requires. In a layer's `data` that breaks §4.6: every shard holds at
  least one entry, so a shard whose entries all read as zero is missing or damaged, and
  cytoplex refuses it (`CP-E107`, issue 68).
- `empty_chunks` (optional, issue 68) is the attribute
  `{"cytoplex": {"empty_chunks": [<chunk numbers>]}}` of a layer's `tile_offsets` and
  `indices`, a graph's three arrays (§7) and an embedding (§6, beside `axis`). It lists,
  increasing, the chunks (shards) the writer left out because every value is 0, as
  positions along the first axis; `[]` if it left out none. Any other chunk without a file
  was lost, and cytoplex refuses it (`CP-E107` for a layer, `CP-E126` for the others).
  Without the attribute a reader cannot tell. `data` of a layer needs none (§4.6), nor
  does `indptr`, which `tile_offsets` checks. Written after cytoplex 0.2.1 with no change
  of `format_version`, as `pca` in §6 (decided by the user, Dec 20, 2026): readers of 0.2
  ignore it.
- Because entry chunks are cut by count, not by tile, reading one tile decodes the inner
  chunks that overlap its entry range: at most two partially used ones at its edges.
  If `K` is much larger than a typical tile's nnz, each tile read decodes entries of
  neighbouring tiles. 10.4 MUST choose the default `K` relative to typical tile nnz
  (`C * G * density`), not on its own.
- Edge chunks and the last shard always have the full chunk shape; the part beyond the
  array shape holds the fill value (Zarr v3 rule). A chunk shape larger than the array
  shape is valid.

### 4.5 Index dtypes and overflow limits

Writers MUST check these before writing and fail with a coded error; readers MAY trust
them.

| Quantity | Limit | Why |
| --- | --- | --- |
| `C * G` | `<= 2^32 - 1` | tile nnz `<= rows(b) * width(g) <= C * G` fits `indptr` (`u32`) |
| `n_features` | `<= 2^32 - 1` | global feature index (`u32` in CellBlock `indices`, 5.1) |
| `n_cells` | `<= 2^32 - 1` | graph `indices` (`u32`, §7) and Polars' default row index (`u32`) |
| layer or graph `nnz` | `<= 2^63 - 1` | `tile_offsets` and graph `indptr` are `u64`; the `i64` bound keeps NumPy, Arrow and SciPy interop safe |
| local feature index | `< width(g) <= G` | fits `u32` because `G <= 2^32 - 1`, and `u16` when `G <= 2^16` (§4.2) |
| one `indptr` shard | `max(1, n_feature_blocks) * (C + 1) * 4 <= 2^31` bytes | the writer buffers one shard per cell block; also caps tiny `G` with large `C` |
| `K`, `S` (entries) | `K * 4 <= 2^31` and `S * 4 <= 2^31` bytes | one inner chunk and one shard are buffered whole |
| embedding chunk | `C * width * itemsize <= 2^31` bytes (cells; `G` for features) | one chunk is buffered whole |

The CellBlock's `indptr` is `u64` (5.1) because one CellBlock spans all selected feature
blocks, so its nnz can exceed `u32`. A tile's cannot, by the first row.

### 4.6 Zeros, absence and special values (R9)

- **An absent entry is exactly 0.** A layer has no nulls.
- **Explicit zeros are forbidden** (decided by the user, Nov 7, 2026): every stored
  `data` value is non-zero. For `float32`, `-0.0` counts as zero and is not stored, so
  it reads back as `+0.0`. With sorted, unique indices (§4.3) this makes the stored form
  of a matrix unique (canonical CSR), which 8.7 needs.
- Writers drop zeros produced by computation (for example after a subtraction) before
  writing. Readers MAY assume none are stored.
- `NaN` and `+-inf` are values, not absence, and are stored like any non-zero value.

### 4.7 Reading a tile

To read tile `(b, g)` of a layer (the unit task 2.4 counts):

1. Read `tile_offsets` once when the store is opened (it is small: 8 bytes per tile).
2. Let `t = b * n_feature_blocks + g`, `start = tile_offsets[t]`, `end = tile_offsets[t+1]`.
   If `start == end` the tile is empty: stop.
3. Read inner chunk `(b, g)` of `indptr` (one shard index lookup plus one chunk).
4. Read `indices[start..end]` and `data[start..end]`.

A feature selection maps to the set of feature blocks `{floor(j / G)}` of its features; a cell
selection maps to the set of cell blocks `{floor(i / C)}`. A reader reads exactly the
tiles in the product of the two sets and never touches others. Entries of features or
cells outside the selection inside a read tile are filtered in memory.

### 4.8 From tiles to a CellBlock

A CellBlock (5.1) holds rows of one or more cells over the selected features. To build it
for cell block `b`, take the read tiles `(b, g)` in increasing `g`, and for each row
concatenate that row's entries from each tile, converting local feature indices to global
ones (`g*G + local`). CellBlock `indices` are positions in the feature selection, and the
selection is always held as sorted, unique table positions, so increasing `g` keeps
indices sorted. A user selection in another order or with repeats is canonicalised
by the plan; any reordering for output happens at the terminal, not in the CellBlock. A CellBlock MAY cover only part of a cell block (5.5 shrinks blocks to
fit a memory limit); tiles stay the storage unit.

## 5. Metadata tables

### 5.1 Files and row order

- `cells.parquet` has exactly `n_cells` rows; row `i` describes matrix row `i`.
- `features.parquet` has exactly `n_features` rows; row `j` describes matrix column `j`.
- Each is a single Parquet file written with Polars (plan 2.3).

### 5.2 ID columns

- The first column of `cells.parquet` is `cell_id`; of `features.parquet`, `feature_id`.
- Its dtype is `String`. Values are non-null, non-empty and **unique** (exact byte
  comparison, no normalisation). Writers check this and raise `CP-E101` on duplicates
  (plan 2.3).
- `cell_id` and `feature_id` are reserved: no other column of either table may use them.
- An `.h5ad` file or `AnnData` whose `obs` has a column named `cell_id`, or whose `var` has
  one named `feature_id`, gives the IDs in that column, not in its index (issue 79):
  `to_anndata(var_names="symbol")` writes such a `var`, and reading it back gives the
  original IDs. The column must hold text (`CP-E121`) and follow the rules above. An index
  with a name of its own is kept as a column of that name, unless there is one already; an
  index without a name (`_index`) is dropped.
- `symbol` is reserved in `features.parquet` for gene symbols (plan 3.9). It is optional;
  when present it follows §5.3 like any string column. Symbols need not be unique.

### 5.3 Column dtypes

Allowed Polars dtypes in v0: `Boolean`, `Int8`, `Int16`, `Int32`, `Int64`, `UInt8`,
`UInt16`, `UInt32`, `UInt64`, `Float32`, `Float64`, `String` (ID columns only) and
`Enum` (§5.4). Nested, temporal, binary, `Categorical` and `Object` dtypes are not
valid in v0.

### 5.4 Categoricals (Enum)

Decided by the user, Nov 7, 2026: **every string column other than the ID column is a
Polars `Enum`.**

- The category list is fixed per column, unique, non-null, and kept in order,
  including categories no row uses (as anndata categoricals do).
- The categories live in the Parquet file only: the column is dictionary encoded and
  carries Polars' Enum type metadata. `schema.json` records the category count and an
  `ordered` flag (§8), so a column with millions of categories (barcodes, free text)
  does not bloat it. Each row group's dictionary needs only the categories its rows use:
  cytoplex writes only those when the column has more categories than the row group has
  rows, and readers accept both. `ordered` is kept for a lossless round trip to anndata, and it
  decides comparisons in expressions: ordering (`<`, `<=`, `>`, `>=`) an unordered
  Enum is `CP-E205`, an ordered one compares in category order, and with a label or a column outside its
  categories is `CP-E205` when the plan runs; `==` and `!=` compare labels
  ([col_names.md](col_names.md) §5, task 3.5).
- An Enum with zero categories (an all-null column) is valid. The empty string is a
  valid category.
- A writer given a plain `String` column stores it as an `Enum` whose categories are
  the column's distinct non-null values in byte order, as anndata sorts the categories
  of string columns. An `Enum` given to a writer keeps its category list as is.

### 5.5 Nulls

- Any non-ID column may hold nulls. Null means missing (R9).
- `NaN` in a float column is a value, not null. cytoplex's own writers (the store writer,
  plan sinks) never turn one into the other.
- Importers map their source's missing values to null (§12). The `.h5ad` importer also
  makes `NaN` in an `obs` or `var` float column null: anndata has no nullable float
  encoding, so there `NaN` means missing (decided by the user, Nov 7, 2026, task 3.7).
  Layer values are never changed: a `NaN` in a matrix stays a value. The mtx importer
  reads string metadata only; a 10x `.h5` feature column keeps its own type and values.
  The `.h5ad` export writes float nulls as `NaN`, so after a round trip through `.h5ad`
  a float `NaN` of a store comes back as null.

### 5.6 Column names

Column names are unique within a table, non-empty, valid UTF-8, and MUST NOT contain
`:` (the feature resolver uses `<prefix>:<name>`, [col_names.md](col_names.md)).

### 5.7 Parquet settings

- Compression `zstd`. Column statistics on (they drive predicate pushdown, 2.4).
- `cells.parquet` SHOULD use one row group per cell block (`C` rows), so row-group
  statistics map to cell blocks. `features.parquet` SHOULD use row groups of `G` rows.
  Readers MUST NOT rely on row-group boundaries.

## 6. Embeddings

Embedding `<embedding>` is a Zarr array `embeddings/<embedding>`:

| Field | Value |
| --- | --- |
| attributes | `{"cytoplex": {"axis": "cells"}}` or `{"cytoplex": {"axis": "features"}}`; optional `pca` (below) and `empty_chunks` (§4.4) beside `axis` |
| shape | `[n_cells, width]` or `[n_features, width]`, `width >= 1` |
| dtype | `float32` or `float64` |
| `dimension_names` | `["cell", "component"]` or `["feature", "component"]` |
| chunk shape | `[C, width]` (cells) or `[G, width]` (features), aligned to blocks; not sharded |
| codecs | `[bytes(little), zstd(L)]` |
| `fill_value` | `0` |

- Dense: every element is stored (subject to the all-fill-chunk rule of §4.4). There
  are no nulls; `NaN` is a value.
- `pca` (optional, issue 47) describes the PCA (or LSI) whose cell embedding this is:
  `{"variance": [...], "variance_ratio": [...]}`, `width` numbers each, component 0 first;
  `null` stands for `NaN`. Written from cytoplex 0.2.1 with no change of `format_version`, an
  exception to §11 decided by the user on Dec 19, 2026: readers of 0.2 use no attribute here
  but `axis`, so they read such a store as before.
- Readers MUST ignore attributes this section does not name, on an embedding and on a graph
  (§7), inside `cytoplex` and beside it. A method can so store its own values with its result
  without a new version.
- Row `i` of a cells embedding is cell `i`; row `j` of a features embedding is feature `j`
  (for example PCA loadings, anndata `varm`).

### 6.1 Tissue images

From 0.4 (issue 97). An image library is one tissue section (what scanpy and squidpy call a
`library_id`): any number of images of it, and the scale factors that place cells on them.
Library `<library>` is the Zarr group `images/<folder>` and each image an array in it.

| Field of an image | Value |
| --- | --- |
| attributes | `{"cytoplex": {}}` with the optional `scale` and `divisor` (below) |
| shape | `[rows, columns]` (grey) or `[rows, columns, channels]` with 1, 3 (RGB) or 4 (RGBA) channels; 1 to 131,072 rows and columns, at most 2^36 values |
| dtype | `uint8` or `float32` |
| `dimension_names` | `["y", "x"]` or `["y", "x", "channel"]` |
| chunk shape | `[512, 512]` or `[512, 512, channels]`; not sharded |
| codecs | `[bytes, zstd(L)]` |
| `fill_value` | `0` |

- **Every chunk is stored**, also one that is all 0, unlike in §4.4. A reader so finds a missing
  chunk (`CP-E126`) instead of reading black, before it takes the memory for the pixels.
- `scale` (a finite number) is what a coordinate is multiplied with to get a pixel: the
  cell at `(x, y)` lies at column `x * scale` and row `y * scale`. It is scanpy's
  `tissue_<image>_scalef`. Without one the scale is not known, and readers MUST NOT assume 1.
- `divisor` is `255` or absent. With it the array is `uint8` and readers give `float32`, each value
  the one nearest to the stored value divided by 255. Image readers such as
  matplotlib give 8-bit pictures so, and stores of them are about a quarter as large. A writer uses
  it only if every value of a `float32` image comes back bit for bit.
- The group of a library has the attributes `{"cytoplex": {}}` with the optional `spot_diameter`, in
  the units of the coordinates (scanpy's `spot_diameter_fullres`), and `scale_factors`, an object of
  the remaining numbers by name, such as `fiducial_diameter_fullres`. A library MAY have
  them and no images.
- Image names follow §2.1. Library names are any text of 1 to 256 bytes without `/` or control
  characters, since users choose them (`Slice 1 (left)`). `<folder>` is the name
  if §2.1 allows it, else `library_<n>` with the place of the library in the list of §8, or the next free number; `schema.json`
  then says which (`folder`). Library names are told apart by case, folders are not.
- **Coordinates** are the cell embedding `spatial` of the same store (or modality), two or more columns,
  `x` first, in pixels of the image the scales refer to.
- **Which cells lie on which library.** With one library, all of them. With several, the cell
  column `library_id` holds the library's name, the column squidpy uses; a cell with null there
  lies on none. The column is an ordinary one, and readers MUST accept a store without it.
- Images belong to the store and not to its cells: a filter keeps them all. Only `aggregate`, whose
  rows are groups, drops them.
- Shapes of cells and spots (issue 104) will have a group of their own beside `images/`, with the same
  library names. Nothing of them is in 0.4.

## 7. Graphs

Graph `<graph>` is a Zarr group `graphs/<graph>/` with attributes
`{"cytoplex": {"kind": "csr", "axis": "cells"}}`: an `n_cells x n_cells` sparse matrix in
plain (untiled) CSR. v0 has cell graphs only (`axis` is always `"cells"`).

| Array | Shape | Dtype | Chunks |
| --- | --- | --- | --- |
| `indptr` | `[n_cells + 1]` | `uint64` | `[65536]`, not sharded |
| `indices` | `[nnz]` | `uint32` | sharded like layer `indices` (§4.4), with the graph's own `K` and `S` |
| `data` | `[nnz]` | `float32` or `float64` | sharded like layer `data` (§4.4), with the graph's own `K` and `S` |

- Row `i` holds entries `indptr[i]..indptr[i+1]`; within a row `indices` are strictly
  increasing and `< n_cells`. `indptr[0] == 0`, `indptr[n_cells] == nnz`.
- A stored entry is an **edge**; its weight MAY be 0 (for example a distance of 0 to a
  duplicate cell). Absence means no edge, read as 0 when densified. This differs from
  layers (§4.6) on purpose; see §13.2.
- Extra attributes are ignored, as for embeddings (§6).
- Self loops are allowed. Symmetry is not required.
- Graphs are untiled because they are read whole (6.7 to 6.9).

## 8. `schema.json`

One JSON object summarising the store so it can be inspected without reading the
matrix (8.3). It is the input of `AtlasSchema` (3.1). Keys, in this order:

```json
{
  "n_cells": 2700,
  "n_features": 32738,
  "tiling": {"cell_block_size": 4096, "feature_block_size": 1024},
  "cells": {
    "columns": [
      {"name": "cell_id", "dtype": "String"},
      {"name": "louvain", "dtype": "Enum", "n_categories": 3, "ordered": false},
      {"name": "n_features", "dtype": "UInt32", "lineage": {"layer": "counts", "node": "3"}}
    ]
  },
  "features": {
    "columns": [
      {"name": "feature_id", "dtype": "String"},
      {"name": "symbol", "dtype": "Enum", "n_categories": 32738, "ordered": false},
      {"name": "highly_variable", "dtype": "Boolean", "from_cells": true}
    ]
  },
  "layers": [{"name": "counts", "dtype": "uint32", "nnz": 2286884}],
  "default_layer": "counts",
  "embeddings": [{"name": "X_pca", "axis": "cells", "width": 50, "dtype": "float32"}],
  "graphs": [{"name": "connectivities", "axis": "cells", "dtype": "float32", "nnz": 37134}]
}
```

- `columns` lists every Parquet column, in Parquet order, ID column first. `dtype` uses
  the Polars dtype names of §5.3 (array dtypes below use Zarr names). `n_categories` and
  `ordered` appear exactly when `dtype` is `"Enum"`.
- `lineage` is optional and lives only here. It marks a stored derived column with the
  layer and plan node it came from. `node` is the bare node ID as a string (`"3"`); the
  `n<ID>` form (`"n3"`) is only for the keys of `seeds`, `devices.nodes` and
  `run.timings` in `provenance.json` (§9). Node IDs are the stable, deterministic IDs of
  the plan JSON (4.3), so lineage does not break 8.7. Its use (3.8): a cell column with
  `lineage` was computed over every feature of the store, so a plan that changes the feature
  axis (`filter_features`) refuses to read it as stored (`CP-E301`) and reads it
  recomputed on request (`cell_column(name).recompute()`, which needs `lineage`:
  `CP-E302`). A cytoplex sink writes `lineage` for a column a `with_cells`/`with_features`
  computed from exactly one layer it also writes unchanged, naming that `with_columns`
  node; a column carried over from the scanned store keeps that store's `lineage`. To
  recompute, the executor (5.11) reads the plan back from `provenance.json` (§9) and
  takes the expression of node `node` for the column (`CP-E303` when the plan is
  missing or that node does not compute it). Importers write no `lineage`.
- `from_cells` (optional, from 0.3, issue 16) is `true` on a feature column whose values were
  computed from the cells of the store, and left out otherwise; `false`, or the key on a
  cell column, is not valid. A column with `lineage` was computed from them too and does not
  need the key. Only `aggregate()` reads it: its groups replace the cells, so it leaves out
  every feature column with `from_cells` or `lineage`. Cell filters, `CP-E301` and
  `.recompute()` do not look at it. A cytoplex sink writes it, on a feature column without
  `lineage`, for:
  - the columns of `highly_variable_genes()`;
  - a `with_features()` column whose expression reads a layer, a feature embedding (only `pca()`
    computes one), or a feature column with `from_cells` or `lineage`;
  - a column carried over from a store that marks it, or whose `lineage` this store cannot
    keep (the layer it names is not written). `concat` marks a column that has `from_cells`
    or `lineage` in any source.

  An import and `join_features` never write it, and an `.h5ad` has no place for it. Stores of
  0.1 and 0.2 have no marks: there a column without `lineage` counts as not computed from
  the cells.
- JSON integers (`nnz`, counts) can exceed `2^53`; readers MUST parse them as `u64`,
  not as floating point.
- `layers`, `embeddings` and `graphs` list every member of the matching group, sorted by
  name (byte order). Array dtypes use Zarr names.
- `default_layer` (optional, from 0.3, issue 80) names one of `layers`: the one a feature name
  without a layer is read from when the store is opened. A cytoplex sink writes the layer the plan's names were read from: its default layer, else
  the one written last; it leaves the key out if there is neither or the sink does not write
  that layer, and never puts another in its place. It is for names only, not a choice
  of the plan: after a step that writes a layer names read that one, `with_default_layer`
  replaces it, and a matrix step or a QC metric without `layer=` does not read it (`CP-E211`),
  as the layer such a step would have read before the store was written can be another. `concat` keeps it when
  every source records the same one. An import writes it for the `X` of a cytoplex export under
  its recorded name (§12), else none. A name that is none of `layers` is
  invalid (`CP-E122`), as is `null`. A store without the key has no default layer.
- `images` (from 0.4) comes after `graphs`, only in a store with images (§6.1):

  ```json
  "images": [
    {"name": "Slice 1", "folder": "library_1", "images": [
      {"name": "hires", "shape": [2000, 1921, 3], "dtype": "float32"}
    ]}
  ]
  ```

  Libraries and their images are sorted by name. `folder` is there only if it is not the name.
  `dtype` is the one readers give: `float32` also with a `divisor`. The list is never empty.
- `modalities` (from 0.3) comes after `graphs` and `images`, only in a store with modalities (§2.2):

  ```json
  "modalities": [{"name": "rna", "same_cells": true}, {"name": "protein", "same_cells": false}]
  ```

  It lists every modality, in the order the store was given them. `same_cells` is `true` when
  the modality has exactly the root's cells in the same order, so blocks can be read side by
  side without matching IDs. The writer works it out. Everything else about a modality is in
  its own `schema.json`.
- Every value here MUST agree with the member it describes (Parquet schema, `zarr.json`
  shapes and dtypes). A reader that finds a mismatch raises a coded storage error.
- Unknown keys: see §11.

## 9. `provenance.json`

How the store was made (task 8.5; 4.3 defines the plan JSON). v0 keys:

```json
{
  "cytoplex_version": "0.1.0",
  "dependencies": {"polars": "1.x.y", "zarrs": "0.x.y", "zstd": "1.x.y"},
  "plan": null,
  "source": {"kind": "h5ad", "path": "pbmc3k.h5ad", "sha256": "..."},
  "seeds": {"n7": 0},
  "device": "metal",
  "devices": {"requested": "metal", "found": "cpu, metal", "nodes": {"n0": {"device": "cpu", "device_note": null}, "n1": {"device": "metal", "device_note": "within 1e-6 of cpu"}, "n3": {"device": "cpu", "device_note": null}}},
  "run": {"started_at": "2026-11-07T10:00:00Z", "finished_at": "2026-11-07T10:00:05Z", "timings": {"n7": 1.25}}
}
```

| Key | Required | Meaning |
| --- | --- | --- |
| `cytoplex_version` | yes | cytoplex package version that wrote the store |
| `dependencies` | yes | versions of libraries that affect the bytes or the numbers, name to version string |
| `plan` | yes | the plan JSON (4.3) whose output the store holds, without its sink step (a cytoplex sink writes it, 5.11; the target path is not recorded, so it does not vary with where the store is written, 8.5), or `null` for a plain import. Stores written before 8.5 recorded the sink step too; readers drop a trailing sink step. A plan with an `aggregate` is recorded whole, from its scan, under the node IDs it was built with; stores written before issue 3 was fixed (cytoplex 0.1.0) recorded only the steps after the aggregate, over a scan of a temporary store deleted since. A plan with a `collect()` is recorded whole too, with a `collect` step (below) |
| `source` | yes | for an import: input kind, path as given (`"<AnnData>"` for `from_anndata`, whose `.h5ad` file is temporary), and the SHA-256 of the input file; otherwise `null`. The kind is `h5ad`, `h5mu`, `anndata_zarr`, `10x_h5` or `mtx`. For `anndata_zarr`, a folder, the hash is over its files in the byte order of their paths, each as its path in the folder (with `/`), a zero byte, its length (8 bytes, little endian) and its bytes; links are followed, except back to a folder they lie in. Optional last key `member` (from 0.3): the part of the input the store came from, such as `mod/rna` or `Antibody Capture`, left out when it is the whole input |
| `seeds` | yes | plan node ID to seed, for every seeded node of `plan` (a step with an integer `seed` argument), keyed `n<ID>` in ID order (`{}` if none). The seeds are also in `plan`; this is the summary |
| `device` | yes | the device the run computed on, as `explain()` names it: `"cpu"`, or the GPU (`"cuda"`, `"metal"`, `"vulkan"`, `"dx12"`) a step was placed on (9.1); the device asked for is the plan's `on` step |
| `devices` | yes | where the plan ran (9.9), as `explain(format="json")` gives it: `requested` (the device asked for with `on`, `"cpu"` without one) and `found` (the devices found, `"cpu, metal"`), as its `optimized.device`, and `nodes`: plan node ID (keyed `n<ID>`, in ID order) to `{"device", "device_note"}`, as the optimized node it ran in gives them (every node a fused pass came from gets the pass's), for each node of the run, the sink included; a node with no work at run time (an `on` step) has no optimized node and is not listed. `found` depends on the machine and the build, not on the thread count. `null` when `plan` is (an import, a `concat`). After an `aggregate` or a `collect`, `device` and `nodes` cover the last run only: the last of those steps in `plan` and the steps after it. The steps before it ran on their own, and where they ran is not recorded |
| `run` | yes | `started_at` and `finished_at` (RFC 3339, UTC, whole seconds) and `timings`: plan node ID (keyed `n<ID>`, in ID order) to seconds, for each node that runs its own passes or in-memory step (a cross-cell node such as a median `normalize_total`, `highly_variable_genes`, `scale`, `pca` or `scrublet`; a feature step; `neighbors`, `leiden`/`louvain`, `umap`) and for the sink node, whose time is the output's stream with the per-cell steps fused into it and the writes. After an `aggregate` or a `collect`, only the steps after the last one are timed. `{}` for an import |

In a store with modalities (§2.2) each modality records its own `provenance.json`. The root's
records how the joint level was made: `plan` and `source` are both `null` when it was only put
together from modalities.

`run` and `source.path` are the only parts that vary between identical runs; 8.7
excludes them when comparing stores (§10.3). Unknown keys: see §11.

**The `collect` step** (issue 26). `collect()` writes a plan's output to a temporary store
and starts a new plan on it. A sink after it records the steps before the `collect()`, a
`collect` step and the steps after it, numbered as one plan from the first scan:

```json
{"id": 2, "input": 1, "step": {"method": "collect", "schema": {}, "feature_ids": [], "symbols": null}}
```

- `schema`, `feature_ids` and `symbols` are those of the temporary store, as a `scan` step
  holds them; the store's path is not recorded, as the store is deleted with the atlas.
- The step cannot be left out of a replay: sums over cells (`pca`, for one) are added up
  per cell block, and a filtered atlas has other blocks once it is collected.
- The steps after it start a new chain, as `collect()` does: the CPU without an `on` of
  their own, and the layer the `schema` records as `default_layer`; one chosen before the
  `collect()` is set by a `with_default_layer` step. An `on` after it does
  not reach the steps before it, which had already run.
- Running such a plan writes the temporary store again first.

`format_version` is the same with this step: only `plan` is affected, no data member. A
cytoplex without it (0.1.0) reads the store's data as before, but refuses the recorded plan
(`CP-E217`: an unknown step), so there `provenance()` of such a store raises `CP-E304` and
`.recompute()` `CP-E303`. Stores that such a version wrote after a `collect()` recorded only
the steps after it, over a scan of the deleted temporary store.

**The `join_cells` and `join_features` steps** (issue 21) hold the joined frame by value, so a
replay needs no other file:

```json
{"id": 1, "input": 0, "step": {"method": "join_cells", "ids": ["AAAC-1", "AAAG-1"], "columns": [{"name": "cell_type", "dtype": "Enum", "categories": ["B", "T"], "values": [1, null]}]}}
```

- `values` has one entry per ID: `null`, a boolean, a number, or for an `Enum` (which alone
  has `categories`) the category's position. A float that is not finite is `"NaN"`, `"inf"`
  or `"-inf"`.
- `format_version` is the same with these steps: the columns are stored like any other,
  without `lineage`. A cytoplex without them (0.1.0) refuses the recorded plan as it does one
  with a `collect` step.

`Atlas.provenance()` (8.5) rebuilds `plan` into a plan; sinking it again with the same
cytoplex version and `dependencies` writes the same store, `run` aside (§10.3). Its scan
reads the store or `.h5ad` file at the path the original plan's scan recorded. A sink never
writes over that input or inside it, with overwrite and after a `collect()` or an
`aggregate()` too (`CP-E118`, for an `.h5ad` target `CP-E123`; issue 31), so a store never
records itself as its input. cytoplex 0.1.0 allowed it after those two: such a record
cannot be replayed to the same store.

## 10. Writing a store

### 10.1 Atomic write

1. The writer creates a temporary directory next to the target, in the same parent
   directory (so the rename stays on one filesystem):
   `<parent>/.<target name>.cpx-tmp-<random>`.
2. It writes the whole store there (order in §10.2), then fsyncs every file and
   directory in it, so a power loss after step 3 cannot expose truncated files.
3. It renames the temporary directory to the target path and fsyncs the parent
   directory. Only then does the target exist. If the target already exists the writer
   fails before step 1, unless the caller asked to overwrite. Overwrite renames the old
   store aside to `<parent>/.<target name>.cpx-old-<random>`, renames the new one in,
   then deletes the old one (never rename onto an existing directory: Windows refuses,
   POSIX only allows it when empty). 2.5 implements this.
   A **one-file store** (§14) is written the same way: a temporary file of that name instead
   of a directory, fsynced and renamed. Where the target is a file too, the rename replaces
   it in one step; nothing is renamed aside unless the old or the new store is a folder.
4. On any failure it removes the temporary directory (best effort). A leftover
   `.cpx-tmp-` directory never has a target name, is never a valid store, and is safe
   to delete.
5. **Stale temporaries** (a killed writer runs no cleanup). `<random>` is 16 lowercase
   hex digits. While it writes, a writer holds an OS file lock on
   `<parent>/.<target name>.cpx-tmp-<random>.lock`, created before the directory and
   deleted after the rename. The OS releases the lock when the process dies, even by
   SIGKILL. A writer starting on a target first deletes every
   `.<target name>.cpx-tmp-<random>` directory of that target whose lock it can take,
   and lock files left without a directory; directories whose lock is held belong to a
   live writer and are kept. `.cpx-old-` directories are never deleted automatically:
   after a kill between the two renames of an overwrite, the old store there is the only
   copy.

**Readers** find a replaced store by its `schema.json`, or by the one file, which every write
replaces: its length and modification time are another's. cytoplex remembers them when it scans
a local store and compares them after every read, a layer's after every window of blocks. As a
store never comes back once it is replaced, what was read before a comparison that agrees came
from one store; otherwise the read is `CP-E127` (issue 77). What this does not find: a file
inside a store's folder that something other than cytoplex changes or deletes while
`schema.json` stays; and a store of the same length written within one tick of the file
system's clock (nanoseconds to 10 ms on most systems, up to 2 s on FAT and some network disks).

Implemented by `cytoplex_store::StoreWriter` (2.5). If the target exists, it fails with
`CP-E118`; with overwrite it replaces only a cytoplex store (a folder or a
one-file store, in either form, whose root `zarr.json` has
`attributes.cytoplex.format_version`), never another file or directory.
Writes to one target from two processes at once are safe (each has its own temporary
directory) but only the first rename succeeds. A symbolic link at the target is not
followed: overwrite replaces the link itself with the new store and leaves what it
pointed at untouched.

A killed write therefore leaves the target path absent (2.5 Done when). Object stores
(2.8) have no atomic rename; there the root `zarr.json`, written last, is the commit
marker (§3).

### 10.2 Write order (streaming)

- **Before the first CellBlock** the writer MUST know the final feature axis (`n_features` and
  feature order), because it fixes `n_feature_blocks` and every tile. A plan whose feature set is
  known only after a pass over the data (for example `filter_genes(min_cells=3)`) runs
  that pass first (5.4); the planner guarantees this, the writer checks it.
- Matrix rows arrive as CellBlocks of any size, each carrying the same rows for every
  layer being written. The writer re-blocks them into cell blocks of exactly `C` rows
  (the last may be shorter) and, per cell block and per layer, writes the `indptr` shard
  and appends that block's tiles (feature blocks in increasing order) to `indices` and
  `data`, flushing whole shards of `S` entries as they fill. The last shard is flushed
  at the end, full shape (§4.4).
- `cells.parquet` is written in row groups as cell blocks complete when its schema,
  including every Enum category list, is known before the first row group. Otherwise
  (for example a cluster label computed at the end) the writer buffers the cell table,
  which is small next to the matrix, and writes it at the end.
- Shapes (`n_cells`, `nnz`) are known only at the end. In this order, at the end: each
  array's `zarr.json`, `tile_offsets`, the embeddings and graphs, the `zarr.json` of
  every layer and graph group and of `layers/`, `embeddings/` and `graphs/`, the images,
  `features.parquet` (and `cells.parquet` if buffered), `provenance.json`, then
  `schema.json` with final counts.
- The root `zarr.json` is written **last**.
- With modalities (§2.2), each modality is written whole in this order, its own `zarr.json`
  last, into `modalities/<modality>/` of the same temporary directory. The root's part follows,
  its `zarr.json` last of all, and then the single rename of §10.1. If any modality fails, there
  is no store.
- Writer memory (2.5): per layer, fewer than `C` buffered rows, fewer than `S`
  unwritten entries and `tile_offsets` (8 bytes per tile) between pushes; during a push,
  a copy of the pushed rows and one `indptr` shard. Never a whole layer. `StoreWriter`
  takes the cell table whole at the end (the buffered path above).

### 10.3 Determinism (R11, 8.7)

The same input, plan and seed, written by the same cytoplex version with the same
`dependencies` (zstd and Parquet writer versions change bytes), MUST give
byte-identical files for every member except the `run` object and `source.path` of
each `provenance.json`, on any thread count. This follows from: fixed
tile order (§4.3), canonical CSR (§4.6), no all-fill chunks (§4.4), fixed codec
parameters, JSON keys in the order this spec lists them, member lists in the order of §8,
and no timestamps outside `run`.

**The checksum rule (8.7).** Two writes are the same store when the SHA-256 of every
file, keyed by its path relative to the store root, is the same, with one exception:
every `provenance.json`, the root's and each modality's (§2.2), is hashed after parsing it,
deleting `run` and `source.path` (when `source` is not `null`), and dumping it again (key order
kept). Nothing else is left
out: every data member (layer, embedding and graph chunks and `zarr.json` files,
`cells.parquet`, `features.parquet`, `schema.json`, the root `zarr.json`) is compared
byte for byte, and the two stores must hold the same set of paths. An `.h5ad` written
by a cytoplex sink is compared as one file, every byte: the HDF5 writer records no object
creation or modification times (no `obj_track_times` on the file, its groups or its
datasets), so the same store exports to the same bytes. `tests/test_reproducibility.py`
applies the rule to a pipeline on pbmc3k that writes every kind of member, at one
thread and at one thread per core, in both sinks (full check and CI).

## 11. Versioning and compatibility

- Writers write the lowest `format_version` whose rules cover what the store holds (§3; decided by the
  user, Dec 2026). Today this is `"0.4"` for a store with images and `"0.3"` for any
  other, which then has the same bytes as before 0.4 existed, so older readers open it.
- A **minor** bump (`0.1` to `0.2`) adds only optional members, optional JSON keys or new
  allowed values (two exceptions without a bump: `pca` in §6 and `empty_chunks` in §4.4; one
  larger change within a minor bump: the names of the second axis in 0.3, §11.2). A **major** bump changes the meaning of an existing member or adds a
  required one.
- **While MAJOR is 0, there is no compatibility promise.** A reader accepts exactly the
  `0.x` versions it implements and rejects every other version with a coded storage
  error that names the store's version and the supported ones.
- **From 1.0 on** (the release policy of task 10.6 is in
  [release.md](release.md#reading-older-stores)): a reader that implements `1.m`
  reads any `1.x`. For `x > m` it ignores members and JSON keys it does not know. It
  rejects a different major.
- Readers never modify a store, so reading never upgrades a version.

### 11.1 Version history

| Version | Change | Written by | Read by |
| --- | --- | --- | --- |
| 0.1 | First version (task 2.1) | cytoplex before task 10.4 | every cytoplex 0.1.x |
| 0.2 | A layer's `indices` are `uint16` when `G <= 65536` (§4.2), a new allowed dtype, so a minor bump. Everything else as 0.1. | cytoplex from task 10.4 (Dec 1, 2026) to 0.3.x | cytoplex from task 10.4 |
| 0.3 | The optional `from_cells` on feature columns (§8), stores with several modalities (§2.2), the optional `source.member` (§9), the optional `default_layer` (§8), and the rule that extra attributes of embeddings and graphs are ignored (§6, which readers already followed). The second axis is named `features` instead of `genes` (§11.2). Everything else as 0.2. | cytoplex after 0.3.x | cytoplex after 0.3.x |
| 0.4 | Tissue images (§6.1), `images` in `schema.json` (§8). Everything else as 0.3. Written only for a store that holds images, in itself or in a modality (§2.2). | cytoplex after 0.5.x, stores with images | cytoplex after 0.5.x |

cytoplex reads 0.1 to 0.4. It writes 0.4 if the store holds images and 0.3 if not: cytoplex 0.4 and
0.5 open the second and refuse the first by its version (`CP-E115`). With modalities the root is 0.4 if any part has images, and each modality
has the version its own content needs. An older store is read
as it is and never rewritten. `tests/fixtures/stores/format_0_1` holds a store written by the
0.1 writer, and tests check that it reads as its source converted today does.
`tests/fixtures/stores/format_0_2` holds one that cytoplex 0.3.0, the last 0.2 writer, wrote
from that store with a pipeline; tests check that it reads as the same pipeline run today.

### 11.2 The names of the second axis

Formats 0.1 and 0.2 call the second axis `genes`. From 0.3 it is `features`, because a store
can hold proteins or open chromatin as well as genes (issue 74, decided by the user, Dec 22,
2026):

| Where | 0.1 and 0.2 | From 0.3 |
| --- | --- | --- |
| the table (§5) | `genes.parquet` | `features.parquet` |
| its ID column (§5.2) | `gene_id` | `feature_id` |
| `schema.json` (§8) | `n_genes`, `genes`, `gene_block_size` | `n_features`, `features`, `feature_block_size` |
| `axis` of an embedding (§6, §8) | `"genes"` | `"features"` |
| `dimension_names` (§4.2, §6; not read) | `"gene_block"`, `"gene"` | `"feature_block"`, `"feature"` |

- **This renames required members, which a minor bump may not do.** It is an exception to §11:
  no release had written 0.3 when it was made, and while MAJOR is 0 there is no compatibility
  promise. A store that a development version wrote as 0.3 with the old names is not valid and
  has to be written again.
- A reader of a 0.1 or 0.2 store gives everything under today's names. Such a store may have a
  gene column of its own named `feature_id`, which was not reserved then: readers give that
  column as `gene_id`, which is free now.
- The plan in `provenance.json` (§9) is plan JSON version 1 in stores written before 0.3, and
  version 2 from 0.3 on. cytoplex reads version 2 only, so of an older store `provenance()`
  raises `CP-E304` and `.recompute()` `CP-E303`. Everything else about the store reads as
  before.

## 12. Differences from anndata's on-disk Zarr format

anndata stores `X`, `layers`, `obs`, `var`, `obsm`, `varm`, `obsp`, `varp`, `uns` and
`raw` as Zarr nodes with `encoding-type` attributes (and an `.h5ad` file as the same HDF5
groups and datasets; `convert` reads both by the rules below, Zarr v2 and v3): dense matrices as arrays, sparse
ones (`csr_matrix`, `csc_matrix`) as groups, dataframes as groups. CSR may hold
unsorted or duplicate indices; categoricals use code `-1` for missing; nullable
integers and booleans carry a mask. cytoplex maps them as follows.

| anndata | cytoplex v0 | Note |
| --- | --- | --- |
| `X` | a named layer | No unnamed matrix (R4). `convert` (2.6) names it by its `layer` argument; without one, by the name an export recorded (below), else `counts`. |
| `layers/*` | `layers/<name>` | Tiled canonical CSR only (§4); dense, CSC, unsorted and duplicate-index inputs are converted on import (duplicates summed, as scipy does; repeated booleans stay 1). |
| `obs`, `var` (dataframe groups, `_index`) | `cells.parquet`, `features.parquet` with `cell_id`, `feature_id` | IDs must be unique (§5.2); anndata only warns. They are the index, or the column named `cell_id` or `feature_id` if there is one (§5.2). |
| categoricals (`codes` + `categories`, `ordered`) | Polars `Enum` + `ordered` in `schema.json` | Category order and unused categories kept; code `-1` becomes null (§5.4). Plain string columns also become `Enum`. |
| nullable masks in `obs`, `var` | Polars nulls | Masked entries become null (§5.5). |
| `NaN` in `obs`, `var` float columns | Polars nulls | anndata's missing float (no nullable float encoding); `NaN` in `X` and `layers` stays a value (§5.5). |
| `obsm`, `varm` | `embeddings/<name>` with `axis` | Dense 2-d arrays: `float32` stays so; `float64`, integers and booleans as `float64`. Sparse and dataframe entries are left out (below). |
| `obsp` | `graphs/<name>` | Cell graphs only, stored as canonical CSR also when the source is CSC, dense (its zeros are no edges), unsorted or holds repeated entries (summed, as scipy does); stored zeros kept (§7); dtypes as `obsm`. |
| `uns["spatial"]` | `images/` (§6.1) | `<library>/images/<image>` and `<library>/scalefactors/<name>` (below). |
| `varp`, the rest of `uns`, `raw` | not stored | v0 gap. Of the rest of `uns` only `cytoplex_x_layer` is read and written (below). |
| any value dtype | layers `float32` or `uint32` | 5.1 CellBlock types. |
| explicit zeros allowed in sparse `X` | forbidden (§4.6) | nnz can be smaller than anndata's. |

**Embeddings and graphs** (issue 57) keep the names they have in `obsm`, `varm` and `obsp`, in
`convert`, `scan` and `from_anndata` alike. An entry a store cannot hold is left out, and one
`UserWarning` names each with the reason: a dataframe, a sparse matrix in `obsm` or `varm`, values
that are not numbers or are `float16`, a shape other than rows x components, a name §2.1 does not allow, a name
used before (ignoring case, `obsm` before `varm`), and all of `varp`. An entry with another
number of rows than `obs` or `var`, or a broken sparse matrix, is refused (`CP-E121`), as a layer
is. `concat` carries none of them over.

**Tissue images** (issue 97) are read from `uns["spatial"]` and written there again, where scanpy, squidpy and
cellestial look for them. `uint8` and `float32` pixels keep dtype and values; `float64` ones are
rounded to `float32`. Scale factors are numbers, whole ones too are given back as floating point.
Left out, and named in the warning, are images of another dtype or a shape or name §6.1 does not
allow or whose own chunks are over 1 GiB, scale factors that are no finite number, and everything else
in a library, such as `metadata`. `concat` carries images over. A library name that several of its
sources have becomes `<library>-<key>`, with the key as in the label column and `/` in it
as `_`, and the column `library_id` follows; a source with one library and no such column gets it. If the label column
itself is `library_id`, a library is named by the key alone.
If no source has images, no column is added.

**The name of `X`.** `X` has no name in an `.h5ad`, so `sink_h5ad` and `to_anndata` record the
layer they write there as the string `uns["cytoplex_x_layer"]` (issue 80); a file without `X`
has no such entry. `from_anndata`, `scan`, `convert` and `concat` name `X` so when the caller
gives no `layer`, and names are read from it again (`default_layer`, §8).

- A `layer` given by the caller always wins.
- A value that is not a string, or not a valid layer name (§2.1), is ignored: `X` is `counts`, as
  in a file without the entry.
- A name that is also one of `layers/*` is refused (`CP-E103`), as any name used twice.
- The entry is a record of the export and says nothing of later changes: anndata and scanpy keep
  it and do not read it, so it stays when `X` is replaced or scaled. Pass `layer` then, or
  delete the entry.

Semantic differences are rows in [deviations.md](../deviations.md).

### 12.1 MuData files

`convert` reads the `.h5mu` files of `mudata` (issue 58), with or without the 512 bytes it puts
before the HDF5 part, into a store with modalities (§2.2), also when there is only one.

| `.h5mu` | cytoplex | Note |
| --- | --- | --- |
| `mod/<name>`, `mod-order` | `modalities/<name>/` and their order | Each by the rules above. Names follow §2.1. Without `mod-order`, the order in which HDF5 lists them. |
| `obs` | root `cells.parquet` | In the file's order, with cells no modality has. The index gives the IDs, always. |
| `obsm`, `obsp` | root `embeddings/`, `graphs/` | By the rules above. The true/false array of each modality in `obsm` is not stored: it says which cells the modality has. |
| `uns["spatial"]` | root `images/` | By the rules above; `mod/<name>/uns/spatial` becomes images of the modality. |
| `obsmap`, `varmap` | not stored | Cells are matched by ID. `obsmap` tells cells apart that share one (`on_duplicate_ids="suffix"`). |
| `var`, `varm`, `varp`, `uns` | not stored | Named in the warning, unless they repeat the modalities. |
| `axis` 1 and -1, a MuData as a modality, `.zarr` folders | refused | `CP-E120` |

- A column `<modality>:<column>` of the global `obs` belongs to the modality. If it has the column with the
  same values, the global one is a copy and is dropped; if it lacks the column, the column is moved
  there. If the values differ, the modality's stays and the warning names the other, with the number of cells that
  differ. Values for cells the modality does not have are named too.
- A column `cell_id` in `obs` is left out and named, unless it repeats the index: MuData links its parts
  by the index alone. In `var` of a modality, `feature_id` gives the IDs as in an `.h5ad` file (§5.2).
- A cell of a modality that the global `obs` lacks is refused (`CP-E121`).

### 12.2 Writing MuData files

`sink_h5mu` (issue 59) writes a store with modalities as an `.h5mu` file with the encoding `mudata` 0.4
uses (`encoding-type` "mudata", version "0.1.0"). Its specification leaves parts of that out; these are
from `mudata`'s code.

| `.h5mu` | From | Note |
| --- | --- | --- |
| first 512 bytes | - | `MuData (format-version=0.1.0;creator=cytoplex;creator-version=...)`, then zeros. The HDF5 part starts after them. |
| `mod/<name>`, `mod-order` | `modalities/<name>/`, their order | Each the members `sink_h5ad` writes for the modality alone. |
| `obs` | root `cells.parquet` | Every cell, in its order, with those no modality has. |
| `obsm`, `obsp` | root `embeddings/`, `graphs/` | Beside them, `obsm/<name>` is an `n x 1` true/false array of the cells a modality has. A joint embedding named like a modality is refused (`CP-E124`). |
| `obsmap/<name>` | the cell IDs | `uint32`: the cell's row in the modality, from 1, or 0 if it lacks the cell. |
| `var` | the feature IDs of the modalities | The names only, one modality after another. A name that several have is there as often, and `varmap` tells them apart. |
| `varmap/<name>`, `varm/<name>` | the same | As `obsmap` and `obsm/<name>`, for features. |
| `uns` | root `images/` | `uns["spatial"]`, by the rules above; empty without images. |
| `varp` | - | Empty. |
| `axis` | - | 0: the modalities share cells. |

- Columns of a modality are not copied into the global `obs` and `var`. `mudata` 0.4 does not do so either
  unless `pull_obs()` or `pull_var()` is called.
- `convert` of the file gives the same tables, layers, embeddings, graphs, modalities and order back. What
  an `.h5ad` file has no place for is lost as there: a column's lineage, the provenance, and a
  default layer that was not written as `X`.
- The bytes depend neither on the number of threads nor on the memory limit.

## 13. Decisions and open questions

### 13.1 Decisions (user, Nov 7, 2026, task 2.1)

| Question | Options considered | Decision |
| --- | --- | --- |
| Tile layout | flat CSR arrays + `tile_offsets` with regular chunks; same with the rectilinear chunk grid (one chunk per tile, a Zarr extension); one variable-length blob per tile | flat CSR arrays + `tile_offsets` (§4.2): any Zarr v3 reader can open it |
| Feature order | fixed table order; writer-chosen permutation | fixed table order (§4.1) |
| String columns | Polars `Enum`; `Categorical`; dictionary-encoded `String` | `Enum` (§5.4) |
| Explicit zeros in layers | forbidden (canonical); allowed | forbidden (§4.6) |

### 13.2 Open questions

- **Graph zeros.** §7 allows stored zero-weight edges, unlike layers, because an edge
  with distance 0 is information. Revisit with 6.6 (neighbours) against scanpy's
  `distances`.
- **`n_cells <= 2^32 - 1`.** Set by `u32` graph indices and Polars' default index. Raise
  it in a later version if an atlas needs more.
- **Dense layers, `varp`, the rest of `uns`.** Not in v0; each needs a minor version.

## 14. A store in one file

A store MAY be one file instead of a folder (issue 75, decided by the user, Dec 2026). The
file is a zip that is **not compressed**: its chunks and tables already are. It has the name
a folder would have, `<name>.cpx`, and it is no new `format_version`: it came with 0.3, and a
store of any version may be put in one file.

cytoplex writes this form unless told otherwise (`layout="folder"`). `cytoplex.pack` and
`cytoplex.unpack` turn one form into the other.

- **Entries.** One for each file of §2, named by its path from the store's root with `/`
  between the parts (`zarr.json`, `layers/counts/data/c/0`), with the same bytes as in a
  folder. The root `zarr.json` is at the top of the zip, not in a folder. A modality (§2.2)
  is not a zip of its own: its entries start with `modalities/<modality>/`. There are no
  entries for folders, and readers ignore any.
- **No compression, no encryption, no links.** Every entry is stored (method 0), so readers
  read it in place, at its position in the file. A reader MUST refuse a zip with a
  compressed or encrypted entry, a link, a name that comes twice, entries that overlap, or
  the store inside one more folder, and SHOULD say how to make it right: unzip it and pack
  the folder with `cytoplex.pack`.
- **64-bit sizes** (zip64) are used where a size or position reaches 2^32 - 1 or there are
  65,535 entries or more, and for tables, whose size is not known when they are started.
  Readers MUST read them.
- **Order.** The list of contents at the end of the file names the `.json` files first, then
  the others, each in byte order. The entries themselves lie in the order they were written
  (§10.2). While several layers are written at once they take turns, each with all shards of
  a cell block, so the order depends neither on the number of threads nor on how the rows
  were batched. An import that splits its input into modalities reads it once, so the shards
  of the modalities alternate in the same way. `cytoplex.pack` puts the entries in the order of the list.
- **Determinism** (§10.3). Entries are dated 1980-01-01 00:00 and have the permissions
  `0644`, so a file has the same bytes whenever and wherever it is written, apart from `run`
  in `provenance.json` and what follows from its length.
- **Checksums.** Each entry has the CRC-32 every zip has. Readers check it when they read a
  whole entry. Parts of a shard are checked as in a folder (§4.4).
- **Reading.** A reader opens the file once, reads its list, and keeps the file open. A store
  that is replaced meanwhile (§10.1) still reads as it was. A reader that opens it again
  has to check that it is the same file, as for a folder (§10.1). Over a network every request
  names the version of the object it began with, where the server gives one, so a replaced
  object is an error and never a mix of two stores.
- **Changing.** A one-file store is never changed in place. Adding a file to it with a zip
  tool is not supported.

`unzip`, Python's `zipfile` and other zip tools read such a file. What they unpack is the
folder form of the store.
