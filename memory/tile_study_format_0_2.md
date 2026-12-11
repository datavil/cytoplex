# Tile sizes, zstd level and format 0.2's `uint16` indices (task 10.4)

**Works:**
- `4096 x 1024` tiles, `K = 64 Ki`, `S = 1 Mi` and zstd level 3 are the measured best
  for full passes, PCA and `rank_genes_groups`.
- Format 0.2 stores a layer's local `indices` as `uint16` when `G <= 65,536`. This
  decodes 38% faster and gives zstd half the bytes, with the same values and output bits.
- The reader widens `indices` while copying each shard piece out
  (`read_entries_widened`), so the join and the CellBlock stay `u32`.
- `open_layer` takes the checked `format_version`, which fixes the dtype (0.1: always
  `uint32`). `read_layer`, with no root, passes `None`.

**Does not pay:**
- Higher zstd levels read 10 to 18% faster, but a sink's write on 1 thread takes 1.9x
  (level 6) or 3.8x (level 9) as long.
- Byte shuffle decodes `data` slower and doubles `log1p`'s size.
- Row deltas shrink indices with no decode gain.

**Watch:**
- Smaller `G` only pays once gene selections reach the store read. Today the executor
  reads `AxisSelection::All`, so `pull_genes` decodes the whole layer (task 12.14).
- Changing `C` changes reduction bits (leaves are store cell blocks,
  [deterministic_reductions](deterministic_reductions.md)). Changing the index width
  does not.
- Tests that hand-write a root `zarr.json` over a `write_layer` layer must use
  `FORMAT_VERSION`: a `"0.1"` root over `uint16` indices is refused (`CP-E107`).
- `tests/fixtures/stores/format_0_1` is a real 0.1 store, written by `514becb`. Never
  regenerate it with a newer writer.
- `crates/cytoplex-store/examples/tile_study.rs` does the following:
  - converts with any tiling, `K`, `S` and level;
  - times candidate codecs on a layer's chunks;
  - times lookups with the gene selection pushed into the read.
