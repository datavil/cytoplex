# Reading HDF5 chunks without the HDF5 library (task 2.10)

- **Let the library describe, never decode.** It runs its filters under one process-wide
  lock, so 10 threads read a gzip matrix as slowly as one. Its chunk addresses
  (`chunks_visit`) plus positional reads and our own decoders scale. They count from the
  end of a user block: such files stay with the library.
- **A filter that only checks is still work.** Fletcher-32 changes no value, so dropping it
  looked harmless, and a flipped bit then gave a wrong count silently. A filter we do not
  undo *and* check sends the dataset to the library.
- **Test a compression on a file anndata wrote.** `write_h5ad(compression=...)` applies to
  every array: `indptr`, the cell IDs, the category codes. A decoder that passes its unit
  tests does not make a zstd file readable: string arrays need the library, which is built
  without zstd.
- **A new reader of a scanned path goes through `AtlasSource`** (cytoplex-store), not
  `read_table` and friends: those open a store's files and fail with `CP-E110` on an
  `.h5ad`. `scan_source(plan.root())` gives it.
- **New keys in a plan's JSON are refused by older versions** (`deny_unknown_fields`). Write
  a key only when the plan needs it, so a plan without the feature still reads everywhere.
