# One-file stores: scattered writes, no-replace renames, checksums of tables (issue #75)

**Works:** threads compress shards, take a place in the file under a short lock and write
outside it with `write_all_at`. Layers take turns, each with a whole cell block,
so the order depends neither on the threads nor on how rows were batched. Waiting shards are
compressed, and peak memory equals a folder's. Taking turns shard by shard instead used 6 to
8% more on one thread, where every other layer waited (performance.md).

**Broke (bug hunt):**
- `rename` onto a folder fails, `rename` onto a **file replaces it**. Two writers to one new
  target both succeeded and one store was lost. Without `overwrite` the finished file is
  hard-linked to its name, which fails if the name is taken; `rename` only where links do not exist.
- Polars checks little of a Parquet file: one flipped bit gave another value, or aborted the
  process. A mapped table is checked against the zip's CRC-32 first.
- A check that relied on "a store is a folder" (`sink_h5ad` never replaces a directory) did not
  protect a store that is a file. Search for `is_dir` and `canonicalize` when the form changes.

**Also:**
- Closing a large file writes all of the system's cache out on one thread (0.1 s of 1.8 s for
  730 MB). A flush in the background every 64 MB removes that.
- APFS keeps space reserved past the end of a file written at scattered positions (up to 6%
  more on disk). `set_len(size + 1)` then `set_len(size)` gives it back.
- Timing a writer: deleting the old output of hundreds of files must stay out of the
  measured time, or the folder looks slower than it is (`benchmarks/scanpy_workflow/one_file.py`).
- A test job started with `&` from a script ignores Ctrl-C (SIGINT), so the Ctrl-C tests fail
  there. Start it from Python with SIGINT reset.
