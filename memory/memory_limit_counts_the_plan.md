# memory_limit counts what the plan adds (issue #2)

**Decision (user, Dec 14, 2026), reversing Nov 11, 2026:** a `memory_limit` bounds the
process's peak RSS during the call minus its RSS when the call began. Nothing the process
holds is subtracted from the limit, so a second run, a notebook and a script accept the same
limit. Too small a limit: leaner writer, then smaller blocks, then `CP-E401`. A result handed
back to Python is counted before the run starts.

**Model** (`CostEstimate::process_memory`), calibrated on macOS in fresh processes, 1 to 8
threads, stores of 0.1 to 45 million entries: blocks in flight +100%, a sink's writer +100%,
what is held to the end +15%, and 10 MB. Runs added 20% to 95% of what was priced, never more.
Linux (glibc) is checked by the same tests in CI only.

**What was missing before:**
- The writer. A tile holds all 4,096 rows of a cell block, so `sink_zarr` gathers a whole
  cell block per layer whatever the stream's blocks are. It is the floor of a store sink.
- Density. A block was priced at the mean; a store whose first tenth of cells was 5 times as
  full went over by 52%. Under a limit `PhysicalOptions::densest_block_percent` is read from
  the layers' `tile_offsets` (an `.h5ad` file's `indptr`), small arrays a run opens anyway.
  Density inside a cell block is not known without reading entries.
- HDF5. The library holds 15 to 25 MB of its own on files of 30 or more chunks, and a copy of
  the tables' strings. `peak_alloc` does not see it (C `malloc`); only RSS shows it.
- Results: `to_scipy` takes 2.5 to 2.6 times the matrix it returns, for a moment.

- Embeddings and graphs. A sink holds each twice and the largest once more (bug-hunter: a
  store with two of each went over by 64 MB). Calibrate with plans that only copy a store: the
  slack of `normalize_total` and `log1p` hid both this and the writer's true overhead.
- `aggregate()`'s middle stage. It reads whole cell blocks (splitting them would change the
  last bits) and keeps a row per group: `estimate_aggregate.rs`. The number of groups is known
  early only from categories or `metacells`.

**Realistic limits only (user, Dec 14, 2026):** tune for what a laptop user sets, about 2 GB and
up. A limit too small is refused; no work goes into making it fit. Checked at `"2GB"` on 40,000
cells with 3,400 genes each, `normalize_total`, `log1p` and `pca`, 12 threads: `sink_zarr` added
1,372 MB (3,717 without a limit), `sink_h5ad` 1,349 MB (3,700), same stored bytes. The model is
far on the safe side there (it asks for 7.2 GB to run without shrinking): a tighter one would
make such runs faster, they took 40 to 62 s instead of 28 to 30.

**A sum of upper bounds hides what is missing (issue #69).** PCA's basis was priced at 30
blocks where a run keeps 6 (`pca_basis_columns`; a `debug_assert` in `pca.rs` holds the run
to it). Pricing it right showed what the slack had covered: held passes folded one leaf per
*thread* though the limit had cut the blocks in flight; the projected rows were not
counted; the last pass's rows were doubled as `f64`; and the buffers PCA allocates and
frees each pass leave as much behind as blocks do (+100%, not +15%). A run on 300,000
sparse cells went 3% over before that. After any estimate is lowered, run plans at exactly
the limit `CP-E401` names, on stores where one term dominates: many features and few entries,
many cells and few entries, dense. Phases that never overlap (a node's passes, the
sink's writer) are compared, not added.

**Vectors of many sizes break any limit (issue #69).** On a store whose cell blocks grow, a
vector of exactly one block's size never serves the next block, and macOS keeps what was
freed: three times the heap, and over the limit by up to 41%. `MallocLargeCache=0` shows it
(the peak falls to the heap's). So reads get room for the densest block (`densest_rows` in
`tile_reader.rs`, `WithRoom` for `.h5ad`): room nothing fills is not resident. Pooled buffers
get exactly what they need first and a quarter more when they grow, or every block allocates;
the estimate counts that quarter (`REUSED_BUFFER_SPARE_DIVISOR`). Even stores hide all of this:
test with one whose blocks grow.
The pool's buffers and the writer's copies need the room as well: a read tells the pool
(`BlockBuffers::take`), a copy takes it from the block (`CellBlock::room`). Rows denser than
their block's mean pass the room, so it grows in fixed steps (`space_for`), never to the exact
size. To find such a vector, interpose `malloc` and count the sizes above 256 KB: many sizes, each
allocated a few times, are the leak. The growth must be smooth (every 250 cells): a store that
grows in ten steps hid it.

**Stages of one call add up (issue #69).** `aggregate()` and a replayed `collect()` run several
plans in one process. Each ends at about its peak (290 MB of which 78 were live), and the next
cannot use that memory: its buffers are larger. So a stage gets `MemoryLimit::beside` what the
earlier ones were priced at and the least the later ones need, and `CostEstimate::then` adds.
Only the 10 MB a run takes once are not repeated. A refusal names the call's total.

**What is left of the gap** between `estimate()` and the peak (1.4 times on 40,000 cells and
12 threads, 2.5 on 10,000 and 2) is mostly the +100% on blocks: one shape needs nearly all
of it, so it cannot be cut without pricing shapes apart.

**Open:** `pca` after `filter(highly_variable)` is priced at every gene of the store
(before issue #69: 1,163 MB for the README's plan on pbmc3k, which adds 177 MB). `n_top_genes` is not a bound: `seurat` and
`cell_ranger` flag every gene tied at the cutoff, as scanpy does.

**Did not work:** giving freed memory back (`malloc_zone_pressure_relief` returned nothing),
mimalloc (higher peaks), and subtracting the RSS a process already holds (a second run was
refused for memory the first had freed).

**Testing:** a debug test binary is 500 MB and the code pages it touches count as RSS (35 MB
on an `.h5ad` sink): `crates/cytoplex-exec/tests/memory_limit.rs` runs the plan on a tiny store
first. `tests/test_memory_limit.py` measures the released code from a cold start. On Linux
read `VmHWM`, not `ru_maxrss`, which a child starts with its parent's.

**Blocks of one cell (Dec 28, 2026):** at the least limit every block was one cell, and each
decoded its whole 1 Mi-entry chunk of a `.cpx` again: 40,000 times, 90 s instead of 1. On macOS 15 (GitHub's
arm64 machine, not on 26 or 27) that also left 421 to 1,119 MB behind for a limit of 748.
`FEWEST_CELLS` (64) in `memory_limit.rs` is the floor. A tight limit is slow only for a `.cpx`,
so time both a store and an `.h5ad` file.
