# The held store and the store read path (task 12.10)

**Works:** a plan that passes over the store more than once holds the scanned layers in
the scan, as read (`cytoplex-exec/src/held_store.rs`). Later passes copy each held block into
their pool's buffers, inside the window's parallel map (a serial copy costs a 10-thread
pass about what its decode did), then run every operator on it. These are the blocks the
readers give, in the same order, so the bits match on any thread count. Holding before
any operator keeps one held copy for every operator prefix: QC and the cell filter run
again each pass, a few percent of it.

**Choice:**
- The plan decides (`hold_store`, a scan's `holds_input`), not the executor, so the
  estimate counts it: one pass, plus `held_store_bytes`.
- The default cap is fixed at 4 GiB (`DEFAULT_HOLD_STORE_BYTES`) so `explain()` is the
  same on every machine.
- `hold_inputs=false` turns it off too, and so does a pipeline whose own output makes
  fewer than 2 store passes (a multi-output plan counts them all).
- `within_memory_limit` keeps it only if the plan fits at the blocks given. Shrinking
  blocks never pays for it.

**Watch:**
- Tests that count store reads or cancel at a given read set `hold_store_bytes: 0`
  (`multi_pass.rs`, `run_control.rs`); the held path has tests of its own.
- Progress gains a pass: the read.
- Peak RSS at 50k roughly doubles (0.47 to 0.93 GB on 1 thread) and reaches 4.3 GB at
  200k.

**Read path lessons:**
- Reading a cell block's adjacent tiles as one range per array halves the file opens and
  stops decoding boundary chunks twice.
- But one zarrs `retrieve` over a multi-shard range holds the decoded bytes and the
  converted `Vec` of the whole run at once: peak RSS rose 34 to 68 MB. Split runs at
  shard boundaries (`read_entries`).
- PCA's folds without FMA (FMA would change the bits) are at their limit: three register
  blocking variants were all slower than 5.15's tiling.
