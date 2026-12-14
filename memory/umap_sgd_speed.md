# UMAP SGD speed: a power kernel for an `f32` input, and an exact parallel SGD (12.6, 12.12)

**Works:**
- The SGD is one dependent chain (each negative sample reads the head the last one wrote), so
  its time is latency: `pow`'s 15.8 ns sat on every sample. `x^b` for an `f32` `x` and a fixed
  `b` is `2^(b e) · c^b · (1 + r)^b`: two table loads (277 exponents, 256 mantissa buckets) and
  a degree-6 series by Estrin, `r` by FMA (no division). Tables built in double-double from IEEE
  operations and `mul_add` only (no libm), so the bits are the same on every platform
  (`umap_power.rs`, digest test). Within 2.2 ulp of libm.
- The `f32` rounding of positions absorbed the ulp differences: the 50k and pbmc3k layouts came
  out bit-identical to the libm ones. Check with a forced rebuild and a 1e-12 perturbation
  (which does change the layout) before believing an identical digest.
- Per-edge records (one struct, not 6 arrays) and Lemire's fastmod for Python's `%` on the
  `i32` draws: same bits, small gain. With the kernel: 16.0 s to about 10 s at 50k.
- Spectral start: `dot` and the Gram-Schmidt update parallel over fixed 4096-row chunks, the
  chunk sums added in row order: the same bits on any thread count.

**Breaks:**
- Exact (dependence-preserving) parallel SGD, levels of conflicting units (a head's due edges
  in an epoch): correct, bit-identical, but 50k has about 1,650 levels an epoch, so the level
  hand-overs alone cost about 3 s; 1.5x at 4 threads, nothing more at 10. Not shipped in 12.6;
  12.12 fixed it (below).
- Workers that spin and then `yield` collapse on a loaded machine (144 s against 10 s on one
  thread at load 20): a descheduled thread holding a unit stalls everyone. Any wait in a
  level-barrier scheme must park after a short spin.
- Per-vertex dataflow counters (atomic RMW per touched vertex) and `rayon::join` with nested
  parallel iterators in the planner were both slower than one sequential planner job.

**12.12, what made the level scheme work** (`umap_sgd_parallel.rs`):
- The floor was overhead, not levels: a simulator replaying the real schedule showed the levels
  alone allow about 2.2 s on 10 threads. Build a cheap simulator before tuning executors.
- Claim only ready units (a CAS below the open level's end), never claim and then wait: a
  waiting worker must hold no work. Spin about 2,000 times, then `sleep(20 µs)`; 200 µs was
  worse, `park`/`unpark` not needed. Under 20 busy loops: 0.32x the sequential time.
- Two units of one level interleaved sample by sample on one core: 1.42x per core, since the
  out-of-order core overlaps two dependent chains. Bits unchanged (disjoint writes).
- Plan ahead: draws and due edges per head range in parallel, levels in one sequential pass
  (`[u32; 2]` written/read levels per vertex). Workers never touch the schedule.
- Generic accessors cost speed: the per-axis loop re-read coordinates through the trait; a 2-D
  path reading each coordinate once, same operations in the same order, was bit-identical and
  matched the prototype.
- Memory: one 1M epoch's plan is about 300 MB; three alive cost 1.2 GB peak. Chunks of at most
  4M edges brought it to the sequential SGD's peak for about 12% SGD time. macOS keeps freed
  large blocks resident, so reuse the plan buffers rather than reallocating each epoch.
- Result: 50k step 6.77 / 4.40 / 3.99 s on 1 / 4 / 10 threads (was 9.78 / 9.64 / 10.19),
  1M 94.1 s (was 203.9). Two busy cores (a transcode) took the 10-thread step to 4.95 s:
  time 10-thread runs only with every other process stopped.
