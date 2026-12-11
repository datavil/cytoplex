# `rank_genes_groups` speed: imports on the clock, groups in parallel (12.9)

- **Check what the clock holds before optimizing.** 12.1's t-test time (0.23 s, 3.3x
  scanpy) was mostly the first `import polars`: cytoplex-py imports it inside
  `rank_genes_groups` (for `pl.defer`), and the harness times a fresh process, while
  scanpy's side is timed after its imports and a warm-up. `extra_steps.py` now imports
  polars before the clock.
- **`PYTHONDONTWRITEBYTECODE=1` is set in agent shells.** Every fresh process then
  compiles polars from source (0.41 s instead of 0.055 s; the profile shows
  `Py_CompileStringObject`). Before timing fresh processes: `unset
  PYTHONDONTWRITEBYTECODE` and point `PYTHONPYCACHEPREFIX` at a scratch folder.
  `extra_steps.py` warns when it is set.
- **A per-group fold is exactly parallel.** Welford per (group, gene) in cell order
  gives the same bits if each group folds its own rows in order: a stable counting sort
  of a block's rows by group, then the groups on the stream's own pool
  (`BlockStream::thread_pool`, `install` between blocks, as the sink does in 5.20).
  Per-block partial moments merged by Chan would change the bits: not taken.
- **A/B on a busy machine:** keep both `.so` files (`python/cytoplex/_cytoplex.abi3.so`, the
  package is editable) and swap them between interleaved runs; numbers taken hours
  apart differed by 50% on the same build.
- What is left is the read on one thread (zstd, one file open per tile read), shared
  store code owned by 12.10.
