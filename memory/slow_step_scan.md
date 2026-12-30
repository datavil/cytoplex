# What made Leiden slow, and what to check in the other heavy steps (issue #115)

**What happened:** `leiden` took 126 to 220 s on 1.25M real cells, scanpy's `igraph` flavour with two
iterations 38 s. There were two causes:

1. **It repeated until no cell moved:** 142 iterations on 1.2M made-up cells, where 3 give nearly all the
   quality (modularity 0.8564, against 0.8583 at the end).
2. **Each iteration ran on one thread and visited every cell**, even when almost none moved.

**Why nobody saw it:** the benchmark's synthetic cells form well separated clusters. 1M of them took 6.6 s.

**What worked:** look the neighbours up in parallel, then decide cell by cell in the old order and look up
again only what went stale. The labels stay the same bit for bit on any number of threads (R11): 271 s
became 48 s. A default of 3 iterations made it 3 s.

## To check in every other heavy step

Planned, not started: the user starts it (Dec 30, 2026). UMAP is a good first one, the next slowest step on the
1.25M cells (125 s, scanpy 500 s).

- [ ] **Loops until convergence:** time and quality after each round, and the reference's own limit.
- [ ] **One thread "for R11":** can the lookups run in parallel and the decisions stay in order?
- [ ] **Rounds that redo everything** although little changed. `leiden(n_iterations=-1)` still does, and loses to
  scanpy on 1.2M cells (47 s against 20 s, at a higher modularity).
- [ ] **Timed on synthetic data only:** time it on real data too, at two sizes.
- [ ] **Unequal comparisons:** the same settings on both sides, and quality beside time.

The numbers are in `performance.md`, "Leiden on several threads, with the same labels (#115)".
