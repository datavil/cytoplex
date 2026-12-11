# Native Harmony (task 6.21)

- **Port harmonypy 2.1's C++ core, not the paper.** harmonypy 2 is R harmony2's
  algorithm: harmony2 seeding (K random cells, then per centroid the cell with the
  smallest `-log(u)/distance`, then up to 10 Armadillo-style Lloyd steps), blocks
  reassigned in a shuffled order with `O`/`E` updated per block, ridge with penalty
  `alpha * E` whose intercept becomes the next centroid, and the kmeans window of 3.
  Read it from the sdist (hash it against `uv.lock`); the Python paper code differs.
- **Same draws on macOS.** `std::mt19937` is fixed by the standard, but the
  distributions are not: libc++ (macOS wheels) makes `uniform_real_distribution<float>`
  as `float(u32) / 2^32` and `std::shuffle` from `uniform_int_distribution<ptrdiff_t>`
  (low `w` bits, rejection). `harmony_random.rs` replays those, so cytoplex matches
  harmonypy to float32 rounding on darwin (max abs ~1e-6). Linux wheels (libstdc++)
  shuffle differently: that is another seed, compared by median row error and kNN
  overlap (`harmony.rows_other_draws`, `harmony.knn_other_draws`).
- **Python rounding.** The default cluster count is `min(round(n / 30), 100)` with
  Python's round-half-even (`round_ties_even`), not `f64::round`.
- **R11 without losing parity.** Every reduction runs over fixed 1,024-cell tasks (or
  fixed runs of `max(1024, ceil(n / 1024))` cells for the ridge sums, in f64) combined
  in order; the per-block reassignment is per run of one batch's cells, so `O`
  updates are added in a fixed order whatever the threads.
- **Seed spread is large.** harmonypy against itself across seeds: median row error
  5e-3 to 2e-2, kNN overlap 0.92 to 0.97; iLISI moves in the second decimal. Do not
  set cross-platform tolerances tighter than that.
- **Speed (performance.md "Harmony"):** cytoplex is slower than harmonypy on the same
  PCA; harmonypy links only libc++ (Armadillo's own kernels, `-O3`). Profiling waits
  for M6. Release wheels are stripped: `sample` shows no symbols, so profile a build
  with symbols.
