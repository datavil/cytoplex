# numpy's draws in Rust

Issue #37 (plan 6.26), Dec 25, 2026. `crates/cytoplex-exec/src/numpy_random.rs`.

- **Same seed, same genes.** scanpy's `score_genes` draws its reference genes with pandas'
  `.sample`, which is `RandomState(seed).permutation(n)[:size]`; decoupler ranks equal values in
  the order of `default_rng(seed).choice(n, n, replace=False)`. Replaying both makes the results
  equal to the references instead of similar, so the parity tests need no agreement rates.
- **`permutation` is not `shuffle` of 64-bit draws.** The legacy bounded draw masks one 32-bit
  word to the next power of two and rejects; one word per try, last index first.
- **`choice(replace=False)` has two algorithms.** Up to 10,000 values it is Floyd's sampling with a
  shuffle after it, above it a shuffle of the tail of `arange(n)`. The cutoff moves with `n`, so
  test both sides. The bounded draw is Lemire's, on the buffered halves of PCG64's 64-bit words.
- **The order counts the features kept.** decoupler shuffles after it has dropped the genes no cell
  has: the draw depends on their number, so it can only be made after the statistics pass.
- **An operator that turns a layer into cell columns must say so** in `Operator::columns_need_layers`.
  A stream without output layers otherwise reads no layer and drops the operator, and the column is
  missing at the end (`CP-E113`).
