# RNA velocity (`velocity_moments`, `velocity`, issue #90)

- **Never hold the moments.** They are dense. The pass keeps both sparse input layers and the neighbour
  lists; every later pass computes the means again for the blocks in flight. A velocity reads them 4 times.
- **Neither step writes the chain's layer** (`Transform::writes_side_layers`): the next step reads what it did
  before. Stored columns computed from a replaced layer still become stale, and the sink's lineage counts
  these layers.
- **An exact percentile in a stream:** the values from the percentile up are 1 in 20, so each leaf keeps its
  `k` largest and joins cut back to `k`. Zeros are implied.
- **NumPy 2 rounds `np.percentile` of `float32` values to `float32`.** About 1 gene in 20 then got one more
  cell on its line, and rates 1e-3 apart. Compare with the percentile taken in `float64`.
- **Simulated cells give back their rates only if** most counts are in genes that do not change (else
  `normalize_total` flattens the process) and the PCA has no more components than the process (else the
  neighbours share the noise of single genes, and a rate was 26% off).
- **Filter features first:** all of `Ms` and `Mu` for 20,000 genes is slow to write and large.
