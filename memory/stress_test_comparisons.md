# Comparing with scanpy on generated data

Issue 77. What looked like a bug in cytoplex and was a wrong expectation:

- **PCA:** compare components only where the singular values have a gap, up to sign: with
  tied values any rotation is right, with loadings of equal size the sign rule is a coin.
- **Highly variable genes:** a bin whose dispersions are equal divides 0 by 0, so rounding
  decides between 0 and infinity. scanpy itself changes from `float32` to `float64`; leave out
  values where its two answers differ (`deviations.md`, "bins of equal dispersions").
- **Neighbour graphs:** scanpy computes distances in the embedding's dtype. In `float32` that
  alone moves a cosine weight by up to 5e-5 (from `float64`, it gives cytoplex's exactly).
- **UMAP:** `collect()` between `neighbors` and `umap` changes the layout of a graph in many
  pieces, since a stored graph does not know its embedding.
- **Statistics over cells** are the same bits for any number of threads, not for another
  order or split of the cells: compare within `equivalence.*`.
- **anndata** drops unused categories in a view and sorts text categories naturally.

Speed: `collect()` once and read the result, as every terminal runs its plan again. Stores are
synced to disk, so long runs go to a RAM disk (`TMPDIR` and `--basetemp`), about 10 times
faster on a busy computer.
