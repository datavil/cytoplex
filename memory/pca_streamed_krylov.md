# Streamed PCA: block Krylov on the genes' side (task 6.5)

- **Breaks:** the plan's cell-side Halko (`A Omega`, then `A^T Q` / `A Z` per power
  iteration, `Q^T A` last: 16 passes, 10 oversamples) was 4.6e-2 off scanpy's variances
  on pbmc3k's 50 components (2,000 HVGs); 1e-3 needed ~100 oversamples and 22+ passes,
  and the cell-side blocks hold `n_cells x l` twice.
- **Works:** iterate on `C = Xc^T Xc` from the genes' side. A pass computes
  `X^T (X Q)` one sparse row at a time (`w = x Q`, then `x^T w`), so nothing per cell is
  kept; each pass's product grows a Krylov basis (project off twice, thin SVD, drop
  directions below 1e-10 of the block); Rayleigh-Ritz on the whole basis at the end.
  Exact when the basis spans every gene (synthetic's 100 genes).
- **A fixed number of products breaks** (issue #1): 9 gave pbmc3k's log HVGs to 1.3e-6,
  but its scaled HVGs (a flat spectrum) were up to 0.23 rad off and all its genes scaled
  0.54, and the variances (1e-3, 6e-3) hardly showed it: check the angle and the shared
  neighbours against an exact SVD, on scaled data too. 20 products were enough
  everywhere and too many for log data.
- **Stop on the residual instead:** `C Q = Q T + Q_next R` on the last block only, so
  `|C v - theta v|` is `|R y_last|`, with no pass over the data. At most 1e-4 of `theta`
  for every component gave angles up to 2.4e-4 in 6 to 20 products (1e-3: 4.9e-3). It is
  the angle that follows the tolerance, the variance error its square. Take a floor of
  1e-10 of the first eigenvalue for `theta`: components beyond the rank are rounding.
- Grow `T = Q^T C Q` with the basis and keep no products: the peak fell although more
  products run. The `K x K` eigendecomposition costs `6 K^2` `f64`s at the peak.
- **A scaled layer is sparse in disguise** (issue #29): `scale` turns every zero of a gene
  into one `float32` value, and a PCA does not see a shift per gene. So `pca` finds each
  gene's most frequent value in the first 64 cells and reads the layer as the entries
  that differ from it (`pca/baseline.rs`): exact with any clipping, no plan rewrite, and it
  works on stored scaled layers. 102k cells: products 6.4 s to 0.3 s, peak 1.8 GB to 0.4 GB.
  The choice must not see genes outside a gene set (a filter gives the same bits), nor
  how blocks are cut.
- **Small inputs are bound by the dense steps, not the passes** (pbmc3k scaled: 0.47 of
  0.72 s, mostly the eigendecompositions of a basis grown to 960 columns). A thick restart
  (keep the leading Ritz vectors, `T` their eigenvalues, the next block unchanged) caps
  it; the residual formula still holds. Keep at least 240 directions: 4 widths of 20 no
  longer settled pure noise in 30 products.
- **Cut dense products by rows, not by blocks** (issue #29): after a restart one block holds most
  of the basis, so parts made of blocks leave one thread with the work. And run them on as
  many threads as parts (`dense_pool`): in the wide pool every thread ends up keeping gemm's packing
  buffers (10 MB on pbmc3k). Time a PCA with `select("X_pca:0")`: `_execute` also streams every
  stored layer, and `to_numpy` also writes and syncs a temporary store (0.1 s).
- Centring stays implicit but per row: `w = x Q - mu^T Q`, then `C Q = X^T W - mu (sum w)`.
  `X^T X Q - n mu mu^T Q` cancels catastrophically (1.7e-2 off at means of 1e7,
  bug-hunter). Identical cells: total variance 0, report variance 0 and ratio NaN. Sketch `X^T Omega - mu (1^T
  Omega)` in pass 0 needs no means yet (sum `Omega`'s rows alongside).
- `Omega` rows: SplitMix64 of (seed, store table position), uniform `[-1, 1)`: no
  libm, independent of threads, blocks and filters (R11).
- scanpy 1.12.5 + scikit-learn >= 1.5 on sparse `arpack` goes through `sklearn.PCA`
  (not `_pca_compat_sparse`): `svd_flip(u_based_decision=False)` (largest absolute
  loading positive), `explained_variance_ = S^2 / (n - 1)`, ratio over the genes'
  `ddof=1` variances. Compute the total variance from centred squares
  (`sum_stored (x - mu)^2 + (n - stored) mu^2`), not `sum x^2 - n mu^2`.
- Testing: the seed changes nothing when the basis spans every gene; check it only on
  a sketched fixture. Compare trailing components by subspace angle only (flat spectrum).
