# propeller and limma's moderated variances (issue #93)

- **speckle's `propeller` is limma on transformed shares.** Checked against `lmFit`, `contrasts.fit` and
  `eBayes(robust=TRUE)` of limma 3.66; speckle itself was not installed.
- **limma caps the t-test's degrees of freedom, not the F-test's**: `df.total` is at most that of all rows
  together for t, but `classifyTestsF` uses `df.prior + df.residual`, infinite included. Copied: with two
  conditions `differential_abundance` always takes the t-test, so both forms of the call agree.
- **limma's `squeezeVar` leaves fewer than 3 variances alone, and `robust` does nothing below 10.**
- **limma's `uniroot` stops at 1e-8**, which shows as 5e-9 in the statistics. To tell this from a bug, patch
  `tol` in `fitFDistRobustly` with `assignInNamespace`: 3,000 random sets of variances then agree to 2e-9.
- **Outliers need the log of the F tail**: it is below the smallest `float64` for a variance ratio of 1e5
  with 15 degrees of freedom or more, and a tail of 0 gives other prior degrees of freedom.
