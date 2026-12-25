# PyDESeq2 parity: emulate its optimiser, not just its model

Task 6.20 (Dec 2, 2026). `differential_expression(method="deseq2")` matches PyDESeq2 0.7
(`crates/cytoplex-algo/src/deseq2*.rs`, `filter_by_expression.rs`, `lbfgsb_1d.rs`).

- **The dispersion MLE must stop where scipy's L-BFGS-B stops.** PyDESeq2 fits each
  gene's log-dispersion with `scipy.optimize.minimize(method="L-BFGS-B")` from the
  MoM start. On genes whose start is at the lower bound (1e-8) or on a flat stretch,
  scipy stops at once (projected gradient below `pgtol=1e-5`, or `factr * eps`), and
  R DESeq2 behaves alike. A "better" optimiser moves those genes, which changes the
  set feeding the mean trend (`genewise > 10 * min_disp`) and then every MAP
  dispersion: fold changes were off by 1e-2. A 1-D port of L-BFGS-B (Cauchy point,
  `y/s` curvature, Moré-Thuente `dcsrch`/`dcstep`, scipy's stopping rules) fixed it:
  mean-trend fixtures then agree to about 1e-7.
- **The parametric trend is the remaining gap.** PyDESeq2 fits `a0 + a1/mean` with a
  2-D L-BFGS-B on the gamma deviance that stops early; cytoplex solves it to convergence
  (Fisher scoring). Fold changes within 1e-5, p-values within 1e-3 relative
  (`deseq2.*` tolerances). Porting the 2-D L-BFGS-B would close it.
- **`max_disp` is `max(10, n_samples)`** in PyDESeq2 (`DeseqDataSet.__init__`), not 10: with more than 10 samples, genes at the bound change the mean trend for every gene. Read the constructor, not only the docs' defaults.
- **Fixtures need biological variance.** Gamma-Poisson cells summed per sample have
  almost no between-sample variance, so every gene falls to the mean trend; add a
  per-sample log-normal factor (sd 0.35) to reach the parametric path. Cook's refit
  needs 7+ samples per condition; outliers need one large cell.
- **decoupler's `filter_by_expr` counts unused categories** (value_counts of a
  categorical: a 0-sized group), so compare on labels with only used categories.
- Read PyDESeq2's source for each step (size factors, `fit_rough_dispersions`,
  `fit_moments_dispersions`, `irls_solver`, `fit_alpha_mle`, `trimmed_mean`, the
  lowess in `independent_filtering`): the docs omit the clipping and fallbacks.
- **Since issue #65 three steps follow R's DESeq2, not PyDESeq2 0.7**: p-value 1 for features
  emptied by the outlier replacement, the genes of the trend, and the prior's variance with
  3 or fewer residual degrees of freedom. PyDESeq2's main branch has the first two; when it is
  released, drop `_fit_as_r` from `tests/test_deseq2.py`.
- **DESeq2's source runs in base R without Bioconductor**: evaluate the one function out of
  `R/core.R` on an S3 stand-in (`mcols`, `dispersionFunction` and `[` are all it needs).
