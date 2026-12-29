# Tests along a numeric column (`differential_expression_along`, issue #91)

- **Two runs, not one:** the knots are quantiles of the column, so it must be known before the layer
  streams. The first run gives only the cell columns, the second only the layer, so a `dpt` in the
  plan runs once. A step both need (a filter on the pseudotime) runs twice. The memory limit is shared:
  the second run's least need is kept from the first.
- **Make the design orthonormal first**, then a gene needs only `sum(y^2)`, its products with the spline's
  functions and its sum per combination of the covariates; zeros cost nothing.
- **The basis:** functions that are 1 at one knot and 0 at the others. Truncated powers lose rank when a few
  cells lie far away and the knots are close together.
- **`sum(y^2)` around 0 costs digits** for a gene whose mean is far above its spread (1e-8 at a ratio
  of 2,000). Not worth centring sparse data for. The same rounding sets the threshold for "does not vary".
- **Rare genes:** with the pseudotime of pbmc3k shuffled, genes seen in 1 or 2 cells have p < 0.001 in 2.1% of
  the tests, in 10 to 29 cells 0.5%, in 100 or more 0.12%. At 0.05 all are near 5 to 6%.
