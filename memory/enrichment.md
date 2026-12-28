# Gene set enrichment (issue #92)

- **Polars' null logic biases a background.** `(null p-value < 0.05) & (change > 1)` is `false` for a
  small change and null for a large one, so "null means not tested" would keep half of the untested
  genes. Mask every row with a null in a column the expression reads, before reading its answer.
- **`Expr.meta.root_names()` leaves out selectors**, patterns, `pl.all()` and `pl.nth()`, alone or
  beside a `pl.col`. The text of the expression shows them as `cs.`; `selected=` refuses them.
- **decoupler 2.3.1:** `mt.ora` is two-sided with a background of 20,000; `mt.gsea` and `mt.ora`
  return corrected p-values only (pass one set at a time for the plain ones) and drop genes that are 0
  in every row (`empty=False` keeps them).
- **A walk needs reading only at the set's genes**: O(set) instead of O(genes) for each permutation, which
  is where the 25x over decoupler comes from.
