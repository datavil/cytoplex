# Cross-cell leaves in a cell expression: `is_outlier` (task 6.22)

**Shape:** `qc.is_outlier(expr, n_mads, by=...)` is an expression leaf
(`Source::Outlier`) whose value depends on every cell, not just its own row. The plan
marks any cell step holding one `CellScope::CrossCell` (`filter.rs`, `with_columns.rs`):
the physical plan gives it one statistics pass, predicate pushdown never moves it, and no
filter is pushed below it (the filter would change the median). Use the same route for
any future leaf that needs a whole-column statistic.

**Run:** before the cell step's apply pass, `pipeline.rs` streams the operators below the
step plus a gathering step whose columns are `\0is_outlier:{k}:value` and `:group` (the NUL
keeps them clear of user names), collects each group's non-null, non-NaN values
(`cytoplex-exec/src/outlier.rs`) and turns them into `OutlierLimits` (R's median: mean of the
two middle values; `mad = constant * median|x - med|`). The step's evaluation then
compares strictly. A median ignores the order, so flags are the same at any thread count
(R11) without sorting by cell.

**Walkers:** a leaf that holds an expression needs every walker to descend into it:
`members.rs::for_each_leaf` and `expr_reads`, `recipe.rs::substitute`,
`Prepared::nested_leaves` (layer checks, embeddings), `expr_json.rs::nested_size`. Missing
one shows up as a "layer not read" or a recipe name that never resolves.

**Parity:** scater's `isOutlier` (scuttle 1.18, constant 1.4826) and the book's
`is_outlier` (scipy MAD, constant 1) are both just `constant`. scater's references are
precomputed (`tests/fixtures/make_scater_reference.py`, R 4.5) because the full check has no R.
scanpy's top-N percent sums float32 totals: 5e-5 relative on a float layer, exact on counts.
