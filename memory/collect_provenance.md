# Collect: the live plan is a scan, the record is the whole plan

Issue 26 (Dec 14, 2026). `collect()` returns a plan rooted on a temporary store. A sink
after it recorded that deleted store as its scan. The user chose to record the steps before
the collect, a `collect` step, then the steps after it.

- **The collect cannot be dropped from the record.** Cross-cell sums are added up per store
  cell block, so after a cell filter `filter -> collect -> pca` and `filter -> pca` differ in
  the last bits, and clusters can move (19 of 1,993 pbmc3k cells in one run).
- **Two forms of one plan.** The live one scans the temporary store with IDs from 0:
  `explain()`, `to_json()` and every run use it, so nothing is written twice. `Plan::recorded`
  builds the long one by replaying the live steps onto a `COLLECT` root (a virtual scan, like
  an aggregate's), which the live scan remembers (`Scan::writer`: a plan, never the store's
  folder, or the store would outlive its atlas).
- **IDs in the store are the long plan's.** They are the live IDs plus one number,
  `SinkSpec::id_offset`: seeds, devices, timings and lineage. A column carried over from the
  collected store already has the long plan's ID. `Recipes` looks nodes up with
  `staged_nodes()`, or a column computed before the collect has no recipe.
- **Ask `Scan::is_stored()`** before opening a root's store. `aggregated()` answers only for
  an aggregate; a `COLLECT` root has no store either.
- **The device stops at a collect**, unlike at an aggregate (issue 27): the steps before it
  had already run when a later `on()` was asked for, and a replay must run them there too.
- **The step holds the real schema and gene IDs** of the collected store. Later steps were
  resolved on exactly that, not on the bounds a plan knows before it runs.
