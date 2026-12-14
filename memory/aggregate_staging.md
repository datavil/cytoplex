# Aggregate: a step that changes the cell axis, staged through temporary stores

Task 6.19 (Nov 29, 2026). `aggregate(by=, layer=, how=)` makes the groups of a cell
column into the cells of a new atlas. Other steps keep one row per input cell; this one
cannot be fused into the streaming pipeline, so it is staged.

- **The plan side is a virtual scan.** The aggregated plan is rooted on a `Scan` whose
  `origin` is the `Aggregate` node (input plan, by, layer, how, centroids). Its schema is
  synthesized with upper bounds (cells: groups bound, `min(cells, n_metacells)` when the
  nearest writer of `by` is `metacells`; nnz `min(layer nnz, groups x genes)`), so every
  later step resolves, explains and estimates as on a store. `NodeState::aggregated`
  carries the input's gene ids and removed genes (R9 survives the cut).
- **Running it: stage, aggregate, rebase.** `cytoplex-py/src/stage.rs` writes the input's
  members the aggregate reads (`Aggregate::reads`) to a temp `input.cpx`, runs
  `cytoplex_exec::aggregate_store` into `output.cpx`, opens it and `Plan::rebase`s: it
  replays the steps above the virtual root through `plan_json::replay_node`. Every
  terminal (sinks, `to_polars`, feature access, `rank_genes_groups`) must stage first;
  `Pipeline::new` on an unstaged aggregate is CP-E601, so a missed caller fails loudly.
  `Output::with_plan` re-targets the requested members onto the rebased plan.
- **What a sink records is the plan as built** (issue 3, Dec 14, 2026; chosen by the user).
  The rebased root takes the aggregate's node ID (no extra `with_default_layer` node), and
  its `Scan::stands_for` holds the aggregated root, which `staged_nodes` follows. So
  `to_json` of a rebased plan is the original plan's, and everything keyed by node ID
  (lineage, seeds, devices, timings) already fits it. Keep the IDs equal: lineage with the
  wrong ID is `CP-E303`. `device`, `devices.nodes` and timings cover only the last run (the
  last aggregate and the steps above); the user chose to document that (format.md §9).
- **The device crosses the aggregate both ways** (issue 27): the rebased root takes the
  aggregated root's device, and the first run is of `Plan::staging_input` (the input, on
  the device of the whole plan), never of `Aggregate::input` directly.
- **Explain and JSON walk `staged_nodes()`**, not `nodes()`: the virtual scan hides the
  input chain, so `staged_nodes`/`staged_input` stitch it back (ids stay unique).
- **Estimate composes**: `CostEstimate::then(later, held)`. Don't add a new estimate dict
  key: test_metacells compares estimate dicts of plans without metacells for equality.
- **scanpy's group order**: categorical category order, strings sorted, integers by
  value; nulls and unused categories are no group. cytoplex's store writer turns a plain
  String column into an Enum with sorted categories, so both sides agree for free.
- **Sums are bit for bit** with `sc.get.aggregate` because integer counts in f64 are
  exact in any order; per-block partials merged in block order keep R11 anyway.
- **CP-E2xx must fire at plan build** (build_validation.rs checks every code of the
  range has a build-time case), so a data-dependent error of a new step belongs in
  another range: the group-name / overflow / centroid error is CP-E128 StoreInputError.
