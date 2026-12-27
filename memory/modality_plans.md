# Plans on a store with several modalities (issue 54)

- A modality is named by its path, `<store>/modalities/<name>`, also inside a one-file store.
  Plans, `explain`, provenance, plan JSON and the changed-store check then need nothing new.
- The temporary store of a `collect()` on the joint level has no modalities, so
  `Scan::output_schema` takes them from the plan before it. Compare a store with
  `plan.root().schema()`, never with `plan.schema()`.
- That also makes `to_json()` of a collected joint atlas write the longer, recorded plan: one
  that only scans the temporary store could be written without its modalities unnoticed.
- `CP-E133` is checked where the user writes (`sink_zarr`, `sink_h5ad`, `to_anndata`,
  `_execute`), not in `Plan::sink`, which `collect` and the estimates use too. A new way to write
  must call `check_keeps_modalities`.
- A check that every step makes must not walk to `plan.root()`: a chain of 100,000 steps then
  takes minutes. Ask the schema first, which is at hand
  (`long_chains_drop_compare_and_print_without_recursion` finds it, by being slow).
- Check targets against `protected_paths` of every source: a modality protects the store that lists
  it, also when its folder is a link. `concat`, `pack`, `unpack` and `convert` share one check.
