# Plans on a store with several modalities (issues 54, 56)

- A modality is named by its path, `<store>/modalities/<name>`, also inside a one-file store.
  Plans, `explain`, provenance, plan JSON and the changed-store check then need nothing new.
- The temporary store of a `collect()` on the joint level has no modalities, so
  `Scan::output_schema` takes them from the plan before it. Compare a store with
  `plan.root().schema()`, never with `plan.schema()`.
- That also makes `to_json()` of a collected joint atlas write the longer, recorded plan: one
  that only scans the temporary store could be written without its modalities unnoticed.
- The same holds for the scan that `Plan::rebase` puts in the place of a replayed `COLLECT` root:
  `output_schema` asks `stands_for` too. Without that a plan replayed from its JSON was saved
  without its modalities, with no error. Test every state: live, collected, from JSON, and the
  record of a written store saved once more.
- A store sink copies the modalities from `Plan::kept_modalities` (the scan across every `collect()`),
  byte for byte, or fails with `CP-E134`. Only `SinkMode::joint_only()` leaves them out, for a store
  cytoplex deletes itself. A new sink without a place for them must call `check_no_modalities`
  (`CP-E133`).
- `take_cells` keeps the order of the store, not of the list. Modalities with other orders are put in
  one by `write_reordered`, after the plan ran.
- `provenance()` must give the store it was read from, or fail. A store put together from several
  plans records none at its root, and a reordered modality none either: the parent's joint plan
  there rebuilt a store with the parent's old modalities, with no error.
- Several runs in one call share the memory limit: each must leave the later ones their least
  (`Call::expect` in `sink_modalities.rs`, `above` in `stage.rs`). A run given the whole rest takes it,
  whatever the limit.
- A check that every step makes must not walk to `plan.root()`: a chain of 100,000 steps then
  takes minutes. Ask the schema first, which is at hand
  (`long_chains_drop_compare_and_print_without_recursion` finds it, by being slow).
- Check targets against `protected_paths` of every source: a modality protects the store that lists
  it, also when its folder is a link. `concat`, `pack`, `unpack` and `convert` share one check.
