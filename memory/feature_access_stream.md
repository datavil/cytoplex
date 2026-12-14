# Feature access reads a stream, not a temporary store (task 7.4)

**Works:** a terminal that needs a few cell values (`pull`, `select`, `pull_genes`) adds
them as hidden `with_cells` columns (`__cytoplex_feature_<i>`, resolved with
`Plan::resolve` first so errors quote the user's feature, not the hidden name), builds
`Output::members(plan, [CellColumn(...)])`, optimizes and runs it through
`run::run_with`, and keeps each `PipelineBlock`'s `cells` (store positions) and
`columns`. Projection pushdown then reads only the layers the features read (a test
deletes the other layer first), and nothing is written. Cell IDs come from the store's
cell table gathered by position; gene results from `BlockStream::genes()` (a
`with_genes` step always yields it). 7.3's terminals instead sink the output to a
temporary store; this path is the cheaper one when a terminal reads a few members.

**Works (task 5.19):** a handle terminal's temporary store holds only the member it reads.
`materialize` sinks `Output::members(plan.sink(..), [member])`: a sink node reads nothing
of its own (`node_reads`), so projection pushdown keeps only what feeds that member, and
`SinkSpec::new(plan, output.reads())` writes those members plus the ID columns. A
`sink_zarr`/`collect()` passes `Output::all`, which is every member, as before. On the 50k
data, `embedding("X_pca").to_numpy()` stopped writing `counts`, `normalized` and `log1p`
(54 zstd shards). Check that the temporary store really is smaller by walking `TMPDIR` from
the progress callback (`os.walk`, since the writer's `.cpx-tmp-*` folders are hidden and
`glob` skips them).

**Works:** counts and IDs need no run when the plan knows them:
`output_schema().n_cells()/n_genes()` are exact without a filter on data, and
`cell_axis_changed_by().is_none()` means the store's cell IDs are the output's.

**Gotcha:** a stream that yields no block (no cell left) gives no column to take a dtype
from: build the empty column from the plan's declared `ColumnDtype`. That holds only the
number of an `Enum`'s categories, so read them from the stored column (issue 19), found by
following plain reads through every `with_cells` down to the scan: a step may have put
another column under a stored one's name. Go through an
aggregate into its input, not to the store it is staged to: an empty run writes that one
with no categories for a computed column. Labels the plan computes are an `Enum`
without categories (deviations.md, "Empty cluster labels"; their number is `None` in the
plan schema, issue 4).
