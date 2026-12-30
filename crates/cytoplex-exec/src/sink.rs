//! Sinks in the executor (task 5.9): write a plan's stream as a cytoplex store or an
//! `.h5ad` file.
//!
//! Does: [`SinkSpec`] is what a plan ending in `sink_zarr`/`sink_h5ad` writes, fixed
//! when the pipeline is lowered: the members its output reads (every member for a
//! `sink_zarr`, `sink_h5ad` or `collect()`; only the one a handle terminal reads for its
//! temporary store, task 5.19, so the optimizer leaves out what feeds nothing else): the
//! layers (name order, the dtype its schema declares), the cell and feature table columns
//! of its schema in schema order, the ID columns always
//! (stored columns at the kept cells, `with_cells`/`with_features` columns added or
//! replacing stored ones), with lineage carried for stored derived columns still valid,
//! and stale ones (those a read would refuse with `CP-E301`, task 3.8) dropped.
//! [`Pipeline::sink`] drains the output's stream into 2.5's [`StoreWriter`] (each block
//! pushed as it arrives, the blocks recycled) and finishes it with the cell table of
//! the kept cells and the feature table of the features present (5.8's
//! [`crate::Features`]). An
//! `.h5ad` is drained the same way into [`H5adWriter`] (task 12.8: the plan's default
//! layer as `X`, the content 2.7's export gives for the same store, with no store
//! compressed and decoded in between); one whose positions might not fit int32
//! ([`H5adWriter::fits`], from the scanned cells and the output's features) is still
//! written as a store in a hidden temporary directory next to the target, exported by
//! 2.7's [`cytoplex_store::sink_h5ad`] and deleted. Every write (the writer's pushes and
//! finish, the `.h5ad` export) runs on the run's rayon pool, of the threads asked for
//! (R7, task 5.20). Any error or a
//! cancel (`CP-E503`) leaves the target as it was: the writers write to temporaries
//! renamed on success, and each checks the run's cancel flag once more right before
//! its rename ([`cytoplex_store::CommitCheck`]), so a cancel that comes
//! after the last block (while the tables are written, or during an `.h5ad` export)
//! still leaves no target. Once the target is renamed into place the sink has
//! finished: a later cancel changes nothing.
//! Embeddings and graphs (task 5.11): every one the output reads is written, from the
//! scanned store or from the statistics of the node that computed it (`pca`'s
//! embedding and loadings, `umap`'s layout, `neighbors`' graphs), at the rows of the
//! cells written (in their order) and of the features present; a graph keeps the edges
//! between the cells written, re-indexed (anndata's `obsp` subset). The plan is
//! recorded in `provenance.json` without its sink step (so the target path is not part
//! of the store), with its seeds, the run's start and the seconds each node took (task
//! 8.5: a node with its own passes or in-memory step, and the sink node for the
//! output's stream and the writes). After a `collect()` the recorded plan also has the steps
//! before it ([`Plan::recorded`], issue #26), and every node ID written to the store is that
//! plan's: the ID here plus [`SinkSpec::id_offset`]. A column a
//! `with_cells`/`with_features` computes from one layer gets `lineage` naming that layer
//! and the node, so a later plan can recompute it (`recipe.rs`): only when the sink writes
//! that layer and no node between the column and the sink rewrites it or changes the other
//! axis, and the table columns it reads (a QC feature set's feature columns included) reach
//! the sink unchanged (the stored values then are what the recipe gives on the new store).
//! A plan on the joint level of a store with modalities is written with a copy of them
//! ([`SinkMode::joint_only`] says when not), and [`Pipeline::sink_modality`] and
//! [`Pipeline::sink_joint_level`] write the parts of one new store from several plans (issue 56);
//! [`Pipeline::sink_h5mu_modality`] and [`Pipeline::sink_h5mu`] those of a MuData file (issue 59).
//! A feature column computed from the cells that gets no `lineage` gets `from_cells`
//! instead (issue #16). Does not: remote targets (the path is a local path), or count the
//! tables, embeddings and graphs it holds in the estimate (5.10). Cluster labels (6.8)
//! arrive as an `Enum` computed column and are written as one.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime};

use cytoplex_core::{Axis, CellExpr, ColumnDtype, ExprNode, FeatureExpr, Lineage, Source};
use cytoplex_error::CytoplexError;
use cytoplex_plan::{
    Columns, LogicalNode, Member, Members, Plan, Scan, Sink, Transform, all_members,
};
use cytoplex_store::{
    CellBlock, CommitCheck, Embedding, Graph, H5adWriter, H5muWriter, ImageLibrary, LayerReader,
    LayerSpec, LayerWriteOptions, SinkH5adOptions, StoreLayout, StoreWriter, TableAxis, Tiling,
    ValueDtype, modality_path, protected_paths, sink_h5ad_checked,
};
use polars::prelude::{Column, DataFrame, DataType, IdxCa, IdxSize, NamedFrom, Series};
use zarrs::storage::ReadableStorageTraits;

use crate::expression::{Prepared, cast};
use crate::pipeline::{ExecuteOptions, Pipeline, ResolvedMembers, scan_source};
use crate::run_members::{EmbeddingSource, GraphSource, StoredMembers};

/// One column a sink writes.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WrittenColumn {
    pub(crate) name: String,
    /// Lineage carried over from the scanned store (a stored derived column), or of a
    /// column the plan computes from one layer (task 5.11).
    pub(crate) lineage: Option<Lineage>,
    /// A feature column computed from the cells that has no `lineage` to say so (format.md
    /// §8, issue #16).
    pub(crate) from_cells: bool,
    /// An `Enum` recorded as ordered in the scanned store.
    pub(crate) ordered: bool,
    /// The dtype the plan declares (an empty computed column has it).
    pub(crate) dtype: ColumnDtype,
}

/// What a plan's sink writes, fixed when the pipeline is lowered.
#[derive(Debug, Clone)]
pub(crate) struct SinkSpec {
    pub(crate) target: Sink,
    /// What the plan's data come from ([`Plan::inputs`]): never written over.
    pub(crate) inputs: Vec<String>,
    /// The layers, in name order (the order of the stream's `output_layers`).
    pub(crate) layers: Vec<LayerSpec>,
    pub(crate) tiling: Tiling,
    /// The layer an `.h5ad` stores as `X` and a store records as its default (issue 80):
    /// [`Plan::layer_in_use`], if the sink writes it.
    pub(crate) default_layer: Option<String>,
    pub(crate) cells: Vec<WrittenColumn>,
    pub(crate) features: Vec<WrittenColumn>,
    /// The embeddings and graphs, by name, with their sources (set by
    /// [`SinkSpec::set_members`]).
    pub(crate) embeddings: Vec<(String, Option<EmbeddingSource>)>,
    pub(crate) graphs: Vec<(String, Option<GraphSource>)>,
    /// Whether the output has tissue images, which no step changes (issue 97).
    pub(crate) images: bool,
    /// The plan JSON (task 4.3) recorded in `provenance.json`: the plan whose output
    /// the sink writes, without the sink step (its target path is not part of the
    /// store, format.md §9, task 8.5).
    pub(crate) plan: Option<serde_json::Value>,
    /// The sink node's ID in this plan: the output's stream and the writes are timed
    /// under it.
    pub(crate) node: u64,
    /// What to add to a node ID of this plan for its ID in the recorded one: the steps
    /// before a `collect()` (issue #26), else 0.
    pub(crate) id_offset: u64,
    /// The device the run computes on (`provenance.json`, task 9.1): set by
    /// `Pipeline::new` from the output's placements.
    pub(crate) device: &'static str,
    /// The device asked for, the devices found and each plan node's placement
    /// (`provenance.json`'s `devices`, task 9.9): set by `Pipeline::new`.
    pub(crate) devices: Option<serde_json::Value>,
    /// The store whose modalities a store sink copies ([`Plan::kept_modalities`], issue 56),
    /// or why it cannot keep them.
    pub(crate) modalities: Result<Option<Scan>, CytoplexError>,
}

impl SinkSpec {
    /// The spec of the sink node `plan`, writing the members `reads` (its output's: a
    /// handle terminal reads one, task 5.19). The ID columns are always written.
    ///
    /// # Errors
    /// Those of [`Plan::recorded`] (none for a plan built by cytoplex).
    pub(crate) fn new(plan: &Plan, reads: &Members) -> Result<Self, CytoplexError> {
        let Plan::Sink(node) = plan else {
            unreachable!("SinkSpec::new is called on sink nodes only")
        };
        let recorded = node.input().map(Plan::recorded).transpose()?;
        let id_offset = match (&recorded, node.input()) {
            (Some(recorded), Some(input)) => recorded.id().0 - input.id().0,
            _ => 0,
        };
        let schema = plan.output_schema().atlas();
        // A table column outside every member (the ID column) always comes along.
        let members = all_members(schema);
        let written = |member: Member| reads.contains(&member) || !members.contains(&member);
        let mut layers: Vec<LayerSpec> = schema
            .layers
            .iter()
            .filter(|layer| written(Member::Layer(layer.name.clone())))
            .map(|layer| LayerSpec {
                name: layer.name.clone(),
                dtype: ValueDtype::from(layer.dtype),
                options: LayerWriteOptions::default(),
            })
            .collect();
        layers.sort_by(|left, right| left.name.cmp(&right.name));
        let default_layer = plan
            .layer_in_use()
            .filter(|name| layers.iter().any(|layer| layer.name == *name))
            .map(str::to_owned);
        let mut cells = written_columns(plan, Axis::Cells, &layers, id_offset);
        cells.retain(|column| written(Member::column(Axis::Cells, column.name.clone())));
        let mut features = written_columns(plan, Axis::Features, &layers, id_offset);
        features.retain(|column| written(Member::column(Axis::Features, column.name.clone())));
        Ok(Self {
            target: node.params().clone(),
            inputs: plan.inputs().map(str::to_owned).collect(),
            tiling: schema.tiling,
            default_layer,
            cells,
            features,
            embeddings: schema
                .embeddings
                .iter()
                .filter(|embedding| written(Member::Embedding(embedding.name.clone())))
                .map(|embedding| (embedding.name.clone(), None))
                .collect(),
            graphs: schema
                .graphs
                .iter()
                .filter(|graph| written(Member::Graph(graph.name.clone())))
                .map(|graph| (graph.name.clone(), None))
                .collect(),
            images: !schema.images.is_empty(),
            plan: recorded.and_then(|recorded| serde_json::from_str(&recorded.to_json()).ok()),
            node: plan.id().0,
            id_offset,
            device: "cpu",
            devices: None,
            layers,
            modalities: plan.kept_modalities().map(<Option<&Scan>>::cloned),
        })
    }

    /// Where each embedding and graph the sink writes comes from (task 5.11).
    pub(crate) fn set_members(&mut self, members: &ResolvedMembers) {
        for (name, source) in &mut self.embeddings {
            *source = members.embeddings.get(name).cloned();
        }
        for (name, source) in &mut self.graphs {
            *source = members.graphs.get(name).cloned();
        }
    }
}

/// The columns of `axis` the sink `plan` writes: its schema's, in order, without the
/// stored derived columns a read at the sink refuses as stale (`CP-E301`); a column the
/// plan computes gets the lineage of [`computed_lineage`], its node's ID raised by
/// `id_offset`.
fn written_columns(
    plan: &Plan,
    axis: Axis,
    layers: &[LayerSpec],
    id_offset: u64,
) -> Vec<WrittenColumn> {
    plan.output_schema()
        .table(axis)
        .columns
        .iter()
        .filter_map(|column| {
            let lineage = match computed_lineage(plan, axis, &column.name, layers, id_offset) {
                Some(lineage) => lineage,
                None => {
                    let stale = column.lineage.is_some()
                        && match axis {
                            Axis::Cells => plan
                                .resolve(&CellExpr::column(column.name.clone()))
                                .is_err(),
                            Axis::Features => plan
                                .resolve(&FeatureExpr::column(column.name.clone()))
                                .is_err(),
                        };
                    if stale {
                        return None;
                    }
                    // A layer the plan carries but this sink leaves out (a handle
                    // terminal's store, task 5.19): no lineage naming a missing layer.
                    column.lineage.clone().filter(|lineage| {
                        layers.iter().any(|layer| layer.name == lineage.layer)
                            || !plan
                                .output_schema()
                                .atlas()
                                .layers
                                .iter()
                                .any(|layer| layer.name == lineage.layer)
                    })
                }
            };
            Some(WrittenColumn {
                name: column.name.clone(),
                from_cells: axis == Axis::Features && lineage.is_none() && column.describes_cells(),
                lineage,
                ordered: matches!(column.dtype, ColumnDtype::Enum { ordered: true, .. }),
                dtype: column.dtype,
            })
        })
        .collect()
}

/// For a column `name` of `axis` the sink `plan` computes (the last `with_cells` or
/// `with_features` writing it), `Some` of its lineage: that node and the one layer its
/// expression reads (feature values, QC metrics or profiles of it, besides table columns
/// and literals), when the sink writes that layer and no node between the column and
/// the sink rewrites it or changes the other axis, and every table column it reads (its
/// own axis's, and the feature columns of a QC feature set) reaches the sink as that node
/// read it: no node from it on writes one (`with_columns`, a join, a clustering's `into`)
/// and the sink keeps it. `Some(None)` otherwise. `None` when the plan does not compute the
/// column.
fn computed_lineage(
    plan: &Plan,
    axis: Axis,
    name: &str,
    layers: &[LayerSpec],
    id_offset: u64,
) -> Option<Option<Lineage>> {
    let other = match axis {
        Axis::Cells => Axis::Features,
        Axis::Features => Axis::Cells,
    };
    let mut unchanged = true;
    let mut rewritten: Vec<&str> = Vec::new();
    // The table columns written from the sink back to the current node.
    let mut written: Vec<(Axis, String)> = Vec::new();
    for node in plan.nodes() {
        match node {
            Plan::WithColumns(with) => match with.params().columns() {
                Columns::Cells(columns) => written.extend(
                    columns
                        .iter()
                        .map(|(column, _)| (Axis::Cells, column.clone())),
                ),
                Columns::Features(columns) => written.extend(
                    columns
                        .iter()
                        .map(|(column, _)| (Axis::Features, column.clone())),
                ),
            },
            Plan::JoinTable(join) => written.extend(
                join.params()
                    .columns()
                    .iter()
                    .map(|column| (join.params().axis(), column.name.clone())),
            ),
            Plan::Cluster(cluster) => written.push((Axis::Cells, cluster.params().into.clone())),
            _ => {}
        }
        // Given by value: no layer it could be computed from again.
        if let Plan::JoinTable(join) = node
            && join.params().axis() == axis
            && join
                .params()
                .columns()
                .iter()
                .any(|column| column.name == name)
        {
            return Some(None);
        }
        if let Plan::WithColumns(with) = node {
            let expression = match (with.params().columns(), axis) {
                (Columns::Cells(columns), Axis::Cells) => columns
                    .iter()
                    .find(|(column, _)| column == name)
                    .map(|(_, expr)| Arc::clone(expr.node())),
                (Columns::Features(columns), Axis::Features) => columns
                    .iter()
                    .find(|(column, _)| column == name)
                    .map(|(_, expr)| Arc::clone(expr.node())),
                _ => None,
            };
            if let Some(expression) = expression {
                let lineage = single_layer(&expression)
                    .filter(|layer| {
                        unchanged
                            && !rewritten.contains(&layer.as_str())
                            && layers.iter().any(|written| written.name == *layer)
                            && table_reads(&expression, axis)
                                .iter()
                                .all(|read| !written.contains(read) && kept_at_sink(plan, read))
                    })
                    .map(|layer| Lineage {
                        layer,
                        node: (node.id().0 + id_offset).to_string(),
                    });
                return Some(lineage);
            }
        }
        if node.changes_axis() == Some(other) {
            unchanged = false;
        }
        match node {
            Plan::MapElementwise(map) => rewritten.extend(map.params().writes_layer()),
            Plan::CrossCell(cross_cell) => {
                rewritten.extend(cross_cell.params().writes_layer());
                rewritten.extend(cross_cell.params().writes_side_layers());
            }
            _ => {}
        }
    }
    None
}

/// The table columns `expression` (of `axis`) reads: its own axis's columns, and the
/// feature columns of each QC metric's feature set.
fn table_reads(expression: &Arc<ExprNode>, axis: Axis) -> Vec<(Axis, String)> {
    let prepared = Prepared::new(expression);
    let mut reads: Vec<(Axis, String)> = prepared
        .columns
        .into_iter()
        .map(|column| (axis, column))
        .collect();
    for leaf in &prepared.leaves {
        if let Source::Qc { metric, .. } = leaf
            && let Some(features) = metric.features()
        {
            reads.extend(
                Prepared::new(features.node())
                    .columns
                    .into_iter()
                    .map(|column| (Axis::Features, column)),
            );
        }
    }
    reads
}

/// Whether the sink `plan` writes table column `read` (not dropped as stale).
fn kept_at_sink(plan: &Plan, read: &(Axis, String)) -> bool {
    let (axis, name) = read;
    plan.output_schema().column(*axis, name).is_some()
        && match axis {
            Axis::Cells => plan.resolve(&CellExpr::column(name.clone())).is_ok(),
            Axis::Features => plan.resolve(&FeatureExpr::column(name.clone())).is_ok(),
        }
}

/// The one layer the leaves of `expression` read, if it reads exactly one and nothing
/// but layers, table columns and literals.
fn single_layer(expression: &Arc<ExprNode>) -> Option<String> {
    let mut found: Option<String> = None;
    for leaf in Prepared::new(expression).leaves {
        let layer = match leaf {
            Source::FeatureValues {
                layer: Some(layer), ..
            }
            | Source::Qc {
                layer: Some(layer), ..
            }
            | Source::CellValues {
                layer: Some(layer), ..
            }
            | Source::FeatureQc {
                layer: Some(layer), ..
            } => layer,
            _ => return None,
        };
        match &found {
            Some(known) if *known != layer => return None,
            _ => found = Some(layer),
        }
    }
    found
}

/// How a sink writes its target: what is not part of the plan. `true` and `false` stand for a
/// folder with that `overwrite`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SinkMode {
    /// Replace a cytoplex store (`sink_zarr`) or file (`sink_h5ad`) at the target.
    pub overwrite: bool,
    /// Write a store as a folder or as one file (format.md §14).
    pub layout: StoreLayout,
    /// Write the joint level of a store with modalities without them: for a store cytoplex
    /// deletes after use (`collect()`, a handle terminal), whose plan still says where they
    /// are, or one that gets others. Any other store gets a copy of them.
    pub joint_only: bool,
    /// Leave the tissue images out: for the store of a handle terminal, which reads one member
    /// of it. Any other store or file gets a copy of them (issue 97).
    pub without_images: bool,
}

impl SinkMode {
    /// How cytoplex writes a store for itself: a new folder, without modalities.
    pub fn joint_only() -> Self {
        Self {
            joint_only: true,
            ..Self::default()
        }
    }
}

impl From<bool> for SinkMode {
    fn from(overwrite: bool) -> Self {
        Self {
            overwrite,
            ..Self::default()
        }
    }
}

impl Pipeline {
    /// Run a plan ending in a sink and write its target; the number of cells written.
    /// The store is the scan's source, a local directory. With `mode.overwrite`, an existing
    /// cytoplex store (`sink_zarr`) or file (`sink_h5ad`) at the target is replaced once the
    /// new one is complete; anything else there is never replaced.
    ///
    /// # Errors
    /// Those of [`Pipeline::sink_on`], and `CP-E110` if the store cannot be opened.
    pub fn sink(
        &self,
        options: ExecuteOptions,
        mode: impl Into<SinkMode>,
    ) -> Result<u64, CytoplexError> {
        self.sink_readers(|| self.local_readers(), options, mode.into())
    }

    /// [`Pipeline::sink`] reading the store from `storage`. Blocks until the target is
    /// written. On any error the target is as it was before.
    ///
    /// # Errors
    /// - `CP-E215` if the plan's output is not a sink.
    /// - `CP-E118` (`sink_zarr`) or `CP-E123` (`sink_h5ad`) if the target exists and
    ///   may not be replaced, or is (or lies inside) the scanned store or the one the
    ///   chain started from, before a `collect()` or `aggregate()` (checked before
    ///   anything is read; a store target is checked again when it is created).
    /// - Any error of [`Pipeline::run_on`] or the stream (`CP-E503` when cancelled, at
    ///   any moment before the target is renamed into place).
    /// - The writers' errors ([`StoreWriter`], [`cytoplex_store::sink_h5ad`]): `CP-E124`
    ///   for names an `.h5ad` cannot hold, `CP-E110` for the file system.
    pub fn sink_on<S>(
        &self,
        storage: Arc<S>,
        options: ExecuteOptions,
        mode: impl Into<SinkMode>,
    ) -> Result<u64, CytoplexError>
    where
        S: ?Sized + ReadableStorageTraits + Send + Sync + 'static,
    {
        self.sink_readers(|| self.readers_on(&storage), options, mode.into())
    }

    /// [`Pipeline::sink_on`] with the scanned layers' readers opened by `open`, after
    /// the checks that need none.
    fn sink_readers<S>(
        &self,
        open: impl FnOnce() -> Result<Vec<LayerReader<S>>, CytoplexError>,
        options: ExecuteOptions,
        mode: SinkMode,
    ) -> Result<u64, CytoplexError>
    where
        S: ?Sized + ReadableStorageTraits + Send + Sync + 'static,
    {
        let Some(spec) = &self.sink else {
            return Err(CytoplexError::InvalidArgument {
                function: "Pipeline::sink".to_owned(),
                parameter: "plan".to_owned(),
                value: "an output without a sink".to_owned(),
                problem: "the output does not end in sink_zarr or sink_h5ad".to_owned(),
                accepted: "a plan ending in a sink; stream other outputs with Pipeline::run"
                    .to_owned(),
            });
        };
        let target = PathBuf::from(spec.target.path());
        let inputs = spec.inputs.iter().map(String::as_str);
        check_target(
            &spec.target,
            inputs.chain([self.store.as_str()]),
            mode.overwrite,
        )?;
        let destination = match &spec.target {
            Sink::Zarr { .. } => Destination::Store,
            Sink::H5ad { .. } => Destination::H5ad,
        };
        if matches!(destination, Destination::Store) && !mode.joint_only {
            spec.modalities.as_ref().map_err(Clone::clone)?;
        }
        self.write_output(spec, open()?, options, &target, mode, destination)
    }

    /// Run a plan ending in `sink_zarr` and write its output as the modality `name` of `root`,
    /// a store being written, instead of as a store of its own (issue 56): the same bytes, with
    /// `root`'s cell block size. The number of cells written. Nothing appears at a path before
    /// `root` is finished; the caller checked that path ([`check_store_target`]).
    ///
    /// # Errors
    /// `CP-E215` if the plan does not end in `sink_zarr`; those of [`Pipeline::sink`] but for
    /// the target's, and of [`StoreWriter::modality`].
    pub fn sink_modality(
        &self,
        options: ExecuteOptions,
        root: &mut StoreWriter,
        name: &str,
    ) -> Result<u64, CytoplexError> {
        self.sink_part(options, Destination::Modality(root, name))
    }

    /// [`Pipeline::sink_modality`] for the joint level itself: the output, which has no
    /// features and no layers, becomes that of `root`, which is then finished. No plan is
    /// recorded for it (format.md §9: the store is put together from modalities).
    ///
    /// # Errors
    /// As [`Pipeline::sink_modality`], and those of [`StoreWriter::finish`].
    pub fn sink_joint_level(
        &self,
        options: ExecuteOptions,
        root: StoreWriter,
    ) -> Result<u64, CytoplexError> {
        self.sink_part(options, Destination::Joint(Box::new(root)))
    }

    /// Run a plan ending in `sink_h5ad` and write its output as the modality `name` of `root`, a
    /// MuData file being written, instead of as a file of its own (issue 59): the same members.
    /// The number of cells written. Nothing appears at a path before `root` is finished; the
    /// caller checked that path ([`check_sink_target`]).
    ///
    /// # Errors
    /// `CP-E215` if the plan does not end in `sink_h5ad`; those of [`Pipeline::sink`] but for
    /// the target's, and of [`H5muWriter::modality`].
    pub fn sink_h5mu_modality(
        &self,
        options: ExecuteOptions,
        root: &mut H5muWriter,
        name: &str,
    ) -> Result<u64, CytoplexError> {
        self.sink_part(options, Destination::H5muModality(root, name))
    }

    /// [`Pipeline::sink_h5mu_modality`] for the joint level: the output becomes the global tables
    /// of `root`, which is then finished. What there is to say about its feature names is left
    /// as a warning of the run ([`crate::RunControl::take_warnings`]).
    ///
    /// # Errors
    /// As [`Pipeline::sink_h5mu_modality`], and those of [`H5muWriter::finish_checked`].
    pub fn sink_h5mu(
        &self,
        options: ExecuteOptions,
        root: H5muWriter,
    ) -> Result<u64, CytoplexError> {
        self.sink_part(options, Destination::H5muJoint(Box::new(root)))
    }

    /// Write the plan's output into a part of a store or file that is being written.
    fn sink_part(
        &self,
        options: ExecuteOptions,
        destination: Destination<'_>,
    ) -> Result<u64, CytoplexError> {
        let (function, method) = match &destination {
            Destination::H5muModality(..) | Destination::H5muJoint(_) => {
                ("Pipeline::sink_h5mu", "sink_h5ad")
            }
            _ => ("Pipeline::sink_modality", "sink_zarr"),
        };
        let Some(spec) = (self.sink.as_ref()).filter(|spec| spec.target.method() == method) else {
            return Err(CytoplexError::InvalidArgument {
                function: function.to_owned(),
                parameter: "plan".to_owned(),
                value: format!("an output without {method}"),
                problem: format!("the output does not end in {method}"),
                accepted: format!("a plan ending in {method}"),
            });
        };
        let target = PathBuf::from(spec.target.path());
        let readers = self.local_readers()?;
        let mode = SinkMode::joint_only();
        self.write_output(spec, readers, options, &target, mode, destination)
    }

    /// Stream the plan into `destination` at `target`; the cells written. Every write
    /// runs on the run's rayon pool, never on rayon's global one, so the sink uses the
    /// threads asked for and no more (R7, task 5.20); the stream is read outside it (a
    /// pool thread waiting for a block would stall a one-thread run).
    fn write_output<S>(
        &self,
        spec: &SinkSpec,
        readers: Vec<LayerReader<S>>,
        options: ExecuteOptions,
        target: &Path,
        mode: SinkMode,
        destination: Destination<'_>,
    ) -> Result<u64, CytoplexError>
    where
        S: ?Sized + ReadableStorageTraits + Send + Sync + 'static,
    {
        let control = options.control.clone();
        let started_at = SystemTime::now();
        // This plan made the joint level alone, not the store: its record would give another one.
        let whole = !matches!(destination, Destination::Joint(_));
        let mut stream = self.run_readers(readers, options)?;
        let streamed = Instant::now();
        let thread_pool = Arc::clone(stream.thread_pool());
        let features = match stream.features() {
            Some(features) => features.table().clone(),
            None => self.source.table(TableAxis::Features)?,
        };
        let features = select_columns(
            &features,
            &spec.features,
            None,
            TableAxis::Features,
            &self.store,
        )?;
        let mut writer = thread_pool.install(|| {
            OutputWriter::create(
                spec,
                &features,
                target,
                mode,
                destination,
                self.grid.n_cells(),
            )
        })?;
        for (axis, columns) in [
            (TableAxis::Cells, &spec.cells),
            (TableAxis::Features, &spec.features),
        ] {
            for column in columns {
                if column.ordered {
                    writer.mark_ordered(axis, &column.name);
                }
                if let Some(lineage) = &column.lineage {
                    writer.set_lineage(axis, &column.name, lineage.clone());
                }
                if column.from_cells {
                    writer.mark_from_cells(&column.name);
                }
            }
        }
        if let Some(layer) = &spec.default_layer {
            writer.set_default_layer(layer)?;
        }
        let mut positions: Vec<IdxSize> = Vec::new();
        let mut written: Vec<u64> = Vec::new();
        let mut computed: Option<DataFrame> = None;
        while let Some(block) = stream.next() {
            let mut block = block?;
            written.extend_from_slice(&block.cells);
            for cell in &block.cells {
                positions.push(IdxSize::try_from(*cell).map_err(|_| {
                    corrupt(&self.store, "a cell position is beyond Polars' index")
                })?);
            }
            if block.columns.width() > 0 {
                let columns = std::mem::take(&mut block.columns);
                match &mut computed {
                    Some(frame) => {
                        frame
                            .vstack_mut_owned(columns)
                            .map_err(|error| corrupt(&self.store, &error.to_string()))?;
                    }
                    None => computed = Some(columns),
                }
            }
            let layers: Vec<CellBlock> = spec
                .layers
                .iter()
                .map(|layer| {
                    block.layers.remove(&layer.name).ok_or_else(|| {
                        corrupt(
                            &self.store,
                            "a streamed block misses a layer the sink writes",
                        )
                    })
                })
                .collect::<Result<_, CytoplexError>>()?;
            let pushed = thread_pool.install(|| writer.push(&layers));
            for layer in layers {
                stream.pool().recycle(layer);
            }
            stream.recycle(block);
            pushed?;
        }
        // The stream has ended (its producer is joined): the rest runs on the pool.
        let stream_features = stream.features();
        let statistics = stream.statistics();
        let timings = stream.timings();
        let n_cells = thread_pool.install(|| -> Result<u64, CytoplexError> {
            // Only the columns written, and of those only the stored ones (issue 49): a text
            // column with a value per cell costs more to read than a feature table's run.
            let names: Vec<&str> = std::iter::once("cell_id")
                .chain(spec.cells.iter().map(|column| column.name.as_str()))
                .filter(|name| {
                    computed
                        .as_ref()
                        .is_none_or(|frame| frame.column(name).is_err())
                })
                .collect();
            let stored = self
                .source
                .table_columns(TableAxis::Cells, &names, self.grid.n_cells())?
                .take(&IdxCa::new("cells".into(), positions))
                .map_err(|error| corrupt(&self.store, &error.to_string()))?;
            let cells = select_columns(
                &stored,
                &spec.cells,
                computed.as_ref(),
                TableAxis::Cells,
                &self.store,
            )?;
            let n_cells = cells.height() as u64;
            let feature_positions: Vec<u64> = match stream_features {
                Some(features) => features.positions().to_vec(),
                None => (0..features.height() as u64).collect(),
            };
            let mut members = StoredMembers::new(&self.source);
            for (name, source) in &spec.embeddings {
                let source = known(source.as_ref(), "embedding", name)?;
                let rows = members.rows(source, statistics)?;
                let keys = match source.axis() {
                    Axis::Cells => &written,
                    Axis::Features => &feature_positions,
                };
                writer.add_embedding(Embedding {
                    name: name.clone(),
                    axis: source.axis(),
                    width: rows.width as u64,
                    values: rows.take(keys, "embedding", name)?,
                    pca: rows.pca.clone(),
                });
            }
            for (name, source) in &spec.graphs {
                let source = known(source.as_ref(), "graph", name)?;
                let graph = members
                    .keyed_graph(source, statistics)?
                    .induced(&written, name)?;
                writer.add_graph(Graph {
                    name: name.clone(),
                    indptr: graph.indptr,
                    indices: graph.indices,
                    weights: graph.weights,
                });
            }
            let images = spec.images && !mode.without_images;
            if images {
                writer.add_images(self.source.image_libraries()?);
            }
            if let Some(store) = writer.store()
                && whole
            {
                if let Some(plan) = &spec.plan {
                    store.set_seeds(plan_seeds(plan));
                    store.set_plan(plan.clone());
                }
                let mut timings = timings.clone();
                timings.insert(spec.node, streamed.elapsed().as_secs_f64());
                let timings = timings
                    .into_iter()
                    .map(|(node, seconds)| (node + spec.id_offset, seconds))
                    .collect();
                store.set_run(started_at, timings);
                store.set_device(spec.device);
                if let Some(devices) = &spec.devices {
                    store.set_devices(devices.clone());
                }
            }
            if let Some(store) = writer.store()
                && !mode.joint_only
                && let Ok(Some(scan)) = &spec.modalities
            {
                copy_modalities(scan, store, &|| control.check())?;
            }
            // The last cancel point: after it, the target is renamed into place.
            let before_commit = || {
                control.check()?;
                // The pixels are read while the target is finished, from the atlas scanned.
                if images {
                    self.source.check_scanned()?;
                }
                Ok(())
            };
            let warning =
                writer.finish_checked(&cells, spec, target, mode.overwrite, &before_commit)?;
            if let Some(warning) = warning {
                control.warn(warning);
            }
            Ok(n_cells)
        })?;
        Ok(n_cells)
    }
}

/// Copy the modalities of the store `scan` reads into `store`, byte for byte (issue 56).
fn copy_modalities(
    scan: &Scan,
    store: &mut StoreWriter,
    check: CommitCheck<'_>,
) -> Result<(), CytoplexError> {
    let source = scan_source(scan);
    source.check_schema(scan.schema())?;
    for entry in &scan.schema().modalities {
        store.copy_modality(
            &entry.name,
            &modality_path(source.path(), &entry.name),
            check,
        )?;
    }
    // A store that was replaced meanwhile has other modalities.
    source.check_scanned()
}

/// What a sink writes to.
enum Destination<'a> {
    /// A cytoplex store (`sink_zarr`).
    Store,
    /// An `.h5ad` file (`sink_h5ad`).
    H5ad,
    /// The modality of this name of a store being written (`sink_modalities`).
    Modality(&'a mut StoreWriter, &'a str),
    /// The joint level of a store whose modalities are written.
    Joint(Box<StoreWriter>),
    /// The modality of this name of a MuData file being written (`sink_h5mu`).
    H5muModality(&'a mut H5muWriter, &'a str),
    /// The joint level of a MuData file whose modalities are written.
    H5muJoint(Box<H5muWriter>),
}

/// The writer a sink drains its stream into.
enum OutputWriter<'a> {
    /// A cytoplex store at the target.
    Store(StoreWriter),
    /// An `.h5ad` file, or a modality of a MuData file, written straight from the stream (task
    /// 12.8).
    H5ad(H5adWriter),
    /// The joint level of a MuData file.
    H5mu(Box<H5muWriter>),
    /// An `.h5ad` too large for int32 positions in advance
    /// ([`H5adWriter::fits`]): a store in a hidden directory next to the target
    /// (deleted when dropped, on success, error or panic), exported by 2.7's
    /// [`cytoplex_store::sink_h5ad`] at the end, as before 12.8; into the modality of a MuData
    /// file, if one is given.
    H5adThroughStore(
        StoreWriter,
        tempfile::TempDir,
        Option<(&'a mut H5muWriter, &'a str)>,
    ),
}

impl<'a> OutputWriter<'a> {
    /// Start writing `destination` at `target` with the feature table `features`; an output
    /// of at most `max_cells` cells.
    fn create(
        spec: &SinkSpec,
        features: &DataFrame,
        target: &Path,
        mode: SinkMode,
        destination: Destination<'a>,
        max_cells: u64,
    ) -> Result<Self, CytoplexError> {
        let n_features = features.height() as u64;
        match destination {
            Destination::Store => Ok(Self::Store(StoreWriter::create_as(
                mode.layout,
                target,
                features,
                &spec.layers,
                spec.tiling,
                mode.overwrite,
            )?)),
            Destination::Modality(root, name) => Ok(Self::Store(root.modality(
                name,
                features,
                &spec.layers,
                spec.tiling.feature_block_size,
            )?)),
            Destination::Joint(root) => Ok(Self::Store(*root)),
            Destination::H5ad if H5adWriter::fits(max_cells, n_features) => {
                Ok(Self::H5ad(H5adWriter::create(
                    target,
                    features,
                    &spec.layers,
                    spec.default_layer.as_deref(),
                    max_cells,
                    mode.overwrite,
                )?))
            }
            Destination::H5muModality(root, name) if H5adWriter::fits(max_cells, n_features) => {
                Ok(Self::H5ad(root.modality(
                    name,
                    features,
                    &spec.layers,
                    spec.default_layer.as_deref(),
                    max_cells,
                )?))
            }
            Destination::H5muJoint(root) => Ok(Self::H5mu(root)),
            Destination::H5ad | Destination::H5muModality(..) => {
                let part = match destination {
                    Destination::H5muModality(root, name) => Some((root, name)),
                    _ => None,
                };
                let parent = match target.parent() {
                    Some(parent) if !parent.as_os_str().is_empty() => parent,
                    _ => Path::new("."),
                };
                // A killed process leaves it, as 2.7's file.
                let scratch = tempfile::Builder::new()
                    .prefix(".cpx-sink-")
                    .tempdir_in(parent)
                    .map_err(|error| CytoplexError::StoreIo {
                        operation: "create a temporary store".to_owned(),
                        path: parent.display().to_string(),
                        detail: error.to_string(),
                    })?;
                let store = StoreWriter::create(
                    &scratch.path().join("store"),
                    features,
                    &spec.layers,
                    spec.tiling,
                    false,
                )?;
                Ok(Self::H5adThroughStore(store, scratch, part))
            }
        }
    }

    fn mark_ordered(&mut self, axis: TableAxis, column: &str) {
        match self {
            Self::Store(writer) | Self::H5adThroughStore(writer, ..) => {
                writer.mark_ordered(axis, column);
            }
            Self::H5ad(writer) => writer.mark_ordered(axis, column),
            // The joint level has no features.
            Self::H5mu(writer) => {
                if axis == TableAxis::Cells {
                    writer.mark_ordered(column);
                }
            }
        }
    }

    /// Lineage is part of a store's `schema.json`; an `.h5ad` has no place for it.
    fn set_lineage(&mut self, axis: TableAxis, column: &str, lineage: Lineage) {
        match self {
            Self::Store(writer) | Self::H5adThroughStore(writer, ..) => {
                writer.set_lineage(axis, column, lineage);
            }
            Self::H5ad(_) | Self::H5mu(_) => {}
        }
    }

    /// An `.h5ad` writer was given its `X` when it was created.
    fn set_default_layer(&mut self, layer: &str) -> Result<(), CytoplexError> {
        match self {
            Self::Store(writer) | Self::H5adThroughStore(writer, ..) => {
                writer.set_default_layer(layer)
            }
            Self::H5ad(_) | Self::H5mu(_) => Ok(()),
        }
    }

    /// As [`OutputWriter::set_lineage`]: an `.h5ad` has no place for the mark.
    fn mark_from_cells(&mut self, column: &str) {
        match self {
            Self::Store(writer) | Self::H5adThroughStore(writer, ..) => {
                writer.mark_from_cells(column);
            }
            Self::H5ad(_) | Self::H5mu(_) => {}
        }
    }

    fn push(&mut self, blocks: &[CellBlock]) -> Result<(), CytoplexError> {
        match self {
            Self::Store(writer) | Self::H5adThroughStore(writer, ..) => writer.push(blocks),
            Self::H5ad(writer) => writer.push(blocks),
            // The joint level has no layers, so its blocks hold no values.
            Self::H5mu(_) => Ok(()),
        }
    }

    fn add_embedding(&mut self, embedding: Embedding) {
        match self {
            Self::Store(writer) | Self::H5adThroughStore(writer, ..) => {
                writer.add_embedding(embedding);
            }
            Self::H5ad(writer) => writer.add_embedding(embedding),
            Self::H5mu(writer) => writer.add_embedding(embedding),
        }
    }

    fn add_graph(&mut self, graph: Graph) {
        match self {
            Self::Store(writer) | Self::H5adThroughStore(writer, ..) => writer.add_graph(graph),
            Self::H5ad(writer) => writer.add_graph(graph),
            Self::H5mu(writer) => writer.add_graph(graph),
        }
    }

    fn add_images(&mut self, libraries: Vec<ImageLibrary>) {
        match self {
            Self::Store(writer) | Self::H5adThroughStore(writer, ..) => {
                writer.add_images(libraries);
            }
            Self::H5ad(writer) => writer.add_images(libraries),
            Self::H5mu(writer) => writer.add_images(libraries),
        }
    }

    /// The store writer, for what only `provenance.json` records (an `.h5ad` has none).
    fn store(&mut self) -> Option<&mut StoreWriter> {
        match self {
            Self::Store(writer) | Self::H5adThroughStore(writer, ..) => Some(writer),
            Self::H5ad(_) | Self::H5mu(_) => None,
        }
    }

    /// Finish the target with the cell table `cells`; `before_commit` is the last
    /// cancel check before the target is renamed into place. Returns a warning for the user, if
    /// there is one.
    fn finish_checked(
        self,
        cells: &DataFrame,
        spec: &SinkSpec,
        target: &Path,
        overwrite: bool,
        before_commit: CommitCheck<'_>,
    ) -> Result<Option<String>, CytoplexError> {
        match self {
            Self::Store(writer) => writer.finish_checked(cells, None, before_commit)?,
            Self::H5ad(writer) => writer.finish_checked(cells, before_commit)?,
            Self::H5mu(writer) => return writer.finish_checked(cells, before_commit),
            Self::H5adThroughStore(writer, scratch, part) => {
                let store = scratch.path().join("store");
                writer.finish_checked(cells, None, before_commit)?;
                let export = SinkH5adOptions {
                    x_layer: spec.default_layer.clone(),
                    overwrite,
                    ..SinkH5adOptions::default()
                };
                // The export is not cancellable midway (5.7 Open (2)); a cancel during
                // it is seen here, before the file appears. Its reads of the temporary
                // store decode on the current rayon pool (the run's, R7, task 5.20).
                match part {
                    None => sink_h5ad_checked(&store, target, &export, before_commit)?,
                    Some((root, name)) => {
                        root.export_modality(name, &store, &export)?;
                        before_commit()?;
                    }
                }
            }
        }
        Ok(None)
    }
}

/// Every seeded node of the plan JSON `plan`, plan node ID to seed (`provenance.json`'s
/// `seeds`, format.md §9, task 8.5): the nodes whose step has an integer `seed`
/// argument, so a seeded step added later is found without a list to update.
fn plan_seeds(plan: &serde_json::Value) -> BTreeMap<u64, u64> {
    let nodes = plan.get("nodes").and_then(serde_json::Value::as_array);
    nodes
        .into_iter()
        .flatten()
        .filter_map(|node| {
            let id = node.get("id")?.as_u64()?;
            let seed = node.get("step")?.get("seed")?.as_u64()?;
            Some((id, seed))
        })
        .collect()
}

/// The columns `columns` of `table`, in their order, each from `computed` when it holds
/// one of that name (a computed column replaces a stored one). Without rows, no block
/// computed anything: a column neither stored nor computed is empty, of its dtype.
fn select_columns(
    table: &DataFrame,
    columns: &[WrittenColumn],
    computed: Option<&DataFrame>,
    axis: TableAxis,
    store: &str,
) -> Result<DataFrame, CytoplexError> {
    let selected = columns
        .iter()
        .map(|column| {
            computed
                .and_then(|frame| frame.column(&column.name).ok())
                .or_else(|| table.column(&column.name).ok())
                .cloned()
                .map(Ok)
                .or_else(|| {
                    (table.height() == 0).then(|| {
                        let empty = Series::new_empty(column.name.as_str().into(), &DataType::Null);
                        cast(empty, &column.name, &column.dtype, store).map(Column::from)
                    })
                })
                .unwrap_or_else(|| {
                    Err(
                    corrupt(
                        store,
                        &format!(
                            "the {} column '{}' of the plan's schema is neither stored nor computed",
                            axis.as_str(),
                            column.name
                        ),
                    ))
                })
        })
        .collect::<Result<Vec<Column>, CytoplexError>>()?;
    DataFrame::new(table.height(), selected).map_err(|error| corrupt(store, &error.to_string()))
}

/// Fail if `plan` ends in a sink whose target may not be written, as [`Pipeline::sink`]
/// does: for a plan whose `aggregate()` or replayed `collect()` runs before its pipeline
/// is built, so that nothing has run when the target is refused.
///
/// # Errors
/// `CP-E118` (`sink_zarr`) or `CP-E123` (`sink_h5ad`), as [`Pipeline::sink_on`].
pub fn check_sink_target(plan: &Plan, overwrite: bool) -> Result<(), CytoplexError> {
    match plan {
        Plan::Sink(node) => check_target(node.params(), plan.inputs(), overwrite),
        _ => Ok(()),
    }
}

/// Fail if a store may not be written to `target` from all of `plans` together: as
/// [`check_sink_target`] for each, over what every one of them reads (issue 56).
///
/// # Errors
/// `CP-E118`, as [`Pipeline::sink_on`].
pub fn check_store_target<'a>(
    target: &Path,
    plans: impl IntoIterator<Item = &'a Plan>,
    overwrite: bool,
) -> Result<(), CytoplexError> {
    let sink = Sink::Zarr {
        path: target.display().to_string(),
    };
    check_target(&sink, plans.into_iter().flat_map(Plan::inputs), overwrite)
}

/// Fail before reading anything if the target may not be written: it exists and
/// `overwrite` is off, or it is one of the plan's `inputs`, lies inside one or holds one.
fn check_target<'a>(
    sink: &Sink,
    inputs: impl Iterator<Item = &'a str>,
    overwrite: bool,
) -> Result<(), CytoplexError> {
    let inputs: Vec<&str> = inputs.collect();
    let target = Path::new(sink.path());
    let exists = |problem: &str| match sink {
        Sink::Zarr { .. } => CytoplexError::StoreExists {
            path: target.display().to_string(),
            problem: problem.to_owned(),
        },
        Sink::H5ad { .. } => CytoplexError::OutputExists {
            path: target.display().to_string(),
            problem: problem.to_owned(),
        },
    };
    // The target's nearest existing ancestor (the target itself if it exists).
    let mut existing = Some(target);
    let resolved = loop {
        match existing {
            Some(path) if path.as_os_str().is_empty() => break std::env::current_dir().ok(),
            Some(path) => match path.canonicalize() {
                Ok(resolved) => break Some(resolved),
                Err(_) => existing = path.parent(),
            },
            None => break None,
        }
    };
    // Of a modality, the store it is part of too.
    let held: Vec<PathBuf> = (inputs.iter())
        .flat_map(|input| protected_paths(Path::new(input)))
        .collect();
    if resolved.is_some_and(|resolved| held.iter().any(|held| resolved.starts_with(held))) {
        return Err(exists(
            "it is the store or file the plan reads, or a modality of it, or lies inside it; \
             write elsewhere",
        ));
    }
    if target.symlink_metadata().is_ok() {
        if !overwrite {
            return Err(exists("it exists; pass overwrite to replace it"));
        }
        // Replacing a store deletes what it holds, a modality the plan reads included.
        let holds = (target.canonicalize())
            .is_ok_and(|target| held.iter().any(|held| held.starts_with(&target)));
        if holds {
            return Err(exists(
                "it holds the store or file the plan reads; write elsewhere",
            ));
        }
    }
    Ok(())
}

/// The source `Pipeline::new` resolved for a member the sink writes.
fn known<'a, T>(source: Option<&'a T>, kind: &str, name: &str) -> Result<&'a T, CytoplexError> {
    source.ok_or_else(|| CytoplexError::InvalidArgument {
        function: "Pipeline::sink".to_owned(),
        parameter: kind.to_owned(),
        value: format!("'{name}'"),
        problem: "no step of the plan writes it and the store does not hold it".to_owned(),
        accepted: "a plan built by cytoplex".to_owned(),
    })
}

fn corrupt(store: &str, problem: &str) -> CytoplexError {
    CytoplexError::CorruptTable {
        path: format!("{store}/cells.parquet"),
        problem: problem.to_owned(),
    }
}
