//! The pipeline executor (task 5.2): turns one output of a physical plan into a chain
//! of streamed operators and runs it.
//!
//! Does: walk from the output's node down to the scan, keep what the stream runs
//! today (the scan's layers, `with_default_layer`, per-cell `normalize_total`/`log1p`
//! maps, alone or fused, the cross-cell nodes of task 5.4: a median
//! `normalize_total`, alone or first in a fused pass, and `highly_variable_genes`
//! (with or without batches; its feature columns join the feature table, task 6.3) and
//! `scale` (its apply pass writes the scaled layer, task 6.4), `pca` (its embedding,
//! loadings and variances are statistics, task 6.5), and
//! the steps of task 5.8: cell and feature filters, `select_features`, `take_cells`,
//! `with_cells` and `with_features`), `join_cells` and `join_features` (issue #21),
//! `neighbors` on the embedding of a `pca` below it (task 6.6: searched once that node's
//! passes are done, in memory, its graph a statistic), `leiden`/`louvain` on a graph of a
//! `neighbors` node below (task 6.8: clustered once that graph is built, in memory, its
//! labels a computed cell column on every block after it), and refuse the rest with
//! `CP-E601` naming the task that adds it, before anything is read. Cell steps run on every
//! block (`cell_steps.rs`); feature steps run once, in plan order, between the statistics
//! passes (`feature_steps.rs`: a step reading a cell's profile streams the store once to
//! collect it), and leave a feature selection for the blocks after them. The cell and
//! feature tables are read (from the scan's local store) only when a step needs them.
//! [`Pipeline::run`] opens the scan's layers once, runs every
//! cross-cell node's statistics passes in plan order (each pass streams the node's
//! input again from the scan, through the stages below it; exactly the passes the
//! physical plan gives the node; its blocks reduced in a fixed tree in block order,
//! task 5.6), then starts the output's stream ([`BlockStream`],
//! carrying the [`Statistics`]) on a thread pool of exactly the threads asked for
//! ([`ExecuteOptions`], R7), with the plan's `blocks_in_flight` blocks read and
//! computed at once. A cross-cell node without an apply pass (HVG) leaves the blocks as
//! they are. The output's stream reads the store only when the output reads a layer
//! (4.6's final pass); otherwise it streams the cells' rows alone.
//! A plan ending in a sink keeps what it writes ([`crate::sink`], task 5.9;
//! [`Pipeline::sink`] runs it).
//! Does not: neighbours on an embedding read from the store or past a cell filter or
//! `take_cells` above its `pca`, clusterings of a graph read from the store or past a
//! cell filter or `take_cells` above its `neighbors` (5.11), expression leaves
//! reading embeddings or recomputing stored columns (see the error each one gives), or
//! memory limits (5.5). Tables of a remote store (`run_on` other storage)
//! are still read from the scan's path (plan 5.8 Open).

use std::collections::{BTreeMap, BTreeSet};
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;
use std::time::Instant;

use cytoplex_core::{
    AtlasSchema, Axis, CellExpr, ColumnDtype, ExprNode, FeatureExpr, Outlier, Source,
};
use cytoplex_error::CytoplexError;
use cytoplex_gpu::DeviceKernels;
use cytoplex_plan::{
    Blocks, Cluster, Columns, CrossCellOp, Diffmap, Dpt, HarmonyIntegrate, JoinTable, Member,
    Members, Metacells, Metric, NeighborSearch, Neighbors, Operation, PhysicalPlan, Plan,
    Predicate, SampleCells, Scan, Tsne, Umap, WeightedNeighbors, WithEmbedding, centroids_name,
    loadings_name,
};
use cytoplex_store::{AtlasSource, FloatValues, LayerReader, StoreStorage, TableAxis, TileGrid};
use polars::prelude::DataFrame;
use zarrs::storage::ReadableStorageTraits;

use crate::annotate::Votes;
use crate::block_stream::{BlockStream, StreamSource};
use crate::cell_steps::{CellLeaf, CellStep, Evaluation, Take, is_block_leaf};
use crate::cell_values::CellValueColumn;
use crate::cluster_graph::CellGraph;
use crate::cluster_labels::ClusterLabels;
use crate::connectivities::{self, ConnectivityGraph};
use crate::cross_cell::{Accumulator, CrossCellKind, CrossCellStage, starts_with_median};
use crate::diffmap::{self, DiffmapStatistics, DptStatistics};
use crate::elementwise::ElementwiseMaps;
use crate::expression::Prepared;
use crate::feature_steps::{FeatureStepKind, Features, collect_inputs, pass_layers};
use crate::gene_scores::GeneScores;
use crate::harmony::{self, HarmonyStatistics};
use crate::held_input::{HeldInput, stream_baseline};
use crate::held_store::HeldStore;
use crate::hvg;
use crate::hvg_pass::BatchColumn;
use crate::join_table::JoinedColumns;
use crate::leiden::{self, ClusterStatistics};
use crate::metacells::{self, MetacellStatistics};
use crate::neighbors::{self, NeighborStatistics};
use crate::operator::{Operator, kept_layers};
use crate::outlier::{self, OutlierGroups, gathered_column};
use crate::pca_dense;
use crate::qc::{CellQc, FeatureSet};
use crate::recipe::Recipes;
use crate::reduction::reduce_pass;
use crate::run_control::RunControl;
use crate::run_members::{
    EmbeddingSource, GraphSource, KeyedGraph, Rows, StoredMembers, WeightedGraph,
    collect_cell_labels, collect_cells,
};
use crate::sample_cells::{self, CellGroups};
use crate::sink::SinkSpec;
use crate::statistics::{GivenEmbedding, NodeStatistics, Statistics};
use crate::subclusters::OldLabels;
use crate::transfer_labels::TransferAccumulator;
use crate::transition_matrix::TransitionMatrix;
use crate::tsne::{self, TsneStatistics};
use crate::umap::{self, UmapStatistics};
use crate::weighted_neighbors::{self, WeightedNeighborStatistics};

/// How a pipeline runs, apart from the plan.
#[derive(Debug, Clone)]
pub struct ExecuteOptions {
    /// Threads that read and compute blocks (a thread pool of its own per run; the
    /// caller's thread consumes the stream). The output is the same on any number (R11).
    pub threads: NonZeroUsize,
    /// The run's cancel flag and progress counters (task 5.7); keep a clone to cancel
    /// the run or read its progress from another thread.
    pub control: RunControl,
}

impl ExecuteOptions {
    /// Run on `threads` threads, with a control of its own (nobody else cancels it).
    pub fn new(threads: NonZeroUsize) -> Self {
        Self {
            threads,
            control: RunControl::new(),
        }
    }

    /// The same options, cancelled and followed through `control` (task 5.7).
    #[must_use]
    pub fn with_control(self, control: RunControl) -> Self {
        Self { control, ..self }
    }
}

/// One step of a lowered pipeline, from the scan up.
#[derive(Debug, Clone)]
pub(crate) enum Stage {
    /// Per-cell maps, run on every block as it streams by.
    Maps(ElementwiseMaps),
    /// A cross-cell node: statistics passes first.
    CrossCell(CrossCellStage),
    /// A cell filter, `take_cells`, `with_cells` or `join_cells`, run on every block (task 5.8).
    /// A cell step, with the GPU its QC leaves run on (task 9.10), `None` for the CPU.
    Cells(CellStage, Option<DeviceKernels>),
    /// A feature filter, `select_features`, `with_features` or `join_features`, run once
    /// with the statistics passes the physical plan gives it (task 5.8).
    Features { kind: FeatureStepKind, passes: u32 },
    /// `neighbors` (tasks 6.6, 6.7), searched and weighted in memory once its embedding
    /// is computed.
    Neighbors(NeighborStage),
    /// `weighted_neighbors` (issue #62), computed in memory once its two embeddings are.
    WeightedNeighbors(WeightedNeighborStage),
    /// `leiden`/`louvain` (task 6.8), clustered in memory once its graph is built.
    Cluster(ClusterStage),
    /// `umap` (task 6.9), laid out in memory once its graph is computed.
    Umap(UmapStage),
    /// `tsne` (issue #43), laid out in memory once its embedding is computed.
    Tsne(TsneStage),
    /// `diffmap` (issue #41), computed in memory once its graph is.
    Diffmap(DiffmapStage),
    /// `dpt` (issue #41), computed in memory once its graph and diffusion map are.
    Dpt(DptStage),
    /// `with_embedding` (task 6.11): given values, keyed to the cells reaching it.
    Embedding(EmbeddingStage),
    /// `metacells` (task 6.16), grouped in memory once its embedding is computed.
    Metacells(MetacellStage),
    /// `harmony_integrate` (task 6.21), corrected in memory once its embedding is
    /// computed, with the batch of each cell reaching it (one more pass).
    Harmony(HarmonyStage),
}

/// A `harmony_integrate` node and where its embedding comes from.
#[derive(Debug, Clone)]
pub(crate) struct HarmonyStage {
    /// The node's index in the optimized plan.
    node: usize,
    params: HarmonyIntegrate,
    /// The embedding's source (resolved by `Pipeline::new`).
    embedding: EmbeddingSource,
}

/// A `metacells` node and where its embedding comes from.
#[derive(Debug, Clone)]
pub(crate) struct MetacellStage {
    /// The node's index in the optimized plan.
    node: usize,
    params: Metacells,
    /// The embedding's source (resolved by `Pipeline::new`).
    embedding: EmbeddingSource,
    /// As [`NeighborStage::filtered`].
    filtered: bool,
}

/// A `with_embedding` node.
#[derive(Debug, Clone)]
pub(crate) struct EmbeddingStage {
    /// The node's index in the optimized plan.
    node: usize,
    params: WithEmbedding,
    /// Whether a cell filter or `take_cells` lies below the node: the cells reaching
    /// it are then found by one pass (task 5.11), else they are the store's, in order.
    filtered: bool,
}

/// A clustering node and where its graph comes from.
#[derive(Debug, Clone)]
pub(crate) struct ClusterStage {
    /// The node's index in the optimized plan.
    node: usize,
    params: Cluster,
    /// The graph's source (resolved by `Pipeline::new`).
    graph: GraphSource,
    /// Whether a cell filter or `take_cells` lies between the graph and the node: the
    /// graph is then re-indexed to the cells reaching it (task 5.11).
    filtered: bool,
}

/// A `umap` node and where its graph comes from.
#[derive(Debug, Clone)]
pub(crate) struct UmapStage {
    /// The node's index in the optimized plan.
    node: usize,
    params: Umap,
    /// The graph's source (resolved by `Pipeline::new`).
    graph: GraphSource,
    /// As [`ClusterStage::filtered`].
    filtered: bool,
}

/// A `diffmap` node and where its graph comes from.
#[derive(Debug, Clone)]
pub(crate) struct DiffmapStage {
    /// The node's index in the optimized plan.
    node: usize,
    params: Diffmap,
    /// The graph's source (resolved by `Pipeline::new`).
    graph: GraphSource,
    /// As [`ClusterStage::filtered`].
    filtered: bool,
}

/// A `dpt` node and where its graph and diffusion map come from.
#[derive(Debug, Clone)]
pub(crate) struct DptStage {
    /// The node's index in the optimized plan.
    node: usize,
    params: Dpt,
    /// The graph's source (resolved by `Pipeline::new`).
    graph: GraphSource,
    /// The diffusion map's source (resolved by `Pipeline::new`).
    embedding: EmbeddingSource,
    /// Whether a cell filter or `take_cells` lies between the graph or the diffusion map
    /// and the node: its cells are then those reaching it.
    filtered: bool,
}

/// A `tsne` node and where its embedding comes from.
#[derive(Debug, Clone)]
pub(crate) struct TsneStage {
    /// The node's index in the optimized plan.
    node: usize,
    params: Tsne,
    /// The embedding's source (resolved by `Pipeline::new`).
    embedding: EmbeddingSource,
    /// Whether a cell filter or `take_cells` lies between the embedding and the node: its
    /// cells are then those reaching it.
    filtered: bool,
}

/// A `neighbors` node and where its embedding comes from.
#[derive(Debug, Clone)]
pub(crate) struct NeighborStage {
    /// The node's index in the optimized plan.
    node: usize,
    params: Neighbors,
    /// The embedding's source (resolved by `Pipeline::new`).
    embedding: EmbeddingSource,
    /// Whether a cell filter or `take_cells` lies between the embedding and the node:
    /// only the rows of the cells reaching it are searched (task 5.11).
    filtered: bool,
    /// The GPU exact search proposes candidates on (task 9.8), `None` on the CPU.
    gpu: Option<DeviceKernels>,
}

/// A `weighted_neighbors` node and where its embeddings come from.
#[derive(Debug, Clone)]
pub(crate) struct WeightedNeighborStage {
    /// The node's index in the optimized plan.
    node: usize,
    params: WeightedNeighbors,
    /// The embeddings' sources, in the order of its modalities (resolved by
    /// `Pipeline::new`).
    embeddings: [EmbeddingSource; 2],
    /// Whether a cell filter or `take_cells` lies between an embedding and the node: its
    /// cells are then those reaching it.
    filtered: bool,
}

impl Stage {
    /// Whether the operator it leaves in the output's stream takes cells or cell columns
    /// from the blocks' layers ([`Operator::columns_need_layers`], before it is built).
    fn columns_need_layers(&self) -> bool {
        match self {
            Self::Cells(stage, _) => stage.reads_layers(),
            Self::CrossCell(stage) => matches!(
                stage.kind,
                CrossCellKind::GeneScores { .. }
                    | CrossCellKind::CellTypes { .. }
                    | CrossCellKind::Ambient { .. }
            ),
            _ => false,
        }
    }

    /// Whether the stage streams the cells reaching it once more, to know which they
    /// are (task 5.11).
    fn collects_cells(&self) -> bool {
        match self {
            Self::Neighbors(stage) => stage.filtered,
            Self::WeightedNeighbors(stage) => stage.filtered,
            // Restricted, the pass also reads each cell's label.
            Self::Cluster(stage) => stage.filtered || stage.params.restrict_to.is_some(),
            Self::Umap(stage) => stage.filtered,
            Self::Tsne(stage) => stage.filtered,
            Self::Diffmap(stage) => stage.filtered,
            Self::Dpt(stage) => stage.filtered,
            Self::Embedding(stage) => stage.filtered,
            Self::Metacells(stage) => stage.filtered,
            // The pass that reads each cell's batch.
            Self::Harmony(_) => true,
            // The pass that finds the cells a `sample` draws from (issue #86).
            Self::Cells(CellStage::Sample(_), _) => true,
            _ => false,
        }
    }
}

/// A cell step as the plan gives it, before its leaves are resolved against the features
/// present at its place.
#[derive(Debug, Clone)]
pub(crate) enum CellStage {
    Filter(Prepared),
    Take(Vec<String>),
    /// Keep cells drawn at random (issue #86), found by a pass of their own.
    Sample(SampleCells),
    Columns(Vec<(String, Prepared, ColumnDtype)>),
    Join(JoinTable),
}

impl CellStage {
    /// Its distinct outlier leaves (task 6.22): their medians take a statistics pass.
    fn outliers(&self) -> Vec<Outlier> {
        let prepared: Vec<&Prepared> = match self {
            Self::Filter(prepared) => vec![prepared],
            Self::Take(_) | Self::Sample(_) | Self::Join(_) => Vec::new(),
            Self::Columns(columns) => columns.iter().map(|(_, prepared, _)| prepared).collect(),
        };
        outlier::distinct(prepared.into_iter().flat_map(Prepared::outliers).cloned())
    }

    /// Whether the cells or columns it gives come from the blocks' layers.
    fn reads_layers(&self) -> bool {
        match self {
            Self::Filter(prepared) => prepared.reads_layers(),
            Self::Columns(columns) => {
                (columns.iter()).any(|(_, prepared, _)| prepared.reads_layers())
            }
            Self::Take(_) | Self::Sample(_) | Self::Join(_) => false,
        }
    }
}

/// What `scan` reads: the store, or the `.h5ad` file with its options (task 2.10), as it
/// was when scanned: reads of another version are `CP-E127`.
pub fn scan_source(scan: &Scan) -> AtlasSource {
    let source = AtlasSource::new(scan.source(), scan.h5ad().cloned());
    let version = match source.h5ad() {
        None => scan.version(|| source.stamp().ok()),
        Some(_) => None,
    };
    source.with_scanned(version)
}

/// One output of a physical plan, lowered to a scan and a chain of streamed operators.
#[derive(Debug, Clone)]
pub struct Pipeline {
    /// The scanned path, for errors and the store's members.
    pub(crate) store: String,
    /// What the scan reads: a store or an `.h5ad` file (task 2.10).
    pub(crate) source: AtlasSource,
    pub(crate) grid: TileGrid,
    /// The layers the scan reads.
    pub(crate) layers: Vec<String>,
    pub(crate) stages: Vec<Stage>,
    /// The plan node ID of each stage (the first logical node of its optimized node),
    /// for the timings in `provenance.json` (task 8.5).
    pub(crate) stage_nodes: Vec<u64>,
    /// The layers the output reads; the stream drops each other one as soon as no
    /// later operator reads it (task 5.16).
    pub(crate) output_layers: BTreeSet<String>,
    pub(crate) blocks_in_flight: NonZeroUsize,
    /// Cells per streamed block: the scan's execution's (the store's `C`, or fewer
    /// under a memory limit, task 5.5).
    pub(crate) block_cells: NonZeroU64,
    /// Cells per read: `block_cells`, or more when blocks are cut in memory from what
    /// is read (task 5.14, [`cytoplex_plan::PhysicalOptions::store_blocks_in_flight`]).
    pub(crate) read_cells: NonZeroU64,
    /// What the plan's sink writes, when the output ends in one (task 5.9).
    pub(crate) sink: Option<SinkSpec>,
    /// The source of each embedding of the plan at each stage, by stage (task 5.11).
    pub(crate) embeddings_at: Vec<BTreeMap<String, EmbeddingSource>>,
    /// The optimized nodes that hold their input in memory for their statistics
    /// passes (task 5.12, [`cytoplex_plan::Execution::holds_input`]).
    pub(crate) held: BTreeSet<usize>,
    /// Whether the scan holds the store's layers in memory, read once for every pass
    /// (task 12.10: a scan's [`cytoplex_plan::Execution::holds_input`]).
    pub(crate) holds_store: bool,
}

impl Pipeline {
    /// Lower output `output` of `plan` (its position in
    /// `plan.optimized().outputs()`). Reads nothing.
    ///
    /// # Errors
    /// - `CP-E215` if there is no output `output`.
    /// - `CP-E504` if the plan asks for a device that was not found, `CP-E501` if a
    ///   node of it has no kernel on the device asked for (or one placed on a GPU that
    ///   this executor cannot dispatch there): never silently on the CPU.
    /// - `CP-E505` if the GPU runtime of a node placed on a GPU does not start.
    /// - `CP-E601` for a node the executor does not run yet, naming the task that adds it.
    /// - `CP-E104` if the store's schema holds a tiling the reader rejects.
    pub fn new(plan: &PhysicalPlan, output: usize) -> Result<Self, CytoplexError> {
        let optimized = plan.optimized();
        let outputs = optimized.outputs();
        let Some(output_entry) = outputs.get(output) else {
            return Err(CytoplexError::InvalidArgument {
                function: "Pipeline::new".to_owned(),
                parameter: "output".to_owned(),
                value: output.to_string(),
                problem: format!("the plan has {} outputs", outputs.len()),
                accepted: format!("an output position below {}", outputs.len()),
            });
        };
        let nodes = optimized.nodes();
        let executions = plan.executions();
        if let Some(error) = plan.device_error() {
            return Err(error);
        }
        let mut gpus = GpuKernels::default();
        let mut stages = Vec::new();
        let mut stage_nodes = Vec::new();
        let mut next = Some(output_entry.node());
        let mut scan = None;
        let mut block_cells = None;
        let mut holds_store = false;
        let mut sink = None;
        while let Some(index) = next {
            let node = &nodes[index];
            let passes = executions[index].statistics_passes();
            let gpu = gpus.for_node(node, executions[index].device())?;
            let lowered = stages.len();
            match node.operation() {
                Operation::Scan { plan, reads } => {
                    // An aggregated atlas runs on the store its aggregation writes, and a
                    // replayed collect on the one it writes: the input is staged and the
                    // plan rebased first (task 6.19, issue #26).
                    if !plan.root().is_stored() {
                        return Err(CytoplexError::NotImplementedYet {
                            method: format!(
                                "Pipeline::new on a plan whose {} is not staged",
                                plan.node().method()
                            ),
                            task: "6.19 (stage it: run its input, write the store, Plan::rebase)"
                                .to_owned(),
                        });
                    }
                    scan = Some((Arc::clone(plan), layer_names(reads).collect()));
                    holds_store = executions[index].holds_input();
                    if let Blocks::Cells(cells) = executions[index].blocks() {
                        block_cells = NonZeroU64::new(cells);
                    }
                }
                Operation::Fused { maps, writes } => {
                    if starts_with_median(maps) {
                        stages.push(Stage::CrossCell(CrossCellStage::new(
                            index,
                            passes,
                            CrossCellKind::MedianNormalize {
                                maps: maps.clone(),
                                keep: Some(writes.clone()),
                                gpu,
                            },
                        )));
                    } else {
                        stages.push(Stage::Maps(
                            ElementwiseMaps::new(maps.clone(), Some(writes)).on_gpu(gpu),
                        ));
                    }
                }
                Operation::Node(logical) if matches!(**logical, Plan::Sink(_)) => {
                    let mut spec = SinkSpec::new(logical, output_entry.reads())?;
                    spec.device = run_device(nodes, executions, output_entry.node());
                    spec.devices = Some(run_devices(plan, output_entry.node(), spec.id_offset));
                    sink = Some(spec);
                }
                Operation::Node(logical) => {
                    if let Some(stage) = lower_node(logical, index, passes, gpu)? {
                        stages.push(stage);
                    }
                }
            }
            if stages.len() > lowered {
                stage_nodes.push(node.origin().first().map_or(0, |id| id.0));
            }
            next = node.input();
        }
        // The arena's inputs end at a scan (OptimizedPlan's invariant).
        let Some((scan, layers)) = scan else {
            unreachable!("an optimized plan's nodes lead down to a scan")
        };
        stages.reverse();
        stage_nodes.reverse();
        let root = scan.root();
        let schema = root.schema();
        let source = scan_source(root);
        let members = resolve_members(&mut stages, nodes, schema)?;
        substitute_recipes(&mut stages, &mut Recipes::new(&source, schema))?;
        check_leaves(&stages)?;
        if let Some(sink) = &mut sink {
            sink.set_members(&members);
        }
        let grid = TileGrid::new(schema.n_cells, schema.n_features, schema.tiling)?;
        // A scan streams in blocks of at most C cells (physical_plan.rs).
        let store_cells = NonZeroU64::new(grid.cell_block_size()).unwrap_or(NonZeroU64::MIN);
        let block_cells = block_cells.map_or(store_cells, |cells| cells.min(store_cells));
        // Reading splits a cell block only for max_block_cells (a memory limit, 5.5);
        // smaller blocks for many threads are cut in memory from it (task 5.14).
        let read_cells = NonZeroU64::new(plan.options().scan_read_cells(store_cells.get()))
            .unwrap_or(NonZeroU64::MIN)
            .max(block_cells);
        // At most one window of every block (as 4.6's estimate counts them), so a huge
        // blocks_in_flight sizes nothing beyond the store; at least 1.
        let n_blocks = grid.n_cell_blocks().saturating_mul(
            grid.cell_block_size()
                .min(grid.n_cells())
                .div_ceil(block_cells.get()),
        );
        let blocks_in_flight = plan.options().blocks_in_flight.get().min(n_blocks);
        let blocks_in_flight = usize::try_from(blocks_in_flight)
            .ok()
            .and_then(NonZeroUsize::new)
            .unwrap_or(NonZeroUsize::MIN);
        let output_layers = layer_names(output_entry.reads()).collect();
        Ok(Self {
            store: root.source().to_owned(),
            source,
            grid,
            layers,
            stages,
            stage_nodes,
            output_layers,
            blocks_in_flight,
            block_cells,
            read_cells,
            sink,
            embeddings_at: members.at_stage,
            held: executions
                .iter()
                .enumerate()
                .filter(|(_, execution)| execution.holds_input())
                .map(|(index, _)| index)
                .collect(),
            holds_store,
        })
    }

    /// Whether the output ends in a sink, written by [`Pipeline::sink`] (task 5.9).
    pub fn is_sink(&self) -> bool {
        self.sink.is_some()
    }

    /// The layers the scan reads, in name order.
    pub fn layers(&self) -> &[String] {
        &self.layers
    }

    /// The layers each block of the stream holds: those the output reads.
    pub fn output_layers(&self) -> &BTreeSet<String> {
        &self.output_layers
    }

    /// Cell blocks read and computed at once: the plan's `blocks_in_flight`, at most
    /// the store's cell blocks (at least 1).
    pub fn blocks_in_flight(&self) -> NonZeroUsize {
        self.blocks_in_flight
    }

    /// Cells per streamed block: the store's `C`, or fewer when the physical plan
    /// splits blocks (task 5.5, [`cytoplex_plan::PhysicalOptions::max_block_cells`]).
    pub fn block_cells(&self) -> NonZeroU64 {
        self.block_cells
    }

    /// Run on the store at the scan's source: a local directory, or an `.h5ad` file.
    ///
    /// # Errors
    /// Those of [`Pipeline::run_on`], and `CP-E110` if the directory cannot be opened.
    pub fn run(&self, options: ExecuteOptions) -> Result<BlockStream, CytoplexError> {
        self.run_readers(self.local_readers()?, options)
    }

    /// A reader per scanned layer of the local store, or `.h5ad` file, at the scan's
    /// source.
    pub(crate) fn local_readers(&self) -> Result<Vec<LayerReader<StoreStorage>>, CytoplexError> {
        self.layers
            .iter()
            .map(|layer| self.source.layer_reader(layer, self.grid))
            .collect()
    }

    /// A reader per scanned layer of the store in `storage`.
    pub(crate) fn readers_on<S>(
        &self,
        storage: &Arc<S>,
    ) -> Result<Vec<LayerReader<S>>, CytoplexError>
    where
        S: ?Sized + ReadableStorageTraits + Send + Sync + 'static,
    {
        self.layers
            .iter()
            .map(|layer| LayerReader::open(Arc::clone(storage), &self.store, layer, self.grid))
            .collect()
    }

    /// Run on the store in `storage` (the scan's store, for example a remote one).
    /// Opens every layer the scan reads, runs the statistics passes of the cross-cell
    /// nodes (blocking: each streams the store once), then returns the output's stream,
    /// which runs in a thread of its own (see [`BlockStream`]).
    ///
    /// # Errors
    /// - Any error a statistics pass's stream gives (as the output's stream would).
    /// - `CP-E116`, `CP-E115`, `CP-E109`, `CP-E107` or `CP-E110` if a layer cannot be
    ///   opened ([`LayerReader::open`]).
    /// - `CP-E502` if the threads cannot be started.
    pub fn run_on<S>(
        &self,
        storage: Arc<S>,
        options: ExecuteOptions,
    ) -> Result<BlockStream, CytoplexError>
    where
        S: ?Sized + ReadableStorageTraits + Send + Sync + 'static,
    {
        self.run_readers(self.readers_on(&storage)?, options)
    }

    /// [`Pipeline::run_on`] with the scanned layers' readers opened by the caller.
    pub(crate) fn run_readers<S>(
        &self,
        readers: Vec<LayerReader<S>>,
        options: ExecuteOptions,
    ) -> Result<BlockStream, CytoplexError>
    where
        S: ?Sized + ReadableStorageTraits + Send + Sync + 'static,
    {
        let readers = Arc::new(readers);
        // Every statistics pass and the output's stream compute every cell once.
        let control = options.control.clone();
        let passes = self.stages.iter().fold(1_u64, |passes, stage| match stage {
            // One pass to find the cells reaching it (task 5.11).
            _ if stage.collects_cells() => passes.saturating_add(1),
            // One pass for the medians of its outlier flags (task 6.22).
            Stage::Cells(cell_stage, _) if !cell_stage.outliers().is_empty() => {
                passes.saturating_add(1)
            }
            Stage::Maps(_)
            | Stage::Cells(..)
            | Stage::Neighbors(_)
            | Stage::WeightedNeighbors(_)
            | Stage::Cluster(_)
            | Stage::Umap(_)
            | Stage::Tsne(_)
            | Stage::Diffmap(_)
            | Stage::Dpt(_)
            | Stage::Embedding(_)
            | Stage::Metacells(_)
            | Stage::Harmony(_) => passes,
            // A held input (task 5.12) streams once more, to be held.
            Stage::CrossCell(cross_cell) => passes
                .saturating_add(u64::from(cross_cell.passes))
                .saturating_add(u64::from(self.held.contains(&cross_cell.node))),
            Stage::Features { passes: more, .. } => passes.saturating_add(u64::from(*more)),
        });
        // The held store (task 12.10) is read in a pass of its own, when this output
        // passes over the store's layers more than once (the plan's count covers all
        // of its outputs): its statistics passes and, if it reads layers, its stream, for
        // the output or for a cell step.
        let stream_reads_layers =
            !self.output_layers.is_empty() || self.stages.iter().any(Stage::columns_need_layers);
        let store_passes = passes
            .saturating_sub(1)
            .saturating_add(u64::from(stream_reads_layers));
        let holds_store = self.holds_store && !self.layers.is_empty() && store_passes >= 2;
        let passes = passes.saturating_add(u64::from(holds_store));
        control.set_total(self.grid.n_cells().saturating_mul(passes));
        control.check()?;
        let thread_pool = rayon::ThreadPoolBuilder::new()
            .num_threads(options.threads.get())
            .thread_name(|index| format!("cytoplex-exec-{index}"))
            .build()
            .map_err(|error| CytoplexError::ThreadStart {
                threads: options.threads.get() as u64,
                problem: error.to_string(),
            })?;
        let thread_pool = Arc::new(thread_pool);
        let source = |readers: Arc<Vec<LayerReader<S>>>,
                      operators: &[Operator],
                      output_layers: BTreeSet<String>,
                      held_store: &Option<Arc<HeldStore>>| {
            let layers = if readers.is_empty() {
                Vec::new()
            } else {
                self.layers.clone()
            };
            // A stream without layers needs no held blocks.
            let held = if readers.is_empty() {
                None
            } else {
                held_store.clone()
            };
            StreamSource {
                readers,
                layers,
                grid: self.grid,
                operators: operators.iter().map(Operator::fresh).collect(),
                kept: kept_layers(operators, &output_layers),
                output_layers,
                window: self.blocks_in_flight,
                block_cells: self.block_cells,
                read_cells: self.read_cells,
                store: self.store.clone(),
                control: control.clone(),
                held,
            }
        };
        // The store's layers read once and held for every pass (task 12.10), if the
        // physical plan holds them; dropped with the output's stream.
        let held_store = if holds_store {
            let every_layer = self.layers.iter().cloned().collect();
            Some(Arc::new(HeldStore::read(
                &source(Arc::clone(&readers), &[], every_layer, &None),
                &thread_pool,
            )?))
        } else {
            None
        };

        // The stages below each cross-cell node or feature step run as operators in its
        // statistics passes.
        let mut operators = Vec::new();
        let mut statistics = Statistics::default();
        let mut tables = RunTables::new(
            &self.store,
            &self.source,
            self.grid.n_cells(),
            self.grid.n_features(),
        );
        // Every `join_cells` finds its cells first: a frame whose IDs match none is refused
        // before any pass over the matrix (issue #21).
        let mut joins = BTreeMap::new();
        for (position, stage) in self.stages.iter().enumerate() {
            if let Stage::Cells(stage @ CellStage::Join(_), gpu) = stage {
                joins.insert(position, tables.cell_step(stage, &[], gpu.as_ref(), &[])?);
            }
        }
        let mut members = StoredMembers::new(&self.source);
        // The rows each `neighbors` node searched (row-major, width), for umap's
        // placement of graph components.
        let mut searched: BTreeMap<usize, Rows> = BTreeMap::new();
        // One pass over the steps so far, keeping only the cells (task 5.11): the
        // layers are read only if a cell step reads them.
        let cells_source = |operators: &[Operator]| {
            let reads_layers = operators.iter().any(Operator::columns_need_layers);
            let (readers, operators): (_, Vec<Operator>) = if reads_layers {
                (Arc::clone(&readers), operators.to_vec())
            } else {
                let kept = operators
                    .iter()
                    .filter(|operator| !operator.reads_layers())
                    .cloned()
                    .collect();
                (Arc::new(Vec::new()), kept)
            };
            source(readers, &operators, BTreeSet::new(), &held_store)
        };
        let cells_pass =
            |operators: &[Operator]| collect_cells(&cells_source(operators), &thread_pool);
        // The same pass, with each cell's label in a cell column (task 6.21).
        let labels_pass = |operators: &[Operator],
                           argument,
                           batch: &BatchColumn,
                           keep: &mut (dyn FnMut(Vec<String>) + Send)| {
            collect_cell_labels(
                &cells_source(operators),
                &thread_pool,
                argument,
                batch,
                keep,
            )
        };
        let mut timings = BTreeMap::new();
        for (position, stage) in self.stages.iter().enumerate() {
            // Maps and cell steps run in later streams; the rest compute here.
            let timed = !matches!(stage, Stage::Maps(_) | Stage::Cells(..));
            let _timer = StageTimer {
                node: self.stage_nodes.get(position).copied().filter(|_| timed),
                timings: &mut timings,
                started: Instant::now(),
            };
            let cross_cell = match stage {
                Stage::Maps(maps) => {
                    operators.push(Operator::Maps(maps.clone()));
                    continue;
                }
                Stage::Cells(cell_stage, gpu) => {
                    if let Some(join) = joins.remove(&position) {
                        operators.push(Operator::Cells(join));
                        continue;
                    }
                    if let CellStage::Sample(sample) = cell_stage {
                        let positions = match sample.by() {
                            Some(by) => {
                                let batch = BatchColumn {
                                    name: by.to_owned(),
                                    table: tables.cells(&["cell_id", by])?,
                                    store: self.store.clone(),
                                };
                                let mut groups = CellGroups::default();
                                let argument = ("sample", "by", "group");
                                let cells =
                                    labels_pass(&operators, argument, &batch, &mut |labels| {
                                        groups.add(labels);
                                    })?;
                                sample_cells::draw(sample, &cells, Some(&groups))
                            }
                            None => sample_cells::draw(sample, &cells_pass(&operators)?, None),
                        };
                        let take = Take::new(positions, &[]);
                        let step = CellStep::take(take, tables.cells(&[])?, &self.store);
                        operators.push(Operator::Cells(step));
                        continue;
                    }
                    let embeddings = self.embedding_rows(position, &mut members, &statistics)?;
                    // Outlier flags (task 6.22): one pass over the steps below gathers
                    // each flag's values per group, for its limits.
                    let outliers = cell_stage.outliers();
                    let mut limits = Vec::new();
                    if !outliers.is_empty() {
                        let gather = tables.gather_step(&outliers, &embeddings, gpu.as_ref())?;
                        let mut below = operators.clone();
                        below.push(Operator::Cells(gather));
                        let found = outlier::gather(
                            &source(Arc::clone(&readers), &below, BTreeSet::new(), &held_store),
                            &thread_pool,
                            &outliers,
                            &format!("{}/cells.parquet", self.store),
                        )?;
                        limits = outliers
                            .into_iter()
                            .zip(found.into_iter().map(Arc::new))
                            .collect();
                    }
                    operators.push(Operator::Cells(tables.cell_step(
                        cell_stage,
                        &embeddings,
                        gpu.as_ref(),
                        &limits,
                    )?));
                    continue;
                }
                Stage::Features { kind, passes } => {
                    let profiles = kind.profiles();
                    let qc_layers = kind.qc_layers();
                    let mut values = Vec::new();
                    let mut counts = Vec::new();
                    if profiles.is_empty() && qc_layers.is_empty() {
                        // A pass the plan counts that this step does not need (a feature
                        // embedding leaf is read in memory): counted as done.
                        control.add_done(self.grid.n_cells().saturating_mul(u64::from(*passes)));
                    } else {
                        let wanted = profiles
                            .iter()
                            .map(|(layer, cell_id)| {
                                Ok((layer.clone(), tables.cell_of_expression(cell_id, layer)?))
                            })
                            .collect::<Result<Vec<_>, CytoplexError>>()?;
                        let n_features = tables.features()?.len();
                        let found = collect_inputs(
                            &source(
                                Arc::clone(&readers),
                                &operators,
                                pass_layers(&profiles, &qc_layers),
                                &held_store,
                            ),
                            &thread_pool,
                            &wanted,
                            &qc_layers,
                            n_features,
                        )?;
                        counts.extend(qc_layers.into_iter().zip(found.counts));
                        for (profile, found) in profiles.into_iter().zip(found.profiles) {
                            let Some(found) = found else {
                                return Err(CytoplexError::UnknownName {
                                    kind: "cell".to_owned(),
                                    name: profile.1.clone(),
                                    expression: cell_code(&profile.1, &profile.0),
                                    problem:
                                        "an earlier step (a cell filter or take_cells) removed it"
                                            .to_owned(),
                                    suggestions: Box::default(),
                                });
                            };
                            values.push((profile, found));
                        }
                    }
                    let embeddings = self.embedding_rows(position, &mut members, &statistics)?;
                    let features = tables.features()?;
                    if let Some(selection) =
                        kind.apply(features, &values, &counts, &embeddings, &self.store)?
                    {
                        operators.push(Operator::Features(selection));
                    }
                    continue;
                }
                Stage::Neighbors(stage) => {
                    let rows = members.rows(&stage.embedding, &statistics)?;
                    let (cells, values) = if stage.filtered {
                        let kept = cells_pass(&operators)?;
                        let values = rows.take(&kept, "embedding", &stage.params.embedding)?;
                        (Arc::new(kept), values.to_f32())
                    } else {
                        (Arc::clone(&rows.keys), rows.values.to_f32())
                    };
                    let (graph, weights) = thread_pool.install(|| {
                        neighbors::search(
                            &values,
                            rows.width,
                            &stage.params,
                            stage.gpu.as_ref(),
                            &control,
                        )
                        .map(|graph| {
                            let weights = connectivities::connectivities(&graph);
                            (graph, weights)
                        })
                    })?;
                    searched.insert(
                        stage.node,
                        Rows::new(Arc::clone(&cells), rows.width, FloatValues::F32(values)),
                    );
                    let found = NeighborStatistics {
                        cells,
                        distances: graph,
                        connectivities: weights,
                    };
                    statistics
                        .nodes
                        .insert(stage.node, NodeStatistics::Neighbors(Box::new(found)));
                    continue;
                }
                Stage::WeightedNeighbors(stage) => {
                    let params = &stage.params;
                    let first = members.rows(&stage.embeddings[0], &statistics)?;
                    let second = members.rows(&stage.embeddings[1], &statistics)?;
                    let cells = if stage.filtered {
                        Arc::new(cells_pass(&operators)?)
                    } else {
                        Arc::clone(&first.keys)
                    };
                    // The rows as they are, unless a filter or another order needs a copy.
                    let of_cells = |rows: &Rows, name: &str| {
                        (rows.keys != cells)
                            .then(|| rows.take(&cells, "embedding", name))
                            .transpose()
                    };
                    let names = &params.modalities;
                    let first_taken = of_cells(&first, &names[0].embedding)?;
                    let second_taken = of_cells(&second, &names[1].embedding)?;
                    let result = thread_pool.install(|| {
                        weighted_neighbors::weighted_neighbors(
                            [
                                (first_taken.as_ref().unwrap_or(&first.values), first.width),
                                (
                                    second_taken.as_ref().unwrap_or(&second.values),
                                    second.width,
                                ),
                            ],
                            params,
                            &control,
                        )
                    })?;
                    for (name, weights) in params.weight_names().iter().zip(result.weights()) {
                        operators.push(Operator::Values(CellValueColumn::new(
                            name, &cells, weights,
                        )));
                    }
                    let found = WeightedNeighborStatistics { cells, result };
                    statistics.nodes.insert(
                        stage.node,
                        NodeStatistics::WeightedNeighbors(Box::new(found)),
                    );
                    continue;
                }
                Stage::Cluster(stage) => {
                    let graph = members.keyed_graph(&stage.graph, &statistics)?;
                    let old_labels = match &stage.params.restrict_to {
                        Some(restrict_to) => {
                            let column = BatchColumn {
                                name: restrict_to.column.clone(),
                                table: tables.cells(&["cell_id", &restrict_to.column])?,
                                store: self.store.clone(),
                            };
                            let found = OldLabels::read(
                                &cells_source(&operators),
                                &thread_pool,
                                stage.params.method.name(),
                                &column,
                                restrict_to,
                            )?;
                            Some((restrict_to, found))
                        }
                        None => None,
                    };
                    let graph = match &old_labels {
                        Some((_, found)) => {
                            Arc::new(graph.induced(&found.chosen(), &stage.params.graph)?)
                        }
                        None if stage.filtered => {
                            Arc::new(graph.induced(&cells_pass(&operators)?, &stage.params.graph)?)
                        }
                        None => graph,
                    };
                    let weights = graph.weights.to_f32();
                    let cell_graph = CellGraph::new(&graph.indptr, &graph.indices, &weights)?;
                    let clustering =
                        thread_pool.install(|| leiden::run(cell_graph, &stage.params, &control))?;
                    let labels = match old_labels {
                        Some((restrict_to, found)) => {
                            found.relabel(&stage.params, restrict_to, &clustering)?
                        }
                        None => ClusterLabels::new(
                            &stage.params.into,
                            &graph.cells,
                            clustering.labels(),
                            clustering.n_clusters(),
                        )?,
                    };
                    operators.push(Operator::Labels(labels));
                    let found = ClusterStatistics {
                        cells: Arc::clone(&graph.cells),
                        clustering,
                    };
                    statistics
                        .nodes
                        .insert(stage.node, NodeStatistics::Cluster(Box::new(found)));
                    continue;
                }
                Stage::Umap(stage) => {
                    let graph = members.keyed_graph(&stage.graph, &statistics)?;
                    let graph = if stage.filtered {
                        Arc::new(graph.induced(&cells_pass(&operators)?, &stage.params.graph)?)
                    } else {
                        graph
                    };
                    let weights = graph.weights.to_f32();
                    // Checked as clustering checks a graph (a stored one may be anything).
                    CellGraph::new(&graph.indptr, &graph.indices, &weights)?;
                    let connectivity = ConnectivityGraph::from_parts(
                        graph.indptr.clone(),
                        graph.indices.clone(),
                        weights,
                    );
                    let data = self.neighbor_data(&stage.graph, &searched, &graph.cells)?;
                    let layout = thread_pool.install(|| {
                        umap::layout(
                            &connectivity,
                            data.as_ref()
                                .map(|(values, width, metric)| (&values[..], *width, *metric)),
                            &stage.params,
                            &control,
                        )
                    })?;
                    let found = UmapStatistics {
                        cells: Arc::clone(&graph.cells),
                        layout,
                    };
                    statistics
                        .nodes
                        .insert(stage.node, NodeStatistics::Umap(Box::new(found)));
                    continue;
                }
                Stage::Diffmap(stage) => {
                    let graph = members.keyed_graph(&stage.graph, &statistics)?;
                    let graph = if stage.filtered {
                        Arc::new(graph.induced(&cells_pass(&operators)?, &stage.params.graph)?)
                    } else {
                        graph
                    };
                    let (eigenvalues, embedding) = thread_pool.install(|| {
                        let matrix = transitions(&graph, "diffmap")?;
                        let params = &stage.params;
                        diffmap::diffusion_map(&matrix, params.n_components, params.seed, &control)
                    })?;
                    let found = DiffmapStatistics {
                        cells: Arc::clone(&graph.cells),
                        eigenvalues,
                        embedding,
                    };
                    statistics
                        .nodes
                        .insert(stage.node, NodeStatistics::Diffmap(Box::new(found)));
                    continue;
                }
                Stage::Dpt(stage) => {
                    let params = &stage.params;
                    let root = tables.root_cell(&params.root)?;
                    let graph = members.keyed_graph(&stage.graph, &statistics)?;
                    let map = members.rows(&stage.embedding, &statistics)?;
                    // The map's eigenvalues belong to the graph between the cells it was
                    // computed on, whatever a later filter kept.
                    let used = usize::try_from(params.n_components).unwrap_or(usize::MAX);
                    let eigenvalues = thread_pool.install(|| {
                        let own = if graph.cells == map.keys {
                            Arc::clone(&graph)
                        } else {
                            Arc::new(
                                graph
                                    .induced(&map.keys, &params.graph)
                                    .map_err(|_| map_of_other_cells(params))?,
                            )
                        };
                        let matrix = transitions(&own, "dpt")?;
                        let values = map.values.to_f32();
                        diffmap::map_eigenvalues(&matrix, &values, map.width, used, params)
                    })?;
                    let (graph, cells) = if stage.filtered {
                        let kept = cells_pass(&operators)?;
                        let graph = Arc::new(graph.induced(&kept, &params.graph)?);
                        (graph, Arc::new(kept))
                    } else {
                        (Arc::clone(&graph), Arc::clone(&graph.cells))
                    };
                    let Some(root) = cells.iter().position(|&cell| cell == root) else {
                        return Err(root_removed(&params.root));
                    };
                    let values = map.take(&cells, "embedding", &params.embedding)?.to_f32();
                    let pseudotime = Arc::new(diffmap::pseudotime(
                        &values,
                        map.width,
                        &eigenvalues,
                        (&graph.indptr, &graph.indices),
                        root,
                    ));
                    operators.push(Operator::Values(CellValueColumn::new(
                        &params.into,
                        &cells,
                        &pseudotime,
                    )));
                    let found = DptStatistics { cells, pseudotime };
                    statistics
                        .nodes
                        .insert(stage.node, NodeStatistics::Dpt(Box::new(found)));
                    continue;
                }
                Stage::Embedding(stage) => {
                    let cells: Vec<u64> = if stage.filtered {
                        cells_pass(&operators)?
                    } else {
                        (0..self.grid.n_cells()).collect()
                    };
                    let n_rows = stage.params.n_rows();
                    if cells.len() as u64 != n_rows {
                        return Err(CytoplexError::InvalidArgument {
                            function: "with_embedding".to_owned(),
                            parameter: "values".to_owned(),
                            value: format!("{n_rows} rows"),
                            problem: format!(
                                "{} cells reach the step when the plan runs",
                                cells.len()
                            ),
                            accepted: "one row per cell of the plan, in its cell_ids() order"
                                .to_owned(),
                        });
                    }
                    let found = GivenEmbedding {
                        cells: Arc::new(cells),
                        width: usize::try_from(stage.params.width()).unwrap_or(usize::MAX),
                        values: Arc::clone(stage.params.values()),
                    };
                    statistics
                        .nodes
                        .insert(stage.node, NodeStatistics::WithEmbedding(Box::new(found)));
                    continue;
                }
                Stage::Metacells(stage) => {
                    let rows = members.rows(&stage.embedding, &statistics)?;
                    let (cells, values) = if stage.filtered {
                        let kept = cells_pass(&operators)?;
                        let values = rows.take(&kept, "embedding", &stage.params.embedding)?;
                        (Arc::new(kept), values)
                    } else {
                        (Arc::clone(&rows.keys), rows.values.clone())
                    };
                    let values: Vec<f64> = match values {
                        FloatValues::F32(values) => values.into_iter().map(f64::from).collect(),
                        FloatValues::F64(values) => values,
                    };
                    let grouping = thread_pool.install(|| {
                        metacells::group(&values, rows.width, &stage.params, &control)
                    })?;
                    let n_metacells = u32::try_from(grouping.n_metacells()).unwrap_or(u32::MAX);
                    operators.push(Operator::Labels(ClusterLabels::new(
                        &stage.params.into,
                        &cells,
                        grouping.labels(),
                        n_metacells,
                    )?));
                    let found = MetacellStatistics { cells, grouping };
                    statistics
                        .nodes
                        .insert(stage.node, NodeStatistics::Metacells(Box::new(found)));
                    continue;
                }
                Stage::Tsne(stage) => {
                    let rows = members.rows(&stage.embedding, &statistics)?;
                    let (cells, values) = if stage.filtered {
                        let kept = cells_pass(&operators)?;
                        let values = rows.take(&kept, "embedding", &stage.params.embedding)?;
                        (Arc::new(kept), values.to_f32())
                    } else {
                        (Arc::clone(&rows.keys), rows.values.to_f32())
                    };
                    let layout = thread_pool
                        .install(|| tsne::layout(&values, rows.width, &stage.params, &control))?;
                    let found = TsneStatistics {
                        cells,
                        n_components: usize::try_from(stage.params.n_components).unwrap_or(2),
                        layout,
                    };
                    statistics
                        .nodes
                        .insert(stage.node, NodeStatistics::Tsne(Box::new(found)));
                    continue;
                }
                Stage::Harmony(stage) => {
                    let rows = members.rows(&stage.embedding, &statistics)?;
                    let batch = BatchColumn {
                        name: stage.params.key.clone(),
                        table: tables.cells(&["cell_id", &stage.params.key])?,
                        store: self.store.clone(),
                    };
                    let mut labels = Vec::new();
                    let argument = ("harmony_integrate", "key", "batch");
                    let cells = labels_pass(&operators, argument, &batch, &mut |found| {
                        labels.extend(found);
                    })?;
                    let values = rows.take(&cells, "embedding", &stage.params.embedding)?;
                    let values = match values {
                        FloatValues::F32(values) => values,
                        // harmonypy's core works in float32.
                        #[allow(clippy::cast_possible_truncation)]
                        FloatValues::F64(values) => {
                            values.into_iter().map(|value| value as f32).collect()
                        }
                    };
                    let result = thread_pool.install(|| {
                        harmony::harmony(&values, rows.width, &labels, &stage.params, &control)
                    })?;
                    let found = HarmonyStatistics {
                        cells: Arc::new(cells),
                        result,
                    };
                    statistics
                        .nodes
                        .insert(stage.node, NodeStatistics::Harmony(Box::new(found)));
                    continue;
                }
                Stage::CrossCell(cross_cell) => cross_cell,
            };
            let n_features = usize::try_from(tables.n_features()).unwrap_or(usize::MAX);
            let mut columns = cross_cell.cell_columns();
            let cells = if columns.is_empty() {
                None
            } else {
                columns.push("cell_id");
                Some(tables.cells(&columns)?)
            };
            // The features a `pca` or `velocity` over a feature set uses, among the features
            // present here (as a QC metric's feature set, task 6.14).
            let feature_set = match cross_cell.feature_set() {
                Some(features) => Some(FeatureSet::evaluate(
                    tables.features()?.table(),
                    features,
                    &format!("{}/features.parquet", self.store),
                )?),
                None => None,
            };
            let mut accumulator = match &cross_cell.kind {
                // Its model covers the features that reach it (issue #38).
                CrossCellKind::CellTypes { layer, params } => {
                    let clusters = params.clusters.as_ref().zip(cells);
                    let clusters = clusters.map(|(name, table)| BatchColumn {
                        name: name.clone(),
                        table,
                        store: self.store.clone(),
                    });
                    let ids = tables.features()?.ids(&self.store)?;
                    Accumulator::Votes(Box::new(Votes::new(layer, params, &ids, clusters)?))
                }
                // Its reference is projected onto by the features that reach it (issue #88).
                CrossCellKind::Transfer { layer, params } => {
                    let ids = tables.features()?.ids(&self.store)?;
                    let transfer = thread_pool
                        .install(|| TransferAccumulator::new(layer, params, &ids, &control))?;
                    Accumulator::Transfer(Box::new(transfer))
                }
                _ => cross_cell.accumulator(
                    n_features,
                    cells,
                    &self.store,
                    feature_set.as_ref().map(FeatureSet::mask),
                ),
            };
            if let Accumulator::Ambient(ambient) = &mut accumulator {
                // The profile of the features that reach it (issue #39).
                ambient.set_features(&tables.features()?.ids(&self.store)?)?;
            }
            if let Accumulator::Dsb(dsb) = &mut accumulator {
                // The background of the features that reach it (issue #61).
                dsb.set_features(&tables.features()?.ids(&self.store)?)?;
            }
            let input = cross_cell.input_layers();
            // The input read once and held for every pass (task 5.12), if the physical
            // plan holds it; dropped when the passes end.
            let held = if self.held.contains(&cross_cell.node) {
                Some(HeldInput::read(
                    &source(Arc::clone(&readers), &operators, input.clone(), &held_store),
                    &thread_pool,
                    cross_cell.input_layer(),
                    &accumulator,
                )?)
            } else {
                None
            };
            // A layer almost without zeros is read as differences from each feature's most
            // frequent value (issue #29), the same one whether it is held or streamed.
            let baseline = match &held {
                Some(held) => held.baseline().cloned(),
                None if accumulator.takes_baseline() => stream_baseline(
                    source(Arc::clone(&readers), &operators, input.clone(), &held_store),
                    &thread_pool,
                    cross_cell.input_layer(),
                    &accumulator,
                )?,
                None => None,
            };
            if let Some(baseline) = baseline {
                accumulator.set_baseline(baseline);
            }
            // Pca's dense steps run on a few threads of their own (task 5.15, issue #29).
            let dense_pool = match &cross_cell.kind {
                CrossCellKind::Pca { .. } => {
                    pca_dense::dense_pool(thread_pool.current_num_threads())?
                }
                _ => None,
            };
            let end_pool = dense_pool.as_ref().unwrap_or(&thread_pool);
            for pass in 0..cross_cell.passes {
                if accumulator.skips(pass) {
                    // Nothing left to compute (pca's basis stopped growing): counted as done.
                    control.add_done(self.grid.n_cells());
                    continue;
                }
                // A tree in block order over the store's cell blocks (task 5.6, R11),
                // over the held blocks or streamed from the store: the same bits.
                let reduced = match &held {
                    Some(held) => {
                        let reduced = held.reduce_pass(
                            &thread_pool,
                            &accumulator,
                            pass,
                            self.blocks_in_flight,
                            &control,
                        )?;
                        // A pass over every cell, as a streamed one counts it.
                        control.add_done(self.grid.n_cells());
                        reduced
                    }
                    None => reduce_pass(
                        &source(Arc::clone(&readers), &operators, input.clone(), &held_store),
                        &thread_pool,
                        cross_cell.input_layer(),
                        &accumulator,
                        pass,
                    )?,
                };
                end_pool.install(|| accumulator.end_pass(pass, reduced))?;
            }
            drop(held);
            if let Accumulator::Rows(rows) = accumulator {
                // Scrublet runs its search on the run's pool (task 6.12).
                let (found, columns) = thread_pool.install(|| rows.finish(&control))?;
                statistics
                    .nodes
                    .insert(cross_cell.node, NodeStatistics::Scrublet(Box::new(found)));
                operators.push(Operator::Doublets(columns));
                continue;
            }
            if let Accumulator::Votes(votes) = accumulator {
                let (found, columns) = votes.finish()?;
                statistics
                    .nodes
                    .insert(cross_cell.node, NodeStatistics::CellTypes(Box::new(found)));
                operators.push(Operator::CellTypes(columns));
                continue;
            }
            if let Accumulator::Transfer(transfer) = accumulator {
                let (found, columns, warning) =
                    thread_pool.install(|| transfer.finish(&control))?;
                if let Some(warning) = warning {
                    control.warn(warning);
                }
                statistics.nodes.insert(
                    cross_cell.node,
                    NodeStatistics::TransferLabels(Box::new(found)),
                );
                operators.extend(columns);
                continue;
            }
            if let Accumulator::NeighborMoments(moments) = accumulator {
                let CrossCellKind::Moments { graph, .. } = &cross_cell.kind else {
                    unreachable!("the accumulator comes from CrossCellStage::accumulator")
                };
                let graph = members.keyed_graph(graph, &statistics)?;
                operators.push(Operator::Moments(moments.finish(&graph)?));
                continue;
            }
            if let Accumulator::Velocity(velocity) = accumulator {
                let (found, velocities) = velocity.finish();
                // In the feature table later steps read, as `highly_variable_genes`' columns.
                (tables.features()?).set_columns(&found.columns, &self.store)?;
                statistics
                    .nodes
                    .insert(cross_cell.node, NodeStatistics::Velocity(Box::new(found)));
                operators.push(Operator::Velocity(velocities));
                continue;
            }
            if let Accumulator::Ambient(ambient) = accumulator {
                let (found, warnings, corrected) = ambient.finish();
                for warning in warnings {
                    control.warn(warning);
                }
                statistics
                    .nodes
                    .insert(cross_cell.node, NodeStatistics::Ambient(Box::new(found)));
                operators.push(Operator::Ambient(corrected));
                continue;
            }
            if let Accumulator::Dsb(dsb) = accumulator {
                let (found, warning, normalized) = dsb.finish()?;
                if let Some(warning) = warning {
                    control.warn(warning);
                }
                statistics
                    .nodes
                    .insert(cross_cell.node, NodeStatistics::Dsb(Box::new(found)));
                operators.push(Operator::Dsb(normalized));
                continue;
            }
            if let (Accumulator::Sums(sums), CrossCellKind::GeneScores { layer, scores }) =
                (&accumulator, &cross_cell.kind)
            {
                // Its genes are found among the features that reach it (issue #37).
                let ids = tables.features()?.ids(&self.store)?;
                let (found, columns) = sums.finish(layer, scores, &ids)?;
                statistics
                    .nodes
                    .insert(cross_cell.node, NodeStatistics::GeneScores(Box::new(found)));
                operators.push(Operator::GeneScores(columns));
                continue;
            }
            let (mut node_statistics, apply) = cross_cell.finish(accumulator);
            if let NodeStatistics::Pca(pca) = &mut node_statistics {
                // The features its loadings' rows are (task 5.11).
                pca.features = Arc::new(tables.feature_positions());
                if let Some(warning) = pca.warning(cross_cell.input_layer()) {
                    control.warn(warning);
                }
            }
            if let (
                NodeStatistics::HighlyVariableGenes(hvg),
                CrossCellKind::HighlyVariableGenes { n_top_genes, .. },
            ) = (&mut node_statistics, &cross_cell.kind)
            {
                // The feature columns (task 6.3), in the feature table later steps read.
                let features = tables.features()?;
                let ids = features.ids(&self.store)?;
                hvg.columns = hvg::columns(hvg, *n_top_genes, &ids)?;
                features.set_columns(&hvg.columns, &self.store)?;
            }
            statistics.nodes.insert(cross_cell.node, node_statistics);
            operators.extend(apply);
        }

        // The output's stream reads the store only for the layers it outputs or a cell
        // step reads; without any, it streams the cells' rows through the cell steps
        // alone, with nothing to map.
        let reads_layers =
            !self.output_layers.is_empty() || operators.iter().any(Operator::columns_need_layers);
        let readers = if reads_layers {
            readers
        } else {
            operators.retain(|operator| !operator.reads_layers());
            Arc::new(Vec::new())
        };
        let mut stream = BlockStream::start(
            source(readers, &operators, self.output_layers.clone(), &held_store),
            thread_pool,
            statistics,
            tables.into_features(),
        )?;
        stream.set_timings(timings);
        Ok(stream)
    }
}

/// Adds the seconds from its creation to its drop to `timings[node]` (task 8.5): a
/// stage's time, however the loop body leaves it (`continue`, `?`).
struct StageTimer<'a> {
    node: Option<u64>,
    timings: &'a mut BTreeMap<u64, f64>,
    started: Instant,
}

impl Drop for StageTimer<'_> {
    fn drop(&mut self) {
        if let Some(node) = self.node {
            *self.timings.entry(node).or_default() += self.started.elapsed().as_secs_f64();
        }
    }
}

/// The device a run of the chain below optimized node `top` computes on, as `explain`
/// names it: the GPU of a step placed on one, else `cpu` (task 9.1; `provenance.json`).
fn run_device(
    nodes: &[cytoplex_plan::OptimizedNode],
    executions: &[cytoplex_plan::Execution],
    top: usize,
) -> &'static str {
    let mut next = Some(top);
    let mut device = cytoplex_plan::Device::Cpu;
    while let Some(index) = next {
        if let Some(gpu) = executions[index].device().filter(|device| device.is_gpu()) {
            device = gpu;
        }
        next = nodes[index].input();
    }
    device.name()
}

/// Where the chain below optimized node `top` of `plan` runs, for `provenance.json`'s
/// `devices` (task 9.9): the device asked for and the devices found, as
/// `explain(format="json")`'s `optimized.device` gives them, and each plan node's
/// device and note, as its optimized node's entry gives them, keyed `n<ID>` in ID
/// order (every logical node a fused pass came from gets the pass's placement), the IDs
/// raised by `id_offset` to the recorded plan's. Nothing in it depends on the thread count.
fn run_devices(plan: &PhysicalPlan, top: usize, id_offset: u64) -> serde_json::Value {
    let nodes = plan.optimized().nodes();
    let executions = plan.executions();
    let mut placed = BTreeMap::new();
    let mut next = Some(top);
    while let Some(index) = next {
        let placement = executions[index].placement();
        for id in nodes[index].origin() {
            placed.insert(id.0 + id_offset, placement);
        }
        next = nodes[index].input();
    }
    let steps: serde_json::Map<String, serde_json::Value> = placed
        .into_iter()
        .map(|(id, placement)| {
            (
                format!("n{id}"),
                serde_json::json!({
                    "device": placement.name(),
                    "device_note": placement.note(),
                }),
            )
        })
        .collect();
    serde_json::json!({
        "requested": plan.device_request().name(),
        "found": plan.options().devices.to_string(),
        "nodes": steps,
    })
}

/// The GPU kernels of a pipeline's nodes (task 9.2), one client per device, opened
/// when the first node placed on it is lowered.
#[derive(Debug, Default)]
struct GpuKernels {
    opened: Vec<DeviceKernels>,
}

impl GpuKernels {
    /// The kernels `node` runs on when placed on `device`: `None` on the CPU.
    ///
    /// # Errors
    /// - `CP-E501` if `node` is placed on a GPU but is not a step this executor runs
    ///   there (only the per-cell maps, `normalize_total` and `log1p`, and the cell
    ///   steps whose leaves are QC metrics and table columns, task 9.10, `pca` and
    ///   exact `neighbors`, task 9.8, have GPU kernels; the kernel table and this check
    ///   move together).
    /// - `CP-E505` if the device's runtime does not start.
    fn for_node(
        &mut self,
        node: &cytoplex_plan::OptimizedNode,
        device: Option<cytoplex_plan::Device>,
    ) -> Result<Option<DeviceKernels>, CytoplexError> {
        let Some(device) = device.filter(|device| device.is_gpu()) else {
            return Ok(None);
        };
        let runs_on_gpu = match node.operation() {
            Operation::Fused { .. } => true,
            Operation::Node(plan) => match &**plan {
                Plan::MapElementwise(_) => true,
                // Task 9.10: a cell step whose leaves are QC metrics and table columns.
                Plan::Filter(filter) => match filter.params().predicate() {
                    Predicate::Cells(predicate) => qc_leaves_only(predicate.node()),
                    Predicate::Features(_) => false,
                },
                Plan::WithColumns(with_columns) => match with_columns.params().columns() {
                    Columns::Cells(columns) => {
                        columns.iter().all(|(_, expr)| qc_leaves_only(expr.node()))
                    }
                    Columns::Features(_) => false,
                },
                // Task 9.8: `pca`'s products and exact neighbours' candidates.
                Plan::CrossCell(node) => matches!(node.params().op(), CrossCellOp::Pca { .. }),
                Plan::Neighbors(node) => node.params().search == NeighborSearch::Exact,
                _ => false,
            },
            Operation::Scan { .. } => false,
        };
        let operation = node_operation(node);
        if !runs_on_gpu {
            return Err(CytoplexError::MissingKernel {
                operation: operation.to_owned(),
                device: device.name().to_owned(),
            });
        }
        if let Some(kernels) = self
            .opened
            .iter()
            .find(|kernels| kernels.device() == device)
        {
            return Ok(Some(kernels.clone()));
        }
        let kernels = DeviceKernels::open(device, operation)?;
        self.opened.push(kernels.clone());
        Ok(Some(kernels))
    }
}

/// Whether every leaf of the tree under `root` other than a table column is a QC metric
/// (task 9.10: a cell step the GPU runs, its QC leaves through the row-sum and nnz
/// kernels).
fn qc_leaves_only(root: &Arc<ExprNode>) -> bool {
    Prepared::new(root)
        .leaves
        .iter()
        .all(|leaf| matches!(leaf, Source::Qc { .. }))
}

/// The plan method of an optimized node, as `CP-E501` names it: its logical node's, a
/// fused pass's first map's, `scan`.
fn node_operation(node: &cytoplex_plan::OptimizedNode) -> &'static str {
    match node.operation() {
        Operation::Scan { .. } => "scan",
        Operation::Fused { maps, .. } => maps
            .first()
            .map_or("normalize_total", cytoplex_plan::LogicalNode::method),
        Operation::Node(plan) => plan.node().method(),
    }
}

/// The stage of logical node `index` (with the plan's statistics `passes`), `None`
/// for one with no work at run time, or `CP-E601` for one the executor does not run
/// yet.
fn lower_node(
    plan: &Plan,
    index: usize,
    passes: u32,
    gpu: Option<DeviceKernels>,
) -> Result<Option<Stage>, CytoplexError> {
    match plan {
        Plan::WithDefaultLayer(_) | Plan::OnDevice(_) => Ok(None),
        Plan::MapElementwise(node) => {
            let maps = vec![node.params().clone()];
            if starts_with_median(&maps) {
                let kind = CrossCellKind::MedianNormalize {
                    maps,
                    keep: None,
                    gpu,
                };
                return Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))));
            }
            Ok(Some(Stage::Maps(
                ElementwiseMaps::new(maps, None).on_gpu(gpu),
            )))
        }
        Plan::CrossCell(node) => match node.params().op() {
            CrossCellOp::HighlyVariableGenes {
                layer,
                flavor,
                n_top_genes,
                batch_key,
                residuals,
            } => {
                let kind = CrossCellKind::HighlyVariableGenes {
                    layer: layer.clone(),
                    flavor: *flavor,
                    n_top_genes: *n_top_genes,
                    batch_key: batch_key.clone(),
                    residuals: *residuals,
                };
                Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))))
            }
            CrossCellOp::Scale {
                layer,
                into,
                zero_center,
                max_value,
            } => {
                let kind = CrossCellKind::Scale {
                    layer: layer.clone(),
                    into: into.clone(),
                    zero_center: *zero_center,
                    max_value: *max_value,
                };
                Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))))
            }
            CrossCellOp::NormalizePearsonResiduals {
                layer,
                into,
                residuals,
            } => {
                let kind = CrossCellKind::Pearson {
                    layer: layer.clone(),
                    into: into.clone(),
                    residuals: *residuals,
                };
                Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))))
            }
            CrossCellOp::RegressOut {
                layer,
                into,
                regressors,
            } => {
                let kind = CrossCellKind::RegressOut {
                    layer: layer.clone(),
                    into: into.clone(),
                    regressors: regressors.clone(),
                };
                Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))))
            }
            CrossCellOp::Tfidf {
                layer,
                into,
                weights,
            } => {
                let kind = CrossCellKind::Tfidf {
                    layer: layer.clone(),
                    into: into.clone(),
                    weights: *weights,
                };
                Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))))
            }
            CrossCellOp::NormalizeClr { layer, into, per } => {
                let kind = CrossCellKind::Clr {
                    layer: layer.clone(),
                    into: into.clone(),
                    per: *per,
                };
                Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))))
            }
            CrossCellOp::NormalizeDsb {
                layer,
                into,
                params,
            } => {
                let kind = CrossCellKind::Dsb {
                    layer: layer.clone(),
                    into: into.clone(),
                    params: params.clone(),
                };
                Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))))
            }
            CrossCellOp::DownsampleCounts {
                layer,
                into,
                target,
                seed,
            } => {
                let kind = CrossCellKind::Downsample {
                    layer: layer.clone(),
                    into: into.clone(),
                    target: *target,
                    seed: *seed,
                };
                Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))))
            }
            CrossCellOp::Lsi {
                layer,
                n_components,
                seed,
                output,
                ..
            } => {
                let kind = CrossCellKind::Pca {
                    layer: layer.clone(),
                    n_components: *n_components,
                    seed: *seed,
                    features: None,
                    gpu: None,
                    lsi: Some(*output),
                };
                Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))))
            }
            CrossCellOp::Pca {
                layer,
                n_components,
                seed,
                features,
                ..
            } => {
                let kind = CrossCellKind::Pca {
                    layer: layer.clone(),
                    n_components: *n_components,
                    seed: *seed,
                    features: features.clone(),
                    gpu,
                    lsi: None,
                };
                Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))))
            }
            CrossCellOp::Scrublet { layer, params } => {
                let kind = CrossCellKind::Scrublet {
                    layer: layer.clone(),
                    params: params.clone(),
                };
                Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))))
            }
            CrossCellOp::RemoveAmbient {
                layer,
                into,
                params,
            } => {
                let kind = CrossCellKind::Ambient {
                    layer: layer.clone(),
                    into: into.clone(),
                    params: params.clone(),
                };
                Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))))
            }
            CrossCellOp::VelocityMoments { params } => {
                let kind = CrossCellKind::Moments {
                    params: params.clone(),
                    // Resolved by `resolve_members`.
                    graph: GraphSource::Stored {
                        name: params.graph.clone(),
                    },
                };
                Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))))
            }
            CrossCellOp::Velocity { params } => {
                let kind = CrossCellKind::Velocity {
                    params: params.clone(),
                };
                Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))))
            }
            CrossCellOp::ScoreGenes { layer, params } => {
                let kind = CrossCellKind::GeneScores {
                    layer: layer.clone(),
                    scores: GeneScores::Genes(params.clone()),
                };
                Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))))
            }
            CrossCellOp::AnnotateCellTypes { layer, params } => {
                let kind = CrossCellKind::CellTypes {
                    layer: layer.clone(),
                    params: params.clone(),
                };
                Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))))
            }
            CrossCellOp::TransferLabels { layer, params } => {
                let kind = CrossCellKind::Transfer {
                    layer: layer.clone(),
                    params: params.clone(),
                };
                Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))))
            }
            CrossCellOp::ScoreGeneSets { layer, params } => {
                let kind = CrossCellKind::GeneScores {
                    layer: layer.clone(),
                    scores: GeneScores::Sets(params.clone()),
                };
                Ok(Some(Stage::CrossCell(CrossCellStage::new(
                    index, passes, kind,
                ))))
            }
        },
        // Their sources are resolved by `resolve_members`.
        Plan::Neighbors(node) => Ok(Some(Stage::Neighbors(NeighborStage {
            node: index,
            params: node.params().clone(),
            embedding: EmbeddingSource::Pca { node: usize::MAX },
            filtered: false,
            gpu,
        }))),
        Plan::WeightedNeighbors(node) => {
            Ok(Some(Stage::WeightedNeighbors(WeightedNeighborStage {
                node: index,
                params: node.params().clone(),
                embeddings: [
                    EmbeddingSource::Pca { node: usize::MAX },
                    EmbeddingSource::Pca { node: usize::MAX },
                ],
                filtered: false,
            })))
        }
        Plan::Cluster(node) => Ok(Some(Stage::Cluster(ClusterStage {
            node: index,
            params: node.params().clone(),
            graph: GraphSource::Stored {
                name: node.params().graph.clone(),
            },
            filtered: false,
        }))),
        Plan::Umap(node) => Ok(Some(Stage::Umap(UmapStage {
            node: index,
            params: node.params().clone(),
            graph: GraphSource::Stored {
                name: node.params().graph.clone(),
            },
            filtered: false,
        }))),
        Plan::Diffmap(node) => Ok(Some(Stage::Diffmap(DiffmapStage {
            node: index,
            params: node.params().clone(),
            graph: GraphSource::Stored {
                name: node.params().graph.clone(),
            },
            filtered: false,
        }))),
        Plan::Dpt(node) => Ok(Some(Stage::Dpt(DptStage {
            node: index,
            params: node.params().clone(),
            graph: GraphSource::Stored {
                name: node.params().graph.clone(),
            },
            embedding: EmbeddingSource::Diffmap { node: usize::MAX },
            filtered: false,
        }))),
        Plan::Metacells(node) => Ok(Some(Stage::Metacells(MetacellStage {
            node: index,
            params: node.params().clone(),
            embedding: EmbeddingSource::Pca { node: usize::MAX },
            filtered: false,
        }))),
        Plan::Tsne(node) => Ok(Some(Stage::Tsne(TsneStage {
            node: index,
            params: node.params().clone(),
            embedding: EmbeddingSource::Pca { node: usize::MAX },
            filtered: false,
        }))),
        Plan::HarmonyIntegrate(node) => Ok(Some(Stage::Harmony(HarmonyStage {
            node: index,
            params: node.params().clone(),
            embedding: EmbeddingSource::Pca { node: usize::MAX },
        }))),
        Plan::WithEmbedding(node) => Ok(Some(Stage::Embedding(EmbeddingStage {
            node: index,
            params: node.params().clone(),
            filtered: false,
        }))),
        Plan::Filter(node) => Ok(Some(match node.params().predicate() {
            Predicate::Cells(predicate) => {
                Stage::Cells(CellStage::Filter(Prepared::new(predicate.node())), gpu)
            }
            Predicate::Features(predicate) => Stage::Features {
                kind: FeatureStepKind::Filter(Prepared::new(predicate.node())),
                passes,
            },
        })),
        Plan::SelectFeatures(node) => Ok(Some(Stage::Features {
            kind: FeatureStepKind::Select(node.params().feature_ids().to_vec()),
            passes,
        })),
        Plan::TakeCells(node) => Ok(Some(Stage::Cells(
            CellStage::Take(node.params().cell_ids().to_vec()),
            None,
        ))),
        Plan::SampleCells(node) => Ok(Some(Stage::Cells(
            CellStage::Sample(node.params().clone()),
            None,
        ))),
        Plan::JoinTable(node) => {
            let join = node.params().clone();
            Ok(Some(match join.axis() {
                Axis::Cells => Stage::Cells(CellStage::Join(join), None),
                Axis::Features => Stage::Features {
                    kind: FeatureStepKind::Join(join),
                    passes,
                },
            }))
        }
        Plan::WithColumns(node) => {
            let schema = plan.output_schema();
            let dtype = |axis: Axis, name: &str| {
                schema
                    .column(axis, name)
                    .map(|column| column.dtype)
                    .ok_or_else(|| CytoplexError::InvalidArgument {
                        function: "Pipeline::new".to_owned(),
                        parameter: "plan".to_owned(),
                        value: name.to_owned(),
                        problem: "a computed column is not in its node's output schema".to_owned(),
                        accepted: "a plan built by cytoplex".to_owned(),
                    })
            };
            Ok(Some(match node.params().columns() {
                Columns::Cells(columns) => Stage::Cells(
                    CellStage::Columns(
                        columns
                            .iter()
                            .map(|(name, expr)| {
                                Ok((
                                    name.clone(),
                                    Prepared::new(expr.node()),
                                    dtype(Axis::Cells, name)?,
                                ))
                            })
                            .collect::<Result<_, CytoplexError>>()?,
                    ),
                    gpu,
                ),
                Columns::Features(columns) => Stage::Features {
                    kind: FeatureStepKind::Columns(
                        columns
                            .iter()
                            .map(|(name, expr)| {
                                Ok((
                                    name.clone(),
                                    Prepared::new(expr.node()),
                                    dtype(Axis::Features, name)?,
                                ))
                            })
                            .collect::<Result<_, CytoplexError>>()?,
                    ),
                    passes,
                },
            }))
        }
        // A sink is lowered by `Pipeline::new` (`SinkSpec`); a scan is the arena's
        // `Operation::Scan`.
        Plan::Scan(_) | Plan::Sink(_) => Ok(None),
    }
}

/// Every leaf of a cell step is one the stream computes (table columns, a feature's
/// values, a QC metric of a named layer, an embedding component), and every leaf of a
/// feature step one the run computes (table columns, a cell's profile or a per-feature QC
/// metric in a named layer,
/// a feature embedding component). A resolved plan holds nothing else (R6), so another
/// leaf means a plan not built by cytoplex: `CP-E215`.
fn check_leaves(stages: &[Stage]) -> Result<(), CytoplexError> {
    for stage in stages {
        let (prepared, cells, method): (Vec<&Prepared>, bool, &str) = match stage {
            Stage::Cells(CellStage::Filter(prepared), _) => (vec![prepared], true, "filter_cells"),
            Stage::Cells(CellStage::Columns(columns), _) => (
                columns.iter().map(|(_, prepared, _)| prepared).collect(),
                true,
                "with_cells",
            ),
            Stage::Features { kind, .. } => (kind.prepared(), false, "a feature step"),
            _ => continue,
        };
        for leaf in prepared
            .iter()
            .flat_map(|prepared| prepared.nested_leaves())
        {
            let leaf = &leaf;
            let supported = match leaf {
                Source::Embedding { .. } => true,
                Source::Outlier(_) => cells,
                Source::FeatureValues { layer, .. } | Source::Qc { layer, .. } => {
                    cells && layer.is_some() && is_block_leaf(leaf)
                }
                Source::CellValues { layer, .. } | Source::FeatureQc { layer, .. } => {
                    !cells && layer.is_some()
                }
                _ => false,
            };
            if !supported {
                return Err(CytoplexError::InvalidArgument {
                    function: "Pipeline::new".to_owned(),
                    parameter: "plan".to_owned(),
                    value: format!("{leaf:?}"),
                    problem: format!("an unresolved leaf in {method}"),
                    accepted: "a plan built by cytoplex (names resolved, R6)".to_owned(),
                });
            }
        }
    }
    Ok(())
}

/// Replace every `.recompute()` leaf of the cell and feature steps by the expression that
/// computed the column ([`Recipes`]).
fn substitute_recipes(
    stages: &mut [Stage],
    recipes: &mut Recipes<'_>,
) -> Result<(), CytoplexError> {
    let mut substitute = |prepared: &mut Prepared, axis: Axis| -> Result<(), CytoplexError> {
        // `nested_leaves`: a `.recompute()` inside an outlier's input is one too (6.22).
        if prepared
            .nested_leaves()
            .iter()
            .any(|leaf| matches!(leaf, Source::Recompute { .. }))
        {
            *prepared = Prepared::new(&recipes.substitute(&prepared.node, axis)?);
        }
        Ok(())
    };
    for stage in stages {
        match stage {
            Stage::Cells(CellStage::Filter(prepared), _) => substitute(prepared, Axis::Cells)?,
            Stage::Cells(CellStage::Columns(columns), _) => {
                for (_, prepared, _) in columns {
                    substitute(prepared, Axis::Cells)?;
                }
            }
            Stage::Features { kind, .. } => {
                for prepared in kind.prepared_mut() {
                    substitute(prepared, Axis::Features)?;
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// The Python code of the values of the cell `id` in `layer`, for messages.
fn cell_code(id: &str, layer: &str) -> String {
    FeatureExpr::cell_values(Some(layer.to_owned()), id.to_owned()).to_string()
}

/// The cell and feature tables of a run, read when a step first needs them (the cell
/// table only the columns the steps read), and the features present at the step being
/// lowered.
struct RunTables {
    store: String,
    source: AtlasSource,
    n_cells: u64,
    n_features: u64,
    /// The cell columns read so far; steps lowered earlier keep the frame they got.
    cells: Option<Arc<DataFrame>>,
    features: Option<Features>,
}

impl RunTables {
    fn new(store: &str, source: &AtlasSource, n_cells: u64, n_features: u64) -> Self {
        Self {
            store: store.to_owned(),
            source: source.clone(),
            n_cells,
            n_features,
            cells: None,
            features: None,
        }
    }

    /// The number of features present.
    fn n_features(&self) -> u64 {
        self.features
            .as_ref()
            .map_or(self.n_features, |features| features.len() as u64)
    }

    /// The cell table with at least its columns `names`, reading those not read yet
    /// (issue 18: never the whole table). A name the store's table does not have (a
    /// column a step computes) is left out; without names nothing is read.
    fn cells(&mut self, names: &[&str]) -> Result<Arc<DataFrame>, CytoplexError> {
        let known = match &self.cells {
            Some(cells) => Arc::clone(cells),
            None => {
                let rows = usize::try_from(self.n_cells).unwrap_or(usize::MAX);
                Arc::new(DataFrame::empty_with_height(rows))
            }
        };
        let missing: Vec<&str> = names
            .iter()
            .copied()
            .filter(|name| known.column(name).is_err())
            .collect();
        if missing.is_empty() {
            return Ok(known);
        }
        let read = self
            .source
            .table_columns(TableAxis::Cells, &missing, self.n_cells)?;
        let cells = known
            .hstack(read.columns())
            .map(Arc::new)
            .map_err(|error| CytoplexError::CorruptTable {
                path: format!("{}/cells.parquet", self.store),
                problem: error.to_string(),
            })?;
        self.cells = Some(Arc::clone(&cells));
        Ok(cells)
    }

    fn features(&mut self) -> Result<&mut Features, CytoplexError> {
        if self.features.is_none() {
            self.features = Some(Features::read(&self.source)?);
        }
        match self.features.as_mut() {
            Some(features) => Ok(features),
            None => unreachable!("set above"),
        }
    }

    fn into_features(self) -> Option<Features> {
        self.features
    }

    /// The store positions of the features present, in their order.
    fn feature_positions(&self) -> Vec<u64> {
        match &self.features {
            Some(features) => features.positions().to_vec(),
            None => (0..self.n_features).collect(),
        }
    }

    /// The store positions of the cells `ids`, in their order; `CP-E210` for an ID
    /// the store does not have (`expression` names the step).
    fn cell_positions(
        &mut self,
        ids: &[String],
        expression: &str,
    ) -> Result<Vec<u64>, CytoplexError> {
        let cells = self.cells(&["cell_id"])?;
        let column = cells
            .column("cell_id")
            .and_then(|column| column.str().cloned())
            .map_err(|error| CytoplexError::CorruptTable {
                path: format!("{}/cells.parquet", self.store),
                problem: error.to_string(),
            })?;
        let wanted: std::collections::HashMap<&str, usize> = ids
            .iter()
            .enumerate()
            .map(|(order, id)| (id.as_str(), order))
            .collect();
        let mut positions = vec![None; ids.len()];
        for (position, id) in column.iter().enumerate() {
            if let Some(order) = id.and_then(|id| wanted.get(id)) {
                positions[*order] = Some(position as u64);
            }
        }
        positions
            .into_iter()
            .zip(ids)
            .map(|(position, id)| {
                position.ok_or_else(|| CytoplexError::UnknownName {
                    kind: "cell".to_owned(),
                    name: id.clone(),
                    expression: expression.to_owned(),
                    problem: "the store has no cell with this ID".to_owned(),
                    suggestions: Box::default(),
                })
            })
            .collect()
    }

    /// The store position of the root cell `id` of a `dpt` step.
    ///
    /// # Errors
    /// `CP-E210` if the store has no such cell.
    fn root_cell(&mut self, id: &str) -> Result<u64, CytoplexError> {
        Ok(self.cell_positions(&[id.to_owned()], &format!("dpt(root={id:?})"))?[0])
    }

    /// The store position of the cell `id` that a feature expression reads from `layer`.
    ///
    /// # Errors
    /// `CP-E210` if the store has no such cell. `col(name)` takes a name that is no feature
    /// column for a cell ID when the plan is built, so the error says that too.
    fn cell_of_expression(&mut self, id: &str, layer: &str) -> Result<u64, CytoplexError> {
        let mut found = self.cell_positions(&[id.to_owned()], &cell_code(id, layer));
        if let Err(CytoplexError::UnknownName { problem, .. }) = &mut found
            && self.features()?.table().column(id).is_err()
        {
            problem.push_str(", and the feature table has no column of this name either");
        }
        Ok(found?[0])
    }

    /// `stage` with its leaves resolved against the features present, its embedding
    /// leaves reading `embeddings` (by name), its QC leaves computed on `gpu` (`None`:
    /// the CPU).
    fn cell_step(
        &mut self,
        stage: &CellStage,
        embeddings: &[(String, Arc<Rows>)],
        gpu: Option<&DeviceKernels>,
        limits: &[(Outlier, Arc<OutlierGroups>)],
    ) -> Result<CellStep, CytoplexError> {
        Ok(match stage {
            CellStage::Filter(predicate) => {
                let predicate = self.evaluation(predicate, embeddings, gpu, limits)?;
                let table = self.cells_read_by([&predicate])?;
                CellStep::filter(predicate, table, &self.store)
            }
            CellStage::Take(ids) => {
                let expression = format!("take_cells([{} IDs])", ids.len());
                let positions = self.cell_positions(ids, &expression)?;
                let table = self.cells(&[])?;
                CellStep::take(Take::new(positions, ids), table, &self.store)
            }
            CellStage::Sample(_) => {
                unreachable!("the pipeline draws the cells of a sample itself")
            }
            CellStage::Join(join) => {
                let table = self.cells(&["cell_id"])?;
                let path = format!("{}/cells.parquet", self.store);
                let ids = table
                    .column("cell_id")
                    .and_then(|column| column.str().cloned())
                    .map_err(|error| CytoplexError::CorruptTable {
                        path: path.clone(),
                        problem: error.to_string(),
                    })?;
                CellStep::join(JoinedColumns::new(join, &ids, &path)?, table, &self.store)
            }
            CellStage::Columns(columns) => {
                let columns = columns
                    .iter()
                    .map(|(name, prepared, dtype)| {
                        Ok((
                            name.clone(),
                            self.evaluation(prepared, embeddings, gpu, limits)?,
                            *dtype,
                        ))
                    })
                    .collect::<Result<Vec<_>, CytoplexError>>()?;
                let table = self.cells_read_by(columns.iter().map(|(_, column, _)| column))?;
                CellStep::columns(columns, table, &self.store)
            }
        })
    }

    /// The cell table with the columns `evaluations` read.
    fn cells_read_by<'a>(
        &mut self,
        evaluations: impl IntoIterator<Item = &'a Evaluation>,
    ) -> Result<Arc<DataFrame>, CytoplexError> {
        let mut names = Vec::new();
        for evaluation in evaluations {
            evaluation.table_columns(&mut names);
        }
        self.cells(&names)
    }

    /// The step an outlier pass ends with (task 6.22): each of `outliers`' inputs as
    /// `Float64` and group columns as text, under their [`gathered_column`] names.
    fn gather_step(
        &mut self,
        outliers: &[Outlier],
        embeddings: &[(String, Arc<Rows>)],
        gpu: Option<&DeviceKernels>,
    ) -> Result<CellStep, CytoplexError> {
        let mut columns = Vec::new();
        for (index, outlier) in outliers.iter().enumerate() {
            let input = Prepared::new(outlier.input.node());
            columns.push((
                gathered_column(index, false),
                self.evaluation(&input, embeddings, gpu, &[])?,
                ColumnDtype::Float64,
            ));
            if let Some(by) = &outlier.by {
                let by = Prepared::new(CellExpr::column(by.clone()).node());
                columns.push((
                    gathered_column(index, true),
                    self.evaluation(&by, embeddings, gpu, &[])?,
                    ColumnDtype::String,
                ));
            }
        }
        let table = self.cells_read_by(columns.iter().map(|(_, column, _)| column))?;
        Ok(CellStep::columns(columns, table, &self.store))
    }

    /// How a block computes each leaf of `prepared` (its QC leaves on `gpu`, `None`:
    /// the CPU).
    fn evaluation(
        &mut self,
        prepared: &Prepared,
        embeddings: &[(String, Arc<Rows>)],
        gpu: Option<&DeviceKernels>,
        limits: &[(Outlier, Arc<OutlierGroups>)],
    ) -> Result<Evaluation, CytoplexError> {
        let store = self.store.clone();
        let leaves = prepared
            .leaves
            .iter()
            .map(|leaf| match leaf {
                Source::FeatureValues {
                    layer: Some(layer),
                    feature_id,
                } => {
                    let position = self.features()?.position(feature_id).ok_or_else(|| {
                        CytoplexError::UnknownName {
                            kind: "feature".to_owned(),
                            name: feature_id.clone(),
                            expression: CellExpr::feature_values(
                                Some(layer.clone()),
                                feature_id.clone(),
                            )
                            .to_string(),
                            problem: "an earlier step (a feature filter or selection) removed it"
                                .to_owned(),
                            suggestions: Box::default(),
                        }
                    })?;
                    Ok(CellLeaf::Feature {
                        layer: layer.clone(),
                        position,
                    })
                }
                Source::Qc {
                    layer: Some(layer),
                    metric,
                } => {
                    // The feature set over the features present at this step (6.1 Open).
                    let feature_set = match metric.features() {
                        Some(features) => Some(FeatureSet::evaluate(
                            self.features()?.table(),
                            features,
                            &format!("{store}/features.parquet"),
                        )?),
                        None => None,
                    };
                    Ok(CellLeaf::Qc {
                        layer: layer.clone(),
                        qc: Box::new(CellQc::new(metric, feature_set).on_gpu(gpu.cloned())),
                    })
                }
                Source::Embedding { name, component } => {
                    let rows = embeddings
                        .iter()
                        .find(|(known, _)| known == name)
                        .map(|(_, rows)| Arc::clone(rows))
                        .ok_or_else(|| unexpected_leaf(leaf))?;
                    Ok(CellLeaf::Embedding {
                        rows,
                        component: usize::try_from(*component).unwrap_or(usize::MAX),
                    })
                }
                // An outlier flag with the limits its pass found (task 6.22).
                Source::Outlier(outlier) => {
                    let found = limits
                        .iter()
                        .find(|(known, _)| known == outlier.as_ref())
                        .map(|(_, found)| Arc::clone(found))
                        .ok_or_else(|| unexpected_leaf(leaf))?;
                    let input = Prepared::new(outlier.input.node());
                    let by = match &outlier.by {
                        Some(by) => Some(Box::new(self.evaluation(
                            &Prepared::new(CellExpr::column(by.clone()).node()),
                            embeddings,
                            gpu,
                            &[],
                        )?)),
                        None => None,
                    };
                    Ok(CellLeaf::Outlier {
                        input: Box::new(self.evaluation(&input, embeddings, gpu, &[])?),
                        by,
                        limits: found,
                    })
                }
                other => Err(unexpected_leaf(other)),
            })
            .collect::<Result<Vec<_>, CytoplexError>>()?;
        Ok(Evaluation::new(prepared.clone(), leaves))
    }
}

/// `CP-E215` for a leaf no step computes (`check_leaves` refused it when the pipeline
/// was built).
fn unexpected_leaf(leaf: &Source) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: "Pipeline::run".to_owned(),
        parameter: "plan".to_owned(),
        value: format!("{leaf:?}"),
        problem: "a leaf the cell steps do not compute".to_owned(),
        accepted: "a plan built by cytoplex (names resolved, R6)".to_owned(),
    }
}

/// The names of the layers among `members`, in name order.
fn layer_names(members: &Members) -> impl Iterator<Item = String> + '_ {
    members.iter().filter_map(|member| match member {
        Member::Layer(name) => Some(name.clone()),
        _ => None,
    })
}

/// The sources of the plan's embeddings and graphs (task 5.11), as `resolve_members`
/// finds them walking the stages.
#[derive(Debug, Clone, Default)]
pub(crate) struct ResolvedMembers {
    /// The embeddings each stage sees (before it runs), by stage.
    pub(crate) at_stage: Vec<BTreeMap<String, EmbeddingSource>>,
    /// The embeddings and graphs after the last stage.
    pub(crate) embeddings: BTreeMap<String, EmbeddingSource>,
    pub(crate) graphs: BTreeMap<String, GraphSource>,
}

/// `CP-E215` for the distances graph of a `neighbors` or `weighted_neighbors` step:
/// `method` reads connectivities, as scanpy's does.
fn refuse_distances(source: &GraphSource, name: &str, method: &str) -> Result<(), CytoplexError> {
    if !matches!(
        source,
        GraphSource::Neighbors {
            distances: true,
            ..
        } | GraphSource::Weighted {
            graph: WeightedGraph::Distances,
            ..
        }
    ) {
        return Ok(());
    }
    Err(CytoplexError::InvalidArgument {
        function: method.to_owned(),
        parameter: "graph".to_owned(),
        value: format!("'{name}'"),
        problem: "it is the distances graph of a neighbors step".to_owned(),
        accepted: "the connectivities graph of a neighbors step".to_owned(),
    })
}

/// The transition matrix of `graph`, checked as clustering checks a graph (a stored one
/// may be anything); `method` names the step in errors.
fn transitions(graph: &KeyedGraph, method: &str) -> Result<TransitionMatrix, CytoplexError> {
    let weights = graph.weights.to_f32();
    CellGraph::new(&graph.indptr, &graph.indices, &weights)?;
    TransitionMatrix::new(&graph.indptr, &graph.indices, &weights, method)
}

/// `CP-E215` for a `dpt` whose diffusion map has cells its graph does not.
fn map_of_other_cells(params: &Dpt) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: "dpt".to_owned(),
        parameter: "embedding".to_owned(),
        value: format!("'{}'", params.embedding),
        problem: format!(
            "it holds cells that the graph '{}' does not, so it was computed on another graph",
            params.graph
        ),
        accepted: "the embedding a diffmap() step computes on this graph".to_owned(),
    }
}

/// `CP-E210` for a `dpt` root cell that no longer reaches the step.
fn root_removed(root: &str) -> CytoplexError {
    CytoplexError::UnknownName {
        kind: "cell".to_owned(),
        name: root.to_owned(),
        expression: format!("dpt(root={root:?})"),
        problem: "an earlier step (a cell filter or take_cells) removed it".to_owned(),
        suggestions: Box::default(),
    }
}

/// Point every `neighbors` stage at the source of its embedding, and every clustering
/// and `umap` at the source of its graph: the nearest stage below that writes it (a
/// `pca`, `umap` or `neighbors`; a later one of the same name replaces it) or the
/// scanned store. Each records whether a cell filter or `take_cells` lies between
/// (the run then streams the cells reaching it and uses the rows of those cells, task
/// 5.11). `CP-E215` for a `umap` of a `distances` graph (umap lays out
/// connectivities, as scanpy's `tl.umap`), or a member the plan does not have (a plan
/// not built by cytoplex).
fn resolve_members(
    stages: &mut [Stage],
    nodes: &[cytoplex_plan::OptimizedNode],
    schema: &AtlasSchema,
) -> Result<ResolvedMembers, CytoplexError> {
    // name -> (source, whether cells were removed since it was written)
    let mut embeddings: BTreeMap<String, (EmbeddingSource, bool)> = schema
        .embeddings
        .iter()
        .map(|embedding| {
            let source = EmbeddingSource::Stored {
                name: embedding.name.clone(),
                axis: embedding.axis,
            };
            (embedding.name.clone(), (source, false))
        })
        .collect();
    let mut graphs: BTreeMap<String, (GraphSource, bool)> = schema
        .graphs
        .iter()
        .map(|graph| {
            let source = GraphSource::Stored {
                name: graph.name.clone(),
            };
            (graph.name.clone(), (source, false))
        })
        .collect();
    let missing = |kind: &str, name: &str, method: &str| CytoplexError::InvalidArgument {
        function: method.to_owned(),
        parameter: kind.to_owned(),
        value: format!("'{name}'"),
        problem: format!("the plan has no {kind} of that name at this step"),
        accepted: "a plan built by cytoplex".to_owned(),
    };
    let mut at_stage = Vec::with_capacity(stages.len());
    // Whether a cell filter or `take_cells` ran so far.
    let mut cells_removed = false;
    for stage in stages {
        at_stage.push(
            embeddings
                .iter()
                .map(|(name, (source, _))| (name.clone(), source.clone()))
                .collect(),
        );
        match stage {
            Stage::CrossCell(cross_cell) => {
                if let CrossCellKind::Moments { params, graph } = &mut cross_cell.kind {
                    let name = &params.graph;
                    let (source, _) = graphs
                        .get(name)
                        .ok_or_else(|| missing("graph", name, "velocity_moments"))?;
                    refuse_distances(source, name, "velocity_moments")?;
                    // The pass gathers the cells that reach it: no `filtered` is needed.
                    *graph = source.clone();
                }
                if let Operation::Node(logical) = nodes[cross_cell.node].operation()
                    && let Plan::CrossCell(node) = &**logical
                {
                    let op = node.params().op();
                    let node = cross_cell.node;
                    if let CrossCellOp::Pca { into, .. } | CrossCellOp::Lsi { into, .. } = op {
                        embeddings.insert(into.clone(), (EmbeddingSource::Pca { node }, false));
                        let loadings = EmbeddingSource::Loadings { node };
                        embeddings.insert(loadings_name(into), (loadings, false));
                    }
                    if let CrossCellOp::TransferLabels { params, .. } = op {
                        let projected = EmbeddingSource::Transferred { node };
                        embeddings.insert(params.embedding_into.clone(), (projected, false));
                    }
                }
            }
            Stage::Cells(CellStage::Filter(_) | CellStage::Take(_) | CellStage::Sample(_), _) => {
                cells_removed = true;
                for entry in embeddings.values_mut() {
                    entry.1 = true;
                }
                for entry in graphs.values_mut() {
                    entry.1 = true;
                }
            }
            Stage::Neighbors(neighbors) => {
                let name = &neighbors.params.embedding;
                let (source, filtered) = embeddings
                    .get(name)
                    .ok_or_else(|| missing("embedding", name, "neighbors"))?;
                neighbors.embedding = source.clone();
                neighbors.filtered = *filtered;
                let node = neighbors.node;
                let (distances, connectivities) = neighbors.params.graph_names();
                let source = |distances| GraphSource::Neighbors { node, distances };
                graphs.insert(distances, (source(true), false));
                graphs.insert(connectivities, (source(false), false));
            }
            Stage::WeightedNeighbors(stage) => {
                stage.filtered = false;
                for (modality, resolved) in
                    stage.params.modalities.iter().zip(&mut stage.embeddings)
                {
                    let name = &modality.embedding;
                    let (source, filtered) = embeddings
                        .get(name)
                        .ok_or_else(|| missing("embedding", name, "weighted_neighbors"))?;
                    *resolved = source.clone();
                    stage.filtered |= *filtered;
                }
                let node = stage.node;
                let kinds = [
                    WeightedGraph::Distances,
                    WeightedGraph::Connectivities,
                    WeightedGraph::Shared,
                ];
                for (name, graph) in stage.params.graph_names().into_iter().zip(kinds) {
                    graphs.insert(name, (GraphSource::Weighted { node, graph }, false));
                }
            }
            Stage::Cluster(cluster) => {
                let name = &cluster.params.graph;
                let method = cluster.params.method.name();
                let (source, filtered) = graphs
                    .get(name)
                    .ok_or_else(|| missing("graph", name, method))?;
                cluster.graph = source.clone();
                cluster.filtered = *filtered;
            }
            Stage::Umap(umap) => {
                let name = &umap.params.graph;
                let (source, filtered) = graphs
                    .get(name)
                    .ok_or_else(|| missing("graph", name, "umap"))?;
                refuse_distances(source, name, "umap")?;
                umap.graph = source.clone();
                umap.filtered = *filtered;
                let layout = EmbeddingSource::Umap { node: umap.node };
                embeddings.insert(umap.params.into.clone(), (layout, false));
            }
            Stage::Diffmap(diffmap) => {
                let name = &diffmap.params.graph;
                let (source, filtered) = graphs
                    .get(name)
                    .ok_or_else(|| missing("graph", name, "diffmap"))?;
                refuse_distances(source, name, "diffmap")?;
                diffmap.graph = source.clone();
                diffmap.filtered = *filtered;
                let map = EmbeddingSource::Diffmap { node: diffmap.node };
                embeddings.insert(diffmap.params.into.clone(), (map, false));
            }
            Stage::Dpt(dpt) => {
                let name = &dpt.params.graph;
                let (graph, graph_filtered) = graphs
                    .get(name)
                    .ok_or_else(|| missing("graph", name, "dpt"))?;
                refuse_distances(graph, name, "dpt")?;
                let name = &dpt.params.embedding;
                let (embedding, map_filtered) = embeddings
                    .get(name)
                    .ok_or_else(|| missing("embedding", name, "dpt"))?;
                dpt.graph = graph.clone();
                dpt.embedding = embedding.clone();
                dpt.filtered = *graph_filtered || *map_filtered;
            }
            Stage::Embedding(stage) => {
                stage.filtered = cells_removed;
                let given = EmbeddingSource::Given { node: stage.node };
                embeddings.insert(stage.params.name().to_owned(), (given, false));
            }
            Stage::Metacells(stage) => {
                let name = &stage.params.embedding;
                let (source, filtered) = embeddings
                    .get(name)
                    .ok_or_else(|| missing("embedding", name, "metacells"))?;
                stage.embedding = source.clone();
                stage.filtered = *filtered;
                let centroids = EmbeddingSource::Metacells { node: stage.node };
                embeddings.insert(centroids_name(&stage.params.into), (centroids, false));
            }
            Stage::Tsne(tsne) => {
                let name = &tsne.params.embedding;
                let (source, filtered) = embeddings
                    .get(name)
                    .ok_or_else(|| missing("embedding", name, "tsne"))?;
                tsne.embedding = source.clone();
                tsne.filtered = *filtered;
                let layout = EmbeddingSource::Tsne { node: tsne.node };
                embeddings.insert(tsne.params.into.clone(), (layout, false));
            }
            Stage::Harmony(stage) => {
                let name = &stage.params.embedding;
                let (source, _) = embeddings
                    .get(name)
                    .ok_or_else(|| missing("embedding", name, "harmony_integrate"))?;
                stage.embedding = source.clone();
                let corrected = EmbeddingSource::Harmony { node: stage.node };
                embeddings.insert(stage.params.into.clone(), (corrected, false));
            }
            Stage::Maps(_) | Stage::Cells(..) | Stage::Features { .. } => {}
        }
    }
    Ok(ResolvedMembers {
        at_stage,
        embeddings: embeddings
            .into_iter()
            .map(|(name, (source, _))| (name, source))
            .collect(),
        graphs: graphs
            .into_iter()
            .map(|(name, (source, _))| (name, source))
            .collect(),
    })
}

impl Pipeline {
    /// The rows of each embedding the leaves of stage `position` read, by name (task
    /// 5.11): from the store, or from the statistics of the node that wrote it.
    fn embedding_rows(
        &self,
        position: usize,
        members: &mut StoredMembers,
        statistics: &Statistics,
    ) -> Result<Vec<(String, Arc<Rows>)>, CytoplexError> {
        let prepared: Vec<&Prepared> = match &self.stages[position] {
            Stage::Cells(CellStage::Filter(prepared), _) => vec![prepared],
            Stage::Cells(CellStage::Columns(columns), _) => {
                columns.iter().map(|(_, prepared, _)| prepared).collect()
            }
            Stage::Features { kind, .. } => kind.prepared(),
            _ => Vec::new(),
        };
        let mut found: Vec<(String, Arc<Rows>)> = Vec::new();
        for leaf in prepared
            .iter()
            .flat_map(|prepared| prepared.nested_leaves())
        {
            let leaf = &leaf;
            if let Source::Embedding { name, .. } = leaf
                && !found.iter().any(|(known, _)| known == name)
            {
                let Some(source) = self.embeddings_at[position].get(name) else {
                    return Err(CytoplexError::InvalidArgument {
                        function: "Pipeline::run".to_owned(),
                        parameter: "embedding".to_owned(),
                        value: format!("'{name}'"),
                        problem: "the plan has no embedding of that name at this step".to_owned(),
                        accepted: "a plan built by cytoplex".to_owned(),
                    });
                };
                found.push((name.clone(), members.rows(source, statistics)?));
            }
        }
        Ok(found)
    }

    /// What the neighbours of a graph from `graph` were searched in, at the rows of
    /// `cells` (the graph's), the leading columns the search used, and its metric: umap
    /// places many graph components by their centroids in it. `None` for a graph read
    /// from the store (components are then placed at random).
    fn neighbor_data(
        &self,
        graph: &GraphSource,
        searched: &BTreeMap<usize, Rows>,
        cells: &[u64],
    ) -> Result<Option<(Vec<f32>, usize, Metric)>, CytoplexError> {
        let GraphSource::Neighbors { node, .. } = graph else {
            return Ok(None);
        };
        let Some(stage) = self.stages.iter().find_map(|stage| match stage {
            Stage::Neighbors(neighbors) if neighbors.node == *node => Some(neighbors),
            _ => None,
        }) else {
            return Ok(None);
        };
        let Some(rows) = searched.get(node) else {
            return Ok(None);
        };
        let width = rows.width;
        let used = stage.params.n_components.map_or(width, |used| {
            usize::try_from(used).unwrap_or(width).min(width)
        });
        let values = rows
            .take(cells, "embedding", &stage.params.embedding)?
            .to_f32();
        let values = if used == width {
            values
        } else {
            values
                .chunks(width.max(1))
                .flat_map(|row| row[..used].iter().copied())
                .collect()
        };
        Ok(Some((values, used, stage.params.metric)))
    }
}
