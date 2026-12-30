//! cytoplex-plan: the lazy logical plan.
//!
//! Does: logical nodes, build-time validation, plan JSON, optimizer rules,
//! the physical plan, `explain` and `estimate`.
//! Does not: execute plans or read matrix data.
//!
//! So far: [`Plan`] (task 3.2), a persistent chain of nodes shared through `Arc`, with
//! the logical nodes of task 4.1, one file each: [`Scan`] (the root), [`WithDefaultLayer`],
//! [`OnDevice`] (task 9.1),
//! [`Filter`] (cells or features), [`SelectFeatures`], [`TakeCells`], [`MapElementwise`]
//! (`normalize_total`, `log1p`), [`CrossCell`] (`scale`, `highly_variable_genes`, `pca`),
//! [`WithColumns`], [`Neighbors`], [`Cluster`], [`WithEmbedding`] (task 6.11), [`JoinTable`]
//! (`join_cells`, `join_features`, issue #21), [`Metacells`]
//! (task 6.16, opt-in), [`HarmonyIntegrate`] (task 6.21),
//! [`WeightedNeighbors`] (issue #62) and [`Sink`]. Each declares the axis it
//! changes and whether it is per-cell or cross-cell ([`LogicalNode`]) and computes its
//! output [`PlanSchema`] from its input's ([`Transform`]). `Plan::resolve` resolves an
//! expression's names against the plan (task 3.5, R6). The read-only handles [`Table`],
//! [`Matrix`], [`Embedding`], and [`Graph`] (task 3.6). The plan JSON
//! (task 4.3): [`Plan::to_json`] and [`Plan::from_json`]; its JSON Schema
//! ([`PLAN_JSON_SCHEMA`]) and [`validate_plan_json`], which lists problems without
//! raising (task 8.4). The optimizer (task 4.4):
//! [`optimize`] (and [`Plan::optimize`]) turns the plans of one or more [`Output`]s into
//! an [`OptimizedPlan`] by common sub-plan reuse, projection pushdown, elementwise
//! fusion and predicate pushdown, each its own `optimize_*.rs` file. The physical plan
//! (task 4.5): [`PhysicalPlan`] (and [`Plan::physical`], [`Plan::explain`]) says the
//! device, passes and blocks of each optimized node; the device of each node follows
//! the plan's [`DeviceRequest`] by the rules of task 9.1 ([`place`], [`Placement`]). The cost estimate (task 4.6):
//! [`CostEstimate`] ([`PhysicalPlan::estimate`], [`Plan::estimate`]) gives the passes
//! over the store, bytes read, peak memory and device without reading anything.
//! Explain (task 4.7): [`Explain`] ([`Plan::explanation`], [`Plan::explain`], [`Plan::explain_json`]) shows
//! the logical and optimized trees with resolved names, as text or JSON. The memory
//! limit (task 5.5): [`MemoryLimit`] and [`PhysicalPlan::within_memory_limit`] shrink
//! the streamed blocks until what the run adds to the process fits beside what the
//! terminal returns ([`Returned`]), or give `CP-E401`. The tree for `repr()`
//! and Jupyter: [`Plan::display_text`] and [`Plan::display_html`], what a plan holds and its steps.
//! Peek (task 8.3): [`Plan::peek_output`], the cell table as an output that the store's
//! tables alone answer (`CP-E219` when it needs a layer, an embedding or a graph).
#![forbid(unsafe_code)]

mod aggregate;
mod ambient_rna;
mod annotate;
mod chain_defaults;
mod clr;
mod cluster;
mod collect;
mod cross_cell;
mod device_placement;
mod diffmap;
mod display_tree;
mod downsample;
mod dpt;
mod dsb;
mod estimate;
mod estimate_aggregate;
mod estimate_tables;
mod explain;
mod filter;
mod gene_scores;
mod handles;
mod harmony;
mod join_table;
mod join_table_json;
mod lsi;
mod map_elementwise;
mod members;
mod memory_limit;
mod metacells;
mod modalities;
mod names;
mod neighbors;
mod node;
mod on_device;
mod optimize;
mod optimize_fusion;
mod optimize_predicate;
mod optimize_projection;
mod optimize_reuse;
mod optimized_plan;
mod pearson;
mod peek;
mod physical_plan;
mod plan;
mod plan_json;
mod plan_schema;
mod plan_validate;
mod regress_out;
mod result_memory;
mod sample;
mod scan;
mod scrublet;
mod select_features;
mod sink;
mod take_cells;
mod tfidf;
mod transfer_labels;
mod tsne;
mod umap;
mod velocity;
mod velocity_moments;
mod weighted_neighbors;
mod with_columns;
mod with_default_layer;
mod with_embedding;

pub use aggregate::{Aggregate, AggregateHow, GROUP_SIZE_COLUMN};
pub use ambient_rna::{AMBIENT_MAX_SHARE_PASSES, AMBIENT_PASSES, AmbientRna};
pub use annotate::{AnnotateCellTypes, CellTypeModel, CellTypeScores, HETEROGENEOUS, UNASSIGNED};
pub use chain_defaults::ChainStep;
pub use clr::ClrPer;
pub use cluster::{Cluster, ClusterMethod, RestrictTo};
pub use cross_cell::{
    CrossCell, CrossCellOp, HvgFlavor, hvg_columns, loadings_name, pca_components,
};
pub use cytoplex_gpu::{Device, Devices, WgpuBackend};
pub use device_placement::{BlockMoves, DEVICE_NAMES, DeviceRequest, Placement, place};
pub use diffmap::{DIFFMAP_MAX_COMPONENTS, DIFFMAP_MIN_COMPONENTS, Diffmap, diffmap_basis_columns};
pub use downsample::CountTarget;
pub use dpt::Dpt;
pub use dsb::{DSB_MIN_FEATURES, DSB_PSEUDOCOUNT, Dsb, too_few_features};
pub use estimate::{
    ASSUMED_NNZ_CHUNK_SIZE, ASSUMED_NNZ_SHARD_SIZE, BLOCK_OVERHEAD_PERCENT, CostEstimate,
    H5AD_CHUNK_BYTES, HDF5_LIBRARY_BYTES, HELD_BLOCK_BYTES, PCA_FIRST_CHECK, PCA_KEPT_DIRECTIONS,
    PCA_KEPT_WIDTHS, PCA_OVERSAMPLES, PCA_PRODUCTS_PER_CHECK, RESIDENT_OVERHEAD_PERCENT,
    REUSED_BUFFER_SPARE_DIVISOR, RUN_OVERHEAD_BYTES, SCRUBLET_ASSUMED_FEATURES,
    WRITER_OVERHEAD_PERCENT, pca_basis_columns, pca_kept_directions,
};
pub use estimate_aggregate::AGGREGATE_BLOCKS_IN_FLIGHT;
pub use estimate_tables::{ASSUMED_CATEGORY_BYTES, ASSUMED_STRING_BYTES};
pub use explain::{DeviceEntry, Explain, LogicalEntry, OptimizedEntry, OutputEntry};
pub use filter::{Filter, Predicate};
pub use gene_scores::{
    CELL_CYCLE_PHASES, CellCycle, GeneSet, GeneSetMethod, NetworkRow, ScoreGeneSets, ScoreGenes,
};
pub use handles::{EDGE_COLUMNS, Embedding, Estimate, Graph, Matrix, Table};
pub use harmony::{HARMONY_MAX_ITERATIONS, HarmonyIntegrate};
pub use join_table::{JoinTable, JoinedColumn, JoinedValues};
pub use lsi::Lsi;
pub use map_elementwise::{ElementwiseOp, MapElementwise};
pub use members::{Member, Members, all_members};
pub use memory_limit::MemoryLimit;
pub use metacells::{METACELLS_MAX_EPOCHS, Metacells, centroids_name};
pub use names::one_of;
pub use neighbors::{Metric, NeighborSearch, Neighbors};
pub use node::{CellScope, LogicalNode, Node, NodeId, Transform};
pub use on_device::OnDevice;
pub use optimize::{OptimizeOptions, Output, optimize};
pub use optimized_plan::{Operation, OptimizedNode, OptimizedOutput, OptimizedPlan};
pub use pearson::PearsonResiduals;
pub use physical_plan::{
    Blocks, DEFAULT_BLOCKS_IN_FLIGHT, DEFAULT_HOLD_STORE_BYTES, Execution,
    PCA_MAX_POWER_ITERATIONS, PhysicalOptions, PhysicalPlan, physical_plan,
};
pub use plan::{Plan, PlanNodes};
pub use plan_json::{PLAN_JSON_FORMAT, PLAN_JSON_VERSION};
pub use plan_schema::{PlanSchema, SparseMember};
pub use plan_validate::{PLAN_JSON_SCHEMA, PlanDiagnostic, validate_plan_json};
pub use regress_out::Regressors;
pub use result_memory::Returned;
pub use sample::{SampleCells, SampleSize};
pub use scan::Scan;
pub use scrublet::Scrublet;
pub use select_features::SelectFeatures;
pub use sink::Sink;
pub use take_cells::TakeCells;
pub use tfidf::Tfidf;
pub use transfer_labels::{
    EmbeddingInput, EmbeddingOrigin, LabelReference, LayerOrigin, OriginSearch, ReferenceScaling,
    TransferLabels,
};
pub use tsne::{TSNE_EXAGGERATED_EPOCHS, Tsne, TsneInit};
pub use umap::{UMAP_MAX_COMPONENTS, Umap, UmapInit};
pub use velocity::{VELOCITY_PASSES, Velocity, velocity_columns};
pub use velocity_moments::VelocityMoments;
pub use weighted_neighbors::{ModalityEmbedding, WeightedNeighbors};
pub use with_columns::{Columns, WithColumns, column_dtype};
pub use with_default_layer::WithDefaultLayer;
pub use with_embedding::{GivenValues, WithEmbedding};
