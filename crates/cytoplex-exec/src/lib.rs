//! cytoplex-exec: the streaming CPU executor.
//!
//! Does: run physical plans over a stream of `CellBlock`s within a memory limit,
//! deterministically, with SIMD kernels. Blocks take their 64-byte aligned buffers from
//! a [`CellBlockPool`] (task 5.1). [`Pipeline`] (task 5.2) lowers one output of a
//! physical plan to a scan and a chain of streamed operators and runs it as a pull-based
//! [`BlockStream`]: rayon over blocks on a pool of the threads asked for
//! ([`ExecuteOptions`]), a bounded channel for backpressure, the same blocks on any
//! thread count (R11). [`Kernels`] (task 5.3) are the SIMD kernels the operators run on
//! (runtime dispatch through `pulp`, the same bits on every instruction set).
//! Cross-cell nodes (task 5.4) run their statistics passes before the output's stream
//! (exactly the passes the physical plan gives them) and hand their results over as
//! [`Statistics`]; each pass folds its blocks in parallel and combines them in a tree
//! of fixed shape in block order (task 5.6), the same bits on any thread count and any
//! block size. A memory limit (task 5.5) is met before a run starts: the physical
//! plan's blocks are already small enough
//! ([`cytoplex_plan::PhysicalPlan::within_memory_limit`]).
//! A run is cancelled and followed through its [`RunControl`] (task 5.7): it stops at
//! its next block with `CP-E503`, and counts the cell rows it has computed.
//! Filters, `select_features`, `take_cells` and computed columns (task 5.8) run in the
//! stream: cell steps on every block (with per-cell QC metrics, [`CellQc`], task 6.1),
//! feature steps once before the output's stream, leaving the features present
//! ([`Features`]). A plan ending in a sink (task 5.9) is written by [`Pipeline::sink`]: its
//! stream into cytoplex-store's `StoreWriter` (an `.h5ad` through a temporary store and
//! `sink_h5ad`). Highly variable genes (task 6.3) take their moments from those passes
//! (with batches, `seurat_v3`'s loess fit, [`loess_fitted`]) and write their feature
//! columns into the feature table later steps read. `scale` (task 6.4) takes per-feature
//! moments from one pass and z-scores the layer in its apply pass ([`ScaleStatistics`]).
//! `neighbors` (task 6.6) searches the embedding of the `pca` below it, exactly or
//! by cluster blocks (task 12.11), and leaves its distance graph and its UMAP connectivities
//! (task 6.7) as [`NeighborStatistics`] ([`nearest_neighbors`] runs the same search
//! on any embedding, [`connectivities`] weights any neighbour graph). `leiden` and
//! `louvain` (task 6.8) cluster the graph of the `neighbors` node below them
//! ([`cluster`] on any [`CellGraph`]) and add their labels as a cell column
//! ([`ClusterStatistics`]). `umap` (task 6.9) lays out a `neighbors` node's
//! connectivities ([`UmapStatistics`]; [`umap_layout`] lays out any connectivity
//! graph). `metacells` (task 6.16, opt-in) groups an embedding's cells by e-means
//! into a label column and a centroid embedding ([`MetacellStatistics`]; [`metacells`]
//! on any rows). `aggregate` (task 6.19) writes a store whose cells are the groups of
//! a cell column of another ([`aggregate_store`]: sums or means of a layer, the
//! metacell centroids carried over). `harmony_integrate` (task 6.21) corrects a cell
//! embedding for the batches of a cell column with Harmony ([`HarmonyStatistics`];
//! [`harmony`] on any rows). `weighted_neighbors` (issue #62) joins two embeddings of the
//! same cells in one neighbour graph, weighted per cell ([`WeightedNeighborStatistics`]).
//! `velocity_moments` and `velocity` (issue #90) average two layers over each cell's
//! neighbours and fit RNA velocities to them ([`VelocityStatistics`]).
//! Does not: build or optimize plans, or implement algorithms (see cytoplex-algo).
//!
//! `unsafe` is allowed here, only in kernels, each block with a `// SAFETY:` note.

mod aggregate;
mod ambient_counts;
mod ambient_rna;
mod annotate;
mod block_stream;
mod cell_block_pool;
mod cell_steps;
mod cell_values;
mod clr;
mod cluster_graph;
mod cluster_labels;
mod compare_categories;
mod connectivities;
mod cross_cell;
mod diffmap;
mod downsample;
mod dsb;
mod dsb_background;
mod dsb_mixture;
mod eigen_symmetric;
mod elementwise;
mod expression;
mod feature_qc;
mod feature_steps;
mod finite;
mod gene_scores;
mod harmony;
mod harmony_random;
mod held_input;
mod held_store;
mod hvg;
mod hvg_pass;
mod hypergeometric;
mod join_table;
mod kernels;
mod leiden;
mod loess;
mod lsi;
mod metacells;
mod neighbors;
mod neighbors_between;
mod neighbors_clusters;
mod neighbors_exact;
mod neighbors_gpu;
mod neighbour_communities;
mod numpy_random;
mod operator;
mod outlier;
mod pca;
mod pca_dense;
mod pearson;
mod pipeline;
mod pipeline_block;
/// Fixed seed and case count of the property tests (task 10.1), shared by every crate.
#[cfg(test)]
#[path = "../../../tests/property_cases.rs"]
mod property_cases;
mod qc;
mod recipe;
mod reduction;
mod regress_out;
mod replaced_labels;
mod run_control;
mod run_members;
mod sample_cells;
mod scale;
mod scrublet;
mod scrublet_pass;
mod scrublet_threshold;
mod shuffled_order;
mod sink;
mod statistics;
mod subclusters;
mod tfidf;
mod transfer_labels;
mod transfer_reference;
mod transition_matrix;
mod tsne;
mod tsne_forces;
mod umap;
mod umap_power;
mod umap_sgd;
mod umap_sgd_parallel;
mod umap_spectral;
mod velocity;
mod velocity_moments;
mod weighted_neighbors;

pub use aggregate::aggregate_store;
pub use ambient_counts::AmbientCounts;
pub use ambient_rna::AmbientStatistics;
pub use annotate::{CellTypeStatistics, ClusterVote};
pub use block_stream::BlockStream;
pub use cell_block_pool::CellBlockPool;
pub use clr::ClrStatistics;
pub use cluster_graph::CellGraph;
pub use connectivities::{
    ConnectivityGraph, MIN_K_DIST_SCALE, SMOOTH_K_ITERATIONS, SMOOTH_K_TOLERANCE, connectivities,
};
pub use diffmap::{DiffmapStatistics, DptStatistics};
pub use downsample::DownsampleStatistics;
pub use dsb::DsbStatistics;
pub use dsb_background::DsbBackground;
pub use feature_steps::Features;
pub use finite::check_finite;
pub use gene_scores::GeneScoreStatistics;
pub use harmony::{HarmonyResult, HarmonyStatistics, harmony};
pub use hypergeometric::hypergeometric_tail;
pub use kernels::{KernelValue, Kernels, SUM_LANES, combine_lanes, log1p};
pub use leiden::{ClusterStatistics, Clustering, cluster, partition_quality};
pub use loess::{loess_at, loess_fitted};
pub use metacells::{MetacellGrouping, MetacellStatistics, metacells};
pub use neighbors::{NeighborGraph, NeighborStatistics, nearest_neighbors};
pub use neighbors_clusters::{APPROXIMATE_PROBES, CLUSTER_ITERATIONS};
pub use pca::PcaStatistics;
pub use pearson::PearsonStatistics;
pub use pipeline::{ExecuteOptions, Pipeline, scan_source};
pub use pipeline_block::PipelineBlock;
pub use qc::{CellQc, FeatureSet, QcValues};
pub use recipe::provenance_plan;
pub use regress_out::RegressionStatistics;
pub use run_control::{Progress, RunControl};
pub use scrublet::{Doublets, ScrubletBatch, ScrubletResult, scrublet};
pub use scrublet_pass::ScrubletStatistics;
pub use shuffled_order::shuffled_order;
pub use sink::{SinkMode, check_sink_target, check_store_target};
pub use statistics::{
    BatchStatistics, ClippedMoments, FeatureMoments, GivenEmbedding, HighlyVariableGeneStatistics,
    HvgValues, NodeStatistics, ScaleStatistics, Statistics,
};
pub use tfidf::TfidfStatistics;
pub use transfer_labels::TransferStatistics;
pub use transfer_reference::{check_layer_of_new_cells, label_reference};
pub use tsne::TsneStatistics;
pub use umap::{UMAP_SMALL_GRAPH_CELLS, UmapLayout, UmapStatistics, find_ab_params, umap_layout};
pub use umap_spectral::Draws;
pub use velocity::VelocityStatistics;
pub use weighted_neighbors::{WeightedNeighborGraphs, WeightedNeighborStatistics};
// The block type lives in cytoplex-store (the tile reader builds it, the writer consumes
// it); the executor names it from here.
pub use cytoplex_store::{
    AlignedBuffer, BUFFER_ALIGNMENT, CellBlock, CellBlockParts, CellData, CellValues, ValueDtype,
};
