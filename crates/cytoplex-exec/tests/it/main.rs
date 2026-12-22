//! cytoplex-exec integration tests: one test binary, one module per former
//! `tests/<name>.rs` file, so HDF5, Polars and cytoplex are linked once (AGENTS.md,
//! Agent-friendliness). Add a new test file here as a module, never as `tests/*.rs`.

/// Fixed seed and case count of the property tests (task 10.1), shared by every crate.
#[path = "../../../../tests/property_cases.rs"]
mod property_cases;

/// The parity tolerance table (task 10.2), shared by every crate's parity tests.
#[path = "../../../../tests/parity/tolerances.rs"]
mod tolerances;

// The 4.4 reference evaluator, shared with cytoplex-plan's tests.
#[path = "../../../cytoplex-plan/tests/it/support.rs"]
mod plan_support;

mod cluster_parity;
mod connectivities_parity;
mod deterministic_reductions;
mod embeddings_graphs;
mod feature_qc_parity;
mod filter_qc_parity;
mod filters_columns;
mod gpu_kernels;
mod gpu_matrix;
mod hvg_parity;
mod inspection;
mod kernels;
mod loess_parity;
mod multi_pass;
mod neighbors;
mod neighbors_parity;
mod neighbors_recall;
mod normalize_log1p_parity;
mod pca;
mod pca_parity;
mod pipeline;
mod run_control;
mod scale_parity;
mod scrublet_parity;
mod sinks;
mod thread_scaling;
mod umap_parity;
