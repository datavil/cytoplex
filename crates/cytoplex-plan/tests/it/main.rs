//! cytoplex-plan integration tests: one test binary, one module per former
//! `tests/<name>.rs` file, so HDF5, Polars and cytoplex are linked once (AGENTS.md,
//! Agent-friendliness). Add a new test file here as a module, never as `tests/*.rs`.

/// Fixed seed and case count of the property tests (task 10.1), shared by every crate.
#[path = "../../../../tests/property_cases.rs"]
mod property_cases;

mod support;

mod aggregate;
mod build_validation;
mod chain_defaults;
mod collect;
mod column_dtype_polars;
mod devices;
mod display_tree;
mod estimate;
mod explain;
mod handles;
mod join_table;
mod lineage;
mod logical_nodes;
mod modalities;
mod normalize_log1p_explain;
mod optimizer;
mod peek;
mod physical_plan;
mod plan_chain;
mod plan_json;
mod plan_validate;
mod resolve_in_plan;
mod transfer_labels;
mod with_embedding;
