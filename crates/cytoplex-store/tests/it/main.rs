//! cytoplex-store integration tests: one test binary, one module per former
//! `tests/<name>.rs` file, so HDF5, Polars and cytoplex are linked once (AGENTS.md,
//! Agent-friendliness). Add a new test file here as a module, never as `tests/*.rs`,
//! unless it starts another program: those are in `tests/child_programs`.

/// Fixed seed and case count of the property tests (task 10.1), shared by every crate.
#[path = "../../../../tests/property_cases.rs"]
mod property_cases;

mod backends;
mod zip_files;

mod atlas_schema;
mod concat;
mod concat_modalities;
mod copy_modality;
mod densest_block;
mod export_h5ad;
mod export_h5mu;
mod gene_symbols;
mod h5ad_writer;
mod import_h5mu;
mod import_modalities;
mod layer_format;
mod members;
mod missing_values;
mod modalities;
mod older_formats;
mod one_file_read;
mod one_file_write;
mod pack;
mod remote_storage;
mod reorder_cells;
mod replaced_store;
mod round_trip;
mod store_writer;
mod table_column;
mod table_format;
mod tile_reader;
