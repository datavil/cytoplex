//! cytoplex-store: the on-disk format of a cytoplex atlas.
//!
//! Does: the Zarr v3 layout, tiled sparse matrix I/O, metadata tables and
//! importers (`.h5ad`, 10x `.h5`, `.mtx`), combining samples, the `.h5ad` export, remote
//! (object store) reads.
//! Does not: plan, optimize or compute anything; it only reads and writes tiles.
//!
//! So far: one whole tiled sparse layer, written by [`write_layer`] and read by
//! [`read_layer`] (task 2.2, `docs/format.md` §4), and the cell and feature tables, written
//! by [`write_table`] and read by [`read_table`] (task 2.3, §5), and selected tiles of a
//! layer, streamed as [`CellBlock`]s by [`LayerReader`] (task 2.4, §4.7, §4.8), and a
//! whole store written atomically from a stream of CellBlocks by [`StoreWriter`] (task
//! 2.5, §10), and inputs imported into a new store by [`convert`] (`.h5ad`, 10x `.h5`,
//! Matrix Market; task 2.6), and a store exported as `.h5ad` by [`sink_h5ad`] (task 2.7), one with
//! modalities as `.h5mu` by [`H5muWriter`] (issue 59; all these writers take a last
//! [`CommitCheck`] before their target appears), and stores on S3, GCS
//! or HTTP read through [`RemoteStorage`] by the same [`LayerReader`] (task 2.8), and `schema.json` read as a
//! [`cytoplex_core::AtlasSchema`] by [`read_atlas_schema`] (task 3.1), the one typed model the
//! writer also writes it from, and several stores or inputs combined into one by [`concat`]
//! (task 2.9), and stores with several modalities written by [`StoreWriter::modality`] and
//! opened as a [`MultimodalStore`] (issue #53, §2.2), or copied from another store
//! ([`StoreWriter::copy_modality`]) or put in another cell order ([`write_reordered`], issue #56).
#![forbid(unsafe_code)]

mod aligned_buffer;
mod atlas_source;
mod atomic_dir;
mod atomic_file;
mod cell_block;
mod celltypist;
mod commit_check;
mod concat;
mod concat_images;
mod concat_modalities;
mod concat_tables;
mod copy_files;
mod csr;
mod embedding_io;
mod empty_chunks;
mod export_h5;
mod export_h5ad;
mod export_h5ad_table;
mod export_h5mu;
mod export_images;
mod graph_io;
mod h5_chunks;
mod h5_filters;
mod h5ad_layer;
mod h5ad_source;
mod h5ad_writer;
mod image_io;
mod import_10x;
mod import_convert;
mod import_file;
mod import_h5;
mod import_h5_matrix;
mod import_h5ad;
mod import_h5mu;
mod import_ids;
mod import_images;
mod import_members;
mod import_modalities;
mod import_mtx;
mod import_rows;
mod import_symbols;
mod import_transpose;
mod import_zarr;
mod layer_io;
mod layer_open;
mod layer_stream;
mod layer_whole;
mod modalities;
mod names;
mod old_names;
mod pack;
mod patient_rename;
mod pickle_data;
mod positioned;
mod remote_store;
mod reorder_cells;
mod selection;
mod store_json;
mod store_layout;
mod store_schema;
mod store_storage;
mod store_version;
mod store_writer;
mod stored_numbers;
mod table_axis;
mod table_check;
mod table_columns;
mod table_io;
mod tile_decode;
mod tile_encode;
mod tile_reader;
mod tiling;
mod value;
mod write_options;
mod zarr_arrays;
mod zip_index;
mod zip_writer;

pub use aligned_buffer::{AlignedBuffer, BUFFER_ALIGNMENT, REUSED_BUFFER_SPARE_DIVISOR};
pub use atlas_source::AtlasSource;
pub use atomic_dir::check_target;
pub use cell_block::{CellBlock, CellBlockParts, CellData, CellValues, DenseValues};
pub use celltypist::CellTypistModel;
pub use commit_check::CommitCheck;
pub use concat::{ConcatOptions, concat};
pub use concat_tables::{Join, natural_order};
pub use csr::CsrMatrix;
pub use embedding_io::{Embedding, FloatValues, PcaVariance, read_embedding};
pub use export_h5ad::{
    DEFAULT_EXPORT_BLOCKS_IN_FLIGHT, SinkH5adOptions, X_LAYER_KEY, sink_h5ad, sink_h5ad_checked,
};
pub use export_h5mu::H5muWriter;
pub use graph_io::{Graph, read_graph};
pub use h5ad_source::is_anndata;
pub use h5ad_writer::{H5AD_CHUNK_ENTRIES, H5adWriter};
pub use image_io::{Image, ImageLibrary, ImagePixels, read_image_libraries};
pub use import_convert::{
    ConvertOptions, DEFAULT_IMPORT_BUDGET_BYTES, DEFAULT_MAIN_LAYER, convert,
};
pub use import_h5mu::refuse_mudata;
pub use import_ids::OnDuplicateIds;
pub use layer_io::{read_layer, write_layer};
pub use layer_open::ValueDtype;
pub use modalities::{MultimodalStore, StoredModality, check_modality_names, modality_path};
pub use names::validate_member_name;
pub use pack::{pack, unpack};
pub use remote_store::RemoteStorage;
pub use reorder_cells::{REORDER_BATCH_ENTRIES, write_reordered};
pub use selection::AxisSelection;
pub use store_json::ImportSource;
pub use store_layout::StoreLayout;
pub use store_schema::{open_atlas_schema, read_atlas_schema};
pub use store_storage::{StoreStorage, protected_paths, read_store_file, store_of_modality};
pub use store_version::{
    FORMAT_VERSION, FORMAT_VERSION_0_1, FORMAT_VERSION_0_2, FORMAT_VERSION_0_4,
    MAX_U16_FEATURE_BLOCK_SIZE, SUPPORTED_FORMAT_VERSIONS, check_format_version,
};
pub use store_writer::{LayerSpec, StoreWriter};
pub use table_axis::TableAxis;
pub use table_columns::{ColumnDtype, ColumnSchema, table_columns};
pub use table_io::{
    read_ids, read_symbols, read_table, read_table_column, read_table_columns, read_table_layout,
    write_table,
};
pub use tile_reader::{
    BlockBuffers, CellBlocks, FilesystemLayerReader, LayerReader, SelectedBlock,
};
pub use tiling::{DEFAULT_CELL_BLOCK_SIZE, DEFAULT_FEATURE_BLOCK_SIZE, TileGrid, Tiling};
pub use value::LayerValue;
pub use write_options::{
    DEFAULT_NNZ_CHUNK_SIZE, DEFAULT_NNZ_SHARD_SIZE, DEFAULT_ZSTD_LEVEL, LayerWriteOptions,
};
