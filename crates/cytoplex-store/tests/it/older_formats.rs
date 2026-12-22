//! Stores of an older `format_version` still read (format.md §11, task 10.4).
//!
//! `tests/fixtures/stores/format_0_1/store.cpx` was written by cytoplex's 0.1 writer
//! (`514becb`, `uint32` `indices`) from `source.h5ad` beside it, with 64-cell by 16-gene
//! tiles and 32-entry inner chunks, so it has many tiles and chunks. The same source
//! converted today gives `uint16` `indices`, as every version from 0.2 on. Both must give the same
//! schema, tables and blocks, for every selection, and the old store must keep its
//! version (reading never upgrades it).

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used)]

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cytoplex_store::{
    AxisSelection, ConvertOptions, FORMAT_VERSION, FORMAT_VERSION_0_1, FORMAT_VERSION_0_2,
    LayerReader, LayerWriteOptions, SelectedBlock, TableAxis, TileGrid, Tiling,
    check_format_version, convert, read_atlas_schema, read_table, read_table_columns,
};
use serde_json::Value;
use zarrs::filesystem::FilesystemStore;

fn fixture() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tests/fixtures/stores/format_0_1")
}

fn indices_dtype(store: &Path, layer: &str) -> String {
    let path = store.join(format!("layers/{layer}/indices/zarr.json"));
    let metadata: Value = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
    metadata["data_type"].as_str().unwrap().to_owned()
}

fn blocks(
    store: &Path,
    layer: &str,
    cells: &AxisSelection,
    genes: &AxisSelection,
) -> Vec<SelectedBlock> {
    let schema = read_atlas_schema(store).unwrap();
    let grid = TileGrid::new(schema.n_cells, schema.n_features, schema.tiling).unwrap();
    let storage = Arc::new(FilesystemStore::new(store).unwrap());
    let reader = LayerReader::open(storage, "store", layer, grid).unwrap();
    reader
        .cell_blocks(cells, genes, NonZeroUsize::new(3).unwrap())
        .unwrap()
        .map(Result::unwrap)
        .collect()
}

#[test]
fn a_format_0_1_store_reads_as_its_source_converted_today() {
    let old = fixture().join("store.cpx");
    let storage = FilesystemStore::new(&old).unwrap();
    assert_eq!(
        check_format_version(&storage, "old").unwrap(),
        FORMAT_VERSION_0_1
    );
    let new_dir = tempfile::tempdir().unwrap();
    let new = new_dir.path().join("store.cpx");
    let options = ConvertOptions {
        tiling: Tiling {
            cell_block_size: 64,
            feature_block_size: 16,
        },
        layer_options: LayerWriteOptions {
            nnz_chunk_size: 32,
            nnz_shard_size: 512,
            zstd_level: 3,
        },
        ..ConvertOptions::default()
    };
    convert(&fixture().join("source.h5ad"), &new, &options).unwrap();
    let new_storage = FilesystemStore::new(&new).unwrap();
    assert_eq!(
        check_format_version(&new_storage, "new").unwrap(),
        FORMAT_VERSION
    );

    assert_eq!(
        read_atlas_schema(&old).unwrap(),
        read_atlas_schema(&new).unwrap()
    );
    for axis in [TableAxis::Cells, TableAxis::Features] {
        assert!(
            read_table(&old, axis)
                .unwrap()
                .equals_missing(&read_table(&new, axis).unwrap())
        );
    }
    let n_cells = read_atlas_schema(&old).unwrap().n_cells;
    let selections = [
        (AxisSelection::All, AxisSelection::All),
        (
            AxisSelection::All,
            AxisSelection::Indices(vec![0, 15, 16, 31, 39]),
        ),
        (AxisSelection::Range(50..200), AxisSelection::Range(10..30)),
        (
            AxisSelection::Indices(vec![0, 63, 64, n_cells - 1]),
            AxisSelection::All,
        ),
    ];
    for layer in ["counts", "umi"] {
        assert_eq!(indices_dtype(&old, layer), "uint32", "{layer}");
        assert_eq!(indices_dtype(&new, layer), "uint16", "{layer}");
        for (cells, genes) in &selections {
            let (before, after) = (
                blocks(&old, layer, cells, genes),
                blocks(&new, layer, cells, genes),
            );
            assert!(!before.is_empty());
            assert_eq!(before, after, "{layer} {cells:?} {genes:?}");
        }
    }
    // Reading never upgrades a store (format.md §11).
    assert_eq!(
        check_format_version(&storage, "old").unwrap(),
        FORMAT_VERSION_0_1
    );
}

/// `format_0_2/store.cpx` is what cytoplex 0.3.0, the last 0.2 writer, wrote from the 0.1
/// store beside it (tests/test_release.py checks its values against its plan run today).
#[test]
fn a_format_0_2_store_reads_with_uint16_indices() {
    let old = fixture().join("../format_0_2/store.cpx");
    let storage = FilesystemStore::new(&old).unwrap();
    assert_eq!(
        check_format_version(&storage, "old").unwrap(),
        FORMAT_VERSION_0_2
    );
    for layer in ["counts", "umi"] {
        assert_eq!(indices_dtype(&old, layer), "uint16", "{layer}");
        let all = AxisSelection::All;
        assert_eq!(
            blocks(&old, layer, &all, &all),
            blocks(&fixture().join("store.cpx"), layer, &all, &all),
            "{layer}"
        );
    }
}

/// Stores before 0.3 name the second axis `genes` (format.md §11.2). An old gene table may
/// have a column named `feature_id`, which was free then: it is read as `gene_id`. A store
/// that says 0.3 but has the old names (a development build wrote those) is refused.
#[test]
fn old_names_are_read_under_an_old_version_only() {
    let copy = tempfile::tempdir().unwrap();
    let store = copy.path();
    for name in ["zarr.json", "schema.json", "genes.parquet"] {
        std::fs::copy(
            fixture().join("../format_0_2/store.cpx").join(name),
            store.join(name),
        )
        .unwrap();
    }
    let old = read_table(store, TableAxis::Features).unwrap();
    assert_eq!(old.get_column_names()[..2], ["feature_id", "symbol"]);
    assert_eq!(
        read_atlas_schema(store).unwrap().features.columns[0].name,
        "feature_id"
    );

    // `symbol` stands in for a column of the file's own named `feature_id`.
    let mut renamed = old.clone();
    renamed
        .set_column_names(
            ["gene_id", "feature_id"]
                .into_iter()
                .map(str::to_owned)
                .chain(
                    old.get_column_names()[2..]
                        .iter()
                        .map(|name| name.to_string()),
                )
                .collect::<Vec<_>>()
                .as_slice(),
        )
        .unwrap();
    let file = std::fs::File::create(store.join("genes.parquet")).unwrap();
    polars::prelude::ParquetWriter::new(file)
        .finish(&mut renamed)
        .unwrap();
    let read = read_table(store, TableAxis::Features).unwrap();
    assert_eq!(read.get_column_names()[..2], ["feature_id", "gene_id"]);
    let ids = cytoplex_store::read_ids(store, TableAxis::Features, 40).unwrap();
    assert_eq!(
        Some(ids[0].as_str()),
        old.column("feature_id").unwrap().str().unwrap().get(0)
    );
    let own = read_table_columns(store, TableAxis::Features, &["gene_id"], 40).unwrap();
    assert_eq!(own.get_column_names(), ["gene_id"]);
    assert!(
        own.column("gene_id")
            .unwrap()
            .equals_missing(read.column("gene_id").unwrap())
    );

    let root = std::fs::read_to_string(store.join("zarr.json")).unwrap();
    std::fs::write(store.join("zarr.json"), root.replace("0.2", "0.3")).unwrap();
    let error = read_atlas_schema(store).unwrap_err();
    assert_eq!(error.code(), "CP-E122");
    assert!(error.to_string().contains("n_genes"), "{error}");
}

/// `read_layer` checks the root's version too: a 0.1 store's `uint32` indices read, and
/// `uint16` indices under a 0.1 root are refused (format.md §4.2).
#[test]
fn read_layer_follows_the_root_version() {
    let old = fixture().join("store.cpx");
    let schema = read_atlas_schema(&old).unwrap();
    let values: cytoplex_store::CsrMatrix<u32> = cytoplex_store::read_layer(
        &old,
        "umi",
        schema.n_cells,
        schema.n_features,
        schema.tiling,
    )
    .unwrap();
    assert!(!values.indices.is_empty());

    let dir = tempfile::tempdir().unwrap();
    let tiling = Tiling {
        cell_block_size: 2,
        feature_block_size: 2,
    };
    let matrix = cytoplex_store::CsrMatrix {
        n_cells: 2,
        n_features: 3,
        indptr: vec![0, 2, 3],
        indices: vec![0, 2, 1],
        data: vec![1.0_f32, 2.0, 3.0],
    };
    cytoplex_store::write_layer(
        dir.path(),
        "x",
        &matrix,
        tiling,
        &LayerWriteOptions::default(),
    )
    .unwrap();
    let read = || cytoplex_store::read_layer::<f32>(dir.path(), "x", 2, 3, tiling);
    assert_eq!(read().unwrap(), matrix);
    let root = |version: &str| {
        std::fs::write(
            dir.path().join("zarr.json"),
            format!(
                r#"{{"zarr_format":3,"node_type":"group","attributes":{{"cytoplex":{{"format_version":"{version}"}}}}}}"#
            ),
        )
        .unwrap();
    };
    root(FORMAT_VERSION);
    assert_eq!(read().unwrap(), matrix);
    root(FORMAT_VERSION_0_1);
    let Err(error) = read() else {
        panic!("uint16 indices under a 0.1 root must be refused")
    };
    assert_eq!(error.code(), "CP-E107");
}
