//! A store with several modalities (format.md §2.2, issue #53): each modality and the joint
//! level read back exactly, cells differ per modality and match by `cell_id`, the bytes are
//! those of a store of its own (§10.3), nothing exists at the target until the whole tree is
//! written (§10.1), a store without modalities has no trace of them (§8), and damage is a
//! coded error, never wrong data. The kill test is in `store_writer_kill.rs`.

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use cytoplex_core::{Axis, ModalityEntry};
use cytoplex_error::CytoplexError;
use cytoplex_store::{
    AtlasSource, CellBlock, ConcatOptions, CsrMatrix, Embedding, FloatValues, Graph, ImportSource,
    LayerSpec, LayerWriteOptions, MultimodalStore, SinkH5adOptions, StoreLayout, StoreWriter,
    TableAxis, TileGrid, Tiling, ValueDtype, check_target, concat, open_atlas_schema,
    protected_paths, read_atlas_schema, read_embedding, read_graph, read_ids, read_layer,
    sink_h5ad,
};
use polars::prelude::{DataFrame, IntoColumn, NamedFrom, Series};
use serde_json::Value;

const TILING: Tiling = Tiling {
    cell_block_size: 2,
    feature_block_size: 1,
};
/// Two features per block for RNA, more than the root's: `G` is each modality's own.
const RNA_G: u64 = 2;
const PROTEIN_G: u64 = 3;

const RNA: [&str; 5] = ["a", "b", "c", "d", "e"];
/// Lacks `b` and `d`, adds `f`, in an order of its own.
const PROTEIN: [&str; 4] = ["f", "c", "a", "e"];
const ROOT: [&str; 6] = ["a", "b", "c", "d", "e", "f"];

fn table(id_column: &str, ids: &[&str]) -> DataFrame {
    DataFrame::new(
        ids.len(),
        vec![Series::new(id_column.into(), ids.to_vec()).into_column()],
    )
    .unwrap()
}

fn features(prefix: &str, n: usize) -> DataFrame {
    let ids: Vec<String> = (0..n).map(|feature| format!("{prefix}{feature}")).collect();
    DataFrame::new(n, vec![Series::new("feature_id".into(), ids).into_column()]).unwrap()
}

fn counts_layer() -> Vec<LayerSpec> {
    vec![LayerSpec {
        name: "counts".to_owned(),
        dtype: ValueDtype::U32,
        options: LayerWriteOptions {
            nnz_chunk_size: 2,
            nnz_shard_size: 4,
            zstd_level: 3,
        },
    }]
}

/// A dense matrix with values from `first`.
fn dense(n_cells: u64, n_features: u64, first: u32) -> CsrMatrix<u32> {
    CsrMatrix {
        n_cells,
        n_features,
        indptr: (0..=n_cells).map(|row| row * n_features).collect(),
        indices: (0..n_cells).flat_map(|_| 0..n_features as u32).collect(),
        data: (first..).take((n_cells * n_features) as usize).collect(),
    }
}

fn rna_matrix() -> CsrMatrix<u32> {
    dense(5, 4, 1)
}

fn protein_matrix() -> CsrMatrix<u32> {
    dense(4, 3, 100)
}

fn block(matrix: &CsrMatrix<u32>) -> CellBlock {
    CellBlock::from_u32(
        matrix.indptr.clone(),
        matrix.indices.clone(),
        matrix.data.clone(),
        matrix.n_features,
    )
    .unwrap()
}

fn embedding(name: &str, n_cells: usize) -> Embedding {
    Embedding {
        name: name.to_owned(),
        axis: Axis::Cells,
        width: 2,
        values: FloatValues::F32((0..2 * n_cells).map(|value| value as f32 - 3.5).collect()),
        pca: None,
    }
}

fn joint_graph() -> Graph {
    Graph {
        name: "wnn".to_owned(),
        indptr: vec![0, 1, 2, 2, 2, 2, 3],
        indices: vec![5, 0, 1],
        weights: FloatValues::F32(vec![0.5, 0.0, 1.0]),
    }
}

fn joint_writer(target: &Path) -> StoreWriter {
    joint_writer_as(StoreLayout::Folder, target)
}

fn joint_writer_as(layout: StoreLayout, target: &Path) -> StoreWriter {
    StoreWriter::create_as(layout, target, &features("g", 0), &[], TILING, false).unwrap()
}

/// Write one finished modality with the matrix `matrix` and an `X_pca` of its own.
fn write_modality(
    root: &mut StoreWriter,
    name: &str,
    cells: &[&str],
    matrix: &CsrMatrix<u32>,
    feature_block_size: u64,
) {
    let table_of_features = features(name, matrix.n_features as usize);
    let mut writer = root
        .modality(
            name,
            &table_of_features,
            &counts_layer(),
            feature_block_size,
        )
        .unwrap();
    writer.push(&[block(matrix)]).unwrap();
    writer.add_embedding(embedding("X_pca", cells.len()));
    writer.finish(&table("cell_id", cells), None).unwrap();
}

/// RNA and protein over different cells, with a joint embedding and graph.
fn write_cite(target: &Path) {
    write_cite_as(StoreLayout::Folder, target);
}

/// [`write_cite`] in the form `layout`.
pub fn write_cite_as(layout: StoreLayout, target: &Path) {
    let mut root = joint_writer_as(layout, target);
    // "rna" after "protein" in byte order: the list keeps the order given.
    write_modality(&mut root, "rna", &RNA, &rna_matrix(), RNA_G);
    write_modality(&mut root, "protein", &PROTEIN, &protein_matrix(), PROTEIN_G);
    assert_eq!(root.joint_cell_ids().unwrap(), ROOT);
    root.add_embedding(embedding("X_pca", ROOT.len()));
    root.add_graph(joint_graph());
    root.finish(&table("cell_id", &ROOT), None).unwrap();
}

pub fn cite() -> (tempfile::TempDir, PathBuf) {
    let parent = tempfile::tempdir().unwrap();
    let target = parent.path().join("cite.cpx");
    write_cite(&target);
    (parent, target)
}

fn read_counts(store: &Path) -> Result<CsrMatrix<u32>, CytoplexError> {
    let schema = open_atlas_schema(store)?;
    read_layer(
        store,
        "counts",
        schema.n_cells,
        schema.n_features,
        schema.tiling,
    )
}

fn read_json(path: &Path) -> Value {
    serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap()
}

fn edit_json(path: &Path, change: impl FnOnce(&mut Value)) {
    let mut value = read_json(path);
    change(&mut value);
    std::fs::write(path, serde_json::to_vec_pretty(&value).unwrap()).unwrap();
}

/// Every file of `store` by relative path, each `provenance.json` as the checksum rule of
/// format.md §10.3 compares it.
fn files(store: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(root: &Path, folder: &Path, found: &mut BTreeMap<String, Vec<u8>>) {
        for entry in std::fs::read_dir(folder).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(root, &path, found);
                continue;
            }
            let mut bytes = std::fs::read(&path).unwrap();
            if path.file_name().unwrap() == "provenance.json" {
                let mut provenance: Value = serde_json::from_slice(&bytes).unwrap();
                provenance.as_object_mut().unwrap().remove("run").unwrap();
                bytes = provenance.to_string().into_bytes();
            }
            let name = path.strip_prefix(root).unwrap();
            found.insert(name.to_string_lossy().replace('\\', "/"), bytes);
        }
    }
    let mut found = BTreeMap::new();
    walk(store, store, &mut found);
    found
}

fn entry(name: &str, same_cells: bool) -> ModalityEntry {
    ModalityEntry {
        name: name.to_owned(),
        same_cells,
    }
}

#[test]
fn modalities_and_the_joint_level_round_trip() {
    let (_parent, target) = cite();
    let store = MultimodalStore::open(&target).unwrap();
    assert_eq!(
        store.schema().modalities,
        [entry("rna", false), entry("protein", false)]
    );
    assert_eq!((store.schema().n_cells, store.schema().n_features), (6, 0));
    let names: Vec<_> = store.modalities().iter().map(|found| &found.name).collect();
    assert_eq!(names, ["rna", "protein"]);

    let rna = store.modality("rna").unwrap();
    assert_eq!(read_counts(&rna.path).unwrap(), rna_matrix());
    assert_eq!(rna.schema.tiling.feature_block_size, RNA_G);
    let protein = store.modality("protein").unwrap();
    assert_eq!(read_counts(&protein.path).unwrap(), protein_matrix());
    assert_eq!(protein.schema.tiling.feature_block_size, PROTEIN_G);
    assert_eq!(
        read_ids(&protein.path, TableAxis::Features, 3).unwrap(),
        ["protein0", "protein1", "protein2"]
    );
    // One name at three levels, each over its own cells.
    for (path, n_cells) in [(&target, 6), (&rna.path, 5), (&protein.path, 4)] {
        assert_eq!(
            read_embedding(path, "X_pca").unwrap(),
            embedding("X_pca", n_cells)
        );
    }
    assert_eq!(read_graph(&target, "wnn").unwrap(), joint_graph());

    // Cells match by ID, in the modality's order.
    assert_eq!(store.cell_rows("rna").unwrap(), [0, 1, 2, 3, 4]);
    assert_eq!(store.cell_rows("protein").unwrap(), [5, 2, 0, 4]);
    let missing = store.modality("Protein").unwrap_err();
    assert_eq!(missing.code(), "CP-E132");
    assert!(missing.to_string().contains("'protein'"), "{missing}");
}

#[test]
fn a_modality_has_the_bytes_of_a_store_of_its_own() {
    let (parent, target) = cite();
    let alone = parent.path().join("rna.cpx");
    let tiling = Tiling {
        feature_block_size: RNA_G,
        ..TILING
    };
    let mut writer =
        StoreWriter::create(&alone, &features("rna", 4), &counts_layer(), tiling, false).unwrap();
    writer.push(&[block(&rna_matrix())]).unwrap();
    writer.add_embedding(embedding("X_pca", 5));
    writer.finish(&table("cell_id", &RNA), None).unwrap();
    assert_eq!(files(&target.join("modalities/rna")), files(&alone));

    // And the whole tree is the same on every write, every provenance.json included.
    let again = parent.path().join("again.cpx");
    write_cite(&again);
    assert_eq!(files(&target), files(&again));
    let provenances = files(&target)
        .into_keys()
        .filter(|name| name.ends_with("provenance.json"));
    assert_eq!(provenances.count(), 3);
}

#[test]
fn the_root_holds_only_the_joint_level() {
    let (_parent, target) = cite();
    let top: Vec<String> = files(&target)
        .into_keys()
        .filter(|name| !name.starts_with("modalities/") && !name.contains("/c/"))
        .collect();
    assert_eq!(
        top,
        [
            "cells.parquet",
            "embeddings/X_pca/zarr.json",
            "embeddings/zarr.json",
            "features.parquet",
            "graphs/wnn/data/zarr.json",
            "graphs/wnn/indices/zarr.json",
            "graphs/wnn/indptr/zarr.json",
            "graphs/wnn/zarr.json",
            "graphs/zarr.json",
            "layers/zarr.json",
            "provenance.json",
            "schema.json",
            "zarr.json",
        ]
    );
    assert!(target.join("modalities/zarr.json").is_file());
    let schema = std::fs::read_to_string(target.join("schema.json")).unwrap();
    assert!(schema.find("\"graphs\"").unwrap() < schema.find("\"modalities\"").unwrap());
    let provenance = read_json(&target.join("provenance.json"));
    assert_eq!(provenance["plan"], Value::Null);
    assert_eq!(provenance["source"], Value::Null);
    for name in ["rna", "protein"] {
        assert_eq!(
            read_json(&target.join("modalities").join(name).join("zarr.json")),
            read_json(&target.join("zarr.json"))
        );
    }
}

#[test]
fn same_cells_needs_the_same_order() {
    let parent = tempfile::tempdir().unwrap();
    let target = parent.path().join("same.cpx");
    let mut root = joint_writer(&target);
    let matrix = dense(3, 2, 1);
    write_modality(&mut root, "rna", &["a", "b", "c"], &matrix, 1);
    write_modality(&mut root, "same", &["a", "b", "c"], &matrix, 1);
    write_modality(&mut root, "reordered", &["b", "a", "c"], &matrix, 1);
    root.finish(&table("cell_id", &["a", "b", "c"]), None)
        .unwrap();
    let store = MultimodalStore::open(&target).unwrap();
    assert_eq!(
        store.schema().modalities,
        [
            entry("rna", true),
            entry("same", true),
            entry("reordered", false)
        ]
    );
    assert_eq!(store.cell_rows("same").unwrap(), [0, 1, 2]);
    assert_eq!(store.cell_rows("reordered").unwrap(), [1, 0, 2]);

    // A wrong flag is found before two modalities are read side by side.
    edit_json(&target.join("schema.json"), |schema| {
        schema["modalities"][2]["same_cells"] = true.into();
    });
    let store = MultimodalStore::open(&target).unwrap();
    let error = store.cell_rows("reordered").unwrap_err();
    assert_eq!(error.code(), "CP-E122");
    assert!(error.to_string().contains("same_cells true"), "{error}");
}

#[test]
fn a_store_without_modalities_has_no_trace_of_them() {
    let parent = tempfile::tempdir().unwrap();
    let target = parent.path().join("plain.cpx");
    let mut writer =
        StoreWriter::create(&target, &features("g", 4), &counts_layer(), TILING, false).unwrap();
    writer.push(&[block(&rna_matrix())]).unwrap();
    writer.finish(&table("cell_id", &RNA), None).unwrap();
    let names: Vec<String> = files(&target)
        .into_keys()
        .filter(|name| !name.contains("/c/"))
        .collect();
    assert_eq!(
        names,
        [
            "cells.parquet",
            "embeddings/zarr.json",
            "features.parquet",
            "graphs/zarr.json",
            "layers/counts/data/zarr.json",
            "layers/counts/indices/zarr.json",
            "layers/counts/indptr/zarr.json",
            "layers/counts/tile_offsets/zarr.json",
            "layers/counts/zarr.json",
            "layers/zarr.json",
            "provenance.json",
            "schema.json",
            "zarr.json",
        ]
    );
    assert_eq!(
        read_json(&target.join("schema.json")).get("modalities"),
        None
    );
    assert!(
        MultimodalStore::open(&target)
            .unwrap()
            .modalities()
            .is_empty()
    );
}

#[test]
fn what_reads_one_matrix_refuses_a_root_with_modalities() {
    let (parent, target) = cite();
    let out = parent.path().join("out.cpx");
    let errors = [
        sink_h5ad(
            &target,
            &parent.path().join("out.h5ad"),
            &SinkH5adOptions::default(),
        )
        .unwrap_err(),
        concat(
            &[target.join("modalities/rna"), target.clone()],
            &out,
            &ConcatOptions::default(),
        )
        .unwrap_err(),
    ];
    for error in errors {
        assert_eq!(error.code(), "CP-E131", "{error}");
        assert!(error.to_string().contains("'rna', 'protein'"), "{error}");
        let folder = target.join("modalities").join("rna").display().to_string();
        assert!(error.hint().contains(&folder), "{}", error.hint());
    }
    assert!(!out.exists());
}

/// Write `cite.cpx`, damage it, and give the error of opening it.
#[test]
fn a_scan_opens_the_joint_level_and_each_modality() {
    for layout in [StoreLayout::Folder, StoreLayout::File] {
        let parent = tempfile::tempdir().unwrap();
        let target = parent.path().join("cite.cpx");
        write_cite_as(layout, &target);
        let store = AtlasSource::scan_store(&target).unwrap();
        let schema = store.schema().unwrap();
        assert_eq!(schema.modality_names(), ["rna", "protein"]);
        assert_eq!(store.embedding("X_pca").unwrap().width, 2);
        assert_eq!(store.graph("wnn").unwrap(), joint_graph());
        let rna = store.modality("rna").unwrap();
        assert_eq!(rna.path(), target.join("modalities").join("rna"));
        assert_eq!(rna.ids(TableAxis::Cells, 5).unwrap(), RNA);
        let grid = TileGrid::new(5, 4, rna.schema().unwrap().tiling).unwrap();
        rna.layer_reader("counts", grid).unwrap();

        // Another store of the same content: neither is the one scanned any more.
        let other = parent.path().join("other.cpx");
        write_cite_as(layout, &other);
        if layout == StoreLayout::Folder {
            std::fs::remove_dir_all(&target).unwrap();
        }
        std::fs::rename(&other, &target).unwrap();
        for error in [
            store.modality("rna").unwrap_err(),
            store.schema().unwrap_err(),
            rna.schema().unwrap_err(),
            rna.ids(TableAxis::Cells, 5).unwrap_err(),
        ] {
            assert_eq!(error.code(), "CP-E127", "{error}");
        }
    }
}

#[test]
fn the_whole_store_of_a_modality() {
    for layout in [StoreLayout::Folder, StoreLayout::File] {
        let parent = tempfile::tempdir().unwrap();
        let target = parent.path().join("cite.cpx");
        write_cite_as(layout, &target);
        let whole = target.canonicalize().unwrap();
        for part in [target.clone(), target.join("modalities/rna")] {
            assert!(protected_paths(&part).contains(&whole), "{part:?}");
        }
        // A folder that is only named so, outside a store.
        let other = parent.path().join("modalities").join("x");
        std::fs::create_dir_all(&other).unwrap();
        assert_eq!(protected_paths(&other), [other.canonicalize().unwrap()]);
    }
}

fn damaged(change: impl FnOnce(&Path)) -> CytoplexError {
    let (_parent, target) = cite();
    change(&target);
    MultimodalStore::open(&target).unwrap_err()
}

#[test]
fn a_damaged_tree_is_refused() {
    let schema = "schema.json";
    let cases: Vec<(&str, CytoplexError)> = vec![
        (
            "its modality 'protein' is missing or incomplete (no such folder)",
            damaged(|store| std::fs::remove_dir_all(store.join("modalities/protein")).unwrap()),
        ),
        (
            "its modality 'rna' is missing or incomplete (no root zarr.json)",
            damaged(|store| std::fs::remove_file(store.join("modalities/rna/zarr.json")).unwrap()),
        ),
        (
            "its modality 'rna' has format_version '0.2', not the root's '0.3'",
            damaged(|store| {
                edit_json(&store.join("modalities/rna/zarr.json"), |group| {
                    group["attributes"]["cytoplex"]["format_version"] = "0.2".into();
                });
            }),
        ),
        (
            "its modality 'rna' has format_version '0.9', not the root's '0.3'",
            damaged(|store| {
                edit_json(&store.join("modalities/rna/zarr.json"), |group| {
                    group["attributes"]["cytoplex"]["format_version"] = "0.9".into();
                });
            }),
        ),
        (
            "it lists modalities, which format_version 0.2 does not have",
            damaged(|store| {
                edit_json(&store.join("zarr.json"), |group| {
                    group["attributes"]["cytoplex"]["format_version"] = "0.2".into();
                });
            }),
        ),
        (
            "its modality 'rna' lists modalities itself",
            damaged(|store| {
                let root = std::fs::read(store.join(schema)).unwrap();
                std::fs::write(store.join("modalities/rna/schema.json"), root).unwrap();
            }),
        ),
        (
            "its modality 'rna' has cell_block_size 4, not the root's 2",
            damaged(|store| {
                edit_json(&store.join("modalities/rna/schema.json"), |schema| {
                    schema["tiling"]["cell_block_size"] = 4.into();
                });
            }),
        ),
        (
            "its modality 'rna' (same_cells true) has 5 cells, but the root has 6",
            damaged(|store| {
                edit_json(&store.join(schema), |schema| {
                    schema["modalities"][0]["same_cells"] = true.into();
                });
            }),
        ),
        (
            "it lists a modality named '../rna'",
            damaged(|store| {
                edit_json(&store.join(schema), |schema| {
                    schema["modalities"][0]["name"] = "../rna".into();
                });
            }),
        ),
        (
            "it lists the modality 'RNA' twice",
            damaged(|store| {
                edit_json(&store.join(schema), |schema| {
                    schema["modalities"][1]["name"] = "RNA".into();
                });
            }),
        ),
        (
            "it cannot have features or layers itself",
            damaged(|store| {
                edit_json(&store.join(schema), |schema| {
                    schema["n_features"] = 3.into()
                });
            }),
        ),
    ];
    for (expected, error) in cases {
        assert_eq!(error.code(), "CP-E122", "{expected}: {error}");
        assert!(error.to_string().contains(expected), "{expected}: {error}");
    }
}

#[test]
fn a_folder_that_is_not_listed_is_ignored() {
    let (_parent, target) = cite();
    std::fs::create_dir(target.join("modalities/atac")).unwrap();
    let store = MultimodalStore::open(&target).unwrap();
    assert_eq!(store.modalities().len(), 2);
}

#[test]
fn a_modality_cell_that_the_root_lacks_is_found() {
    let (_parent, target) = cite();
    // The same number of cells, one of them another.
    std::fs::remove_file(target.join("cells.parquet")).unwrap();
    cytoplex_store::write_table(
        &target,
        TableAxis::Cells,
        &table("cell_id", &["a", "b", "c", "d", "e", "other"]),
        TILING,
    )
    .unwrap();
    let error = MultimodalStore::open(&target)
        .unwrap()
        .cell_rows("protein")
        .unwrap_err();
    assert_eq!(error.code(), "CP-E122");
    assert!(error.to_string().contains("has cell 'f'"), "{error}");
}

#[test]
fn a_lost_chunk_of_a_modality_is_an_error_and_an_empty_one_is_not() {
    let parent = tempfile::tempdir().unwrap();
    let target = parent.path().join("lost.cpx");
    // Rows 2 and 3 (the second cell block) hold nothing, so its indptr chunk is not written.
    let matrix = CsrMatrix {
        n_cells: 6,
        n_features: 2,
        indptr: vec![0, 1, 2, 2, 2, 3, 4],
        indices: vec![0, 1, 0, 1],
        data: vec![1, 2, 3, 4],
    };
    let zeros = Embedding {
        values: FloatValues::F32(vec![
            1.0, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 5.0, 6.0, 7.0, 8.0,
        ]),
        ..embedding("X_lsi", 6)
    };
    let mut root = joint_writer(&target);
    let mut writer = root
        .modality("rna", &features("g", 2), &counts_layer(), 2)
        .unwrap();
    writer.push(&[block(&matrix)]).unwrap();
    writer.add_embedding(zeros.clone());
    writer.finish(&table("cell_id", &ROOT), None).unwrap();
    root.finish(&table("cell_id", &ROOT), None).unwrap();

    let rna = target.join("modalities/rna");
    let indptr = rna.join("layers/counts/indptr/c");
    let lsi = rna.join("embeddings/X_lsi");
    assert!(!indptr.join("1/0/0").exists() && !lsi.join("c/1/0").exists());
    assert_eq!(
        read_json(&lsi.join("zarr.json"))["attributes"]["cytoplex"]["empty_chunks"],
        serde_json::json!([1])
    );
    assert_eq!(read_counts(&rna).unwrap(), matrix);
    assert_eq!(read_embedding(&rna, "X_lsi").unwrap(), zeros);

    std::fs::remove_file(indptr.join("2/0/0")).unwrap();
    std::fs::remove_file(lsi.join("c/2/0")).unwrap();
    assert_eq!(read_counts(&rna).unwrap_err().code(), "CP-E107");
    let error = read_embedding(&rna, "X_lsi").unwrap_err();
    assert_eq!(error.code(), "CP-E126", "{error}");
}

/// The names in `folder`.
fn names(folder: &Path) -> Vec<String> {
    std::fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().to_string_lossy().into_owned())
        .collect()
}

#[test]
fn an_unfinished_tree_leaves_nothing() {
    let parent = tempfile::tempdir().unwrap();
    let target = parent.path().join("cite.cpx");

    // A finished modality alone is not a store yet.
    let mut root = joint_writer(&target);
    write_modality(&mut root, "rna", &RNA, &rna_matrix(), RNA_G);
    assert!(!target.exists());
    drop(root);
    assert!(names(parent.path()).is_empty());

    // The second modality is dropped, still open, or failed by its last check.
    for case in ["dropped", "open", "cancelled"] {
        let mut root = joint_writer(&target);
        write_modality(&mut root, "rna", &RNA, &rna_matrix(), RNA_G);
        let mut protein = root
            .modality("protein", &features("p", 3), &counts_layer(), PROTEIN_G)
            .unwrap();
        protein.push(&[block(&protein_matrix())]).unwrap();
        let mut open = None;
        match case {
            "dropped" => drop(protein),
            "open" => open = Some(protein),
            _ => {
                let cancel = || {
                    Err(CytoplexError::StoreIo {
                        operation: "cancel".to_owned(),
                        path: String::new(),
                        detail: String::new(),
                    })
                };
                protein
                    .finish_checked(&table("cell_id", &PROTEIN), None, &cancel)
                    .unwrap_err();
            }
        }
        assert_eq!(root.joint_cell_ids().unwrap_err().code(), "CP-E110");
        let error = root.finish(&table("cell_id", &ROOT), None).unwrap_err();
        assert_eq!(error.code(), "CP-E110", "{case}");
        assert!(
            error.to_string().contains("'protein' was not finished"),
            "{case}: {error}"
        );
        drop(open);
        assert!(names(parent.path()).is_empty(), "{case}");
    }

    // The root lacks a cell of a modality.
    let mut root = joint_writer(&target);
    write_modality(&mut root, "protein", &PROTEIN, &protein_matrix(), PROTEIN_G);
    let error = root.finish(&table("cell_id", &RNA), None).unwrap_err();
    assert_eq!(error.code(), "CP-E112");
    assert!(
        error
            .to_string()
            .contains("lacks the cell 'f' of modality 'protein'"),
        "{error}"
    );
    assert!(names(parent.path()).is_empty());
}

#[test]
fn a_modality_is_refused_where_it_cannot_be() {
    let parent = tempfile::tempdir().unwrap();
    let start = |root: &mut StoreWriter, name: &str| {
        root.modality(name, &features("g", 2), &counts_layer(), 1)
            .err()
            .map(|error| error.code().to_owned())
    };
    let mut root = joint_writer(&parent.path().join("a.cpx"));
    assert_eq!(start(&mut root, "a/b").as_deref(), Some("CP-E102"));
    assert_eq!(start(&mut root, "..").as_deref(), Some("CP-E102"));
    assert_eq!(start(&mut root, "Zarr.json").as_deref(), Some("CP-E102"));
    let mut rna = root.modality("rna", &features("g", 0), &[], RNA_G).unwrap();
    assert_eq!(start(&mut root, "RNA").as_deref(), Some("CP-E103"));
    assert_eq!(start(&mut rna, "nested").as_deref(), Some("CP-E104"));
    let zero = root.modality("zero", &features("g", 1), &[], 0);
    assert_eq!(zero.err().unwrap().code(), "CP-E104");

    let mut with_features = StoreWriter::create(
        &parent.path().join("b.cpx"),
        &features("g", 2),
        &[],
        TILING,
        false,
    )
    .unwrap();
    assert_eq!(start(&mut with_features, "rna").as_deref(), Some("CP-E104"));
    let mut with_layers = StoreWriter::create(
        &parent.path().join("c.cpx"),
        &features("g", 0),
        &counts_layer(),
        TILING,
        false,
    )
    .unwrap();
    assert_eq!(start(&mut with_layers, "rna").as_deref(), Some("CP-E104"));
}

#[test]
fn a_modality_is_never_written_in_place() {
    let (_parent, target) = cite();
    let before = files(&target);
    for name in ["rna", "atac", "rna/inner.cpx"] {
        let inside = target.join("modalities").join(name);
        for overwrite in [false, true] {
            let error = check_target(&inside, overwrite).unwrap_err();
            assert_eq!(error.code(), "CP-E118", "{name}");
        }
        let error = StoreWriter::create(&inside, &features("g", 1), &[], TILING, true)
            .err()
            .unwrap();
        assert_eq!(error.code(), "CP-E118", "{name}");
    }
    assert_eq!(files(&target), before);

    // Only a store's folder of that name is meant.
    let parent = tempfile::tempdir().unwrap();
    let folder = parent.path().join("modalities");
    std::fs::create_dir(&folder).unwrap();
    check_target(&folder.join("rna.cpx"), false).unwrap();
}

#[test]
fn a_tree_replaces_a_store_only_when_asked() {
    let (_parent, target) = cite();
    let refused = StoreWriter::create(&target, &features("g", 0), &[], TILING, false);
    assert_eq!(refused.err().unwrap().code(), "CP-E118");
    let mut root = StoreWriter::create(&target, &features("g", 0), &[], TILING, true).unwrap();
    write_modality(&mut root, "atac", &RNA, &rna_matrix(), 1);
    assert_eq!(
        MultimodalStore::open(&target).unwrap().modalities().len(),
        2
    );
    root.finish(&table("cell_id", &RNA), None).unwrap();
    let store = MultimodalStore::open(&target).unwrap();
    assert_eq!(store.schema().modalities, [entry("atac", true)]);
    assert!(!target.join("modalities/rna").exists());
}

#[test]
fn the_source_names_its_member_only_when_given() {
    let parent = tempfile::tempdir().unwrap();
    let target = parent.path().join("source.cpx");
    let source = |member: Option<&str>| ImportSource {
        kind: "h5mu".to_owned(),
        path: "cite.h5mu".to_owned(),
        sha256: "00".repeat(32),
        member: member.map(str::to_owned),
    };
    let mut root = joint_writer(&target);
    let rna = root.modality("rna", &features("g", 1), &[], 1).unwrap();
    rna.finish(&table("cell_id", &RNA), Some(&source(Some("mod/rna"))))
        .unwrap();
    root.finish(&table("cell_id", &RNA), Some(&source(None)))
        .unwrap();
    let keys = |path: &str| {
        let provenance = read_json(&target.join(path));
        let source = provenance["source"].as_object().unwrap().clone();
        source.into_iter().map(|(key, _)| key).collect::<Vec<_>>()
    };
    assert_eq!(keys("provenance.json"), ["kind", "path", "sha256"]);
    assert_eq!(
        keys("modalities/rna/provenance.json"),
        ["kind", "path", "sha256", "member"]
    );
    assert_eq!(
        read_json(&target.join("modalities/rna/provenance.json"))["source"]["member"],
        "mod/rna"
    );
}

#[test]
fn readers_ignore_extra_attributes_of_embeddings_and_graphs() {
    let (_parent, target) = cite();
    for member in ["embeddings/X_pca", "graphs/wnn"] {
        edit_json(&target.join(member).join("zarr.json"), |node| {
            node["attributes"]["cytoplex"]["extra"] = serde_json::json!({"values": [1, 2]});
            node["attributes"]["other"] = 1.into();
        });
    }
    assert_eq!(
        read_embedding(&target, "X_pca").unwrap(),
        embedding("X_pca", 6)
    );
    assert_eq!(read_graph(&target, "wnn").unwrap(), joint_graph());
    assert_eq!(read_atlas_schema(&target).unwrap().embeddings.len(), 1);
}
