//! A one-file store (format.md §14, issue #75) reads as the folder with the same files does,
//! for every reader and every format version, on disk and over HTTP; a file that is not one,
//! or a damaged one, is a coded error that says what to do, never wrong data. The reader
//! suites run on one-file stores too (`backends.rs`).

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_store::{
    ConcatOptions, MultimodalStore, OnDuplicateIds, SinkH5adOptions, StoreStorage, TableAxis,
    check_format_version, concat, open_atlas_schema, read_atlas_schema, read_embedding, read_graph,
    read_layer, read_store_file, read_table, sink_h5ad,
};
use zarrs::storage::{ReadableStorageTraits, StoreKey};

use crate::modalities::cite;
use crate::zip_files::{Entry, folder_entries, zip};

fn fixture(version: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/stores")
        .join(version)
        .join("store.cpx")
}

/// `folder` as a one-file store in `parent`.
fn as_file(folder: &Path, parent: &Path, name: &str) -> PathBuf {
    let file = parent.join(name);
    std::fs::write(&file, zip(&folder_entries(folder), false)).unwrap();
    file
}

/// Everything a store of one matrix holds is the same in `left` and `right`.
fn assert_same(left: &Path, right: &Path) {
    let schema = read_atlas_schema(left).unwrap();
    assert_eq!(schema, read_atlas_schema(right).unwrap());
    for axis in [TableAxis::Cells, TableAxis::Features] {
        let (left, right) = (read_table(left, axis), read_table(right, axis));
        assert!(left.unwrap().equals_missing(&right.unwrap()));
    }
    for layer in &schema.layers {
        let read = |store: &Path| {
            let (cells, features) = (schema.n_cells, schema.n_features);
            read_layer::<f32>(store, &layer.name, cells, features, schema.tiling)
        };
        match (read(left), read(right)) {
            (Ok(left), Ok(right)) => assert_eq!(left, right),
            // A `uint32` layer: the same refusal, apart from the path.
            (left, right) => assert_eq!(left.unwrap_err().code(), right.unwrap_err().code()),
        }
    }
    for embedding in &schema.embeddings {
        let read = |store: &Path| read_embedding(store, &embedding.name).unwrap();
        assert_eq!(read(left), read(right));
    }
    for graph in &schema.graphs {
        let read = |store: &Path| read_graph(store, &graph.name).unwrap();
        assert_eq!(read(left), read(right));
    }
}

#[test]
fn stores_of_every_format_read_the_same_from_one_file() {
    let parent = tempfile::tempdir().unwrap();
    for version in ["format_0_1", "format_0_2"] {
        let folder = fixture(version);
        for (name, zip64) in [("small.cpx", false), ("wide.cpx", true)] {
            let file = parent.path().join(name);
            std::fs::write(&file, zip(&folder_entries(&folder), zip64)).unwrap();
            assert_same(&folder, &file);
            let provenance = |store: &Path| read_store_file(store, "provenance.json").unwrap();
            assert_eq!(provenance(&folder), provenance(&file));
            let versions = [&folder, &file]
                .map(|store| check_format_version(&StoreStorage::open(store).unwrap(), "store"));
            let [left, right] = versions.map(Result::unwrap);
            assert_eq!(left, right, "{version}");
        }
    }
}

#[test]
fn modalities_read_the_same_from_one_file() {
    let (parent, folder) = cite();
    let file = as_file(&folder, parent.path(), "one.cpx");
    assert_same(&folder, &file);
    let (left, right) = (
        MultimodalStore::open(&folder).unwrap(),
        MultimodalStore::open(&file).unwrap(),
    );
    assert_eq!(left.schema(), right.schema());
    for name in ["rna", "protein"] {
        let path = &right.modality(name).unwrap().path;
        assert_same(&left.modality(name).unwrap().path, path);
        assert_eq!(
            left.cell_rows(name).unwrap(),
            right.cell_rows(name).unwrap()
        );
        assert_eq!(
            open_atlas_schema(path).unwrap(),
            left.modality(name).unwrap().schema
        );
    }
    // What is not there is not found, in a file as in a folder.
    let code = |store: &Path| {
        let absent = store.join("modalities/atac");
        open_atlas_schema(&absent).unwrap_err().code()
    };
    assert_eq!(code(&file), code(&folder));
}

#[test]
fn a_concat_and_an_export_take_one_file() {
    let parent = tempfile::tempdir().unwrap();
    let folder = fixture("format_0_2");
    let file = as_file(&folder, parent.path(), "one.cpx");
    let run = |store: &Path, name: &str| {
        let target = parent.path().join(name);
        let options = ConcatOptions {
            keys: Some(vec!["a".to_owned(), "b".to_owned()]),
            on_duplicate_ids: OnDuplicateIds::Suffix,
            ..ConcatOptions::default()
        };
        let sources = [store.to_path_buf(), fixture("format_0_1")];
        concat(&sources, &target, &options).unwrap();
        target
    };
    assert_same(&run(&folder, "left.cpx"), &run(&file, "right.cpx"));

    let export = |store: &Path, name: &str| {
        let target = parent.path().join(name);
        sink_h5ad(store, &target, &SinkH5adOptions::default()).unwrap();
        std::fs::read(target).unwrap()
    };
    assert_eq!(export(&folder, "left.h5ad"), export(&file, "right.h5ad"));
}

/// The refusal of a store whose file has `bytes`.
fn refusal(bytes: &[u8]) -> CytoplexError {
    let parent = tempfile::tempdir().unwrap();
    let file = parent.path().join("bad.cpx");
    std::fs::write(&file, bytes).unwrap();
    open_atlas_schema(&file).unwrap_err()
}

#[test]
fn a_file_that_is_no_one_file_store_says_what_to_do() {
    let entries = folder_entries(&fixture("format_0_2"));
    let whole = zip(&entries, false);
    let compressed: Vec<Entry> = entries
        .iter()
        .map(|entry| Entry {
            method: 8,
            ..entry.clone()
        })
        .collect();
    let inside: Vec<Entry> = entries
        .iter()
        .map(|entry| Entry {
            name: format!("store.cpx/{}", entry.name),
            ..entry.clone()
        })
        .collect();
    let link: Vec<Entry> = entries
        .iter()
        .map(|entry| Entry {
            mode: if entry.name == "cells.parquet" {
                0o120_777
            } else {
                0o100_644
            },
            ..entry.clone()
        })
        .collect();
    let twice = [entries.clone(), vec![entries[0].clone()]].concat();
    for (bytes, expected) in [
        (vec![], "the file is empty"),
        (b"cell_id\nc0\n".to_vec(), "not a one-file store"),
        (whole[..whole.len() - 1].to_vec(), "cut off"),
        (whole[..whole.len() / 2].to_vec(), "cut off"),
        (whole[..10].to_vec(), "cut off"),
        ([&whole[..100], &whole[200..]].concat(), "cut off"),
        (zip(&compressed, false), "compressed zip"),
        (zip(&inside, false), "inside the folder 'store.cpx'"),
        (zip(&link, false), "is a link"),
        (zip(&twice, false), "twice"),
        // A zip of something else.
        (zip(&entries[..1], false), "bad.cpx"),
    ] {
        let error = refusal(&bytes);
        assert_eq!(error.code(), "CP-E116", "{expected}: {error}");
        assert!(error.to_string().contains(expected), "{expected}: {error}");
    }
}

/// Cut anywhere, or with any byte of its list changed, a store is refused or reads the same:
/// it never panics or reads as another.
#[test]
fn no_damage_of_the_list_goes_unseen() {
    let entries: Vec<Entry> = folder_entries(&fixture("format_0_2"))
        .into_iter()
        .filter(|entry| entry.name == "zarr.json" || entry.name == "schema.json")
        .collect();
    let parent = tempfile::tempdir().unwrap();
    let file = parent.path().join("bad.cpx");
    let keys: Vec<StoreKey> = entries
        .iter()
        .map(|entry| StoreKey::new(&entry.name).unwrap())
        .collect();
    for zip64 in [false, true] {
        let whole = zip(&entries, zip64);
        for cut in 0..whole.len() {
            std::fs::write(&file, &whole[..cut]).unwrap();
            assert!(StoreStorage::open(&file).is_err(), "cut at {cut}");
        }
        let content: usize = entries.iter().map(|entry| entry.bytes.len()).sum();
        for at in (whole.len() - (whole.len() - content))..whole.len() {
            for flip in [1, 0x80, 0xff] {
                let mut bytes = whole.clone();
                bytes[at] ^= flip;
                std::fs::write(&file, &bytes).unwrap();
                let Ok(storage) = StoreStorage::open(&file) else {
                    continue;
                };
                for (key, entry) in keys.iter().zip(&entries) {
                    if let Ok(Some(read)) = storage.get(key) {
                        assert_eq!(read, entry.bytes, "byte {at} of {}", whole.len());
                    }
                }
            }
        }
    }
}

#[test]
fn a_changed_byte_of_an_entry_is_an_error() {
    let mut entries = folder_entries(&fixture("format_0_2"));
    for entry in &mut entries {
        entry.wrong_crc = entry.name == "schema.json";
    }
    let error = refusal(&zip(&entries, false));
    assert!(error.to_string().contains("checksum"), "{error}");

    // Of a table too, which Polars would read with another value.
    for entry in &mut entries {
        entry.wrong_crc = entry.name == "cells.parquet";
    }
    let parent = tempfile::tempdir().unwrap();
    let file = parent.path().join("one.cpx");
    std::fs::write(&file, zip(&entries, false)).unwrap();
    let error = read_table(&file, TableAxis::Cells).unwrap_err();
    assert!(error.to_string().contains("checksum"), "{error}");
}

/// The file is read as it was opened, whatever is renamed over it (§14).
#[test]
fn an_open_store_does_not_see_its_replacement() {
    let parent = tempfile::tempdir().unwrap();
    let file = as_file(&fixture("format_0_2"), parent.path(), "one.cpx");
    let storage = Arc::new(StoreStorage::open(&file).unwrap());
    let key = StoreKey::new("schema.json").unwrap();
    let before = storage.get(&key).unwrap();
    let other = as_file(&fixture("format_0_1"), parent.path(), "other.cpx");
    std::fs::rename(other, &file).unwrap();
    assert_eq!(storage.get(&key).unwrap(), before);
    assert_ne!(
        StoreStorage::open(&file).unwrap().get(&key).unwrap(),
        before
    );
}
