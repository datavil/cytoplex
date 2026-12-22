//! Writing one file instead of a folder (format.md §14, issue #75): the same files with the
//! same bytes, in an order that depends neither on the threads nor on how the rows were
//! batched, with the same safety: nothing at the target until the store is complete, an old
//! store of either form replaced only when asked, and a reader of the old file undisturbed.
//! The kill test is in `store_writer_kill.rs`.

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use cytoplex_core::Axis;
use cytoplex_store::{
    CellBlock, ConcatOptions, ConvertOptions, Embedding, FloatValues, LayerWriteOptions,
    OnDuplicateIds, SinkH5adOptions, StoreLayout, StoreStorage, StoreWriter, Tiling, check_target,
    concat, convert, open_atlas_schema, pack, read_atlas_schema, sink_h5ad,
};
use proptest::prelude::*;
use serde_json::Value;
use zarrs::storage::{ReadableStorageTraits, StoreKey};

use crate::modalities::write_cite_as;
use crate::property_cases::config;
use crate::store_writer::{layers, matrices, small_store_as, table, write_store_as};
use crate::zip_files::{Entry, Found, folder_entries, unzip};

const LAYOUTS: [StoreLayout; 2] = [StoreLayout::Folder, StoreLayout::File];

/// `provenance.json` without the only part that may vary (format.md §10.3).
fn masked(name: &str, bytes: Vec<u8>) -> Vec<u8> {
    if !name.ends_with("provenance.json") {
        return bytes;
    }
    let mut provenance: Value = serde_json::from_slice(&bytes).unwrap();
    provenance.as_object_mut().unwrap().remove("run").unwrap();
    provenance.to_string().into_bytes()
}

/// The entries of the one-file store `file` in the order of its list, masked.
pub fn listed(file: &Path) -> Vec<Found> {
    let mut found = unzip(&std::fs::read(file).unwrap());
    for entry in &mut found {
        entry.bytes = masked(&entry.name, std::mem::take(&mut entry.bytes));
    }
    found
}

/// Names and bytes in the order the entries lie in the file.
fn in_file_order(file: &Path) -> Vec<(String, Vec<u8>)> {
    let mut found = listed(file);
    found.sort_by_key(|entry| entry.at);
    found
        .into_iter()
        .map(|entry| (entry.name, entry.bytes))
        .collect()
}

/// `file` holds the files of `folder`, listed as format.md §14 says.
pub fn assert_holds(file: &Path, folder: &Path) {
    let mut expected: Vec<Entry> = folder_entries(folder);
    expected.sort_by_key(|entry| !entry.name.ends_with(".json"));
    let expected: Vec<_> = expected
        .into_iter()
        .map(|entry| (masked(&entry.name, entry.bytes), entry.name))
        .collect();
    let found: Vec<_> = listed(file)
        .into_iter()
        .map(|entry| (entry.bytes, entry.name))
        .collect();
    let names = |entries: &[(Vec<u8>, String)]| -> Vec<String> {
        entries.iter().map(|(_, name)| name.clone()).collect()
    };
    assert_eq!(names(&found), names(&expected));
    assert!(found == expected, "an entry has other bytes");
}

/// What lies in `folder`.
pub fn names(folder: &Path) -> Vec<String> {
    let mut names: Vec<String> = std::fs::read_dir(folder)
        .unwrap()
        .map(|entry| entry.unwrap().file_name().into_string().unwrap())
        .collect();
    names.sort();
    names
}

pub fn on_threads<R: Send>(threads: usize, run: impl FnOnce() -> R + Send) -> R {
    rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .unwrap()
        .install(run)
}

proptest! {
    #![proptest_config(config(24))]

    #[test]
    fn one_file_holds_the_folder_whatever_the_threads_and_batches(
        n_cells in 0..60_u64,
        n_features in 1..20_u64,
        seed in any::<u64>(),
        cell_block_size in 1..12_u64,
        feature_block_size in 1..8_u64,
        chunks in 1..4_u64,
        splits in prop::collection::vec(1..40_u64, 1..5),
    ) {
        let (mut floats, counts) = matrices(n_cells, n_features, seed);
        // Another number of shards in each layer: every other row of one is all zeros.
        for cell in (0..n_cells as usize).step_by(2) {
            let row = floats.indptr[cell] as usize..floats.indptr[cell + 1] as usize;
            floats.data[row].fill(0.0);
        }
        let tiling = Tiling { cell_block_size, feature_block_size };
        let options = LayerWriteOptions {
            nnz_chunk_size: 4,
            nnz_shard_size: 4 * chunks,
            zstd_level: 3,
        };
        let parent = tempfile::tempdir().unwrap();
        let folder = parent.path().join("folder.cpx");
        let write = |layout, target: &Path, splits: &[u64]| {
            write_store_as(layout, target, &floats, &counts, tiling, options, splits);
        };
        write(StoreLayout::Folder, &folder, &splits);
        let mut first = None;
        for (threads, splits) in [(1, &splits[..]), (2, &splits[..]), (8, &[7][..])] {
            let file = parent.path().join(format!("{threads}.cpx"));
            on_threads(threads, || write(StoreLayout::File, &file, splits));
            assert_holds(&file, &folder);
            let order = in_file_order(&file);
            let first = first.get_or_insert_with(|| order.clone());
            prop_assert!(*first == order, "{} threads", threads);
        }
    }
}

#[test]
fn a_store_with_modalities_embeddings_and_graphs_is_one_file() {
    let parent = tempfile::tempdir().unwrap();
    let [folder, file] = LAYOUTS.map(|layout| {
        let target = parent.path().join(format!("{layout:?}.cpx"));
        write_cite_as(layout, &target);
        target
    });
    assert!(file.is_file());
    assert_holds(&file, &folder);
    assert_eq!(
        read_atlas_schema(&file).unwrap(),
        read_atlas_schema(&folder).unwrap()
    );
}

#[test]
fn an_import_and_a_concat_write_one_file() {
    let parent = tempfile::tempdir().unwrap();
    let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/stores/format_0_1/source.h5ad");
    let options = |layout| ConvertOptions {
        layout,
        ..ConvertOptions::default()
    };
    let [folder, file] = LAYOUTS.map(|layout| {
        let target = parent.path().join(format!("{layout:?}.cpx"));
        convert(&fixture, &target, &options(layout)).unwrap();
        target
    });
    assert_holds(&file, &folder);
    let [folder, file] = LAYOUTS.map(|layout| {
        let target = parent.path().join(format!("both-{layout:?}.cpx"));
        let concat_options = ConcatOptions {
            keys: Some(vec!["a".to_owned(), "b".to_owned()]),
            on_duplicate_ids: OnDuplicateIds::Suffix,
            convert: options(layout),
            ..ConcatOptions::default()
        };
        concat(&[file.clone(), folder.clone()], &target, &concat_options).unwrap();
        target
    });
    assert_holds(&file, &folder);

    // A file is never replaced by what is made from it.
    let overwrite = ConcatOptions {
        overwrite: true,
        convert: options(StoreLayout::File),
        ..ConcatOptions::default()
    };
    let error = concat(std::slice::from_ref(&file), &file, &overwrite).unwrap_err();
    assert_eq!(error.code(), "CP-E118");
}

#[test]
fn a_store_replaces_one_of_either_form_only_when_asked() {
    let parent = tempfile::tempdir().unwrap();
    let target = parent.path().join("x.cpx");
    for old in LAYOUTS {
        for new in LAYOUTS {
            let _ = std::fs::remove_dir_all(&target);
            let _ = std::fs::remove_file(&target);
            small_store_as(old, &target, false).unwrap();
            let error = small_store_as(new, &target, false).unwrap_err();
            assert_eq!(error.code(), "CP-E118", "{old:?} then {new:?}: {error}");
            assert_eq!(target.is_file(), old == StoreLayout::File);

            small_store_as(new, &target, true).unwrap();
            assert_eq!(target.is_file(), new == StoreLayout::File);
            open_atlas_schema(&target).unwrap();
            assert_eq!(names(parent.path()), ["x.cpx"], "{old:?} then {new:?}");
        }
    }

    // Not a store, or no whole one: kept, even with overwrite.
    let whole = std::fs::read(&target).unwrap();
    for bytes in [&b"notes"[..], &whole[..whole.len() - 5]] {
        std::fs::write(&target, bytes).unwrap();
        let error = small_store_as(StoreLayout::File, &target, true).unwrap_err();
        assert_eq!(error.code(), "CP-E118");
        assert!(error.to_string().contains("not a cytoplex store"));
        assert_eq!(std::fs::read(&target).unwrap(), bytes);
    }
}

#[test]
fn nothing_is_written_into_the_modalities_of_a_file() {
    let parent = tempfile::tempdir().unwrap();
    let file = parent.path().join("cite.cpx");
    write_cite_as(StoreLayout::File, &file);
    let before = std::fs::read(&file).unwrap();
    for name in ["rna", "atac"] {
        let target = file.join("modalities").join(name);
        for layout in LAYOUTS {
            let error = small_store_as(layout, &target, true).unwrap_err();
            assert_eq!(error.code(), "CP-E118", "{error}");
            assert!(error.to_string().contains("modalities"), "{error}");
        }
        assert!(check_target(&target, true).is_err());
    }
    assert_eq!(std::fs::read(&file).unwrap(), before);
}

#[cfg(unix)]
#[test]
fn a_link_at_the_target_is_replaced_and_its_store_kept() {
    let parent = tempfile::tempdir().unwrap();
    let kept = parent.path().join("kept.cpx");
    let link = parent.path().join("link.cpx");
    for old in LAYOUTS {
        small_store_as(old, &kept, true).unwrap();
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&kept, &link).unwrap();
        small_store_as(StoreLayout::File, &link, true).unwrap();
        assert!(!link.symlink_metadata().unwrap().is_symlink());
        open_atlas_schema(&kept).unwrap();
        assert_eq!(names(parent.path()), ["kept.cpx", "link.cpx"]);
    }
}

/// A store that is read while another replaces it reads on as it was.
#[test]
fn a_reader_keeps_the_file_it_opened() {
    let parent = tempfile::tempdir().unwrap();
    let target = parent.path().join("x.cpx");
    write_cite_as(StoreLayout::File, &target);
    let open = StoreStorage::open(&target).unwrap();
    let keys: Vec<(StoreKey, Vec<u8>)> = unzip(&std::fs::read(&target).unwrap())
        .into_iter()
        .map(|entry| (StoreKey::new(entry.name).unwrap(), entry.bytes))
        .collect();
    small_store_as(StoreLayout::File, &target, true).unwrap();
    assert!(open_atlas_schema(&target).unwrap().modalities.is_empty());
    for (key, bytes) in keys {
        assert_eq!(open.get(&key).unwrap().unwrap(), bytes);
    }
}

#[test]
fn a_failed_cancelled_or_dropped_write_leaves_the_old_store() {
    let parent = tempfile::tempdir().unwrap();
    let target: PathBuf = parent.path().join("x.cpx");
    let cells = table("cell_id", "c", 1);
    let writer = || {
        let (features, layers) = (
            table("feature_id", "g", 3),
            layers(LayerWriteOptions::default()),
        );
        let (file, tiling) = (StoreLayout::File, Tiling::default());
        let mut writer =
            StoreWriter::create_as(file, &target, &features, &layers, tiling, true).unwrap();
        let norm = CellBlock::from_f32(vec![0, 1], vec![0], vec![1.0], 3).unwrap();
        let count = CellBlock::from_u32(vec![0, 1], vec![0], vec![1], 3).unwrap();
        writer.push(&[norm, count]).unwrap();
        writer
    };
    small_store_as(StoreLayout::File, &target, false).unwrap();
    let before = std::fs::read(&target).unwrap();
    let unchanged = || {
        assert_eq!(std::fs::read(&target).unwrap(), before);
        assert_eq!(names(parent.path()), ["x.cpx"]);
    };

    let open = writer();
    assert_eq!(
        names(parent.path()).len(),
        3,
        "a temporary file and its lock"
    );
    drop(open);
    unchanged();

    // Too many cells fail in `finish`; so does an embedding with too few rows.
    let two = table("cell_id", "c", 2);
    assert_eq!(writer().finish(&two, None).unwrap_err().code(), "CP-E119");
    unchanged();
    let mut open = writer();
    open.add_embedding(Embedding {
        name: "X".to_owned(),
        axis: Axis::Cells,
        width: 2,
        values: FloatValues::F32(vec![0.0]),
        pca: None,
    });
    assert_eq!(open.finish(&cells, None).unwrap_err().code(), "CP-E104");
    unchanged();

    // The last check sees a complete file beside the old one, and stops the rename.
    let refused = open_atlas_schema(parent.path()).unwrap_err();
    let error = writer().finish_checked(&cells, None, &|| {
        let temporary = names(parent.path())
            .into_iter()
            .find(|name| name.contains(".cpx-tmp-") && !name.ends_with(".lock"))
            .unwrap();
        open_atlas_schema(&parent.path().join(temporary)).unwrap();
        Err(refused.clone())
    });
    assert_eq!(error.unwrap_err().code(), refused.code());
    unchanged();
}

/// More entries than a zip counts in 16 bits.
#[test]
fn a_store_of_many_files_is_one_file() {
    let parent = tempfile::tempdir().unwrap();
    let target = parent.path().join("many.cpx");
    let n_cells = 17_000_u64;
    let features = table("feature_id", "g", 4);
    let options = LayerWriteOptions {
        nnz_chunk_size: 1,
        nnz_shard_size: 1,
        zstd_level: 1,
    };
    let tiling = Tiling {
        cell_block_size: n_cells,
        feature_block_size: 4,
    };
    let specs = &layers(options)[1..];
    let file = StoreLayout::File;
    let mut writer =
        StoreWriter::create_as(file, &target, &features, specs, tiling, false).unwrap();
    let nnz = 4 * n_cells as u32;
    let block = CellBlock::from_u32(
        (0..=n_cells).map(|cell| 4 * cell).collect(),
        (0..nnz).map(|at| at % 4).collect(),
        (1..=nnz).collect(),
        4,
    );
    writer.push(&[block.unwrap()]).unwrap();
    writer
        .finish(&table("cell_id", "c", n_cells), None)
        .unwrap();
    assert!(unzip(&std::fs::read(&target).unwrap()).len() > 65_535);
    let matrix = cytoplex_store::read_layer::<u32>(&target, "counts", n_cells, 4, tiling).unwrap();
    assert_eq!(matrix.data, (1..=nnz).collect::<Vec<_>>());
}

/// Of several writers that start on a new target at once, one gets it and the others fail:
/// no finished store is lost (format.md §10.1).
#[test]
fn one_of_several_writers_gets_a_new_target() {
    let parent = tempfile::tempdir().unwrap();
    let source = parent.path().join("source.cpx");
    small_store_as(StoreLayout::Folder, &source, false).unwrap();
    for round in 0..20 {
        let target = parent.path().join(format!("{round}.cpx"));
        let start = std::sync::Barrier::new(3);
        let results: Vec<_> = std::thread::scope(|scope| {
            let write = || {
                start.wait();
                pack(&source, &target, false)
            };
            let writers: Vec<_> = (0..3).map(|_| scope.spawn(write)).collect();
            writers.into_iter().map(|one| one.join().unwrap()).collect()
        });
        assert_eq!(results.iter().filter(|result| result.is_ok()).count(), 1);
        for error in results.into_iter().filter_map(Result::err) {
            assert_eq!(error.code(), "CP-E118", "{error}");
        }
        open_atlas_schema(&target).unwrap();
        std::fs::remove_file(&target).unwrap();
        assert_eq!(names(parent.path()), ["source.cpx"]);
    }
}

/// `.h5ad` files never replace a store in one file, the exported one included.
#[test]
fn an_h5ad_export_never_replaces_a_store() {
    let parent = tempfile::tempdir().unwrap();
    let (store, other) = (parent.path().join("a.cpx"), parent.path().join("b.cpx"));
    write_cite_as(StoreLayout::File, &store);
    small_store_as(StoreLayout::File, &other, false).unwrap();
    let rna = store.join("modalities/rna");
    let before = std::fs::read(&store).unwrap();
    let options = SinkH5adOptions {
        overwrite: true,
        ..SinkH5adOptions::default()
    };
    for (from, to) in [(&other, &store), (&rna, &store), (&other, &other)] {
        let error = sink_h5ad(from, to, &options).unwrap_err();
        assert_eq!(error.code(), "CP-E123", "{error}");
    }
    assert_eq!(std::fs::read(&store).unwrap(), before);
}
