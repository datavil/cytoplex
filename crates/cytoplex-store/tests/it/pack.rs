//! `pack` and `unpack` (format.md §14, issue #75): the same files with the same bytes there and
//! back, the safety of a written store, and no file outside the folder.

// A test crate: helpers outside `#[test]` fns may unwrap too (clippy.toml allows it in tests).
#![allow(clippy::unwrap_used)]

use std::path::{Path, PathBuf};

use cytoplex_store::{StoreLayout, open_atlas_schema, pack, unpack};

use crate::modalities::write_cite_as;
use crate::one_file_write::{assert_holds, listed, names, on_threads};
use crate::store_writer::small_store_as;
use crate::zip_files::{Entry, folder_entries, zip};

/// A folder with a small store in it, and its path.
fn small_folder() -> (tempfile::TempDir, PathBuf) {
    let parent = tempfile::tempdir().unwrap();
    let folder = parent.path().join("folder.cpx");
    small_store_as(StoreLayout::Folder, &folder, false).unwrap();
    (parent, folder)
}

fn fixture(version: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../tests/fixtures/stores")
        .join(version)
        .join("store.cpx")
}

fn pairs(folder: &Path) -> Vec<(String, Vec<u8>)> {
    folder_entries(folder)
        .into_iter()
        .map(|entry| (entry.name, entry.bytes))
        .collect()
}

#[test]
fn a_store_is_the_same_there_and_back() {
    let parent = tempfile::tempdir().unwrap();
    let (cite, big) = (
        parent.path().join("cite.cpx"),
        parent.path().join("big.cpx"),
    );
    write_cite_as(StoreLayout::Folder, &cite);
    // A file above the 64 MiB copied at a time, whatever it holds, and an empty one.
    small_store_as(StoreLayout::Folder, &big, false).unwrap();
    let large: Vec<u8> = (0..(65_u32 << 20)).map(|at| (at % 251) as u8).collect();
    std::fs::write(big.join("extra.bin"), &large).unwrap();
    std::fs::write(big.join("empty"), b"").unwrap();

    let (file, back) = (
        parent.path().join("file.cpx"),
        parent.path().join("back.cpx"),
    );
    for folder in [cite, big, fixture("format_0_1"), fixture("format_0_2")] {
        let mut files = Vec::new();
        for threads in [1, 2, 8] {
            on_threads(threads, || {
                pack(&folder, &file, true).unwrap();
                unpack(&file, &back, true).unwrap();
            });
            assert!(pairs(&back) == pairs(&folder), "{}", folder.display());
            files.push(std::fs::read(&file).unwrap());
        }
        assert!(files.windows(2).all(|pair| pair[0] == pair[1]));
        assert_holds(&file, &folder);
        // The entries lie in the order of the list.
        let positions: Vec<u64> = listed(&file).iter().map(|entry| entry.at).collect();
        assert!(positions.is_sorted());
        // A folder unpacked and packed again is the same file.
        let again = parent.path().join("again.cpx");
        pack(&back, &again, true).unwrap();
        assert!(std::fs::read(&again).unwrap() == files[0]);
    }
}

#[test]
fn hidden_files_stay_out() {
    let (parent, folder) = small_folder();
    let expected = pairs(&folder);
    std::fs::write(folder.join(".DS_Store"), b"x").unwrap();
    std::fs::create_dir(folder.join(".cache")).unwrap();
    std::fs::write(folder.join(".cache/file"), b"x").unwrap();
    let file = parent.path().join("file.cpx");
    pack(&folder, &file, false).unwrap();
    unpack(&file, &parent.path().join("back.cpx"), false).unwrap();
    assert!(pairs(&parent.path().join("back.cpx")) == expected);
}

#[test]
fn a_target_is_replaced_only_when_asked_and_never_the_source() {
    let (parent, folder) = small_folder();
    let file = parent.path().join("file.cpx");
    pack(&folder, &file, false).unwrap();
    let (files, bytes) = (pairs(&folder), std::fs::read(&file).unwrap());
    let refused = |result: Result<(), cytoplex_error::CytoplexError>, code: &str| {
        assert_eq!(result.unwrap_err().code(), code);
        assert!(pairs(&folder) == files && std::fs::read(&file).unwrap() == bytes);
        assert_eq!(names(parent.path()), ["file.cpx", "folder.cpx"]);
    };
    refused(pack(&folder, &file, false), "CP-E118");
    refused(unpack(&file, &folder, false), "CP-E118");
    refused(pack(&folder, &folder, true), "CP-E118");
    refused(pack(&folder, &folder.join("in.cpx"), true), "CP-E118");
    refused(unpack(&file, &file, true), "CP-E118");
    refused(pack(&file, &parent.path().join("x.cpx"), false), "CP-E104");
    refused(
        unpack(&folder, &parent.path().join("x.cpx"), false),
        "CP-E104",
    );
    let missing = parent.path().join("missing.cpx");
    assert!(pack(&missing, &parent.path().join("x.cpx"), false).is_err());
    assert!(unpack(&missing, &parent.path().join("x.cpx"), false).is_err());
    refused(
        pack(parent.path(), &parent.path().join("../x.cpx"), false),
        "CP-E116",
    );

    // What is no store is kept, even with overwrite.
    let notes = parent.path().join("notes.txt");
    std::fs::write(&notes, b"notes").unwrap();
    assert_eq!(pack(&folder, &notes, true).unwrap_err().code(), "CP-E118");
    assert_eq!(unpack(&file, &notes, true).unwrap_err().code(), "CP-E118");
    assert_eq!(std::fs::read(&notes).unwrap(), b"notes");
}

#[test]
fn no_name_leads_out_of_the_folder() {
    let (parent, folder) = small_folder();
    let file = parent.path().join("file.cpx");
    let target = parent.path().join("deep/target.cpx");
    std::fs::create_dir(parent.path().join("deep")).unwrap();
    for name in [
        "../out",
        "../../out",
        "layers/../../out",
        "/out",
        "//out",
        "a//b",
        "./out",
        "a/.",
        "..",
        "..\\out",
        "a\\..\\..\\out",
        "C:out",
        "C:/out",
        "a:stream",
        "nul\0",
    ] {
        let mut entries = folder_entries(&folder);
        entries.push(Entry {
            name: name.to_owned(),
            bytes: b"bad".to_vec(),
            ..Entry::default()
        });
        std::fs::write(&file, zip(&entries, false)).unwrap();
        let error = unpack(&file, &target, false).unwrap_err();
        assert_eq!(error.code(), "CP-E116", "{name}: {error}");
        assert_eq!(
            names(parent.path()),
            ["deep", "file.cpx", "folder.cpx"],
            "{name}"
        );
        assert!(names(&parent.path().join("deep")).is_empty(), "{name}");
    }
}

#[test]
fn a_damaged_entry_leaves_no_folder() {
    let (parent, folder) = small_folder();
    let (file, target) = (
        parent.path().join("file.cpx"),
        parent.path().join("back.cpx"),
    );
    pack(&folder, &file, false).unwrap();
    small_store_as(StoreLayout::Folder, &target, false).unwrap();
    let before = pairs(&target);
    let mut bytes = std::fs::read(&file).unwrap();
    let last = listed(&file)
        .into_iter()
        .max_by_key(|entry| entry.at)
        .unwrap();
    let at = bytes
        .windows(last.bytes.len())
        .rposition(|window| window == last.bytes)
        .unwrap();
    bytes[at + last.bytes.len() / 2] ^= 1;
    std::fs::write(&file, &bytes).unwrap();
    let error = unpack(&file, &target, true).unwrap_err();
    assert_eq!(error.code(), "CP-E110");
    assert!(error.to_string().contains("checksum"), "{error}");
    assert!(pairs(&target) == before);

    // A file where another entry needs a folder.
    let mut entries = folder_entries(&folder);
    entries.push(Entry {
        name: "layers".to_owned(),
        bytes: b"x".to_vec(),
        ..Entry::default()
    });
    std::fs::write(&file, zip(&entries, false)).unwrap();
    assert_eq!(unpack(&file, &target, true).unwrap_err().code(), "CP-E110");
    assert!(pairs(&target) == before);
    assert_eq!(names(parent.path()), ["back.cpx", "file.cpx", "folder.cpx"]);
}

#[test]
fn a_modality_folder_becomes_a_store_of_its_own() {
    let parent = tempfile::tempdir().unwrap();
    let cite = parent.path().join("cite.cpx");
    write_cite_as(StoreLayout::Folder, &cite);
    let (rna, file) = (cite.join("modalities/rna"), parent.path().join("rna.cpx"));
    pack(&rna, &file, false).unwrap();
    open_atlas_schema(&file).unwrap();
    assert_holds(&file, &rna);

    let whole = parent.path().join("whole.cpx");
    pack(&cite, &whole, false).unwrap();
    let error = unpack(
        &whole.join("modalities/rna"),
        &parent.path().join("x.cpx"),
        false,
    );
    assert_eq!(error.unwrap_err().code(), "CP-E104");
}

#[cfg(unix)]
#[test]
fn a_linked_folder_is_refused() {
    let (parent, folder) = small_folder();
    std::os::unix::fs::symlink(parent.path(), folder.join("loop")).unwrap();
    let error = pack(&folder, &parent.path().join("x.cpx"), false).unwrap_err();
    assert_eq!(error.code(), "CP-E110");
    assert_eq!(names(parent.path()), ["folder.cpx"]);
}
