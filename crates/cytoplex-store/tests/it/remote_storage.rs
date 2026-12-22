//! `RemoteStorage` answers like a filesystem store for the reads zarrs makes (task 2.8):
//! missing keys are `None` even for empty ranges, many ranges come back in order.

#![allow(clippy::unwrap_used)]

use std::sync::{Arc, Mutex};

use crate::backends::{Backend, Served, backends, open_http, serve_http, storage};
use crate::zip_files::{folder_entries, zip};
use zarrs::storage::byte_range::ByteRange;
use zarrs::storage::{ReadableStorageTraits, StoreKey};

#[test]
fn missing_keys_are_none_for_any_ranges() {
    let dir = tempfile::tempdir().unwrap();
    for backend in backends() {
        let storage = storage(backend, dir.path());
        let missing = StoreKey::new("nothing/here").unwrap();
        for ranges in [
            vec![],
            vec![ByteRange::FromStart(0, Some(0))],
            vec![ByteRange::Suffix(0)],
            vec![ByteRange::FromStart(0, Some(4))],
        ] {
            let found = storage
                .get_partial_many(&missing, Box::new(ranges.clone().into_iter()))
                .unwrap();
            assert!(found.is_none(), "{backend:?}: {ranges:?}");
        }
        assert_eq!(storage.size_key(&missing).unwrap(), None);
    }
}

#[test]
fn many_ranges_come_back_in_order() {
    let dir = tempfile::tempdir().unwrap();
    let bytes: Vec<u8> = (0..=255).cycle().take(3000).collect();
    std::fs::write(dir.path().join("blob"), &bytes).unwrap();
    for backend in backends() {
        let storage = storage(backend, dir.path());
        let key = StoreKey::new("blob").unwrap();
        let ranges: Vec<ByteRange> = (0..500)
            .map(|at| ByteRange::FromStart(at * 6, Some(3)))
            .chain([ByteRange::Suffix(5), ByteRange::FromStart(2990, None)])
            .collect();
        let parts: Vec<Vec<u8>> = storage
            .get_partial_many(&key, Box::new(ranges.clone().into_iter()))
            .unwrap()
            .unwrap()
            .map(|part| part.unwrap().to_vec())
            .collect();
        assert_eq!(parts.len(), ranges.len(), "{backend:?}");
        for (range, part) in ranges.iter().zip(&parts) {
            let start = range.start(3000) as usize;
            assert_eq!(
                part,
                &bytes[start..start + part.len()],
                "{backend:?} {range:?}"
            );
            assert_eq!(
                part.len() as u64,
                range.length(3000),
                "{backend:?} {range:?}"
            );
        }
        if backend != Backend::Local {
            assert_eq!(storage.size_key(&key).unwrap(), Some(3000));
        }
    }
}

/// A one-file store replaced on the server while it is read: an error, never bytes of the new
/// file at the positions of the old one. A modality in it opens at its own URL.
#[test]
fn a_replaced_file_is_an_error_and_a_modality_has_a_url() {
    let (_parent, folder) = crate::modalities::cite();
    let bytes = Arc::new(Mutex::new(zip(&folder_entries(&folder), false)));
    let url = serve_http(Served::Object(bytes.clone()));
    let key = StoreKey::new("schema.json").unwrap();
    let (root, rna) = (open_http(&url), open_http(&format!("{url}/modalities/rna")));
    for (storage, folder) in [
        (&root, folder.clone()),
        (&rna, folder.join("modalities/rna")),
    ] {
        let expected = std::fs::read(folder.join("schema.json")).unwrap();
        assert_eq!(storage.get(&key).unwrap().unwrap(), expected);
    }
    bytes.lock().unwrap().insert(0, 0);
    assert!(root.get(&key).is_err());
}
