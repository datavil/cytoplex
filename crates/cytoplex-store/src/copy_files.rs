//! Copy the files of a store to a store being written, each with the same bytes.
//!
//! Does: list the files of a store's folder ([`list_files`]) and copy files from a folder or a
//! one-file store to a new store of either form ([`copy_files`]): many small ones at once, a
//! large one piece by piece. What `pack` does for a store, and `StoreWriter::copy_modality`
//! for a modality.
//! Does not: know what the files hold, or start, finish or rename a store.

use std::path::{Path, PathBuf};

use cytoplex_error::CytoplexError;
use rayon::prelude::*;
use zarrs::storage::{Bytes, StoreKey};

use crate::commit_check::CommitCheck;
use crate::store_storage::StoreStorage;
use crate::zarr_arrays::store_io;

/// Copy `files`, names and sizes as [`StoreStorage::files`] gives them, in their order from
/// `source` to `target`, each with its path for errors. Holds about `batch_bytes` of files at
/// a time, read in parallel on the current rayon pool; a larger file is copied piece by piece.
/// `check` runs before every batch and stops the copy with its error.
///
/// # Errors
/// `CP-E110` if a file cannot be read, is damaged or cannot be written; that of `check`.
pub(crate) fn copy_files(
    (source, from): (&StoreStorage, &Path),
    files: &[(String, u64)],
    (target, to): (&StoreStorage, &Path),
    batch_bytes: u64,
    check: CommitCheck<'_>,
) -> Result<(), CytoplexError> {
    let target_text = to.display().to_string();
    let failed = |error: &dyn std::fmt::Display| store_io("write", &target_text, error);
    let unread = |name: &str, error: &dyn std::fmt::Display| {
        store_io("read", &from.join(name).display().to_string(), error)
    };
    let mut rest = files;
    while let Some((name, size)) = rest.first() {
        check()?;
        if *size > batch_bytes {
            let mut entry = target.create(name).map_err(|error| failed(&error))?;
            source
                .copy(name, &mut entry)
                .map_err(|error| unread(name, &error))?;
            entry.finish().map_err(|error| failed(&error))?;
            rest = &rest[1..];
            continue;
        }
        let mut bytes = 0;
        let taken = rest.iter().take_while(|(_, size)| {
            bytes += size;
            bytes <= batch_bytes
        });
        let (batch, later) = rest.split_at(taken.count());
        let read: Vec<Result<(StoreKey, Bytes), CytoplexError>> = batch
            .par_iter()
            .map(|(name, _)| {
                let key = StoreKey::new(name).map_err(|error| unread(name, &error))?;
                let bytes = source.read(name).map_err(|error| unread(name, &error))?;
                Ok((key, bytes.into()))
            })
            .collect();
        // The first error in the order of the files, on any number of threads (R11).
        let read = read.into_iter().collect::<Result<Vec<_>, _>>()?;
        target.set_all(read).map_err(|error| failed(&error))?;
        rest = later;
    }
    Ok(())
}

/// Add every file below `folder` and its size, named from the store's root: `inside` is
/// `folder`'s own name there, empty or with a `/` at its end.
pub(crate) fn list_files(
    folder: &Path,
    inside: &str,
    files: &mut Vec<(String, u64)>,
) -> Result<(), CytoplexError> {
    let failed = |path: &Path, error: &dyn std::fmt::Display| {
        store_io("read", &path.display().to_string(), error)
    };
    for entry in std::fs::read_dir(folder).map_err(|error| failed(folder, &error))? {
        let entry = entry.map_err(|error| failed(folder, &error))?;
        let path: PathBuf = entry.path();
        let Ok(name) = entry.file_name().into_string() else {
            return Err(failed(&path, &"its name is not UTF-8"));
        };
        if name.starts_with('.') {
            continue;
        }
        let name = format!("{inside}{name}");
        if let Some(problem) = name_problem(&name) {
            return Err(failed(&path, &format!("its name {problem}")));
        }
        // The content of a linked file is taken; a linked folder could lead in circles.
        let found = path.metadata().map_err(|error| failed(&path, &error))?;
        if !found.is_dir() {
            files.push((name, found.len()));
        } else if path.is_symlink() {
            return Err(failed(&path, &"it is a link to a folder"));
        } else {
            list_files(&path, &format!("{name}/"), files)?;
        }
    }
    Ok(())
}

/// Why `name` cannot be a file in the store's folder on every system.
pub(crate) fn name_problem(name: &str) -> Option<&'static str> {
    if name.contains(['\\', ':', '\0']) {
        return Some("holds a character that is no part of a file name everywhere");
    }
    name.split('/')
        .any(|part| matches!(part, "" | "." | ".."))
        .then_some("leads out of the store's folder")
}
