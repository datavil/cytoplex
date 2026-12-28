//! Turn a store folder into one file and back (format.md §14).
//!
//! Does: [`pack`] a folder into an uncompressed zip, and [`unpack`] one into a folder, every
//! file with the same bytes; with the safety of a store that is written (format.md §10.1):
//! nothing at the target until it is complete, an old store replaced only when asked.
//! Refuses to write an entry anywhere but in the new folder.
//! Does not: change, check or upgrade what the files hold, beyond the version of the store and
//! the checksum of each entry.

use std::fs::File;
use std::path::Path;

use cytoplex_error::CytoplexError;
use rayon::prelude::*;

use crate::atomic_dir::AtomicDir;
use crate::commit_check::proceed;
use crate::concat::check_target;
use crate::copy_files::{copy_files, name_problem};
use crate::store_layout::StoreLayout;
use crate::store_storage::{StorePlace, StoreStorage};
use crate::store_version::check_format_version;
use crate::zarr_arrays::store_io;

/// Bytes of files that [`pack`] holds at a time; a larger file is copied piece by piece.
const BATCH_BYTES: u64 = 64 << 20;

/// Write the store folder `source` as one new file `target`.
///
/// Files and folders whose name starts with a dot (`.DS_Store`) are left out: no store has
/// any. The entries are in the order of the list (§14), so equal folders give equal files.
/// Reads the folder's files in parallel on the current rayon pool, about 64 MiB at a time.
///
/// # Errors
/// - `CP-E104` if `source` is a file already.
/// - `CP-E116`, `CP-E115` if it is not a store of a supported version.
/// - `CP-E118` if `target` exists and may not be replaced (`overwrite` replaces only a
///   cytoplex store), or is `source`, lies inside it or holds it.
/// - `CP-E110` if the file system fails, or a file has a name no zip or no other system
///   takes.
pub fn pack(source: &Path, target: &Path, overwrite: bool) -> Result<(), CytoplexError> {
    if let StorePlace::File(..) = StorePlace::of(source) {
        return Err(wrong_form(
            source,
            "a .cpx folder; this one is one file already",
        ));
    }
    let text = source.display().to_string();
    check_format_version(&StoreStorage::open(source)?, &text)?;
    check_target(&[source.to_path_buf()], target)?;
    let before = identity(source)?;
    let folder = StoreStorage::open(source)?;
    let files = folder.files()?;

    let (dir, storage) = AtomicDir::create(target, overwrite, StoreLayout::File)?;
    copy_files(
        (&folder, source),
        &files,
        (&storage, target),
        BATCH_BYTES,
        &proceed,
    )?;
    let target_text = target.display().to_string();
    let failed = |error: &dyn std::fmt::Display| store_io("write", &target_text, error);
    storage.finish().map_err(|error| failed(&error))?;
    if identity(source)? != before {
        return Err(store_io(
            "read",
            &text,
            "the store was replaced while it was packed; pack it again",
        ));
    }
    drop(storage); // Closed before the rename, which Windows refuses for an open file.
    dir.commit(&proceed)
}

/// Write the one-file store `source` as the new folder `target`, every entry checked against
/// its checksum, in parallel on the current rayon pool.
///
/// # Errors
/// - `CP-E104` if `source` is a folder already.
/// - `CP-E116` if it is not a one-file store, or an entry's name leads out of the folder or
///   cannot be a file on every system: nothing is written then. `CP-E115` for a version that
///   is not supported.
/// - `CP-E118` if `target` exists and may not be replaced, or is `source`.
/// - `CP-E110` if the file system fails or an entry is damaged.
pub fn unpack(source: &Path, target: &Path, overwrite: bool) -> Result<(), CytoplexError> {
    match StorePlace::of(source) {
        StorePlace::Folder(folder) if folder.is_dir() => {
            return Err(wrong_form(
                source,
                "a .cpx file; this one is a folder already",
            ));
        }
        StorePlace::File(_, inside) if !inside.is_empty() => {
            return Err(wrong_form(source, "a .cpx file, not a modality inside one"));
        }
        _ => {}
    }
    let text = source.display().to_string();
    let file = StoreStorage::open(source)?;
    let names = file.names();
    if let Some((name, problem)) = names
        .iter()
        .find_map(|name| Some((name, name_problem(name)?)))
    {
        return Err(CytoplexError::NotAStore {
            store: text,
            problem: format!("its entry '{name}' {problem}, so it is not unpacked"),
        });
    }
    check_format_version(&file, &text)?;
    check_target(&[source.to_path_buf()], target)?;

    let (dir, storage) = AtomicDir::create(target, overwrite, StoreLayout::Folder)?;
    drop(storage);
    let written: Vec<Result<(), CytoplexError>> = names
        .par_iter()
        .map(|name| {
            let path = dir.path().join(name);
            let failed = |error: &dyn std::fmt::Display| {
                store_io("unpack", &path.display().to_string(), error)
            };
            if let Some(parent) = path.parent() {
                std::fs::create_dir_all(parent).map_err(|error| failed(&error))?;
            }
            // Two names that are one on this file system are an error, not one lost.
            let mut out = File::create_new(&path).map_err(|error| failed(&error))?;
            file.copy(name, &mut out).map_err(|error| failed(&error))
        })
        .collect();
    // The first error in name order, on any number of threads (R11).
    written.into_iter().collect::<Result<(), _>>()?;
    dir.commit(&proceed)
}

/// What differs between two stores written to the same path: both files name what was written
/// and when.
fn identity(folder: &Path) -> Result<[Option<Vec<u8>>; 2], CytoplexError> {
    let read = |name: &str| match std::fs::read(folder.join(name)) {
        Ok(bytes) => Ok(Some(bytes)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(store_io("read", &folder.display().to_string(), error)),
    };
    Ok([read("schema.json")?, read("provenance.json")?])
}

/// `CP-E104` for a `source` of the other form.
fn wrong_form(source: &Path, accepted: &str) -> CytoplexError {
    CytoplexError::InvalidParameter {
        parameter: "source".to_owned(),
        value: format!("'{}'", source.display()),
        accepted: accepted.to_owned(),
    }
}
