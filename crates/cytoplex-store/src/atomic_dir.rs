//! Write a store in a temporary sibling directory and rename it into place on success
//! (format.md §10.1).
//!
//! A one-file store (format.md §14) is a temporary file of the same name, renamed over the
//! target in one step.
//!
//! Does: check the target path, delete stale temporary directories of the same target
//! that killed writers left behind, create `<parent>/.<name>.cpx-tmp-<random>` guarded
//! by a held lock file, fsync a finished tree, rename it to the target (replacing an
//! existing cytoplex store when asked), and delete the temporary directory on failure or
//! drop.
//! Does not: know what a store holds (see `store_writer`). Object stores (2.8) have no
//! rename; this is for local file systems.
//!
//! The lock file `<parent>/.<name>.cpx-tmp-<random>.lock` sits next to the temporary
//! directory, not inside it, and is held (an OS file lock) until the rename is done. The
//! OS drops the lock when its process dies, even by SIGKILL, so a later writer can tell
//! a stale temporary directory (lock free) from one that is still being written (lock
//! held) and deletes only the stale ones.

use std::fs::{File, OpenOptions};
use std::hash::{BuildHasher, Hasher};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};

use cytoplex_error::CytoplexError;

use crate::commit_check::CommitCheck;
use crate::modalities::MODALITIES;
use crate::patient_rename::rename;
use crate::store_layout::StoreLayout;
use crate::store_storage::{StorePlace, StoreStorage};
use crate::store_version::check_format_version;
use crate::zarr_arrays::store_io;

/// Marker between the target name and the random part of a temporary directory.
const TMP_MARKER: &str = ".cpx-tmp-";
/// Marker of an old store renamed aside during an overwrite.
const OLD_MARKER: &str = ".cpx-old-";
/// Why nothing is written where [`in_modalities`] is true.
pub(crate) const IN_MODALITIES: &str =
    "it lies in the modalities of a store, which are only written with the whole store";
/// Extension of a temporary directory's lock file.
const LOCK_EXTENSION: &str = ".lock";

/// A temporary store directory that becomes the target only on [`AtomicDir::commit`].
///
/// Dropped without a commit, it deletes the temporary directory (best effort).
#[derive(Debug)]
pub(crate) struct AtomicDir {
    target: PathBuf,
    parent: PathBuf,
    /// Target file name, for temporary and old names.
    name: String,
    temporary: PathBuf,
    lock_path: PathBuf,
    /// The held lock; `None` once released.
    lock: Option<File>,
    overwrite: bool,
    committed: bool,
}

impl AtomicDir {
    /// Check `target` and create its temporary directory or, for a one-file store, file
    /// (format.md §10.1 step 1), and open it for writing.
    ///
    /// Stale temporary directories of the same target are deleted first.
    ///
    /// # Errors
    /// - `CP-E118` if `target` exists and `overwrite` is false, or it exists and is not a
    ///   cytoplex store (overwrite replaces only stores).
    /// - `CP-E110` if `target` has no file name or parent, or the file system fails.
    pub(crate) fn create(
        target: &Path,
        overwrite: bool,
        layout: StoreLayout,
    ) -> Result<(Self, StoreStorage), CytoplexError> {
        let target_text = target.display().to_string();
        let name = target
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| {
                store_io(
                    "create store",
                    &target_text,
                    "the path has no UTF-8 file name",
                )
            })?
            .to_owned();
        let parent = match target.parent() {
            Some(parent) if !parent.as_os_str().is_empty() => parent.to_path_buf(),
            _ => PathBuf::from("."),
        };
        check_target(target, overwrite)?;
        remove_stale(&parent, &name);
        let (temporary, lock_path, lock, file) = loop {
            let random = random_suffix();
            let temporary = parent.join(format!(".{name}{TMP_MARKER}{random}"));
            let lock_path = parent.join(format!(".{name}{TMP_MARKER}{random}{LOCK_EXTENSION}"));
            // `create_new` makes the random part ours alone; retry on a collision.
            let lock = match OpenOptions::new()
                .write(true)
                .create_new(true)
                .open(&lock_path)
            {
                Ok(lock) => lock,
                Err(error) if error.kind() == ErrorKind::AlreadyExists => continue,
                Err(error) => {
                    return Err(store_io(
                        "create lock file",
                        &lock_path.display().to_string(),
                        error,
                    ));
                }
            };
            if let Err(error) = lock.lock() {
                drop(lock);
                let _ = std::fs::remove_file(&lock_path);
                return Err(store_io("lock", &lock_path.display().to_string(), error));
            }
            // Another writer's cleanup may have taken the fresh, not yet locked file for
            // an orphan and deleted it; then this lock guards nothing, so start over.
            if !lock_path.exists() {
                continue;
            }
            let created = match layout {
                StoreLayout::Folder => std::fs::create_dir(&temporary).map(|()| None),
                StoreLayout::File => OpenOptions::new()
                    .read(true)
                    .write(true)
                    .create_new(true)
                    .open(&temporary)
                    .map(Some),
            };
            match created {
                Ok(file) => break (temporary, lock_path, lock, file),
                Err(error) => {
                    drop(lock);
                    let _ = std::fs::remove_file(&lock_path);
                    if error.kind() == ErrorKind::AlreadyExists {
                        continue;
                    }
                    return Err(store_io(
                        "create temporary store",
                        &temporary.display().to_string(),
                        error,
                    ));
                }
            }
        };
        let dir = Self {
            target: target.to_path_buf(),
            parent,
            name,
            temporary,
            lock_path,
            lock: Some(lock),
            overwrite,
            committed: false,
        };
        let storage = match file {
            Some(file) => StoreStorage::new_file(file),
            None => StoreStorage::open(dir.path())?,
        };
        Ok((dir, storage))
    }

    /// The temporary directory or file the store is written into.
    pub(crate) fn path(&self) -> &Path {
        &self.temporary
    }

    /// Fsync the temporary tree, rename it to the target and fsync the parent
    /// (format.md §10.1 steps 2 and 3). With `overwrite`, an existing store is renamed
    /// aside first and deleted after the new one is in place; a file replaces a file in one
    /// rename. The new file must be closed and complete. `before_rename` runs once
    /// the tree is synced, right before the first rename.
    ///
    /// # Errors
    /// - The error of `before_rename`; the target is then as it was.
    /// - `CP-E118` if the target appeared since [`AtomicDir::create`] and may not be
    ///   replaced.
    /// - `CP-E110` if the file system fails; the target is then as it was.
    pub(crate) fn commit(mut self, before_rename: CommitCheck<'_>) -> Result<(), CytoplexError> {
        if self.temporary.is_dir() {
            sync_tree(&self.temporary)?;
            sync_dir(&self.temporary)?;
        } else {
            sync_file(&self.temporary)?;
        }
        before_rename()?;
        let target_text = self.target.display().to_string();
        let rename_error =
            |error: std::io::Error| store_io("rename the new store to", &target_text, error);
        let mut old = None;
        if let Ok(replaced) = self.target.symlink_metadata() {
            check_target(&self.target, self.overwrite)?;
            if self.temporary.is_dir() || replaced.is_dir() {
                let aside =
                    self.parent
                        .join(format!(".{}{OLD_MARKER}{}", self.name, random_suffix()));
                rename(&self.target, &aside).map_err(|error| {
                    store_io("rename the old store aside from", &target_text, error)
                })?;
                old = Some(aside);
            }
        }
        if let Err(error) = self.publish() {
            if let Some(aside) = &old {
                // Put the old store back, so a failed overwrite changes nothing.
                let _ = rename(aside, &self.target);
            }
            if error.kind() == ErrorKind::AlreadyExists {
                check_target(&self.target, self.overwrite)?; // `CP-E118`: another was faster.
            }
            return Err(rename_error(error));
        }
        self.committed = true;
        let synced = sync_dir(&self.parent);
        if let Some(aside) = old {
            // The new store is in place; a failure here only leaves the old one behind.
            remove_store(&aside);
        }
        self.release_lock();
        synced
    }

    /// Give the finished store its name. Unlike a folder, a file would replace one that
    /// appeared there since the check, so without `overwrite` it is linked, which fails then.
    fn publish(&self) -> std::io::Result<()> {
        if !self.overwrite && !self.temporary.is_dir() {
            match std::fs::hard_link(&self.temporary, &self.target) {
                Ok(()) => {
                    // The store is in place; a leftover name is deleted by the next write.
                    let _ = std::fs::remove_file(&self.temporary);
                    return Ok(());
                }
                Err(error) if error.kind() == ErrorKind::AlreadyExists => return Err(error),
                Err(_) => {} // A file system without links, such as exFAT.
            }
        }
        rename(&self.temporary, &self.target)
    }

    /// Unlock and delete the lock file.
    fn release_lock(&mut self) {
        if let Some(lock) = self.lock.take() {
            // Close before deleting: Windows does not delete an open file at once.
            drop(lock);
            let _ = std::fs::remove_file(&self.lock_path);
        }
    }
}

impl Drop for AtomicDir {
    fn drop(&mut self) {
        if !self.committed {
            // Best effort (format.md §10.1 step 4); a leftover is deleted by the next
            // write to the same target.
            remove_store(&self.temporary);
        }
        self.release_lock();
    }
}

/// Delete a store in either form, best effort; of a link only the link.
fn remove_store(store: &Path) {
    let is_dir = store.symlink_metadata().is_ok_and(|found| found.is_dir());
    let _ = if is_dir {
        std::fs::remove_dir_all(store)
    } else {
        std::fs::remove_file(store)
    };
}

/// `CP-E118` unless `target` is absent, or it is a cytoplex store and `overwrite` is set. Also
/// `CP-E118` for a target in the `modalities/` folder of a store: a store is written whole, so
/// a modality is never added or replaced in place (format.md §2.2).
///
/// # Errors
/// `CP-E118`, as every store writer raises it for `target`.
pub fn check_target(target: &Path, overwrite: bool) -> Result<(), CytoplexError> {
    let exists = |problem: &str| CytoplexError::StoreExists {
        path: target.display().to_string(),
        problem: problem.to_owned(),
    };
    if in_modalities(target) {
        return Err(exists(IN_MODALITIES));
    }
    if target.symlink_metadata().is_err() {
        return Ok(());
    }
    let is_store = is_cytoplex_store(target);
    match (overwrite, is_store) {
        (true, true) => Ok(()),
        (true, false) => Err(exists(
            "it exists and is not a cytoplex store, so overwrite does not replace it",
        )),
        (false, true) => Err(exists("a cytoplex store already exists there")),
        (false, false) => Err(exists("the path already exists")),
    }
}

/// True if `target` lies in the `modalities/` folder of a cytoplex store. The parent is
/// resolved first, so neither a relative path nor a symbolic link hides the store.
pub(crate) fn in_modalities(target: &Path) -> bool {
    if matches!(StorePlace::of(target), StorePlace::File(_, inside) if !inside.is_empty()) {
        return true;
    }
    let parent = match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    // A missing parent is reported when the temporary directory is created.
    let Ok(parent) = parent.canonicalize() else {
        return false;
    };
    parent.ancestors().any(|folder| {
        let named = folder
            .file_name()
            .is_some_and(|name| name.eq_ignore_ascii_case(MODALITIES));
        named && folder.parent().is_some_and(is_cytoplex_store)
    })
}

/// True if `path` is a folder or a one-file store with a cytoplex root `zarr.json` of any `format_version`.
pub(crate) fn is_cytoplex_store(path: &Path) -> bool {
    let Ok(storage) = StoreStorage::open(path) else {
        return false;
    };
    match check_format_version(&storage, &path.display().to_string()) {
        Ok(_) => true,
        Err(error) => error.code() == "CP-E115",
    }
}

/// Delete the temporary directories of target `name` in `parent` whose lock is free:
/// their writer died (format.md §10.1 step 4). Lock files left without a directory are
/// deleted too. Best effort: errors are ignored.
fn remove_stale(parent: &Path, name: &str) {
    let prefix = format!(".{name}{TMP_MARKER}");
    let Ok(entries) = std::fs::read_dir(parent) else {
        return;
    };
    let mut temporaries = Vec::new();
    let mut locks = Vec::new();
    for entry in entries.flatten() {
        let file_name = entry.file_name();
        let Some(file_name) = file_name.to_str() else {
            continue;
        };
        let Some(random) = file_name.strip_prefix(&prefix) else {
            continue;
        };
        match random.strip_suffix(LOCK_EXTENSION) {
            Some(random) if is_random(random) => locks.push(file_name.to_owned()),
            None if is_random(random) => temporaries.push(file_name.to_owned()),
            _ => {}
        }
    }
    for temporary in &temporaries {
        let lock_path = parent.join(format!("{temporary}{LOCK_EXTENSION}"));
        let Ok(lock) = OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
        else {
            continue;
        };
        if lock.try_lock().is_err() {
            continue; // Its writer is alive.
        }
        remove_store(&parent.join(temporary));
        let _ = std::fs::remove_file(&lock_path);
        drop(lock);
    }
    for lock_name in &locks {
        let directory = lock_name.trim_end_matches(LOCK_EXTENSION);
        if temporaries.iter().any(|temporary| temporary == directory) {
            continue; // Handled above.
        }
        let lock_path = parent.join(lock_name);
        let Ok(lock) = OpenOptions::new().write(true).open(&lock_path) else {
            continue;
        };
        if lock.try_lock().is_ok() {
            // Deleted while it is held: a writer that waits for its fresh lock then finds the
            // file gone and starts over. Let go of first, the writer could go on without a lock
            // file, and the next cleanup would delete its temporary.
            let _ = std::fs::remove_file(&lock_path);
            drop(lock);
        }
    }
}

/// True for the random part of a temporary name: 16 lowercase hex digits.
fn is_random(text: &str) -> bool {
    text.len() == 16
        && text
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
}

/// 16 hex digits from the standard library's randomly keyed hasher. Not part of the
/// store, so it does not affect determinism (format.md §10.3).
pub(crate) fn random_suffix() -> String {
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    hasher.write_u32(std::process::id());
    if let Ok(elapsed) = std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH) {
        hasher.write_u128(elapsed.as_nanos());
    }
    format!("{:016x}", hasher.finish())
}

/// Fsync every file and directory below `directory` (format.md §10.1 step 2).
fn sync_tree(directory: &Path) -> Result<(), CytoplexError> {
    let io_error =
        |path: &Path, error: std::io::Error| store_io("sync", &path.display().to_string(), error);
    let entries = std::fs::read_dir(directory).map_err(|error| io_error(directory, error))?;
    for entry in entries {
        let entry = entry.map_err(|error| io_error(directory, error))?;
        let path = entry.path();
        let file_type = entry.file_type().map_err(|error| io_error(&path, error))?;
        if file_type.is_dir() {
            sync_tree(&path)?;
            sync_dir(&path)?;
        } else {
            sync_file(&path)?;
        }
    }
    Ok(())
}

/// Fsync one file.
fn sync_file(path: &Path) -> Result<(), CytoplexError> {
    // Write access: Windows flushes only handles opened for writing.
    OpenOptions::new()
        .write(true)
        .open(path)
        .and_then(|file| file.sync_all())
        .map_err(|error| store_io("sync", &path.display().to_string(), error))
}

/// Fsync a directory, so the names in it are durable. Windows cannot open a directory
/// as a file and makes renames durable itself, so this is a no-op there.
pub(crate) fn sync_dir(directory: &Path) -> Result<(), CytoplexError> {
    if cfg!(windows) {
        return Ok(());
    }
    File::open(directory)
        .and_then(|file| file.sync_all())
        .map_err(|error| store_io("sync", &directory.display().to_string(), error))
}

#[cfg(test)]
mod tests {
    use zarrs::storage::WritableStorageTraits;

    use super::{AtomicDir, is_random, random_suffix};
    use crate::store_layout::StoreLayout;

    #[test]
    fn random_suffixes_are_recognised_and_differ() {
        let first = random_suffix();
        assert!(is_random(&first));
        assert_ne!(first, random_suffix());
        assert!(!is_random("0123456789abcdeg"));
        assert!(!is_random("0123"));
    }

    #[test]
    fn drop_without_commit_leaves_nothing() {
        let parent = tempfile::tempdir().unwrap();
        let target = parent.path().join("a.cpx");
        for layout in [StoreLayout::Folder, StoreLayout::File] {
            let (dir, storage) = AtomicDir::create(&target, false, layout).unwrap();
            assert_eq!(dir.path().is_dir(), layout == StoreLayout::Folder);
            storage
                .set(&"file".try_into().unwrap(), "x".into())
                .unwrap();
            drop((storage, dir));
            assert_eq!(std::fs::read_dir(parent.path()).unwrap().count(), 0);
        }
    }

    /// A cleanup that let go of a fresh lock before deleting it left its writer without one,
    /// and the next writer took that one's temporary for an orphan.
    #[test]
    fn writers_of_one_target_keep_their_temporaries() {
        let parent = tempfile::tempdir().unwrap();
        let target = parent.path().join("a.cpx");
        let lost = std::sync::atomic::AtomicUsize::new(0);
        std::thread::scope(|scope| {
            for _ in 0..8 {
                scope.spawn(|| {
                    for _ in 0..1_000 {
                        let (dir, _file) =
                            AtomicDir::create(&target, false, StoreLayout::File).unwrap();
                        // Time for another writer's cleanup.
                        std::thread::sleep(std::time::Duration::from_micros(100));
                        let gone = !dir.path().exists();
                        lost.fetch_add(usize::from(gone), std::sync::atomic::Ordering::Relaxed);
                    }
                });
            }
        });
        assert_eq!(lost.into_inner(), 0);
    }

    #[test]
    fn a_live_temporary_is_not_removed_by_a_second_writer() {
        let parent = tempfile::tempdir().unwrap();
        let target = parent.path().join("a.cpx");
        let create = |layout| AtomicDir::create(&target, false, layout).unwrap().0;
        let first = create(StoreLayout::File);
        let second = create(StoreLayout::Folder);
        assert!(first.path().is_file());
        assert!(second.path().is_dir());
        assert_ne!(first.path(), second.path());
    }
}
