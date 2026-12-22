//! One way to open a local store: a folder, or one file (format.md §14), and a path in it.
//!
//! Does: say what the path of a store names ([`StorePlace`]): a folder, a one-file store, or a
//! modality inside one (`cite.cpx/modalities/rna`, which is no path of the file system); and
//! open it as zarrs storage ([`StoreStorage`]), so every reader reads both forms alike. The
//! plain files of a store (its tables and JSON) are read through it too. A one-file store is
//! read in place, from the file as it was opened: replacing it meanwhile changes nothing.
//! Does not: check that it is a cytoplex store (see `store_version`), or open remote stores (see
//! `remote_store`, which reads both forms too).

use std::fs::File;
use std::io::Cursor;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use memmap2::MmapOptions;
use polars_utils::mmap::MMapSemaphore;
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs::storage::{
    Bytes, MaybeBytes, MaybeBytesIterator, ReadableStorageTraits, StorageError, StoreKey,
};

use crate::modalities::MODALITIES;
use crate::positioned::read_exact_at;
use crate::zarr_arrays::store_io;
use crate::zip_index::{LOCAL_SIGNATURE, ReadAt, ZipEntry, ZipIndex, ZipProblem};

/// Where a store path leads.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum StorePlace {
    /// A folder, or nothing yet.
    Folder(PathBuf),
    /// A file, and the path of the store inside it: empty, or `modalities/<name>/`.
    File(PathBuf, String),
}

impl StorePlace {
    /// What `store` names now.
    pub(crate) fn of(store: &Path) -> Self {
        if store.is_dir() {
            return Self::Folder(store.to_path_buf());
        }
        if store.is_file() {
            return Self::File(store.to_path_buf(), String::new());
        }
        if let (Some(name), Some(group)) = (
            store.file_name().and_then(|name| name.to_str()),
            store.parent(),
        ) && group.file_name().is_some_and(|group| group == MODALITIES)
            && let Some(file) = group.parent().filter(|file| file.is_file())
        {
            return Self::File(file.to_path_buf(), format!("{MODALITIES}/{name}/"));
        }
        Self::Folder(store.to_path_buf())
    }

    /// The path of the file system that every write of the store replaces: its
    /// `schema.json`, or the one file.
    pub(crate) fn stamped(&self) -> PathBuf {
        match self {
            Self::Folder(folder) => folder.join("schema.json"),
            Self::File(file, _) => file.clone(),
        }
    }
}

/// `store` with every link resolved, as [`Path::canonicalize`]; also for a modality inside a
/// one-file store, whose path starts with the file's.
///
/// # Errors
/// As [`Path::canonicalize`].
pub fn canonical_store_path(store: &Path) -> std::io::Result<PathBuf> {
    match StorePlace::of(store) {
        StorePlace::File(file, inside) if !inside.is_empty() => {
            Ok(file.canonicalize()?.join(inside.trim_end_matches('/')))
        }
        _ => store.canonicalize(),
    }
}

/// Whether the file `path` is meant as a one-file store: it is named `.cpx`, or starts as a
/// zip does. Opening it says what is wrong with it, if anything is.
pub(crate) fn is_store_file(path: &Path) -> bool {
    path.extension()
        .is_some_and(|extension| extension.eq_ignore_ascii_case("cpx"))
        || starts_as_zip(path)
}

/// Whether the file `path` starts with a zip entry.
pub(crate) fn starts_as_zip(path: &Path) -> bool {
    let mut first = [0; 4];
    File::open(path)
        .and_then(|file| read_exact_at(&file, &mut first, 0))
        .is_ok_and(|()| u32::from_le_bytes(first) == LOCAL_SIGNATURE)
}

/// The bytes of the plain file `name` (`provenance.json`, ...) of the local store at `store`,
/// a folder or one file.
///
/// # Errors
/// Why it cannot be read, as text for the caller's own error.
pub fn read_store_file(store: &Path, name: &str) -> Result<Vec<u8>, String> {
    let storage = StoreStorage::open(store).map_err(|error| error.to_string())?;
    storage.read(name)
}

/// A one-file store opened for reading.
#[derive(Debug)]
struct ZipFile {
    file: File,
    index: ZipIndex,
}

impl ReadAt for File {
    fn read_at(&self, offset: u64, len: u64) -> Result<Bytes, String> {
        // Every caller checked `len` against the file's size, so no damaged file asks for
        // more memory than it has bytes.
        let mut bytes = vec![0; usize::try_from(len).map_err(|error| error.to_string())?];
        read_exact_at(self, &mut bytes, offset).map_err(|error| error.to_string())?;
        Ok(bytes.into())
    }
}

/// What a [`StoreStorage`] reads from.
#[derive(Debug)]
enum Backing {
    Folder(FilesystemStore, PathBuf),
    File(ZipFile),
}

/// A local store opened as zarrs storage: a folder, or one file read in place.
#[derive(Debug)]
pub struct StoreStorage {
    backing: Backing,
    /// Before every key: empty, or the modality's place in the file.
    prefix: String,
}

impl StoreStorage {
    /// Open the store at `store`: a folder, a one-file store, or `<file>/modalities/<name>`.
    /// Nothing is read of a folder; of a file, its list of contents.
    ///
    /// # Errors
    /// - `CP-E116` for a file that is not an uncompressed zip with the store at its top, or
    ///   that is cut off or damaged.
    /// - `CP-E110` if the path or the file cannot be read.
    pub fn open(store: &Path) -> Result<Self, CytoplexError> {
        let text = store.display().to_string();
        let failed = |error: std::io::Error| store_io("open store", &text, error);
        let (path, prefix) = match StorePlace::of(store) {
            StorePlace::Folder(folder) => {
                let storage = FilesystemStore::new(&folder)
                    .map_err(|error| store_io("open store", &text, error))?;
                return Ok(Self {
                    backing: Backing::Folder(storage, folder),
                    prefix: String::new(),
                });
            }
            StorePlace::File(path, prefix) => (path, prefix),
        };
        let file = File::open(&path).map_err(failed)?;
        let size = file.metadata().map_err(failed)?.len();
        let index = ZipIndex::read(&file, size).map_err(|problem| match problem {
            ZipProblem::Io(error) => store_io("open store", &text, error),
            ZipProblem::NotAStore(problem) => CytoplexError::NotAStore {
                store: path.display().to_string(),
                problem,
            },
        })?;
        Ok(Self {
            backing: Backing::File(ZipFile { file, index }),
            prefix,
        })
    }

    /// The bytes of the plain file `name`; why it cannot be read otherwise.
    pub(crate) fn read(&self, name: &str) -> Result<Vec<u8>, String> {
        if let Backing::Folder(_, folder) = &self.backing {
            return std::fs::read(folder.join(name)).map_err(|error| error.to_string());
        }
        let key = StoreKey::new(name).map_err(|error| error.to_string())?;
        match self.get(&key) {
            Ok(Some(bytes)) => Ok(bytes.into()),
            Ok(None) => Err("the store has no such file".to_owned()),
            Err(error) => Err(error.to_string()),
        }
    }

    /// The plain file `name` mapped into memory, as Polars maps a table it opens itself; why
    /// it cannot be otherwise.
    pub(crate) fn map(&self, name: &str) -> Result<MappedFile, String> {
        let mapped = match &self.backing {
            Backing::Folder(_, folder) => {
                let file = File::open(folder.join(name)).map_err(|error| error.to_string())?;
                MMapSemaphore::new_from_file(&file)
            }
            Backing::File(zip) => {
                let name = format!("{}{name}", self.prefix);
                let entry = zip
                    .index
                    .entry(&name)
                    .ok_or_else(|| "the store has no such file".to_owned())?;
                let start = zip.index.data_start(&zip.file, &name, entry)?;
                let len = usize::try_from(entry.size).map_err(|error| error.to_string())?;
                let mut options = MmapOptions::new();
                options.offset(start).len(len);
                MMapSemaphore::new_from_file_with_options(&zip.file, options)
            }
        };
        mapped
            .map(|mapped| MappedFile(Arc::new(mapped)))
            .map_err(|error| error.to_string())
    }

    /// The name of `key` in the zip.
    fn name(&self, key: &StoreKey) -> String {
        format!("{}{key}", self.prefix)
    }
}

/// One file of a store in memory; clones share it.
#[derive(Debug, Clone)]
pub(crate) struct MappedFile(Arc<MMapSemaphore>);

impl MappedFile {
    /// A reader from its start.
    pub(crate) fn reader(&self) -> Cursor<Self> {
        Cursor::new(self.clone())
    }
}

impl AsRef<[u8]> for MappedFile {
    fn as_ref(&self) -> &[u8] {
        (*self.0).as_ref()
    }
}

impl ZipFile {
    /// The whole entry, checked against its checksum.
    fn get(&self, name: &str) -> Result<MaybeBytes, StorageError> {
        let Some(entry) = self.index.entry(name) else {
            return Ok(None);
        };
        let bytes = self
            .index
            .data_start(&self.file, name, entry)
            .and_then(|start| self.file.read_at(start, entry.size))
            .map_err(StorageError::Other)?;
        check_crc(name, entry, &bytes)?;
        Ok(Some(bytes))
    }
}

/// An error unless `bytes`, all of `entry`, have its checksum.
pub(crate) fn check_crc(name: &str, entry: &ZipEntry, bytes: &[u8]) -> Result<(), StorageError> {
    if crc32fast::hash(bytes) == entry.crc {
        return Ok(());
    }
    Err(StorageError::Other(format!(
        "the zip is damaged: the bytes of its entry '{name}' do not have the checksum it gives"
    )))
}

/// The position and length of `range` in an entry of `size` bytes that starts at `start`.
///
/// # Errors
/// If the range passes the end of the entry.
pub(crate) fn place_range(
    name: &str,
    start: u64,
    size: u64,
    range: ByteRange,
) -> Result<(u64, u64), StorageError> {
    let (first, len) = match range {
        ByteRange::FromStart(first, None) => (first, size.checked_sub(first)),
        ByteRange::FromStart(first, Some(len)) => (first, Some(len)),
        ByteRange::Suffix(len) => (size.saturating_sub(len), (len <= size).then_some(len)),
    };
    len.filter(|&len| first.checked_add(len).is_some_and(|end| end <= size))
        .map(|len| (start + first, len))
        .ok_or_else(|| {
            StorageError::Other(format!(
                "the range {range} passes the end of '{name}' ({size} bytes)"
            ))
        })
}

impl ReadableStorageTraits for StoreStorage {
    fn get(&self, key: &StoreKey) -> Result<MaybeBytes, StorageError> {
        match &self.backing {
            Backing::Folder(folder, _) => folder.get(key),
            Backing::File(zip) => zip.get(&self.name(key)),
        }
    }

    fn get_partial_many<'a>(
        &'a self,
        key: &StoreKey,
        byte_ranges: ByteRangeIterator<'a>,
    ) -> Result<MaybeBytesIterator<'a>, StorageError> {
        let zip = match &self.backing {
            Backing::Folder(folder, _) => return folder.get_partial_many(key, byte_ranges),
            Backing::File(zip) => zip,
        };
        let name = self.name(key);
        let Some(entry) = zip.index.entry(&name) else {
            return Ok(None);
        };
        let start = zip
            .index
            .data_start(&zip.file, &name, entry)
            .map_err(StorageError::Other)?;
        Ok(Some(Box::new(byte_ranges.map(move |range| {
            let (at, len) = place_range(&name, start, entry.size, range)?;
            zip.file.read_at(at, len).map_err(StorageError::Other)
        }))))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        match &self.backing {
            Backing::Folder(folder, _) => folder.size_key(key),
            Backing::File(zip) => Ok(zip.index.entry(&self.name(key)).map(|entry| entry.size)),
        }
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}
