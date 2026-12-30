//! One way to open a local store: a folder, or one file (format.md §14), and a path in it.
//!
//! Does: say what the path of a store names ([`StorePlace`]): a folder, a one-file store, or a
//! modality inside one (`cite.cpx/modalities/rna`, which is no path of the file system); and
//! open it as zarrs storage ([`StoreStorage`]), so every reader reads both forms alike. The
//! plain files of a store (its tables and JSON) are read through it too. A one-file store is
//! read in place, from the file as it was opened: replacing it meanwhile changes nothing.
//! While a store is written, the same type is what its writer writes to: a folder, or a new
//! one-file store ([`ZipWriter`]), from which finished files are read back.
//! Does not: check that it is a cytoplex store (see `store_version`), or open remote stores (see
//! `remote_store`, which reads both forms too).

use std::fs::File;
use std::io::{Cursor, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use memmap2::MmapOptions;
use polars_utils::mmap::MMapSemaphore;
use rayon::prelude::*;
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::byte_range::{ByteRange, ByteRangeIterator};
use zarrs::storage::{
    Bytes, MaybeBytes, MaybeBytesIterator, OffsetBytesIterator, ReadableStorageTraits,
    StorageError, StoreKey, StorePrefix, WritableStorageTraits,
};

use crate::atomic_dir::is_cytoplex_store;
use crate::copy_files::list_files;
use crate::modalities::{MODALITIES, modality_path};
use crate::positioned::read_exact_at;
use crate::zarr_arrays::store_io;
use crate::zip_index::{LOCAL_SIGNATURE, ReadAt, ZipEntry, ZipIndex, ZipProblem};
use crate::zip_writer::{EntryStream, ZipWriter};

/// Bytes [`StoreStorage::copy`] holds at a time.
const COPY_BYTES: u64 = 1 << 20;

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
pub(crate) fn canonical_store_path(store: &Path) -> std::io::Result<PathBuf> {
    match StorePlace::of(store) {
        StorePlace::File(file, inside) if !inside.is_empty() => {
            Ok(file.canonicalize()?.join(inside.trim_end_matches('/')))
        }
        _ => store.canonicalize(),
    }
}

/// The paths no writer that reads `store` may write to, into or over, with every link
/// resolved: the store, and for a modality (`cite.cpx/modalities/rna`) the store that lists it.
/// That one is found by the path as given too, as a modality's folder may be a link to
/// elsewhere. Empty if there is no such store.
pub fn protected_paths(store: &Path) -> Vec<PathBuf> {
    let Ok(resolved) = canonical_store_path(store) else {
        return Vec::new();
    };
    let whole_store = |modality: &Path| {
        (modality.parent())
            .filter(|group| group.file_name().is_some_and(|name| name == MODALITIES))
            .and_then(Path::parent)
            .and_then(|whole| std::path::absolute(whole).ok())
            .filter(|whole| is_cytoplex_store(whole))
            .and_then(|whole| whole.canonicalize().ok())
    };
    let whole = [whole_store(store), whole_store(&resolved)];
    let mut paths = vec![resolved];
    paths.extend(whole.into_iter().flatten());
    paths.dedup();
    paths
}

/// The store that `store` is a modality of (`cite.cpx` for `cite.cpx/modalities/rna`), named
/// as in the path given where that says so; `None` if it is a modality of none.
pub fn store_of_modality(store: &Path) -> Option<PathBuf> {
    let named = store
        .parent()
        .filter(|group| group.file_name().is_some_and(|name| name == MODALITIES))
        .and_then(Path::parent)
        .filter(|whole| is_cytoplex_store(whole));
    named.map_or_else(
        || protected_paths(store).into_iter().nth(1),
        |whole| Some(whole.to_path_buf()),
    )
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
pub fn read_store_file(store: &Path, name: &str) -> std::io::Result<Vec<u8>> {
    let storage = StoreStorage::open(store).map_err(std::io::Error::other)?;
    storage.read(name)
}

/// A one-file store opened for reading.
#[derive(Debug)]
struct ZipFile {
    file: File,
    index: ZipIndex,
}

impl ReadAt for File {
    fn read_at(&self, offset: u64, len: u64) -> std::io::Result<Bytes> {
        // Every caller checked `len` against the file's size, so no damaged file asks for
        // more memory than it has bytes.
        let mut bytes = vec![0; usize::try_from(len).map_err(std::io::Error::other)?];
        read_exact_at(self, &mut bytes, offset)?;
        Ok(bytes.into())
    }
}

/// What a [`StoreStorage`] reads from.
#[derive(Debug)]
enum Backing {
    Folder(FilesystemStore, PathBuf),
    File(ZipFile),
    /// A one-file store being written.
    New(Arc<ZipWriter>),
}

/// A local store as zarrs storage: a folder, one file read in place, or one being written.
#[derive(Debug)]
pub struct StoreStorage {
    backing: Backing,
    /// Before every key: empty, or the modality's place in the file.
    prefix: String,
    /// Which of the layers that take turns writes through this ([`ZipWriter::start_turns`]).
    turn: Option<usize>,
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
                    turn: None,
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
            turn: None,
        })
    }

    /// Write a one-file store to `file`, new, empty and open for reading and writing.
    pub(crate) fn new_file(file: File) -> Self {
        Self {
            backing: Backing::New(Arc::new(ZipWriter::new(file))),
            prefix: String::new(),
            turn: None,
        }
    }

    /// The modality `name` of the store being written.
    ///
    /// # Errors
    /// `CP-E110` if its folder cannot be created.
    pub(crate) fn modality(&self, name: &str) -> Result<Self, CytoplexError> {
        match &self.backing {
            Backing::Folder(_, folder) => {
                let path = modality_path(folder, name);
                std::fs::create_dir_all(&path).map_err(|error| {
                    store_io("create folder", &path.display().to_string(), error)
                })?;
                Self::open(&path)
            }
            Backing::File(_) => Err(store_io(
                "write to",
                name,
                "a one-file store is never changed in place",
            )),
            Backing::New(zip) => Ok(Self {
                backing: Backing::New(Arc::clone(zip)),
                prefix: format!("{}{MODALITIES}/{name}/", self.prefix),
                turn: None,
            }),
        }
    }

    /// One storage for each of `count` layers that are written side by side after
    /// [`StoreStorage::start_turns`].
    ///
    /// # Errors
    /// `CP-E110` if the folder cannot be opened.
    pub(crate) fn for_layers(&self, count: usize) -> Result<Vec<Arc<Self>>, CytoplexError> {
        (0..count)
            .map(|layer| {
                let backing = match &self.backing {
                    Backing::New(zip) => Backing::New(Arc::clone(zip)),
                    Backing::Folder(_, folder) => return Self::open(folder).map(Arc::new),
                    Backing::File(zip) => {
                        return Err(store_io("write to", &self.prefix, format!("{zip:?}")));
                    }
                };
                Ok(Arc::new(Self {
                    backing,
                    prefix: self.prefix.clone(),
                    turn: Some(layer),
                }))
            })
            .collect()
    }

    /// Let `count` layers take turns, cell block by cell block, so a one-file store has the
    /// same order whichever thread is faster; 0 when they are written one after the other
    /// again. A folder has no order.
    ///
    /// # Errors
    /// `CP-E110` if another thread is writing layers to the same one-file store.
    pub(crate) fn start_turns(&self, count: usize) -> Result<(), CytoplexError> {
        match &self.backing {
            Backing::New(zip) => zip
                .start_turns(count)
                .map_err(|error| store_io("write", "the new store", error)),
            _ => Ok(()),
        }
    }

    /// This layer wrote all of a cell block.
    pub(crate) fn end_cell_block(&self) -> Result<(), StorageError> {
        match (&self.backing, self.turn) {
            (Backing::New(zip), Some(layer)) => Ok(zip.end_round(layer)?),
            _ => Ok(()),
        }
    }

    /// Write several files, in a one-file store one after the other.
    pub(crate) fn set_all(&self, files: Vec<(StoreKey, Bytes)>) -> Result<(), StorageError> {
        match &self.backing {
            // The first error in the order given, on any number of threads (R11).
            Backing::Folder(folder, _) => files
                .into_par_iter()
                .map(|(key, bytes)| folder.set(&key, bytes))
                .collect::<Vec<_>>()
                .into_iter()
                .collect(),
            Backing::File(_) => Err(StorageError::ReadOnly),
            Backing::New(zip) => {
                let files = files
                    .into_iter()
                    .map(|(key, bytes)| (self.name(&key), bytes))
                    .collect();
                Ok(zip.append(self.turn, files)?)
            }
        }
    }

    /// Start the new plain file `name`, to be written piece by piece and ended with
    /// [`NewFile::finish`].
    ///
    /// # Errors
    /// `AlreadyExists` if it is there; else what the file system says.
    pub(crate) fn create(&self, name: &str) -> std::io::Result<NewFile<'_>> {
        match &self.backing {
            Backing::Folder(_, folder) => {
                let path = folder.join(name);
                if let Some(parent) = path.parent() {
                    std::fs::create_dir_all(parent)?;
                }
                File::create_new(path).map(NewFile::File)
            }
            Backing::File(_) => Err(std::io::ErrorKind::ReadOnlyFilesystem.into()),
            Backing::New(zip) => zip
                .stream(&format!("{}{name}", self.prefix))
                .map(NewFile::Entry),
        }
    }

    /// Whether the store has the file `name`.
    pub(crate) fn has(&self, name: &str) -> bool {
        StoreKey::new(name).is_ok_and(|key| matches!(self.size_key(&key), Ok(Some(_))))
    }

    /// At most the first `len` bytes of the file `name`, unchecked.
    pub(crate) fn read_head(&self, name: &str, len: u64) -> std::io::Result<Vec<u8>> {
        if let Backing::Folder(_, folder) = &self.backing {
            let mut head = Vec::new();
            File::open(folder.join(name))?
                .take(len)
                .read_to_end(&mut head)?;
            return Ok(head);
        }
        let key = StoreKey::new(name).map_err(std::io::Error::other)?;
        let size = self.size_key(&key).map_err(std::io::Error::other)?;
        let size = size.ok_or_else(no_such_file)?;
        let head = ByteRange::FromStart(0, Some(len.min(size)));
        let bytes = self
            .get_partial(&key, head)
            .map_err(std::io::Error::other)?;
        bytes.map(Into::into).ok_or_else(no_such_file)
    }

    /// End a one-file store with its list of contents; nothing for a folder.
    pub(crate) fn finish(&self) -> std::io::Result<()> {
        match &self.backing {
            Backing::New(zip) => zip.finish(),
            _ => Ok(()),
        }
    }

    /// The names of all files of a one-file store opened for reading, in byte order; none for
    /// any other.
    pub(crate) fn names(&self) -> Vec<&str> {
        match &self.backing {
            Backing::File(zip) => zip.index.names(),
            _ => Vec::new(),
        }
    }

    /// The files of the store or modality opened for reading, each with its size, named from
    /// its root: the `.json` files first, then the rest, in byte order, as in the list of a
    /// one-file store (format.md §14).
    ///
    /// # Errors
    /// `CP-E110` if a folder cannot be listed, or a file has a name no zip or no other system
    /// takes.
    pub(crate) fn files(&self) -> Result<Vec<(String, u64)>, CytoplexError> {
        let mut files = Vec::new();
        match &self.backing {
            Backing::Folder(_, folder) => list_files(folder, "", &mut files)?,
            Backing::File(zip) => {
                let inside = |name: &&str| name.starts_with(&self.prefix);
                for name in zip.index.names().into_iter().filter(inside) {
                    let size = zip.index.entry(name).map_or(0, |entry| entry.size);
                    files.push((name[self.prefix.len()..].to_owned(), size));
                }
            }
            Backing::New(_) => {}
        }
        let key = |name: &str| !name.ends_with(".json");
        files.sort_by(|(left, _), (right, _)| (key(left), left).cmp(&(key(right), right)));
        Ok(files)
    }

    /// Copy the file `name` of a store opened for reading to `out` piece by piece; in a
    /// one-file store checked against its checksum at the end.
    pub(crate) fn copy(&self, name: &str, out: &mut impl Write) -> std::io::Result<()> {
        let zip = match &self.backing {
            Backing::File(zip) => zip,
            Backing::Folder(_, folder) => {
                return std::io::copy(&mut File::open(folder.join(name))?, out).map(|_| ());
            }
            Backing::New(_) => return Err(std::io::ErrorKind::Unsupported.into()),
        };
        let name = &format!("{}{name}", self.prefix);
        let entry = zip.index.entry(name).ok_or(std::io::ErrorKind::NotFound)?;
        let mut at = zip.index.data_start(&zip.file, name, entry)?;
        let end = at + entry.size;
        let mut piece = vec![0; entry.size.min(COPY_BYTES) as usize];
        let mut crc = crc32fast::Hasher::new();
        while at < end {
            let piece = &mut piece[..(end - at).min(COPY_BYTES) as usize];
            read_exact_at(&zip.file, piece, at)?;
            crc.update(piece);
            out.write_all(piece)?;
            at += piece.len() as u64;
        }
        if crc.finalize() == entry.crc {
            Ok(())
        } else {
            Err(std::io::Error::other(wrong_crc(name)))
        }
    }

    /// The bytes of the plain file `name`; why it cannot be read otherwise.
    pub(crate) fn read(&self, name: &str) -> std::io::Result<Vec<u8>> {
        if let Backing::Folder(_, folder) = &self.backing {
            return std::fs::read(folder.join(name));
        }
        let key = StoreKey::new(name).map_err(std::io::Error::other)?;
        match self.get(&key) {
            Ok(Some(bytes)) => Ok(bytes.into()),
            Ok(None) => Err(no_such_file()),
            Err(error) => Err(std::io::Error::other(error)),
        }
    }

    /// The plain file `name` mapped into memory, as Polars maps a table it opens itself, and in
    /// a one-file store checked against its checksum; why it cannot be otherwise.
    pub(crate) fn map(&self, name: &str) -> std::io::Result<MappedFile> {
        let mapped = match &self.backing {
            Backing::Folder(_, folder) => {
                let file = File::open(folder.join(name))?;
                MMapSemaphore::new_from_file(&file)
            }
            Backing::File(zip) => {
                let name = format!("{}{name}", self.prefix);
                let entry = zip.index.entry(&name).ok_or_else(no_such_file)?;
                let start = zip.index.data_start(&zip.file, &name, entry)?;
                let len = usize::try_from(entry.size).map_err(std::io::Error::other)?;
                let mut options = MmapOptions::new();
                options.offset(start).len(len);
                let mapped = MMapSemaphore::new_from_file_with_options(&zip.file, options);
                // Polars checks little of what it reads, so damage could change a value.
                if let Ok(mapped) = &mapped {
                    check_crc(&name, entry, mapped.as_ref()).map_err(std::io::Error::other)?;
                }
                mapped
            }
            Backing::New(zip) => {
                let entry = zip
                    .entry(&format!("{}{name}", self.prefix))
                    .ok_or_else(no_such_file)?;
                let len = usize::try_from(entry.size).map_err(std::io::Error::other)?;
                let mut options = MmapOptions::new();
                options.offset(entry.data).len(len);
                MMapSemaphore::new_from_file_with_options(zip.file(), options)
            }
        };
        mapped
            .map(|mapped| MappedFile(Arc::new(mapped)))
            .map_err(std::io::Error::other)
    }

    /// The name of `key` in the zip.
    fn name(&self, key: &StoreKey) -> String {
        format!("{}{key}", self.prefix)
    }
}

/// A plain file of a store while it is written.
#[derive(Debug)]
pub(crate) enum NewFile<'a> {
    File(File),
    Entry(EntryStream<'a>),
}

impl NewFile<'_> {
    /// End the file, which is whole only then.
    pub(crate) fn finish(self) -> std::io::Result<()> {
        match self {
            Self::File(_) => Ok(()),
            Self::Entry(entry) => entry.finish(),
        }
    }
}

impl Write for NewFile<'_> {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        match self {
            Self::File(file) => file.write(bytes),
            Self::Entry(entry) => entry.write(bytes),
        }
    }

    fn flush(&mut self) -> std::io::Result<()> {
        match self {
            Self::File(file) => file.flush(),
            Self::Entry(entry) => entry.flush(),
        }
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
            .map_err(unread)?;
        check_crc(name, entry, &bytes)?;
        Ok(Some(bytes))
    }
}

/// An error unless `bytes`, all of `entry`, have its checksum.
pub(crate) fn check_crc(name: &str, entry: &ZipEntry, bytes: &[u8]) -> Result<(), StorageError> {
    if crc32fast::hash(bytes) == entry.crc {
        return Ok(());
    }
    Err(StorageError::Other(wrong_crc(name)))
}

fn no_such_file() -> std::io::Error {
    std::io::Error::new(std::io::ErrorKind::NotFound, "the store has no such file")
}

fn unread(error: std::io::Error) -> StorageError {
    StorageError::Other(error.to_string())
}

fn wrong_crc(name: &str) -> String {
    format!("the zip is damaged: the bytes of its entry '{name}' do not have the checksum it gives")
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
            Backing::New(zip) => {
                let Some(entry) = zip.entry(&self.name(key)) else {
                    return Ok(None);
                };
                let bytes = zip.file().read_at(entry.data, entry.size);
                bytes.map(Some).map_err(unread)
            }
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
            Backing::New(zip) => {
                let name = self.name(key);
                let Some(entry) = zip.entry(&name) else {
                    return Ok(None);
                };
                return Ok(Some(Box::new(byte_ranges.map(move |range| {
                    let (at, len) = place_range(&name, entry.data, entry.size, range)?;
                    zip.file().read_at(at, len).map_err(unread)
                }))));
            }
        };
        let name = self.name(key);
        let Some(entry) = zip.index.entry(&name) else {
            return Ok(None);
        };
        let start = zip
            .index
            .data_start(&zip.file, &name, entry)
            .map_err(unread)?;
        Ok(Some(Box::new(byte_ranges.map(move |range| {
            let (at, len) = place_range(&name, start, entry.size, range)?;
            zip.file.read_at(at, len).map_err(unread)
        }))))
    }

    fn size_key(&self, key: &StoreKey) -> Result<Option<u64>, StorageError> {
        match &self.backing {
            Backing::Folder(folder, _) => folder.size_key(key),
            Backing::File(zip) => Ok(zip.index.entry(&self.name(key)).map(|entry| entry.size)),
            Backing::New(zip) => Ok(zip.entry(&self.name(key)).map(|entry| entry.size)),
        }
    }

    fn supports_get_partial(&self) -> bool {
        true
    }
}

/// Files are written whole and once: a one-file store has no room to change one.
impl WritableStorageTraits for StoreStorage {
    fn set(&self, key: &StoreKey, value: Bytes) -> Result<(), StorageError> {
        match &self.backing {
            Backing::Folder(folder, _) => folder.set(key, value),
            _ => self.set_all(vec![(key.clone(), value)]),
        }
    }

    fn set_partial_many(
        &self,
        key: &StoreKey,
        offset_values: OffsetBytesIterator,
    ) -> Result<(), StorageError> {
        match &self.backing {
            Backing::Folder(folder, _) => folder.set_partial_many(key, offset_values),
            _ => Err(StorageError::Unsupported(format!(
                "write a part of '{key}' in a one-file store"
            ))),
        }
    }

    fn erase(&self, key: &StoreKey) -> Result<(), StorageError> {
        match &self.backing {
            Backing::Folder(folder, _) => folder.erase(key),
            // zarrs erases a chunk that holds nothing instead of writing it.
            _ if self.size_key(key)?.is_none() => Ok(()),
            _ => Err(StorageError::Unsupported(format!(
                "erase '{key}' from a one-file store"
            ))),
        }
    }

    fn erase_prefix(&self, prefix: &StorePrefix) -> Result<(), StorageError> {
        match &self.backing {
            Backing::Folder(folder, _) => folder.erase_prefix(prefix),
            _ => Err(StorageError::Unsupported(format!(
                "erase '{prefix}' from a one-file store"
            ))),
        }
    }

    fn supports_set_partial(&self) -> bool {
        matches!(&self.backing, Backing::Folder(folder, _) if folder.supports_set_partial())
    }
}
