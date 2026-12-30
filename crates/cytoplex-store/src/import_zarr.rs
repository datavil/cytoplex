//! Zarr folders as an importer input: the `.zarr` folders AnnData writes (issue 76).
//!
//! Does: tell an AnnData Zarr folder by its content ([`is_anndata_zarr`]), find the groups
//! and arrays of a Zarr v2 or v3 folder with their attributes ([`ZarrFolder`]), and read
//! an array's numbers by rows, its strings whole ([`ZarrArray`]); turn what zarrs cannot
//! read (a codec, a dtype) into a coded error naming the array. A sharded array is read
//! by its inner chunks.
//! Does not: know the anndata layout (`import_h5ad` does, for both kinds of input), trust
//! consolidated metadata (each node's own file is read), or read zipped or remote folders.
//!
//! Memory: the values asked for, the decoded chunks being copied (at most
//! [`BATCH_BYTES`], but always one chunk), and per array the last rows of chunks read, kept
//! for the next read of a part of them: at most two, of [`KEPT_BYTES`] together.

use std::collections::HashMap;
use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use bytemuck::Pod;
use cytoplex_core::FileStamp;
use cytoplex_error::CytoplexError;
use rayon::prelude::*;
use serde_json::{Map, Value};
use zarrs::array::codec::CodecOptions;
use zarrs::array::{
    Array, ArrayCreateError, ArrayError, ArrayMetadata, ArrayShardedExt, ArrayShardedReadableExt,
    ArrayShardedReadableExtCache, DataType, ElementOwned,
};
use zarrs::array_subset::ArraySubset;
use zarrs::filesystem::FilesystemStore;
use zarrs::metadata::v2::ArrayMetadataV2;

use crate::h5_chunks::stamp;
use crate::import_h5ad::known_version;
use crate::stored_numbers::{Element, StoredNumbers};

/// Decoded chunks held at once while they are copied to the output.
const BATCH_BYTES: usize = 64 << 20;

/// The most values an array may declare: their bytes are counted in 64 bits.
const MOST_VALUES: u64 = 1 << 58;

/// The most values a chunk may hold, 64 GiB of the widest numbers. Chunks are decoded whole.
const MOST_CHUNK_VALUES: u64 = 1 << 33;

/// Decoded chunks of an array kept from one read to the next: reads end inside a chunk, and
/// those of small blocks of cells take many to use one up.
const KEPT_BYTES: usize = 128 << 20;

/// The metadata files of a folder's root; every write of the folder replaces them.
const ROOT_FILES: [&str; 4] = ["zarr.json", ".zgroup", ".zattrs", ".zmetadata"];

/// What an array must be to be read.
const ACCEPTED: &str = "write the folder with the compressor zarr-python uses by default, or another of Blosc, Zstandard, gzip and zlib, or none";

/// Whether `path` is a folder whose Zarr root (v2 or v3) says it is an `AnnData`, or says
/// nothing and holds the dataframes `obs` and `var` (as an `.h5ad` file, issue 70).
pub(crate) fn is_anndata_zarr(path: &Path) -> bool {
    let Ok(Some(root)) = read_node(path, "") else {
        return false;
    };
    if let Some(kind) = root.attributes.get("encoding-type") {
        return kind == "anndata";
    }
    ["obs", "var"].iter().all(|table| {
        let Ok(Some(node)) = read_node(&path.join(table), "") else {
            return false;
        };
        let text = |name: &str| node.attributes.get(name).and_then(Value::as_str);
        text("encoding-type") == Some("dataframe")
            && text("encoding-version") == known_version("dataframe")
    })
}

/// Whether `path` is a folder whose Zarr root (v2 or v3) is that of a MuData, or says
/// nothing and holds a group `mod`.
pub(crate) fn is_mudata_zarr(path: &Path) -> bool {
    let Ok(Some(root)) = read_node(path, "") else {
        return false;
    };
    match root.attributes.get("encoding-type").and_then(Value::as_str) {
        Some(kind) => kind.eq_ignore_ascii_case("mudata"),
        None => read_node(&path.join("mod"), "").is_ok_and(|node| node.is_some()),
    }
}

/// The [`FileStamp`] of the Zarr folder now at `path`: the length of its root's metadata
/// files together and the last time one was written.
///
/// # Errors
/// `CP-E110` if there is no Zarr folder.
pub(crate) fn folder_stamp(path: &Path) -> Result<FileStamp, CytoplexError> {
    let mut found: Option<FileStamp> = None;
    let mut missing = None;
    for name in ROOT_FILES {
        match std::fs::metadata(path.join(name)) {
            Ok(metadata) => {
                let one = stamp(&metadata);
                found = Some(found.map_or(one, |all| FileStamp {
                    bytes: all.bytes + one.bytes,
                    modified_ns: all.modified_ns.max(one.modified_ns),
                }));
            }
            Err(error) => {
                missing.get_or_insert(error);
            }
        }
    }
    found.ok_or_else(|| {
        let detail = missing.map_or_else(String::new, |error| error.to_string());
        unreadable(&path.display().to_string(), detail)
    })
}

/// A group or array of a Zarr folder.
pub(crate) struct ZarrNode {
    pub is_array: bool,
    pub attributes: Map<String, Value>,
}

/// The `CP-E110` error of `label`, which could not be read.
fn unreadable(label: &str, detail: impl std::fmt::Display) -> CytoplexError {
    CytoplexError::StoreIo {
        operation: "read input".to_owned(),
        path: label.to_owned(),
        detail: detail.to_string(),
    }
}

/// The JSON object in the file at `path`, part of `label`; `None` if there is no such file.
fn read_json(path: &Path, label: &str) -> Result<Option<Map<String, Value>>, CytoplexError> {
    use std::io::ErrorKind::{NotADirectory, NotFound};
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if matches!(error.kind(), NotFound | NotADirectory) => return Ok(None),
        Err(error) => return Err(unreadable(label, error)),
    };
    let name = path.file_name().unwrap_or_default().to_string_lossy();
    serde_json::from_slice(&bytes)
        .map(Some)
        .map_err(|error| unreadable(label, format!("its {name} is not valid ({error})")))
}

/// The Zarr node `label` whose folder is `folder` (v3 first, as zarr-python), if there is one.
fn read_node(folder: &Path, label: &str) -> Result<Option<ZarrNode>, CytoplexError> {
    if let Some(mut metadata) = read_json(&folder.join("zarr.json"), label)? {
        let attributes = match metadata.remove("attributes") {
            Some(Value::Object(attributes)) => attributes,
            _ => Map::new(),
        };
        return Ok(Some(ZarrNode {
            is_array: metadata
                .get("node_type")
                .is_some_and(|kind| kind == "array"),
            attributes,
        }));
    }
    let is_array = folder.join(".zarray").is_file();
    if !is_array && !folder.join(".zgroup").is_file() {
        return Ok(None);
    }
    Ok(Some(ZarrNode {
        is_array,
        attributes: read_json(&folder.join(".zattrs"), label)?.unwrap_or_default(),
    }))
}

/// An open Zarr folder.
pub(crate) struct ZarrFolder {
    root: PathBuf,
    /// The path messages give for it.
    text: String,
    storage: Arc<FilesystemStore>,
    parallel: bool,
    /// The kept chunks of each array, by member: an array opened again finds them.
    kept: Mutex<HashMap<String, KeptChunks>>,
}

impl ZarrFolder {
    /// The folder at `root`, `text` in messages. With `parallel`, chunks are decoded on the current rayon pool;
    /// a caller that holds a lock while it reads must do without: a pool thread that waits
    /// for chunks may take up other work, which could wait for the same lock.
    ///
    /// # Errors
    /// `CP-E110` if it cannot be opened.
    pub(crate) fn open(root: &Path, text: &str, parallel: bool) -> Result<Self, CytoplexError> {
        let storage = FilesystemStore::new(root).map_err(|error| unreadable(text, error))?;
        Ok(Self {
            root: root.to_owned(),
            text: text.to_owned(),
            storage: Arc::new(storage),
            parallel,
            kept: Mutex::default(),
        })
    }

    fn label(&self, member: &str) -> String {
        format!("{}:/{}", self.text, member.trim_start_matches('/'))
    }

    /// The folder of `member` (`/` for the root), or `None` for a name no node has.
    fn folder(&self, member: &str) -> Option<PathBuf> {
        let mut folder = self.root.clone();
        for part in member.split('/').filter(|part| !part.is_empty()) {
            if part == "." || part == ".." {
                return None;
            }
            folder.push(part);
        }
        Some(folder)
    }

    /// The node at `member`, if there is one.
    ///
    /// # Errors
    /// `CP-E110` if its metadata cannot be read.
    pub(crate) fn node(&self, member: &str) -> Result<Option<ZarrNode>, CytoplexError> {
        match self.folder(member) {
            Some(folder) => read_node(&folder, &self.label(member)),
            None => Ok(None),
        }
    }

    /// The names of the groups and arrays in the group `member`, sorted as HDF5 sorts them.
    ///
    /// # Errors
    /// `CP-E110` if the folder cannot be listed.
    pub(crate) fn member_names(&self, member: &str) -> Result<Vec<String>, CytoplexError> {
        let failed = |error: std::io::Error| unreadable(&self.label(member), error);
        let Some(folder) = self.folder(member) else {
            return Ok(Vec::new());
        };
        let mut names = Vec::new();
        for entry in std::fs::read_dir(&folder).map_err(failed)? {
            let entry = entry.map_err(failed)?;
            let Ok(name) = entry.file_name().into_string() else {
                return Err(unreadable(
                    &self.label(member),
                    format!("{:?} is not a UTF-8 name", entry.file_name()),
                ));
            };
            if read_node(&entry.path(), &self.label(&format!("{member}/{name}")))?.is_some() {
                names.push(name);
            }
        }
        names.sort_unstable();
        Ok(names)
    }

    /// The metadata of `member` if it is a Zarr v2 array. zarr-python writes the fill value of
    /// booleans as `false`, which zarrs reads only as a number.
    ///
    /// # Errors
    /// `CP-E110` if it cannot be read or is not a v2 array's.
    fn metadata_v2(&self, member: &str) -> Result<Option<ArrayMetadataV2>, CytoplexError> {
        let label = self.label(member);
        let Some(folder) = self.folder(member) else {
            return Ok(None);
        };
        if folder.join("zarr.json").is_file() {
            return Ok(None);
        }
        let Some(mut metadata) = read_json(&folder.join(".zarray"), &label)? else {
            return Ok(None);
        };
        if let Some(fill) = metadata.get_mut("fill_value")
            && let Some(yes) = fill.as_bool()
        {
            *fill = Value::from(u8::from(yes));
        }
        serde_json::from_value(Value::Object(metadata))
            .map(Some)
            .map_err(|error| unreadable(&label, format!("its .zarray is not valid ({error})")))
    }

    /// Open the array `member`, whose attributes are `attributes`.
    ///
    /// # Errors
    /// `CP-E120` for a codec, dtype or chunk grid that is not read, `CP-E110` if its
    /// metadata cannot be.
    pub(crate) fn array(
        &self,
        member: &str,
        attributes: Map<String, Value>,
    ) -> Result<ZarrArray, CytoplexError> {
        let label = self.label(member);
        let unsupported = |problem: String| CytoplexError::UnsupportedInput {
            path: label.clone(),
            problem,
            accepted: ACCEPTED.to_owned(),
        };
        let path = format!("/{}", member.trim_start_matches('/'));
        let opened = match self.metadata_v2(member)? {
            None => Array::open(Arc::clone(&self.storage), &path),
            Some(metadata) => Array::new_with_metadata(
                Arc::clone(&self.storage),
                &path,
                ArrayMetadata::V2(metadata),
            ),
        };
        let array = opened.map_err(|error| match error {
            ArrayCreateError::StorageError(error) => unreadable(&label, error),
            error => unsupported(error.to_string()),
        })?;
        if let ArrayMetadata::V3(metadata) = array.metadata()
            && metadata.chunk_grid.name() != "regular"
        {
            return Err(unsupported(format!(
                "its chunk grid '{}' is not supported",
                metadata.chunk_grid.name()
            )));
        }
        let shape = array.shape().to_vec();
        let shards = ArrayShardedReadableExtCache::new(&array);
        let chunk = match array.effective_inner_chunk_shape() {
            Some(inner) => inner,
            None if array.is_sharded() => {
                return Err(unsupported(
                    "its shards are stored in a layout that is not supported".to_owned(),
                ));
            }
            None => array
                .chunk_shape(&vec![0; shape.len()])
                .map_err(|error| unsupported(error.to_string()))?,
        };
        let chunk: Vec<u64> = chunk.iter().map(|length| length.get()).collect();
        // Every position computed below then fits, and a chunk that is not stored cannot ask
        // for more memory than there is.
        let product = |lengths: &[u64]| {
            lengths
                .iter()
                .try_fold(1_u64, |all, &length| all.checked_mul(length))
        };
        if product(&shape).is_none_or(|n| n > MOST_VALUES)
            || product(&chunk).is_none_or(|n| n > MOST_CHUNK_VALUES)
        {
            return Err(unsupported(format!(
                "its shape {shape:?} or its chunks of {chunk:?} are larger than can be read"
            )));
        }
        let (element, text) = match array.data_type() {
            DataType::Bool | DataType::UInt8 => (Some(Element::U8), false),
            DataType::Int8 => (Some(Element::I8), false),
            DataType::Int16 => (Some(Element::I16), false),
            DataType::Int32 => (Some(Element::I32), false),
            DataType::Int64 => (Some(Element::I64), false),
            DataType::UInt16 => (Some(Element::U16), false),
            DataType::UInt32 => (Some(Element::U32), false),
            DataType::UInt64 => (Some(Element::U64), false),
            DataType::Float32 => (Some(Element::F32), false),
            DataType::Float64 => (Some(Element::F64), false),
            DataType::String => (None, true),
            _ => (None, false),
        };
        Ok(ZarrArray {
            boolean: matches!(array.data_type(), DataType::Bool),
            array,
            label,
            attributes,
            shape,
            chunk,
            element,
            text,
            shards,
            parallel: self.parallel,
            kept: Arc::clone(
                self.kept
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .entry(path)
                    .or_default(),
            ),
        })
    }
}

/// The decoded chunks of one row of chunks, kept for the next read.
#[derive(Clone)]
struct Kept {
    row: u64,
    chunks: Vec<Arc<Vec<u8>>>,
}

/// The rows of chunks an array keeps, the last one read first.
type KeptChunks = Arc<Mutex<Vec<Kept>>>;

/// An array of a Zarr folder: one value per row, or (2-d) rows of values.
pub(crate) struct ZarrArray {
    array: Array<FilesystemStore>,
    /// `path:/member`, for messages.
    label: String,
    pub attributes: Map<String, Value>,
    pub shape: Vec<u64>,
    /// The shape of a chunk (of an inner chunk, if sharded).
    chunk: Vec<u64>,
    /// The type of its numbers; `None` for strings and what is not read.
    pub element: Option<Element>,
    pub boolean: bool,
    pub text: bool,
    shards: ArrayShardedReadableExtCache,
    parallel: bool,
    kept: KeptChunks,
}

impl ZarrArray {
    /// The name of its dtype, for messages.
    pub(crate) fn dtype_name(&self) -> String {
        self.array.data_type().to_string()
    }

    /// The `CP-E121` error of an array whose numbers were asked for as another type.
    pub(crate) fn not_of_type(&self, wanted: &str) -> CytoplexError {
        self.invalid(&format!(
            "it holds {} values, not {wanted}",
            self.dtype_name()
        ))
    }

    /// Refuse a column no table can hold (its rows are counted in 32 bits). Chunks that are
    /// not stored are fill values, so a damaged length would be read like any other.
    ///
    /// # Errors
    /// `CP-E121`.
    pub(crate) fn check_table_length(&self) -> Result<(), CytoplexError> {
        match self.shape.first() {
            Some(&length) if length > u64::from(u32::MAX) => Err(self.invalid(&format!(
                "it has {length} values, more than a table has rows"
            ))),
            _ => Ok(()),
        }
    }

    /// Every string of a 1-d array of strings.
    ///
    /// # Errors
    /// `CP-E110` if a read fails, `CP-E121` for a damaged chunk.
    pub(crate) fn read_texts(&self) -> Result<Vec<String>, CytoplexError> {
        if self.shape.contains(&0) {
            return Ok(Vec::new());
        }
        self.array
            .retrieve_array_subset_elements_opt::<String>(&self.array.subset_all(), &options())
            .map_err(|error| self.failed("its strings", &error))
    }

    /// The shape of a chunk, which is decoded whole.
    pub(crate) fn chunk_shape(&self) -> &[u64] {
        &self.chunk
    }

    /// The one number of an array of no dimensions; NaN for what is no number.
    ///
    /// # Errors
    /// `CP-E110` if the read fails, `CP-E121` for a damaged chunk.
    pub(crate) fn read_scalar(&self) -> Result<f64, CytoplexError> {
        macro_rules! first {
            ($($element:ident => $number:ty),*) => {
                match self.element {
                    $(Some(Element::$element) => {
                        self.read_region::<$number>(&[])?.first().map(|&value| value as f64)
                    })*
                    None => None,
                }
            };
        }
        let value = first!(
            U8 => u8, U16 => u16, U32 => u32, U64 => u64, I8 => i8, I16 => i16, I32 => i32,
            I64 => i64, F32 => f32, F64 => f64
        );
        Ok(value.unwrap_or(f64::NAN))
    }

    /// The values in `ranges`, one per dimension, in row order. `T` is the array's own type.
    ///
    /// # Errors
    /// `CP-E110` if a read fails, `CP-E121` for a damaged chunk.
    pub(crate) fn read_region<T: ElementOwned>(
        &self,
        ranges: &[Range<u64>],
    ) -> Result<Vec<T>, CytoplexError> {
        let region = ArraySubset::new_with_ranges(ranges);
        self.array
            .retrieve_array_subset_elements_opt::<T>(&region, &options())
            .map_err(|error| self.failed("its values", &error))
    }

    /// The decoded values of chunk `(row, column)`, whole, in row order.
    fn decode(&self, row: u64, column: u64) -> Result<Vec<u8>, CytoplexError> {
        let mut at = vec![row];
        if self.shape.len() == 2 {
            at.push(column);
        }
        self.array
            .retrieve_inner_chunk_opt(&self.shards, &at, &options())
            .and_then(|bytes| Ok(bytes.into_fixed()?.into_owned()))
            .map_err(|error| self.failed(&format!("chunk {at:?}"), &error))
    }

    fn failed(&self, place: &str, error: &ArrayError) -> CytoplexError {
        if let ArrayError::StorageError(error) = error {
            return unreadable(&self.label, format!("{place}: {error}"));
        }
        self.invalid(&format!("{place}: {error}"))
    }

    /// Rows and values per row, 1 for a 1-d array.
    fn rows_and_width(&self) -> Result<(u64, u64), CytoplexError> {
        match self.shape[..] {
            [n_rows] => Ok((n_rows, 1)),
            [n_rows, width] => Ok((n_rows, width)),
            _ => Err(self.invalid(&format!("it has shape {:?}", self.shape))),
        }
    }

    fn invalid(&self, problem: &str) -> CytoplexError {
        CytoplexError::InvalidInput {
            path: self.label.clone(),
            location: "its stored values".to_owned(),
            problem: problem.to_owned(),
            advice:
                "the folder is damaged or was changed while it was read; write it again with anndata"
                    .to_owned(),
        }
    }

    /// Run `each` for `0..n`, on the pool if this array may, and give the results in order,
    /// or the first error (so it does not depend on the thread count, R11).
    fn each<T: Send>(
        &self,
        n: usize,
        each: impl Fn(usize) -> Result<T, CytoplexError> + Sync + Send,
    ) -> Result<Vec<T>, CytoplexError> {
        if !self.parallel || n < 2 {
            return (0..n).map(each).collect();
        }
        let results: Vec<_> = (0..n).into_par_iter().map(each).collect();
        results.into_iter().collect()
    }
}

/// Decoding on the calling thread: the arrays here are spread over the pool by chunks.
fn options() -> CodecOptions {
    CodecOptions::builder().concurrent_target(1).build()
}

impl StoredNumbers for ZarrArray {
    fn element(&self) -> Element {
        self.element.unwrap_or(Element::U8)
    }

    fn on_pool(&self) -> bool {
        self.parallel
    }

    fn chunk_len(&self) -> u64 {
        self.chunk.first().copied().unwrap_or(1)
    }

    fn check_range(&self, range: &Range<u64>) -> Result<(), CytoplexError> {
        let (n_rows, width) = self.rows_and_width()?;
        if self.element.is_none() || range.start > range.end || range.end > n_rows * width {
            return Err(self.invalid(&format!(
                "entries {}..{} are outside the {} numbers stored",
                range.start,
                range.end,
                n_rows * width
            )));
        }
        Ok(())
    }

    /// For a 2-d array the range must cover whole rows.
    fn read_into<N: Pod + Send + Sync>(
        &self,
        range: Range<u64>,
        out: &mut [N],
    ) -> Result<(), CytoplexError> {
        let size = self.element().size();
        debug_assert_eq!(size_of::<N>(), size);
        self.check_range(&range)?;
        let (n_rows, width) = self.rows_and_width()?;
        if range.is_empty() {
            return Ok(());
        }
        debug_assert!(range.start.is_multiple_of(width) && range.end.is_multiple_of(width));
        let (start, end) = (range.start / width, range.end / width);
        let (height, chunk_width) = (self.chunk[0], self.chunk.get(1).copied().unwrap_or(1));
        let n_columns = width.div_ceil(chunk_width);
        let (first, last) = (start / height, (end - 1) / height);
        let n_chunks = ((last - first + 1) * n_columns) as usize;

        let mut kept = self
            .kept
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .clone();
        let chunk_bytes = (height * chunk_width) as usize * size;
        // Kept for the next read: the last row of chunks, if this one uses a part of it.
        let row_bytes = chunk_bytes.saturating_mul(n_columns as usize);
        let part = start > last * height || end < n_rows.min((last + 1) * height);
        let keep = part && row_bytes <= KEPT_BYTES;
        let mut next = Vec::new();
        let bytes: &mut [u8] = bytemuck::cast_slice_mut(out);
        let batch = (BATCH_BYTES / chunk_bytes).max(1).min(n_chunks);
        for batch_start in (0..n_chunks).step_by(batch) {
            let n = batch.min(n_chunks - batch_start);
            let at = |place: usize| {
                let number = (batch_start + place) as u64;
                (first + number / n_columns, number % n_columns)
            };
            let decoded = self.each(n, |place| {
                let (row, column) = at(place);
                if let Some(kept) = kept.iter().find(|kept| kept.row == row) {
                    return Ok(Arc::clone(&kept.chunks[column as usize]));
                }
                self.decode(row, column).map(Arc::new)
            })?;
            for (place, chunk) in decoded.into_iter().enumerate() {
                let (row, column) = at(place);
                let from = start.max(row * height);
                let to = end.min((row + 1) * height);
                let left = column * chunk_width;
                let columns = (width - left).min(chunk_width);
                if columns == width && chunk_width == width {
                    let source = ((from - row * height) * width) as usize * size;
                    let target = ((from - start) * width) as usize * size;
                    let length = ((to - from) * width) as usize * size;
                    bytes[target..target + length].copy_from_slice(&chunk[source..source + length]);
                } else {
                    for line in from..to {
                        let source = ((line - row * height) * chunk_width) as usize * size;
                        let target = ((line - start) * width + left) as usize * size;
                        let length = columns as usize * size;
                        bytes[target..target + length]
                            .copy_from_slice(&chunk[source..source + length]);
                    }
                }
                if keep && row == last {
                    next.push(chunk);
                }
            }
        }
        if keep {
            // Two, for blocks of cells that are not read in their order.
            kept.retain(|kept| kept.row != last);
            kept.insert(
                0,
                Kept {
                    row: last,
                    chunks: next,
                },
            );
            kept.truncate((KEPT_BYTES / row_bytes).clamp(1, 2));
            *self.kept.lock().unwrap_or_else(PoisonError::into_inner) = kept;
        }
        Ok(())
    }
}
