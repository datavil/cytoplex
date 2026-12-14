//! Read ranges of a 1-d HDF5 dataset straight from its file (task 2.10).
//!
//! Does: learn from the HDF5 library where a dataset's values lie ([`ArrayLayout::of`]:
//! one run, or chunks with their addresses and filters), then read any range of them
//! with plain positional reads, pieces in parallel on the current rayon pool, and convert
//! them to the types a layer holds.
//! Does not: use the HDF5 library (or its process-wide lock) once the layout is known,
//! read datasets of more than one dimension, or lay out what it cannot read (other
//! filters, big-endian values, compact or external storage): those give `None`, and the
//! caller reads them through the library.
//!
//! Memory: 24 bytes per chunk of the dataset, and while reading one stored and one
//! decoded chunk per thread.

use std::fs::{File, Metadata};
use std::ops::Range;
use std::path::Path;
use std::time::{SystemTime, UNIX_EPOCH};

use bytemuck::Pod;
use cytoplex_core::FileStamp;
use cytoplex_error::CytoplexError;
use hdf5_metno::Dataset;
use hdf5_metno::datatype::ByteOrder;
use hdf5_metno::plist::dataset_create::{ChunkOpts, FillValue, Layout};
use hdf5_metno::types::{FloatSize, IntSize, TypeDescriptor};
use rayon::prelude::*;

use crate::h5_filters::{ChunkFilter, decode};

/// Bytes per read of values stored as they are: adjacent pieces are joined up to this.
const READ_BYTES: usize = 1 << 22;

/// A file read by position, from many threads, that notices being changed.
pub(crate) struct RawFile {
    file: File,
    path: String,
    stamp: FileStamp,
}

impl RawFile {
    /// Open `path` and remember its length and modification time.
    ///
    /// # Errors
    /// `CP-E110` if it cannot be opened.
    pub(crate) fn open(path: &Path) -> Result<Self, CytoplexError> {
        let text = path.display().to_string();
        let file = File::open(path).map_err(|error| io_error(&text, &error.to_string()))?;
        let stamp = file
            .metadata()
            .map(|metadata| stamp(&metadata))
            .map_err(|error| io_error(&text, &error.to_string()))?;
        Ok(Self {
            file,
            path: text,
            stamp,
        })
    }

    /// The file's stamp when it was opened.
    pub(crate) fn stamp(&self) -> FileStamp {
        self.stamp
    }

    /// `CP-E127` if the file was written to since it was opened: what was read may mix
    /// old and new values, and chunk addresses may be stale. (A file *replaced* at its
    /// path is another file: this one still reads as it was.)
    pub(crate) fn check_unchanged(&self) -> Result<(), CytoplexError> {
        let metadata = self
            .file
            .metadata()
            .map_err(|error| io_error(&self.path, &error.to_string()))?;
        same_stamp(&self.path, self.stamp, stamp(&metadata))
    }

    #[cfg(unix)]
    fn read_at(&self, buffer: &mut [u8], offset: u64) -> std::io::Result<()> {
        std::os::unix::fs::FileExt::read_exact_at(&self.file, buffer, offset)
    }

    #[cfg(windows)]
    fn read_at(&self, mut buffer: &mut [u8], mut offset: u64) -> std::io::Result<()> {
        while !buffer.is_empty() {
            match std::os::windows::fs::FileExt::seek_read(&self.file, buffer, offset)? {
                0 => return Err(std::io::ErrorKind::UnexpectedEof.into()),
                read => {
                    buffer = &mut buffer[read..];
                    offset += read as u64;
                }
            }
        }
        Ok(())
    }
}

/// The [`FileStamp`] of the file now at `path`.
///
/// # Errors
/// `CP-E110` if there is none, or it cannot be looked up.
pub(crate) fn path_stamp(path: &Path) -> Result<FileStamp, CytoplexError> {
    std::fs::metadata(path)
        .map(|metadata| stamp(&metadata))
        .map_err(|error| io_error(&path.display().to_string(), &error.to_string()))
}

/// `CP-E127` unless `now` is the stamp `before`, both of the file at `path`.
pub(crate) fn same_stamp(
    path: &str,
    before: FileStamp,
    now: FileStamp,
) -> Result<(), CytoplexError> {
    if before.matches(&now) {
        return Ok(());
    }
    Err(CytoplexError::StoreChanged {
        store: path.to_owned(),
        problem: if before.bytes == now.bytes {
            "the file was written to or replaced (its modification time is another)".to_owned()
        } else {
            format!(
                "the file was written to or replaced (it had {} bytes, and has {})",
                before.bytes, now.bytes
            )
        },
    })
}

fn stamp(metadata: &Metadata) -> FileStamp {
    let nanoseconds = |time: SystemTime| match time.duration_since(UNIX_EPOCH) {
        Ok(after) => i64::try_from(after.as_nanos()).ok(),
        Err(error) => i64::try_from(error.duration().as_nanos())
            .ok()
            .map(|before| -before),
    };
    FileStamp {
        bytes: metadata.len(),
        modified_ns: metadata.modified().ok().and_then(nanoseconds),
    }
}

fn io_error(path: &str, detail: &str) -> CytoplexError {
    CytoplexError::StoreIo {
        operation: "read input".to_owned(),
        path: path.to_owned(),
        detail: detail.to_owned(),
    }
}

/// The element types read here, little endian. Booleans (an HDF5 enum) are `U8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Element {
    I8,
    I16,
    I32,
    I64,
    U8,
    U16,
    U32,
    U64,
    F32,
    F64,
}

impl Element {
    fn of(dataset: &Dataset) -> Option<Self> {
        let dtype = dataset.dtype().ok()?;
        let descriptor = dtype.to_descriptor().ok()?;
        let element = match descriptor {
            TypeDescriptor::Boolean => return Some(Self::U8),
            TypeDescriptor::Integer(IntSize::U1) => return Some(Self::I8),
            TypeDescriptor::Unsigned(IntSize::U1) => return Some(Self::U8),
            TypeDescriptor::Integer(IntSize::U2) => Self::I16,
            TypeDescriptor::Integer(IntSize::U4) => Self::I32,
            TypeDescriptor::Integer(IntSize::U8) => Self::I64,
            TypeDescriptor::Unsigned(IntSize::U2) => Self::U16,
            TypeDescriptor::Unsigned(IntSize::U4) => Self::U32,
            TypeDescriptor::Unsigned(IntSize::U8) => Self::U64,
            TypeDescriptor::Float(FloatSize::U4) => Self::F32,
            TypeDescriptor::Float(FloatSize::U8) => Self::F64,
            _ => return None,
        };
        (cfg!(target_endian = "little") && dtype.byte_order() == ByteOrder::LittleEndian)
            .then_some(element)
    }

    fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }
}

/// Where a chunk lies. A chunk never written has no address and reads as zeros.
#[derive(Debug, Clone, Copy)]
struct ChunkAt {
    address: Option<u64>,
    bytes: u32,
    mask: u32,
}

enum Storage {
    /// All values in one run from this file offset.
    Run(u64),
    /// Chunks of `size` values, in order.
    Chunks {
        size: u64,
        chunks: Vec<ChunkAt>,
        filters: Vec<ChunkFilter>,
    },
}

/// Where the values of a 1-d dataset lie in its file.
pub(crate) struct ArrayLayout {
    /// `path:/member`, for messages.
    label: String,
    element: Element,
    length: u64,
    storage: Storage,
}

impl ArrayLayout {
    /// The layout of `dataset` (named `label` in messages), or `None` if its values
    /// cannot be read without the HDF5 library.
    pub(crate) fn of(dataset: &Dataset, label: String) -> Option<Self> {
        let [length] = dataset.shape()[..] else {
            return None;
        };
        let element = Element::of(dataset)?;
        let plist = dataset.dcpl().ok()?;
        let length = length as u64;
        let storage = match plist.layout() {
            Layout::Contiguous => Storage::Run(dataset.offset()?),
            Layout::Chunked => {
                // With this option the last chunk skips the filters and its mask does
                // not say so.
                if plist
                    .chunk_opts()
                    .is_some_and(|options| options.contains(ChunkOpts::DONT_FILTER_PARTIAL_CHUNKS))
                {
                    return None;
                }
                let filters = plist
                    .filters()
                    .iter()
                    .map(ChunkFilter::of)
                    .collect::<Option<Vec<_>>>()?;
                let [size] = plist.chunk()?[..] else {
                    return None;
                };
                let size = size as u64;
                let absent = ChunkAt {
                    address: None,
                    bytes: 0,
                    mask: 0,
                };
                let mut chunks = vec![absent; usize::try_from(length.div_ceil(size)).ok()?];
                let mut fits = true;
                dataset
                    .chunks_visit(|chunk| {
                        // Chunks past the end (a dataset made shorter) are not values.
                        if let Some(at) = chunks.get_mut((chunk.offset[0] / size) as usize) {
                            fits &= chunk.size <= u64::from(u32::MAX);
                            *at = ChunkAt {
                                address: Some(chunk.addr),
                                bytes: chunk.size as u32,
                                mask: chunk.filter_mask,
                            };
                        }
                        0
                    })
                    .ok()?;
                // A chunk never written reads as the fill value: here, only as zeros.
                let holes = chunks.iter().any(|chunk| chunk.address.is_none());
                if !fits || (holes && plist.fill_value_defined() == FillValue::UserDefined) {
                    return None;
                }
                Storage::Chunks {
                    size,
                    chunks,
                    filters,
                }
            }
            _ => return None,
        };
        Some(Self {
            label,
            element,
            length,
            storage,
        })
    }

    /// Values `range` as `u32` positions; one that is negative or too large for `u32`
    /// becomes `u32::MAX`, which no axis has.
    ///
    /// # Errors
    /// `CP-E110` if a read fails, `CP-E121` for a damaged chunk.
    pub(crate) fn read_positions(
        &self,
        file: &RawFile,
        range: Range<u64>,
    ) -> Result<Vec<u32>, CytoplexError> {
        Ok(match self.element {
            Element::U32 => self.read::<u32>(file, range)?,
            // A negative i32 read as u32 is at least 2^31, beyond any index it is
            // checked against.
            Element::I32 => {
                let mut values = self.read::<u32>(file, range)?;
                values
                    .par_iter_mut()
                    .with_min_len(1 << 16)
                    .for_each(|value| {
                        if *value > i32::MAX as u32 {
                            *value = u32::MAX;
                        }
                    });
                values
            }
            _ => self.read_map(file, range, |value| match value {
                Number::Int(value) => u32::try_from(value).unwrap_or(u32::MAX),
                Number::Float(_) => u32::MAX,
            })?,
        })
    }

    /// Whether the values are stored as floats.
    pub(crate) fn is_float(&self) -> bool {
        matches!(self.element, Element::F32 | Element::F64)
    }

    /// Values `range` as `i64`, as the HDF5 library converts them.
    ///
    /// # Errors
    /// As [`ArrayLayout::read_positions`].
    pub(crate) fn read_i64(
        &self,
        file: &RawFile,
        range: Range<u64>,
    ) -> Result<Vec<i64>, CytoplexError> {
        self.read_map(file, range, |value| match value {
            Number::Int(value) => i64::try_from(value).unwrap_or(i64::MAX),
            Number::Float(value) => value as i64,
        })
    }

    /// Values `range` as `f64`, as the HDF5 library converts them.
    ///
    /// # Errors
    /// As [`ArrayLayout::read_positions`].
    pub(crate) fn read_f64(
        &self,
        file: &RawFile,
        range: Range<u64>,
    ) -> Result<Vec<f64>, CytoplexError> {
        self.read_map(file, range, |value| match value {
            Number::Int(value) => value as f64,
            Number::Float(value) => value,
        })
    }

    /// Values `range` as `f32`; `None` if one is finite but beyond the `f32` range.
    ///
    /// # Errors
    /// As [`ArrayLayout::read_positions`].
    pub(crate) fn read_f32(
        &self,
        file: &RawFile,
        range: Range<u64>,
    ) -> Result<Option<Vec<f32>>, CytoplexError> {
        if self.element == Element::F32 {
            return self.read::<f32>(file, range).map(Some);
        }
        let wide = self.read_f64(file, range)?;
        Ok(wide
            .into_par_iter()
            .with_min_len(1 << 16)
            .map(|value| {
                let narrow = value as f32;
                (!value.is_finite() || narrow.is_finite()).then_some(narrow)
            })
            .collect())
    }

    /// Values `range` as `u32`; `None` if one is not an integer from 0 to `u32::MAX`.
    ///
    /// # Errors
    /// As [`ArrayLayout::read_positions`].
    pub(crate) fn read_u32(
        &self,
        file: &RawFile,
        range: Range<u64>,
    ) -> Result<Option<Vec<u32>>, CytoplexError> {
        match self.element {
            Element::U32 => self.read::<u32>(file, range).map(Some),
            Element::F32 | Element::F64 => Ok(None),
            _ => Ok(self
                .read_map(file, range, |value| match value {
                    Number::Int(value) => u32::try_from(value).ok(),
                    Number::Float(_) => None,
                })?
                .into_iter()
                .collect()),
        }
    }

    /// Values `range`, each converted by `convert`.
    fn read_map<T: Send>(
        &self,
        file: &RawFile,
        range: Range<u64>,
        convert: impl Fn(Number) -> T + Sync,
    ) -> Result<Vec<T>, CytoplexError> {
        fn map<N: Pod + Send + Sync, T: Send>(
            values: &[N],
            convert: impl Fn(N) -> T + Sync,
        ) -> Vec<T> {
            values
                .par_iter()
                .with_min_len(1 << 16)
                .map(|&value| convert(value))
                .collect()
        }
        macro_rules! read {
            ($stored:ty, $number:expr) => {
                map(&self.read::<$stored>(file, range)?, |value| {
                    convert($number(value))
                })
            };
        }
        Ok(match self.element {
            Element::I8 => read!(i8, |value| Number::Int(i128::from(value))),
            Element::I16 => read!(i16, |value| Number::Int(i128::from(value))),
            Element::I32 => read!(i32, |value| Number::Int(i128::from(value))),
            Element::I64 => read!(i64, |value| Number::Int(i128::from(value))),
            Element::U8 => read!(u8, |value| Number::Int(i128::from(value))),
            Element::U16 => read!(u16, |value| Number::Int(i128::from(value))),
            Element::U32 => read!(u32, |value| Number::Int(i128::from(value))),
            Element::U64 => read!(u64, |value| Number::Int(i128::from(value))),
            Element::F32 => read!(f32, |value| Number::Float(f64::from(value))),
            Element::F64 => read!(f64, Number::Float),
        })
    }

    /// Values `range` as stored; `N` has the element's size.
    fn read<N: Pod + Send>(
        &self,
        file: &RawFile,
        range: Range<u64>,
    ) -> Result<Vec<N>, CytoplexError> {
        debug_assert_eq!(size_of::<N>(), self.element.size());
        if range.start > range.end || range.end > self.length {
            return Err(self.invalid(&format!(
                "entries {}..{} are outside the {} stored",
                range.start, range.end, self.length
            )));
        }
        let mut out = vec![N::zeroed(); (range.end - range.start) as usize];
        // Each piece with the part of the output it fills.
        let mut pieces = Vec::new();
        let mut rest: &mut [u8] = bytemuck::cast_slice_mut(&mut out);
        for piece in self.pieces(range) {
            let (part, after) = rest.split_at_mut(piece.out_bytes());
            pieces.push((piece, part));
            rest = after;
        }
        // Collect every result in order, then take the first error, so the error does
        // not depend on the thread count (R11).
        pieces
            .into_par_iter()
            .map(|(piece, part)| self.read_piece(file, piece, part))
            .collect::<Vec<_>>()
            .into_iter()
            .collect::<Result<(), _>>()?;
        Ok(out)
    }

    /// The reads that give values `range`, in order.
    fn pieces(&self, range: Range<u64>) -> Vec<Piece> {
        let width = self.element.size() as u64;
        let mut pieces = Vec::new();
        match &self.storage {
            Storage::Run(offset) => push_run(
                &mut pieces,
                offset + range.start * width,
                ((range.end - range.start) * width) as usize,
            ),
            Storage::Chunks {
                size,
                chunks,
                filters,
            } => {
                let mut start = range.start;
                while start < range.end {
                    let number = start / size;
                    let end = ((number + 1) * size).min(range.end);
                    let skip = (start - number * size) * width;
                    let bytes = ((end - start) * width) as usize;
                    let chunk = chunks[number as usize];
                    match chunk.address {
                        None => pieces.push(Piece::Zeros(bytes)),
                        // Unfiltered chunks written one after the other read as one run.
                        Some(address) if filters.is_empty() => {
                            push_run(&mut pieces, address + skip, bytes);
                        }
                        Some(_) => pieces.push(Piece::Chunk {
                            number: number as usize,
                            skip: skip as usize,
                            bytes,
                        }),
                    }
                    start = end;
                }
            }
        }
        pieces
    }

    fn read_piece(
        &self,
        file: &RawFile,
        piece: Piece,
        out: &mut [u8],
    ) -> Result<(), CytoplexError> {
        let read_error = |error: std::io::Error| io_error(&self.label, &error.to_string());
        match piece {
            // The output starts as zeros.
            Piece::Zeros(_) => Ok(()),
            Piece::Run { offset, .. } => file.read_at(out, offset).map_err(read_error),
            Piece::Chunk {
                number,
                skip,
                bytes,
            } => {
                let Storage::Chunks {
                    size,
                    chunks,
                    filters,
                } = &self.storage
                else {
                    unreachable!("only chunked storage gives chunk pieces")
                };
                let chunk = chunks[number];
                let mut stored = vec![0_u8; chunk.bytes as usize];
                file.read_at(&mut stored, chunk.address.unwrap_or_default())
                    .map_err(read_error)?;
                let width = self.element.size();
                let values = decode(
                    stored,
                    filters,
                    chunk.mask,
                    width,
                    *size as usize * width,
                    &|problem| self.invalid(&format!("chunk {number}: {problem}")),
                )?;
                out.copy_from_slice(&values[skip..skip + bytes]);
                Ok(())
            }
        }
    }

    fn invalid(&self, problem: &str) -> CytoplexError {
        CytoplexError::InvalidInput {
            path: self.label.clone(),
            location: "its stored values".to_owned(),
            problem: problem.to_owned(),
            advice:
                "the file is damaged or was changed while it was read; write it again with anndata"
                    .to_owned(),
        }
    }
}

/// A stored number, widened without loss (integers up to 64 bits fit `i128`).
enum Number {
    Int(i128),
    Float(f64),
}

/// One read of [`ArrayLayout::read`].
enum Piece {
    /// Values never written.
    Zeros(usize),
    /// Bytes stored as they are.
    Run { offset: u64, bytes: usize },
    /// Bytes `skip..skip + bytes` of a chunk once its filters are undone.
    Chunk {
        number: usize,
        skip: usize,
        bytes: usize,
    },
}

impl Piece {
    fn out_bytes(&self) -> usize {
        match self {
            Self::Zeros(bytes) | Self::Run { bytes, .. } | Self::Chunk { bytes, .. } => *bytes,
        }
    }
}

/// Add a run of `bytes` from `offset`, joined to a run that ends there, in pieces of at
/// most [`READ_BYTES`].
fn push_run(pieces: &mut Vec<Piece>, mut offset: u64, mut bytes: usize) {
    if let Some(Piece::Run {
        offset: start,
        bytes: length,
    }) = pieces.last_mut()
        && *start + *length as u64 == offset
    {
        let more = bytes.min(READ_BYTES.saturating_sub(*length));
        *length += more;
        offset += more as u64;
        bytes -= more;
    }
    while bytes > 0 {
        let piece = bytes.min(READ_BYTES);
        pieces.push(Piece::Run {
            offset,
            bytes: piece,
        });
        offset += piece as u64;
        bytes -= piece;
    }
}

#[cfg(test)]
mod tests {
    use std::io::Write;

    use hdf5_metno::File;

    use super::{ArrayLayout, RawFile};

    #[test]
    fn a_resized_dataset_reads_its_values_and_zeros() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.h5");
        let file = File::create(&path).unwrap();
        let dataset = file
            .new_dataset::<i64>()
            .chunk((4,))
            .shape((0..,))
            .create("x")
            .unwrap();
        dataset.resize((6,)).unwrap();
        dataset.write(&[0_i64, 1, -2, 3, 1 << 40, 5]).unwrap();
        // Two chunks never written, the last one partial.
        dataset.resize((14,)).unwrap();
        let layout = ArrayLayout::of(&dataset, "a.h5:/x".to_owned()).unwrap();
        // The open dataset keeps the file open, and Windows then locks it.
        drop(dataset);
        file.close().unwrap();
        let raw = RawFile::open(&path).unwrap();
        let wide = layout.read_f64(&raw, 1..14).unwrap();
        assert_eq!(wide[..5], [1.0, -2.0, 3.0, (1_u64 << 40) as f64, 5.0]);
        assert_eq!(wide[5..], [0.0; 8]);
        let positions = layout.read_positions(&raw, 0..6).unwrap();
        assert_eq!(positions, [0, 1, u32::MAX, 3, u32::MAX, 5]);
        assert_eq!(layout.read_u32(&raw, 0..6).unwrap(), None);
        assert_eq!(layout.read_u32(&raw, 5..8).unwrap(), Some(vec![5, 0, 0]));
        let error = layout.read_f64(&raw, 3..15).unwrap_err();
        assert_eq!(error.code(), "CP-E121");
    }

    #[test]
    fn a_change_to_the_file_is_noticed() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("a.h5ad");
        std::fs::write(&path, b"before").unwrap();
        let raw = RawFile::open(&path).unwrap();
        raw.check_unchanged().unwrap();
        // Replaced by a rename: the open file is still the old one, whole.
        let other = dir.path().join("b.h5ad");
        std::fs::write(&other, b"another").unwrap();
        std::fs::rename(&other, &path).unwrap();
        raw.check_unchanged().unwrap();
        // Written to in place.
        let raw = RawFile::open(&path).unwrap();
        let mut file = std::fs::OpenOptions::new()
            .append(true)
            .open(&path)
            .unwrap();
        file.write_all(b"!").unwrap();
        let error = raw.check_unchanged().unwrap_err();
        assert_eq!(error.code(), "CP-E127");
        assert!(error.to_string().contains("it had 7 bytes, and has 8"));
    }
}
