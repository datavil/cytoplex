//! A matrix of an `.h5ad` file or AnnData Zarr folder read as a layer, without converting the file (task 2.10).
//!
//! Does: open `X` or a `layers/*` member and read any run of its cells' rows as one tile
//! over every feature, canonical as a stored layer's (format.md §4.3, §4.6). A `csr_matrix`
//! holds its rows one after the other, which is the layout of a tiled layer with one
//! feature block, so a block of cells is one range of `indices` and `data`: read and
//! decoded in parallel ([`ArrayLayout`]) and, when the rows are sorted, free of repeats
//! and zeros and of a fitting dtype, used as they are. Rows that are not go through the
//! importer's [`BlockBuilder`], so values and errors are those of `convert`. Dense
//! matrices, and sparse ones stored in a way [`ArrayLayout`] does not read, go through
//! the importer's readers (and the HDF5 library), one read at a time. A Zarr folder's
//! sparse arrays are read the same way as [`ArrayLayout`]'s, by [`ZarrArray`] (issue 76).
//! The whole matrix is read straight into its arrays, and rows out of order are sorted
//! there; rows that repeat a feature go through the importer's builder, a part at a time
//! ([`H5adLayer::read_whole`], issue 72).
//! Does not: read `csc_matrix` (its rows are spread over the whole file: `CP-E120`, with
//! the advice to convert), skip features (every feature of the rows is decoded), or keep
//! the HDF5 file open (the library closes it once the layout is known).
//!
//! Memory: `indptr` (8 bytes per cell) and the chunk tables; while reading, the rows'
//! entries.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use bytemuck::Pod;
use cytoplex_core::{FileStamp, H5adScan};
use cytoplex_error::CytoplexError;
use rayon::prelude::*;

use crate::cell_block::{CellBlock, CellValues};
use crate::csr::CsrMatrix;
use crate::h5_chunks::{ArrayLayout, RawFile, same_stamp};
use crate::h5ad_source::{h5ad_member, refuse_csc};
use crate::import_file::{InputArray, InputFile, input_stamp, is_float64, read_all};
use crate::import_h5_matrix::{SPARSE_ADVICE, SparseParts, check_indptr};
use crate::import_h5ad::matrix;
use crate::import_rows::BlockBuilder;
use crate::import_zarr::ZarrArray;
use crate::layer_open::ValueDtype;
use crate::stored_numbers::{Element, StoredNumbers, WithRoom};
use crate::tile_decode::strictly_increasing;
use crate::tiling::TileGrid;
use crate::value::LayerValue;

/// Bytes of a dense slab read through the HDF5 library (one at a time per layer).
const LIBRARY_BUDGET_BYTES: u64 = 64 << 20;

/// Stored entries of the rows put in order at once by [`H5adLayer::read_whole`].
const PART_ENTRIES: u64 = 1 << 20;

/// An opened matrix of an `.h5ad` file.
pub(crate) struct H5adLayer {
    pub dtype: ValueDtype,
    n_features: u64,
    /// `path:/member`, for messages.
    label: String,
    source: Source,
}

enum Source {
    /// Read from the chunks directly.
    Chunks {
        version: Version,
        indptr: Vec<u64>,
        /// Entries of the cell block with the most, and the rows of a cell block.
        densest_block: (u64, u64),
        indices: EntryArray,
        data: EntryArray,
        /// As `BlockBuilder::with_f32_sums` and `with_booleans`.
        f32_sums: bool,
        booleans: bool,
    },
    /// Read by the importer; the lock keeps one slab at a time.
    Library {
        path: PathBuf,
        /// A Zarr folder, held open with its last chunks; an `.h5ad` file is opened by each
        /// read.
        folder: Option<InputFile>,
        /// The input as it was when opened.
        stamp: FileStamp,
        member: String,
        shape: (u64, u64),
        one_at_a_time: Mutex<()>,
    },
}

/// Which version of the input was opened.
enum Version {
    /// An `.h5ad` file, held open.
    File(Arc<RawFile>),
    Folder {
        path: PathBuf,
        stamp: FileStamp,
    },
}

impl Version {
    fn of(path: &Path) -> Result<Self, CytoplexError> {
        if path.is_dir() {
            return Ok(Self::Folder {
                path: path.to_owned(),
                stamp: input_stamp(path)?,
            });
        }
        RawFile::open(path).map(|file| Self::File(Arc::new(file)))
    }

    fn stamp(&self) -> FileStamp {
        match self {
            Self::File(file) => file.stamp(),
            Self::Folder { stamp, .. } => *stamp,
        }
    }

    /// `CP-E127` if the input was written to since it was opened.
    fn check_unchanged(&self) -> Result<(), CytoplexError> {
        match self {
            Self::File(file) => file.check_unchanged(),
            Self::Folder { path, stamp } => {
                same_stamp(&path.display().to_string(), *stamp, input_stamp(path)?)
            }
        }
    }
}

/// The `indices` or `data` of a sparse matrix.
pub(crate) enum EntryArray {
    Hdf5(ArrayLayout),
    Zarr(Box<ZarrArray>),
}

impl StoredNumbers for EntryArray {
    fn element(&self) -> Element {
        match self {
            Self::Hdf5(layout) => layout.element(),
            Self::Zarr(array) => array.element(),
        }
    }

    fn chunk_len(&self) -> u64 {
        match self {
            Self::Hdf5(layout) => layout.chunk_len(),
            Self::Zarr(array) => array.chunk_len(),
        }
    }

    fn check_range(&self, range: &Range<u64>) -> Result<(), CytoplexError> {
        match self {
            Self::Hdf5(layout) => layout.check_range(range),
            Self::Zarr(array) => array.check_range(range),
        }
    }

    fn read_into<N: Pod + Send + Sync>(
        &self,
        range: Range<u64>,
        out: &mut [N],
    ) -> Result<(), CytoplexError> {
        match self {
            Self::Hdf5(layout) => layout.read_into(range, out),
            Self::Zarr(array) => array.read_into(range, out),
        }
    }
}

/// Rows read from a matrix: a CSR over every feature, `indptr` local to the rows.
pub(crate) struct Rows<T> {
    pub indptr: Vec<u32>,
    pub indices: Vec<u32>,
    pub data: Vec<T>,
}

impl H5adLayer {
    /// The row positions (one per cell, plus one), if they were read when it was opened.
    pub fn indptr(&self) -> Option<&[u64]> {
        match &self.source {
            Source::Chunks { indptr, .. } => Some(indptr),
            Source::Library { .. } => None,
        }
    }

    /// Open layer `layer` of the `.h5ad` file or Zarr folder at `path`, whose shape must be `grid`'s.
    ///
    /// # Errors
    /// `CP-E109` if the file has no such layer, `CP-E120` for a `csc_matrix` or what the
    /// importer does not read either, `CP-E121` for a broken matrix, `CP-E110` if the
    /// file cannot be read.
    pub(crate) fn open(
        path: &Path,
        layer: &str,
        grid: &TileGrid,
        options: &H5adScan,
    ) -> Result<Self, CytoplexError> {
        // Opened before the library reads the layout, so a change in between is noticed.
        let version = Version::of(path)?;
        let stamp = version.stamp();
        let file = InputFile::open(path)?;
        let member = h5ad_member(&file, layer, options)?;
        let shape = (grid.n_cells(), grid.n_features());
        refuse_csc(&file, &member)?;
        // The importer's checks of the encoding, shape and dtype.
        let dtype = matrix(&file, &member, shape, LIBRARY_BUDGET_BYTES, 1)?.dtype();
        let label = file.label(&member);
        let source = match Self::chunks(&file, version, &member, grid)? {
            Some(source) => source,
            None => Source::Library {
                path: path.to_owned(),
                folder: match file.hdf5() {
                    Some(_) => None,
                    None => Some(InputFile::open_on_this_thread(path)?),
                },
                stamp,
                member,
                shape,
                one_at_a_time: Mutex::new(()),
            },
        };
        Ok(Self {
            dtype,
            n_features: shape.1,
            label,
            source,
        })
    }

    /// The direct source of a `csr_matrix`, or `None` if it needs the HDF5 library.
    fn chunks(
        file: &InputFile,
        version: Version,
        member: &str,
        grid: &TileGrid,
    ) -> Result<Option<Source>, CytoplexError> {
        // Chunk addresses count from the end of a user block: leave that to the library.
        if file.find_group(member)?.is_none()
            || file.hdf5().is_some_and(|file| file.userblock() != 0)
        {
            return Ok(None);
        }
        let parts = SparseParts::open(file, member, grid.n_cells(), grid.n_features())?;
        // Directly too where it can be: the library has no zstd.
        let layout = |name: &str, array: &InputArray| match (array, &version) {
            (InputArray::Hdf5(dataset), Version::File(raw)) => {
                ArrayLayout::of(dataset, raw, file.label(&format!("{member}/{name}")))
            }
            _ => None,
        };
        let indptr = match layout("indptr", &parts.indptr) {
            Some(indptr) => indptr.read_i64(0..parts.indptr.size()),
            None => read_all::<i64>(file, member, &parts.indptr),
        };
        version.check_unchanged()?;
        let indptr = indptr?;
        check_indptr(file, &parts, 0, &indptr)?;
        let f32_sums = !is_float64(file, &format!("{member}/data"), &parts.data)?;
        let booleans = parts.boolean;
        let entries = |name: &str, array: InputArray| match array {
            InputArray::Zarr(array) => Some(EntryArray::Zarr(array)),
            array => layout(name, &array).map(EntryArray::Hdf5),
        };
        let (Some(indices), Some(data)) = (
            entries("indices", parts.indices),
            entries("data", parts.data),
        ) else {
            return Ok(None);
        };
        // Indices stored as floats: the library converts them, as for `convert`.
        if indices.is_float() {
            return Ok(None);
        }
        // Checked: none is negative.
        let indptr: Vec<u64> = indptr.into_iter().map(|at| at as u64).collect();
        let size = grid.cell_block_size();
        let densest = (0..grid.n_cell_blocks())
            .map(|block| {
                let first = block * size;
                indptr[(first + grid.rows(block)) as usize] - indptr[first as usize]
            })
            .max()
            .unwrap_or(0);
        Ok(Some(Source::Chunks {
            version,
            indptr,
            densest_block: (densest, size),
            indices,
            data,
            f32_sums,
            booleans,
        }))
    }

    /// Every row, canonical: the matrix [`H5adLayer::read_rows`] gives one cell block of
    /// `grid` at a time (issue #72). A block is read straight to its place in the matrix,
    /// where its rows are sorted and lose their zeros if they have to; from the first that
    /// needs more (sums of repeated features, an error to report), rows are read a part at
    /// a time and then copied.
    ///
    /// # Errors
    /// Those of [`H5adLayer::read_rows`], for the first cell block that has one.
    pub(crate) fn read_whole<T: H5Value>(
        &self,
        grid: &TileGrid,
    ) -> Result<CsrMatrix<T>, CytoplexError> {
        // Without features nothing is read, as by `tile_reader`: rows without entries.
        if grid.n_features() == 0 {
            return Ok(CsrMatrix {
                n_cells: grid.n_cells(),
                n_features: 0,
                indptr: vec![0; grid.n_cells() as usize + 1],
                indices: Vec::new(),
                data: Vec::new(),
            });
        }
        // Entries stored; rows that are not canonical may keep fewer. A dense matrix does
        // not tell, so its arrays grow.
        let stored = self
            .indptr()
            .and_then(|indptr| indptr.last().copied())
            .unwrap_or(0) as usize;
        let mut out = CsrMatrix {
            n_cells: grid.n_cells(),
            n_features: grid.n_features(),
            indptr: Vec::with_capacity(grid.n_cells() as usize + 1),
            indices: vec![0; stored],
            data: vec![T::zero(); stored],
        };
        out.indptr.push(0);
        // Entries of `out` written so far.
        let mut filled = 0;
        let mut in_place = true;
        for block in 0..grid.n_cell_blocks() {
            let first_cell = block * grid.cell_block_size();
            let cells = first_cell..first_cell + grid.rows(block);
            if in_place {
                if let Some(entries) = self.read_in_place(cells.clone(), filled, &mut out)? {
                    filled += entries;
                    continue;
                }
                in_place = false;
            }
            for cells in self.row_parts(cells) {
                let rows = self.read_rows::<T>(cells)?;
                let end = filled + rows.indices.len();
                if out.indices.len() < end {
                    out.indices.resize(end, 0);
                    out.data.resize(end, T::zero());
                }
                out.indices[filled..end].copy_from_slice(&rows.indices);
                out.data[filled..end].copy_from_slice(&rows.data);
                out.indptr.extend(
                    rows.indptr[1..]
                        .iter()
                        .map(|&row_end| filled as u64 + u64::from(row_end)),
                );
                filled = end;
            }
        }
        if filled < out.indices.len() {
            out.indices.truncate(filled);
            out.indices.shrink_to_fit();
            out.data.truncate(filled);
            out.data.shrink_to_fit();
        }
        Ok(out)
    }

    /// `cells` in runs of at most [`PART_ENTRIES`] stored entries, or one chunk's if that is
    /// more, and at least one cell: summing rows takes several times their size. All of
    /// them for a matrix the library reads.
    fn row_parts(&self, cells: Range<u64>) -> Vec<Range<u64>> {
        let Source::Chunks {
            indptr,
            indices,
            data,
            ..
        } = &self.source
        else {
            return vec![cells];
        };
        let most = PART_ENTRIES.max(indices.chunk_len()).max(data.chunk_len());
        let mut parts: Vec<Range<u64>> = Vec::new();
        for cell in cells {
            let end = indptr[cell as usize + 1];
            match parts.last_mut() {
                Some(part) if end - indptr[part.start as usize] <= most => part.end = cell + 1,
                _ => parts.push(cell..cell + 1),
            }
        }
        parts
    }

    /// Read the rows of `cells` into `out` from its entry `at` on, put them in order there
    /// and add their ends; the number of entries kept. `None`, with no row added, if they
    /// have to go through [`H5adLayer::read_rows`].
    fn read_in_place<T: H5Value>(
        &self,
        cells: Range<u64>,
        at: usize,
        out: &mut CsrMatrix<T>,
    ) -> Result<Option<usize>, CytoplexError> {
        let Source::Chunks {
            version,
            indptr,
            indices,
            data,
            booleans,
            ..
        } = &self.source
        else {
            return Ok(None);
        };
        let row_starts = &indptr[cells.start as usize..=cells.end as usize];
        let (first, last) = (row_starts[0], row_starts[row_starts.len() - 1]);
        let entries = (last - first) as usize;
        let positions = &mut out.indices[at..at + entries];
        let values = &mut out.data[at..at + entries];
        let (read_positions, read_values) = rayon::join(
            || indices.read_positions_into(first..last, positions),
            || T::read_into(data, first..last, values),
        );
        // A change explains any other error, so it is reported first.
        version.check_unchanged()?;
        read_positions?;
        if !read_values? {
            return Ok(None);
        }
        if !is_canonical(row_starts, positions, values, self.n_features) {
            // The builder also makes sure that a boolean is 0 or 1.
            if *booleans || !sort_rows(row_starts, positions, values, self.n_features) {
                return Ok(None);
            }
            return Ok(Some(keep_nonzero(row_starts, at, out)));
        }
        out.indptr.extend(
            row_starts[1..]
                .iter()
                .map(|&row_end| at as u64 + (row_end - first)),
        );
        Ok(Some(entries))
    }

    /// About the entries `n_rows` rows hold in the densest cell block, as
    /// `LayerReader::densest_rows` (0 for a matrix read whole).
    pub(crate) fn densest_rows(&self, n_rows: u64) -> usize {
        let Source::Chunks { densest_block, .. } = &self.source else {
            return 0;
        };
        let (entries, rows) = *densest_block;
        let room = (u128::from(entries) * u128::from(n_rows)).div_ceil(u128::from(rows.max(1)));
        usize::try_from(room).unwrap_or(0)
    }

    /// The rows of `cells` (table positions within the grid), canonical.
    ///
    /// # Errors
    /// `CP-E121` for values or indices `convert` refuses too, `CP-E110` if a read fails,
    /// `CP-E127` if the file was changed since it was opened.
    pub(crate) fn read_rows<T: H5Value>(
        &self,
        cells: Range<u64>,
    ) -> Result<Rows<T>, CytoplexError> {
        match &self.source {
            Source::Chunks {
                version,
                indptr,
                indices,
                data,
                f32_sums,
                booleans,
                ..
            } => {
                let row_starts = &indptr[cells.start as usize..=cells.end as usize];
                let (first, last) = (row_starts[0], row_starts[row_starts.len() - 1]);
                let room = self.densest_rows(cells.end - cells.start);
                let numbers = indices;
                let positions = WithRoom { numbers, room }.read_positions(first..last);
                let numbers = data;
                let values = T::read(&WithRoom { numbers, room }, first..last);
                // A change explains any other error, so it is reported first.
                version.check_unchanged()?;
                let (positions, values) = (positions?, values?);
                let local = row_starts
                    .iter()
                    .map(|start| u32::try_from(start - first).ok())
                    .collect::<Option<Vec<u32>>>();
                if let (Some(local), Some(values)) = (local, values)
                    && is_canonical(&local, &positions, &values, self.n_features)
                {
                    return Ok(Rows {
                        indptr: local,
                        indices: positions,
                        data: values,
                    });
                }
                // Sorted, summed, zeros dropped and every value checked, as `convert`.
                let values = data.read_f64(first..last);
                version.check_unchanged()?;
                let values = values?;
                let mut builder =
                    BlockBuilder::new(self.dtype, self.n_features, cells.start, &self.label)
                        .with_f32_sums(*f32_sums)
                        .with_booleans(*booleans);
                let mut entries = Vec::new();
                for (row, pair) in row_starts.windows(2).enumerate() {
                    entries.clear();
                    for at in (pair[0] - first) as usize..(pair[1] - first) as usize {
                        if u64::from(positions[at]) >= self.n_features {
                            let at_index = first + at as u64;
                            let index = indices.read_i64(at_index..at_index + 1)?[0];
                            return Err(CytoplexError::InvalidInput {
                                path: self.label.clone(),
                                location: format!(
                                    "cell {}, entry {}",
                                    cells.start + row as u64,
                                    first + at as u64
                                ),
                                problem: format!("index {index} is outside 0..{}", self.n_features),
                                advice: SPARSE_ADVICE.to_owned(),
                            });
                        }
                        entries.push((positions[at], values[at]));
                    }
                    builder.push_row(&mut entries)?;
                }
                self.rows_of(&builder.finish()?)
            }
            Source::Library {
                path,
                folder,
                stamp,
                member,
                shape,
                one_at_a_time,
            } => {
                let block = {
                    let _one = one_at_a_time.lock().unwrap_or_else(PoisonError::into_inner);
                    let read = |file: &InputFile| {
                        matrix(file, member, *shape, LIBRARY_BUDGET_BYTES, 1)?
                            .read_rows(cells.start, cells.end)
                    };
                    match folder {
                        Some(folder) => read(folder),
                        None => InputFile::open(path).and_then(|file| read(&file)),
                    }
                };
                same_stamp(&path.display().to_string(), *stamp, input_stamp(path)?)?;
                self.rows_of(&block?)
            }
        }
    }

    /// `block` as [`Rows`], without the zeros a narrowed `float64` may have left (the
    /// store writer drops them after `convert`'s builder).
    fn rows_of<T: H5Value>(&self, block: &CellBlock) -> Result<Rows<T>, CytoplexError> {
        let values = T::of(block.data());
        let mut rows = Rows {
            indptr: Vec::with_capacity(block.indptr().len()),
            indices: Vec::with_capacity(values.len()),
            data: Vec::with_capacity(values.len()),
        };
        rows.indptr.push(0);
        for pair in block.indptr().windows(2) {
            let row = pair[0] as usize..pair[1] as usize;
            for (&feature, &value) in block.indices()[row.clone()].iter().zip(&values[row]) {
                if !value.is_zero() {
                    rows.indices.push(feature);
                    rows.data.push(value);
                }
            }
            let end =
                u32::try_from(rows.indices.len()).map_err(|_| CytoplexError::InvalidInput {
                    path: self.label.clone(),
                    location: "a block of cells".to_owned(),
                    problem: "it holds more than 2^32 - 1 entries".to_owned(),
                    advice: "convert the file with a smaller cell_block_size".to_owned(),
                })?;
            rows.indptr.push(end);
        }
        Ok(rows)
    }
}

/// Whether the rows are as a stored layer holds them: indices strictly increasing and
/// below `n_features` in each row, and no zero. `indptr` holds the rows' positions, the
/// first one that of the first entry of `indices` and `data`.
fn is_canonical<P: Copy + Into<u64> + Sync, T: LayerValue>(
    indptr: &[P],
    indices: &[u32],
    data: &[T],
    n_features: u64,
) -> bool {
    let first: u64 = indptr[0].into();
    indptr.par_windows(2).with_min_len(64).all(|pair| {
        let at = |position: P| (position.into() - first) as usize;
        let row = at(pair[0])..at(pair[1]);
        let features = &indices[row.clone()];
        strictly_increasing(features)
            && features
                .last()
                .is_none_or(|&last| u64::from(last) < n_features)
            // Without a branch, as `strictly_increasing`.
            && !data[row].iter().fold(false, |zero, value| zero | value.is_zero())
    })
}

/// Sort each row by feature where it is, in parallel; false, with the rows in any state, if
/// one repeats a feature or has one that is not below `n_features`. `row_starts` as
/// [`is_canonical`]'s `indptr`.
///
/// Beside the rows it takes room for one row per thread and 32 bytes per row.
fn sort_rows<T: LayerValue>(
    row_starts: &[u64],
    indices: &mut [u32],
    data: &mut [T],
    n_features: u64,
) -> bool {
    let mut rows = Vec::with_capacity(row_starts.len() - 1);
    let (mut indices, mut data) = (indices, data);
    for pair in row_starts.windows(2) {
        let entries = (pair[1] - pair[0]) as usize;
        let (features, more_indices) = indices.split_at_mut(entries);
        let (values, more_data) = data.split_at_mut(entries);
        rows.push((features, values));
        (indices, data) = (more_indices, more_data);
    }
    rows.into_par_iter()
        .with_min_len(64)
        .map_init(
            Vec::new,
            |entries: &mut Vec<(u32, T)>, (features, values)| {
                if !strictly_increasing(features) {
                    entries.clear();
                    entries.extend(features.iter().copied().zip(values.iter().copied()));
                    // Not stable: a row that repeats a feature is refused below.
                    entries.sort_unstable_by_key(|entry| entry.0);
                    for (at, &(feature, value)) in entries.iter().enumerate() {
                        features[at] = feature;
                        values[at] = value;
                    }
                }
                strictly_increasing(features)
                    && features
                        .last()
                        .is_none_or(|&last| u64::from(last) < n_features)
            },
        )
        .all(|fine| fine)
}

/// Close the gaps that zeros leave in the rows read to entry `at` of `out` and on, and add
/// the rows' ends; the number of entries kept. `row_starts` are their stored positions.
fn keep_nonzero<T: LayerValue>(row_starts: &[u64], at: usize, out: &mut CsrMatrix<T>) -> usize {
    let mut kept = at;
    for pair in row_starts.windows(2) {
        for entry in pair[0] - row_starts[0]..pair[1] - row_starts[0] {
            let entry = at + entry as usize;
            let value = out.data[entry];
            if !value.is_zero() {
                out.indices[kept] = out.indices[entry];
                out.data[kept] = value;
                kept += 1;
            }
        }
        out.indptr.push(kept as u64);
    }
    kept - at
}

/// A layer value read from a sparse matrix's `data`.
pub(crate) trait H5Value: LayerValue {
    /// Values `range` of `data`, or `None` if one does not fit the layer's dtype.
    fn read(
        data: &WithRoom<EntryArray>,
        range: Range<u64>,
    ) -> Result<Option<Vec<Self>>, CytoplexError>;

    /// [`H5Value::read`] into `out`, which has the range's length; false (and `out` holds
    /// anything) where that gives `None`.
    fn read_into(
        data: &EntryArray,
        range: Range<u64>,
        out: &mut [Self],
    ) -> Result<bool, CytoplexError>;

    /// The values of a block of this dtype (none of another's).
    fn of<'a>(values: CellValues<'a>) -> &'a [Self];
}

impl H5Value for f32 {
    fn read(
        data: &WithRoom<EntryArray>,
        range: Range<u64>,
    ) -> Result<Option<Vec<Self>>, CytoplexError> {
        data.read_f32(range)
    }

    fn read_into(
        data: &EntryArray,
        range: Range<u64>,
        out: &mut [Self],
    ) -> Result<bool, CytoplexError> {
        data.read_f32_into(range, out)
    }

    fn of<'a>(values: CellValues<'a>) -> &'a [Self] {
        match values {
            CellValues::F32(values) => values,
            CellValues::U32(_) => &[],
        }
    }
}

impl H5Value for u32 {
    fn read(
        data: &WithRoom<EntryArray>,
        range: Range<u64>,
    ) -> Result<Option<Vec<Self>>, CytoplexError> {
        data.read_u32(range)
    }

    fn read_into(
        data: &EntryArray,
        range: Range<u64>,
        out: &mut [Self],
    ) -> Result<bool, CytoplexError> {
        data.read_u32_into(range, out)
    }

    fn of<'a>(values: CellValues<'a>) -> &'a [Self] {
        match values {
            CellValues::U32(values) => values,
            CellValues::F32(_) => &[],
        }
    }
}
