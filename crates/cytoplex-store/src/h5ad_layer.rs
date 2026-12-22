//! A matrix of an `.h5ad` file read as a layer, without converting the file (task 2.10).
//!
//! Does: open `X` or a `layers/*` member and read any run of its cells' rows as one tile
//! over every feature, canonical as a stored layer's (format.md §4.3, §4.6). A `csr_matrix`
//! holds its rows one after the other, which is the layout of a tiled layer with one
//! feature block, so a block of cells is one range of `indices` and `data`: read and
//! decoded in parallel ([`ArrayLayout`]) and, when the rows are sorted, free of repeats
//! and zeros and of a fitting dtype, used as they are. Rows that are not go through the
//! importer's [`BlockBuilder`], so values and errors are those of `convert`. Dense
//! matrices, and sparse ones stored in a way [`ArrayLayout`] does not read, go through
//! the importer's readers and the HDF5 library, one read at a time.
//! Does not: read `csc_matrix` (its rows are spread over the whole file: `CP-E120`, with
//! the advice to convert), skip features (every feature of the rows is decoded), or keep
//! the HDF5 file open (the library closes it once the layout is known).
//!
//! Memory: `indptr` (8 bytes per cell) and the chunk tables; while reading, the rows'
//! entries.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, PoisonError};

use cytoplex_core::{FileStamp, H5adScan};
use cytoplex_error::CytoplexError;
use rayon::prelude::*;

use crate::cell_block::{CellBlock, CellValues};
use crate::h5_chunks::{ArrayLayout, RawFile, path_stamp, same_stamp};
use crate::h5ad_source::{h5ad_member, refuse_csc};
use crate::import_h5::{H5File, is_float64, read_all};
use crate::import_h5_matrix::{SPARSE_ADVICE, SparseParts, check_indptr};
use crate::import_h5ad::matrix;
use crate::import_rows::BlockBuilder;
use crate::layer_open::ValueDtype;
use crate::tiling::TileGrid;
use crate::value::LayerValue;

/// Bytes of a dense slab read through the HDF5 library (one at a time per layer).
const LIBRARY_BUDGET_BYTES: u64 = 64 << 20;

/// An opened matrix of an `.h5ad` file.
pub(crate) struct H5adLayer {
    pub dtype: ValueDtype,
    n_features: u64,
    /// `path:/member`, for messages.
    label: String,
    source: Source,
}

enum Source {
    /// Read from the file's chunks directly.
    Chunks {
        file: RawFile,
        indptr: Vec<u64>,
        indices: ArrayLayout,
        data: ArrayLayout,
        /// As `BlockBuilder::with_f32_sums` and `with_booleans`.
        f32_sums: bool,
        booleans: bool,
    },
    /// Read by the importer through the HDF5 library; the lock keeps one slab at a time.
    Library {
        path: PathBuf,
        /// The file as it was when opened: each read opens it again.
        stamp: FileStamp,
        member: String,
        shape: (u64, u64),
        one_at_a_time: Mutex<()>,
    },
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

    /// Open layer `layer` of the `.h5ad` file at `path`, whose shape must be `grid`'s.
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
        let raw = RawFile::open(path)?;
        let stamp = raw.stamp();
        let file = H5File::open(path)?;
        let member = h5ad_member(&file, layer, options)?;
        let shape = (grid.n_cells(), grid.n_features());
        refuse_csc(&file, &member)?;
        // The importer's checks of the encoding, shape and dtype.
        let dtype = matrix(&file, &member, shape, LIBRARY_BUDGET_BYTES, 1)?.dtype();
        let label = file.label(&member);
        let source = match Self::chunks(&file, raw, &member, shape)? {
            Some(source) => source,
            None => Source::Library {
                path: path.to_owned(),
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
        file: &H5File,
        raw: RawFile,
        member: &str,
        (n_cells, n_features): (u64, u64),
    ) -> Result<Option<Source>, CytoplexError> {
        // Chunk addresses count from the end of a user block: leave that to the library.
        if file.file.dataset(member).is_ok() || file.file.userblock() != 0 {
            return Ok(None);
        }
        let parts = SparseParts::open(file, member, n_cells, n_features)?;
        let layout =
            |name: &str, dataset| ArrayLayout::of(dataset, file.label(&format!("{member}/{name}")));
        let (Some(indices), Some(data)) = (
            layout("indices", &parts.indices),
            layout("data", &parts.data),
        ) else {
            return Ok(None);
        };
        // Indices stored as floats: the library converts them, as for `convert`.
        if indices.is_float() {
            return Ok(None);
        }
        // Directly too where it can be: the library has no zstd.
        let indptr = match layout("indptr", &parts.indptr) {
            Some(indptr) => indptr.read_i64(&raw, 0..parts.indptr.size() as u64),
            None => read_all::<i64>(file, member, &parts.indptr),
        };
        raw.check_unchanged()?;
        let indptr = indptr?;
        check_indptr(file, &parts, 0, &indptr)?;
        let f32_sums = !is_float64(file, &format!("{member}/data"), &parts.data)?;
        Ok(Some(Source::Chunks {
            file: raw,
            // Checked: none is negative.
            indptr: indptr.into_iter().map(|at| at as u64).collect(),
            indices,
            data,
            f32_sums,
            booleans: parts.boolean,
        }))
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
                file,
                indptr,
                indices,
                data,
                f32_sums,
                booleans,
            } => {
                let row_starts = &indptr[cells.start as usize..=cells.end as usize];
                let (first, last) = (row_starts[0], row_starts[row_starts.len() - 1]);
                let positions = indices.read_positions(file, first..last);
                let values = T::read(data, file, first..last);
                // A change explains any other error, so it is reported first.
                file.check_unchanged()?;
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
                let values = data.read_f64(file, first..last);
                file.check_unchanged()?;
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
                            let index = indices.read_i64(file, at_index..at_index + 1)?[0];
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
                stamp,
                member,
                shape,
                one_at_a_time,
            } => {
                let block = {
                    let _one = one_at_a_time.lock().unwrap_or_else(PoisonError::into_inner);
                    H5File::open(path).and_then(|file| {
                        matrix(&file, member, *shape, LIBRARY_BUDGET_BYTES, 1)?
                            .read_rows(cells.start, cells.end)
                    })
                };
                same_stamp(&path.display().to_string(), *stamp, path_stamp(path)?)?;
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
/// below `n_features` in each row, and no zero.
fn is_canonical<T: LayerValue>(
    indptr: &[u32],
    indices: &[u32],
    data: &[T],
    n_features: u64,
) -> bool {
    indptr.par_windows(2).with_min_len(64).all(|pair| {
        let row = pair[0] as usize..pair[1] as usize;
        let features = &indices[row.clone()];
        features.windows(2).all(|pair| pair[0] < pair[1])
            && features
                .last()
                .is_none_or(|&last| u64::from(last) < n_features)
            && !data[row].iter().any(|value| value.is_zero())
    })
}

/// A layer value read from an HDF5 dataset.
pub(crate) trait H5Value: LayerValue {
    /// Values `range` of `data`, or `None` if one does not fit the layer's dtype.
    fn read(
        data: &ArrayLayout,
        file: &RawFile,
        range: Range<u64>,
    ) -> Result<Option<Vec<Self>>, CytoplexError>;

    /// The values of a block of this dtype (none of another's).
    fn of<'a>(values: CellValues<'a>) -> &'a [Self];
}

impl H5Value for f32 {
    fn read(
        data: &ArrayLayout,
        file: &RawFile,
        range: Range<u64>,
    ) -> Result<Option<Vec<Self>>, CytoplexError> {
        data.read_f32(file, range)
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
        data: &ArrayLayout,
        file: &RawFile,
        range: Range<u64>,
    ) -> Result<Option<Vec<Self>>, CytoplexError> {
        data.read_u32(file, range)
    }

    fn of<'a>(values: CellValues<'a>) -> &'a [Self] {
        match values {
            CellValues::U32(values) => values,
            CellValues::F32(_) => &[],
        }
    }
}
