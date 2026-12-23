//! The executor's in-memory batch of CSR rows over the selected features (plan 5.1,
//! format.md §4.8).
//!
//! Does: hold one block of rows as `indptr: u64`, `indices: u32` and `data: f32 | u32`
//! in 64-byte aligned buffers ([`AlignedBuffer`]), read through slices; hand its
//! buffers back ([`CellBlock::into_parts`]) and take filled ones
//! ([`CellBlock::from_parts`]), so a pool (cytoplex-exec `CellBlockPool`, task 5.1) reuses
//! them block after block; densify it, or one feature of it, with every absent entry 0 (R9,
//! task 3.7). Every dense read of layer values goes through these, so the rule lives in
//! one place.
//! Does not: pool buffers itself (cytoplex-exec does), or know which cells its rows are (the
//! tile reader's `SelectedBlock` says).
//!
//! It lives in cytoplex-store because the tile reader (2.4) builds it and the streaming
//! writer (2.5) consumes it; the executor (cytoplex-exec) depends on cytoplex-store, not the
//! other way round.

use cytoplex_error::CytoplexError;

use crate::aligned_buffer::AlignedBuffer;
use crate::layer_open::ValueDtype;

/// The values of a [`CellBlock`], borrowed: `float32` or `uint32`, as the layer stores
/// them (format.md §4.2).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CellValues<'a> {
    /// Values of a `float32` layer.
    F32(&'a [f32]),
    /// Values of a `uint32` layer.
    U32(&'a [u32]),
}

impl CellValues<'_> {
    /// Number of values.
    pub fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::U32(values) => values.len(),
        }
    }

    /// True when there are no values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Dense values densified from a [`CellBlock`], in the layer's dtype. Absent entries
/// are 0, never null or `NaN` (R9).
#[derive(Debug, Clone, PartialEq)]
pub enum DenseValues {
    /// Values of a `float32` layer.
    F32(Vec<f32>),
    /// Values of a `uint32` layer.
    U32(Vec<u32>),
}

impl DenseValues {
    /// Number of values.
    pub fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::U32(values) => values.len(),
        }
    }

    /// True when there are no values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Owned values of a [`CellBlock`], in a 64-byte aligned buffer.
#[derive(Debug, Clone, PartialEq)]
pub enum CellData {
    /// `float32` values.
    F32(AlignedBuffer<f32>),
    /// `uint32` values.
    U32(AlignedBuffer<u32>),
}

impl CellData {
    /// An empty buffer of `dtype` values; allocates nothing.
    pub fn new(dtype: ValueDtype) -> Self {
        match dtype {
            ValueDtype::F32 => Self::F32(AlignedBuffer::new()),
            ValueDtype::U32 => Self::U32(AlignedBuffer::new()),
        }
    }

    /// The dtype of the values.
    pub fn dtype(&self) -> ValueDtype {
        match self {
            Self::F32(_) => ValueDtype::F32,
            Self::U32(_) => ValueDtype::U32,
        }
    }

    /// Number of values.
    pub fn len(&self) -> usize {
        match self {
            Self::F32(values) => values.len(),
            Self::U32(values) => values.len(),
        }
    }

    /// True when there are no values.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// The same allocation, emptied, holding `dtype` values (no copy, no allocation).
    pub fn into_cleared(self, dtype: ValueDtype) -> Self {
        let storage: AlignedBuffer<u32> = match self {
            Self::F32(values) => values.into_cleared(),
            Self::U32(values) => values.into_cleared(),
        };
        match dtype {
            ValueDtype::F32 => Self::F32(storage.into_cleared()),
            ValueDtype::U32 => Self::U32(storage),
        }
    }
}

/// The buffers of a [`CellBlock`], to fill and turn into one with
/// [`CellBlock::from_parts`], or taken back with [`CellBlock::into_parts`].
#[derive(Debug, Clone, PartialEq)]
pub struct CellBlockParts {
    /// Row pointers: `n_rows + 1` entries, starting at 0, ending at the nnz.
    pub indptr: AlignedBuffer<u64>,
    /// Position in the feature selection of each entry.
    pub indices: AlignedBuffer<u32>,
    /// Value of each entry.
    pub data: CellData,
}

impl CellBlockParts {
    /// Empty buffers for a block of `dtype` values; allocates nothing.
    pub fn new(dtype: ValueDtype) -> Self {
        Self {
            indptr: AlignedBuffer::new(),
            indices: AlignedBuffer::new(),
            data: CellData::new(dtype),
        }
    }
}

/// A batch of CSR rows over a feature selection (plan 5.1).
///
/// Its three buffers start on a 64-byte boundary ([`AlignedBuffer`]), and
/// [`CellBlock::into_parts`] gives them back for reuse.
///
/// Row `r` holds entries `indptr[r]..indptr[r + 1]` of `indices` and `data`. `indices`
/// are positions in the feature selection (not table positions), strictly increasing
/// within each row and below [`CellBlock::n_features`] (format.md §4.8). An absent entry
/// is 0 (R9). Blocks from the tile reader hold no zeros (format.md §4.6); a block built
/// with [`CellBlock::from_f32`] or [`CellBlock::from_u32`] may (for example after a
/// subtraction), and the store writer drops them.
#[derive(Debug, Clone, PartialEq)]
pub struct CellBlock {
    indptr: AlignedBuffer<u64>,
    indices: AlignedBuffer<u32>,
    data: CellData,
    n_features: u64,
}

impl CellBlock {
    /// Build a block from valid parts: `indptr` starts at 0, does not decrease and ends
    /// at `indices.len()`, which equals the number of values.
    pub(crate) fn new(
        indptr: AlignedBuffer<u64>,
        indices: AlignedBuffer<u32>,
        data: CellData,
        n_features: u64,
    ) -> Self {
        Self {
            indptr,
            indices,
            data,
            n_features,
        }
    }

    /// Build a `float32` block from CSR parts, checking them.
    ///
    /// Copies the vectors into 64-byte aligned buffers; [`CellBlock::from_parts`] takes
    /// filled buffers without a copy.
    ///
    /// # Errors
    /// `CP-E117` if `indptr` is empty, does not start at 0, decreases or does not end
    /// at `indices.len()`, if `data` has another length, or if a row's `indices` are not
    /// strictly increasing and below `n_features`.
    pub fn from_f32(
        indptr: Vec<u64>,
        indices: Vec<u32>,
        data: Vec<f32>,
        n_features: u64,
    ) -> Result<Self, CytoplexError> {
        check_parts(
            "CellBlock::from_f32",
            &indptr,
            &indices,
            data.len(),
            n_features,
        )?;
        Ok(Self::new(
            AlignedBuffer::from(&indptr[..]),
            AlignedBuffer::from(&indices[..]),
            CellData::F32(AlignedBuffer::from(&data[..])),
            n_features,
        ))
    }

    /// Build a `uint32` block from CSR parts, checking them.
    ///
    /// Copies the vectors, as [`CellBlock::from_f32`] does.
    ///
    /// # Errors
    /// `CP-E117` as for [`CellBlock::from_f32`].
    pub fn from_u32(
        indptr: Vec<u64>,
        indices: Vec<u32>,
        data: Vec<u32>,
        n_features: u64,
    ) -> Result<Self, CytoplexError> {
        check_parts(
            "CellBlock::from_u32",
            &indptr,
            &indices,
            data.len(),
            n_features,
        )?;
        Ok(Self::new(
            AlignedBuffer::from(&indptr[..]),
            AlignedBuffer::from(&indices[..]),
            CellData::U32(AlignedBuffer::from(&data[..])),
            n_features,
        ))
    }

    /// Build a block from filled buffers, checking them as [`CellBlock::from_f32`] does.
    ///
    /// Takes ownership of the buffers (no copy, no allocation), so a pool's buffers
    /// pass through without allocating.
    ///
    /// # Errors
    /// `CP-E117` as for [`CellBlock::from_f32`].
    pub fn from_parts(parts: CellBlockParts, n_features: u64) -> Result<Self, CytoplexError> {
        check_parts(
            "CellBlock::from_parts",
            parts.indptr.as_slice(),
            parts.indices.as_slice(),
            parts.data.len(),
            n_features,
        )?;
        Ok(Self::new(
            parts.indptr,
            parts.indices,
            parts.data,
            n_features,
        ))
    }

    /// Build a block from filled buffers whose `indptr` and `indices` are a copy of
    /// `like`'s (a value-by-value map of `like`, task 12.10), over `like`'s features.
    ///
    /// Checks the copy by comparing the buffers with `like`'s (a `memcmp`) and the
    /// number of values, instead of walking every row as [`CellBlock::from_parts`]
    /// does: `like` already holds the invariants.
    ///
    /// # Errors
    /// `CP-E117` if `indptr` or `indices` differ from `like`'s, or `data` has another
    /// length.
    pub fn from_parts_like(parts: CellBlockParts, like: &CellBlock) -> Result<Self, CytoplexError> {
        let invalid = |problem: &str| {
            Err(CytoplexError::InvalidCellBlock {
                context: "CellBlock::from_parts_like".to_owned(),
                problem: problem.to_owned(),
            })
        };
        if parts.indptr.as_slice() != like.indptr() {
            return invalid("indptr is not the indptr of the block it maps");
        }
        if parts.indices.as_slice() != like.indices() {
            return invalid("indices are not the indices of the block it maps");
        }
        if parts.data.len() != like.indices().len() {
            return invalid("there are not as many values as indices");
        }
        Ok(Self::new(
            parts.indptr,
            parts.indices,
            parts.data,
            like.n_features,
        ))
    }

    /// A copy of this block in `parts`' buffers (emptied first, their capacity kept):
    /// a held block handed to a later pass in pooled buffers (task 12.10). Unchecked:
    /// the copy holds this block's invariants.
    pub fn copy_into(&self, parts: CellBlockParts) -> CellBlock {
        let CellBlockParts {
            mut indptr,
            mut indices,
            data,
        } = parts;
        indptr.clear();
        indptr.extend_from_slice(self.indptr.as_slice());
        indices.clear();
        indices.extend_from_slice(self.indices.as_slice());
        let data = match (&self.data, data.into_cleared(self.dtype())) {
            (CellData::F32(values), CellData::F32(mut copy)) => {
                copy.extend_from_slice(values.as_slice());
                CellData::F32(copy)
            }
            (CellData::U32(values), CellData::U32(mut copy)) => {
                copy.extend_from_slice(values.as_slice());
                CellData::U32(copy)
            }
            // `into_cleared` gave the buffer this block's dtype.
            (CellData::F32(values), CellData::U32(_)) => {
                CellData::F32(AlignedBuffer::from(values.as_slice()))
            }
            (CellData::U32(values), CellData::F32(_)) => {
                CellData::U32(AlignedBuffer::from(values.as_slice()))
            }
        };
        Self::new(indptr, indices, data, self.n_features)
    }

    /// The block's buffers, values kept (no copy), to reuse or rebuild a block from.
    pub fn into_parts(self) -> CellBlockParts {
        CellBlockParts {
            indptr: self.indptr,
            indices: self.indices,
            data: self.data,
        }
    }

    /// Row pointers, length [`CellBlock::n_rows`] + 1, starting at 0.
    pub fn indptr(&self) -> &[u64] {
        self.indptr.as_slice()
    }

    /// Position in the feature selection of each entry.
    pub fn indices(&self) -> &[u32] {
        self.indices.as_slice()
    }

    /// Value of each entry.
    pub fn data(&self) -> CellValues<'_> {
        match &self.data {
            CellData::F32(values) => CellValues::F32(values.as_slice()),
            CellData::U32(values) => CellValues::U32(values.as_slice()),
        }
    }

    /// The dtype of the values.
    pub fn dtype(&self) -> ValueDtype {
        self.data.dtype()
    }

    /// Number of rows (cells).
    pub fn n_rows(&self) -> usize {
        self.indptr.len().saturating_sub(1)
    }

    /// Number of columns: the length of the feature selection.
    pub fn n_features(&self) -> u64 {
        self.n_features
    }

    /// Number of stored entries.
    pub fn nnz(&self) -> u64 {
        self.indices.len() as u64
    }

    /// The entries the block's buffers have room for: in a stream, about those of its
    /// densest block, which a copy of a block should reserve too (`BlockBuffers::take`).
    pub(crate) fn room(&self) -> usize {
        self.indices.capacity()
    }

    /// The block as a dense row-major `n_rows x n_features` array: the value of row `r` and
    /// feature position `g` is at `r * n_features + g`, and every entry the block does not
    /// store is 0 (R9). Stored values, `NaN` included, are copied as they are.
    ///
    /// Allocates the whole array: callers bound its size first (R8; `to_dense(max_bytes=)`
    /// is task 7.3, block sizes are the physical plan's, task 4.5).
    ///
    /// # Errors
    /// `CP-E117` if `n_rows x n_features` values are more bytes than this platform can
    /// address (`isize::MAX`), or if the allocation fails.
    pub fn to_dense(&self) -> Result<DenseValues, CytoplexError> {
        Ok(match &self.data {
            CellData::F32(values) => DenseValues::F32(self.scatter(values.as_slice())?),
            CellData::U32(values) => DenseValues::U32(self.scatter(values.as_slice())?),
        })
    }

    /// The values of feature position `position` (in the feature selection) for every row,
    /// in row order; a row that does not store the feature gives 0 (R9).
    ///
    /// # Errors
    /// `CP-E117` if `position` is not below [`CellBlock::n_features`].
    pub fn feature_values(&self, position: u32) -> Result<DenseValues, CytoplexError> {
        if u64::from(position) >= self.n_features {
            return Err(CytoplexError::InvalidCellBlock {
                context: "CellBlock::feature_values".to_owned(),
                problem: format!(
                    "feature position {position} is not below n_features = {}",
                    self.n_features
                ),
            });
        }
        Ok(match &self.data {
            CellData::F32(values) => DenseValues::F32(self.gather(values.as_slice(), position)),
            CellData::U32(values) => DenseValues::U32(self.gather(values.as_slice(), position)),
        })
    }

    /// The bounds of row `row` in `indices` and `data`.
    fn row_range(&self, row: usize) -> std::ops::Range<usize> {
        // indptr was checked: it does not decrease and ends at indices.len().
        let indptr = self.indptr.as_slice();
        indptr[row] as usize..indptr[row + 1] as usize
    }

    /// `values` written into a zeroed row-major `n_rows x n_features` array.
    fn scatter<T: Copy + Default>(&self, values: &[T]) -> Result<Vec<T>, CytoplexError> {
        let too_large = |reason: &str| CytoplexError::InvalidCellBlock {
            context: "CellBlock::to_dense".to_owned(),
            problem: format!(
                "{} rows x {} features of {} bytes each {reason}; densify fewer rows or features \
                 at a time",
                self.n_rows(),
                self.n_features,
                size_of::<T>()
            ),
        };
        let n_features = usize::try_from(self.n_features).ok();
        let length = n_features.and_then(|n_features| n_features.checked_mul(self.n_rows()));
        let bytes = length.and_then(|length| length.checked_mul(size_of::<T>()));
        let (Some(n_features), Some(length), Some(bytes)) = (n_features, length, bytes) else {
            return Err(too_large("are more bytes than this platform can address"));
        };
        if isize::try_from(bytes).is_err() {
            return Err(too_large("are more bytes than this platform can address"));
        }
        let mut dense = Vec::new();
        dense
            .try_reserve_exact(length)
            .map_err(|_| too_large("could not be allocated"))?;
        dense.resize(length, T::default());
        for row in 0..self.n_rows() {
            let range = self.row_range(row);
            let start = row * n_features;
            for (&feature, &value) in self.indices.as_slice()[range.clone()]
                .iter()
                .zip(&values[range])
            {
                dense[start + feature as usize] = value;
            }
        }
        Ok(dense)
    }

    /// The value at feature `position` of each row, 0 where the row does not store it.
    fn gather<T: Copy + Default>(&self, values: &[T], position: u32) -> Vec<T> {
        (0..self.n_rows())
            .map(|row| {
                let range = self.row_range(row);
                // Indices are strictly increasing within a row.
                match self.indices.as_slice()[range.clone()].binary_search(&position) {
                    Ok(offset) => values[range.start + offset],
                    Err(_) => T::default(),
                }
            })
            .collect()
    }
}

/// Check CSR parts against the invariants [`CellBlock`] documents.
fn check_parts(
    context: &str,
    indptr: &[u64],
    indices: &[u32],
    n_values: usize,
    n_features: u64,
) -> Result<(), CytoplexError> {
    let invalid = |problem: String| {
        Err(CytoplexError::InvalidCellBlock {
            context: context.to_owned(),
            problem,
        })
    };
    if indptr.first() != Some(&0) {
        return invalid("indptr must start with 0 (it has n_rows + 1 entries)".to_owned());
    }
    if indptr.last() != Some(&(indices.len() as u64)) {
        return invalid(format!(
            "indptr ends at {:?} but there are {} indices",
            indptr.last(),
            indices.len()
        ));
    }
    if n_values != indices.len() {
        return invalid(format!(
            "there are {} indices but {n_values} values",
            indices.len()
        ));
    }
    for (row, bounds) in indptr.windows(2).enumerate() {
        if bounds[1] < bounds[0] {
            return invalid(format!(
                "indptr decreases at row {row}: {} then {}",
                bounds[0], bounds[1]
            ));
        }
    }
    // indptr is non-decreasing and ends at indices.len(), so every bound is in range.
    for (row, bounds) in indptr.windows(2).enumerate() {
        let row_indices = &indices[bounds[0] as usize..bounds[1] as usize];
        for (position, &feature) in row_indices.iter().enumerate() {
            if u64::from(feature) >= n_features {
                return invalid(format!(
                    "row {row}: feature position {feature} is not below n_features = {n_features}"
                ));
            }
            if position > 0 && feature <= row_indices[position - 1] {
                return invalid(format!(
                    "row {row}: feature position {feature} follows {}; positions must be strictly increasing",
                    row_indices[position - 1]
                ));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::CellBlock;

    fn problem(indptr: &[u64], indices: &[u32], n_values: usize, n_features: u64) -> String {
        let error = CellBlock::from_u32(
            indptr.to_vec(),
            indices.to_vec(),
            vec![1; n_values],
            n_features,
        )
        .unwrap_err();
        assert_eq!(error.code(), "CP-E117");
        error.to_string()
    }

    #[test]
    fn valid_parts_build_a_block() {
        let block =
            CellBlock::from_f32(vec![0, 2, 2, 3], vec![0, 4, 1], vec![1.0, 0.0, 2.0], 5).unwrap();
        assert_eq!((block.n_rows(), block.nnz(), block.n_features()), (3, 3, 5));
        let empty = CellBlock::from_u32(vec![0], Vec::new(), Vec::new(), 0).unwrap();
        assert_eq!(empty.n_rows(), 0);
    }

    #[test]
    fn each_problem_is_reported() {
        assert!(problem(&[], &[], 0, 3).contains("start with 0"));
        assert!(problem(&[1, 1], &[0], 1, 3).contains("start with 0"));
        assert!(problem(&[0, 1], &[0, 1], 2, 3).contains("ends at Some(1)"));
        assert!(problem(&[0, 1], &[0], 2, 3).contains("2 values"));
        assert!(problem(&[0, 2, 1, 2], &[0, 1], 2, 3).contains("decreases at row 1"));
        assert!(problem(&[0, 1], &[3], 1, 3).contains("not below n_features = 3"));
        assert!(problem(&[0, 2], &[2, 1], 2, 3).contains("follows 2"));
        assert!(problem(&[0, 2], &[1, 1], 2, 3).contains("follows 1"));
    }

    #[test]
    fn a_copy_into_used_buffers_equals_the_block() {
        let block =
            CellBlock::from_f32(vec![0, 2, 2, 3], vec![0, 4, 1], vec![1.5, 0.5, 2.0], 5).unwrap();
        // Buffers of another dtype and longer contents: emptied, then filled.
        let used = CellBlock::from_u32(vec![0, 4], vec![0, 1, 2, 3], vec![7; 4], 9)
            .unwrap()
            .into_parts();
        let copy = block.copy_into(used);
        assert_eq!(copy, block);
        let counts = CellBlock::from_u32(vec![0, 1], vec![2], vec![3], 4).unwrap();
        let copy = counts.copy_into(copy.into_parts());
        assert_eq!(copy, counts);
    }
}
