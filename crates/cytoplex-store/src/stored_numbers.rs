//! Numbers an input stores, read by range and converted to what a layer or table holds.
//!
//! Does: [`StoredNumbers`] is what an array of an AnnData input offers whichever way it is
//! stored (chunks of an HDF5 file, `h5_chunks`; a Zarr array, `import_zarr`): its element
//! type and a range of its values. The conversions to positions, `f32`, `u32`, `i64` and
//! `f64` are written once, on top of it.
//! Does not: open or decode anything.

use std::ops::Range;

use bytemuck::Pod;
use cytoplex_error::CytoplexError;
use rayon::prelude::*;

use crate::aligned_buffer::REUSED_BUFFER_SPARE_DIVISOR;

/// Values converted at once to another type where they are read into place.
const CONVERT_VALUES: u64 = 1 << 20;

/// The element types of the numbers an input stores. Booleans are `U8`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Element {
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
    /// Bytes of one value.
    pub(crate) fn size(self) -> usize {
        match self {
            Self::I8 | Self::U8 => 1,
            Self::I16 | Self::U16 => 2,
            Self::I32 | Self::U32 | Self::F32 => 4,
            Self::I64 | Self::U64 | Self::F64 => 8,
        }
    }
}

/// A stored number, widened without loss (integers up to 64 bits fit `i128`).
pub(crate) enum Number {
    Int(i128),
    Float(f64),
}

/// An array of numbers that is read by range.
pub(crate) trait StoredNumbers {
    /// The type its values are stored as.
    fn element(&self) -> Element;

    /// Whether reads may use the rayon pool. Not for a caller that holds a lock while it
    /// reads: a thread that waits for the pool may take up work that needs the same lock.
    fn on_pool(&self) -> bool {
        true
    }

    /// Values in one chunk along the first axis; 1 if the values lie in one run.
    fn chunk_len(&self) -> u64;

    /// `CP-E121` unless values `range` are in the array.
    fn check_range(&self, range: &Range<u64>) -> Result<(), CytoplexError>;

    /// Values `range` as stored, into `out`, which has the range's length; `N` has the
    /// element's size.
    ///
    /// # Errors
    /// `CP-E110` if a read fails, `CP-E121` for a damaged chunk or a range outside the
    /// array.
    fn read_into<N: Pod + Send + Sync>(
        &self,
        range: Range<u64>,
        out: &mut [N],
    ) -> Result<(), CytoplexError>;

    /// [`StoredNumbers::read_into`] a new vector, with space for [`StoredNumbers::room`]
    /// values if that is more than the range has.
    ///
    /// # Errors
    /// As [`StoredNumbers::read_into`].
    fn read<N: Pod + Send + Sync>(&self, range: Range<u64>) -> Result<Vec<N>, CytoplexError> {
        let mut out = self.vector_for(&range)?;
        self.read_into(range, &mut out)?;
        Ok(out)
    }

    /// Zeros to read values `range` into, with space for [`StoredNumbers::room`]; the range
    /// is checked before the vector is made.
    ///
    /// # Errors
    /// As [`StoredNumbers::check_range`].
    fn vector_for<N: Pod>(&self, range: &Range<u64>) -> Result<Vec<N>, CytoplexError> {
        self.check_range(range)?;
        let entries = (range.end - range.start) as usize;
        let mut out = Vec::with_capacity(space_for(entries, self.room()));
        out.resize(entries, N::zeroed());
        Ok(out)
    }

    /// The values the vectors reads return have space for, however few a range has:
    /// [`WithRoom`]'s, otherwise 0.
    fn room(&self) -> usize {
        0
    }

    /// `range` in parts to convert one after the other, so the values as stored are not
    /// all held beside the converted ones. No chunk is in two parts.
    fn parts(&self, range: Range<u64>) -> Vec<Range<u64>> {
        let size = CONVERT_VALUES.next_multiple_of(self.chunk_len().max(1));
        let mut parts = Vec::new();
        let mut start = range.start;
        while start < range.end {
            let end = ((start / size + 1) * size).min(range.end);
            parts.push(start..end);
            start = end;
        }
        parts
    }

    /// Values `range` as `u32` positions; one that is negative or too large for `u32`
    /// becomes `u32::MAX`, which no axis has.
    ///
    /// # Errors
    /// `CP-E110` if a read fails, `CP-E121` for a damaged chunk.
    fn read_positions(&self, range: Range<u64>) -> Result<Vec<u32>, CytoplexError> {
        Ok(match self.element() {
            Element::U32 | Element::I32 => {
                let mut values = self.vector_for(&range)?;
                self.read_positions_into(range, &mut values)?;
                values
            }
            _ => self.read_map(range, |value| match value {
                Number::Int(value) => u32::try_from(value).unwrap_or(u32::MAX),
                Number::Float(_) => u32::MAX,
            })?,
        })
    }

    /// [`StoredNumbers::read_positions`] into `out`, which has the range's length.
    ///
    /// # Errors
    /// As [`StoredNumbers::read_positions`].
    fn read_positions_into(&self, range: Range<u64>, out: &mut [u32]) -> Result<(), CytoplexError> {
        match self.element() {
            Element::U32 => self.read_into(range, out),
            // A negative i32 read as u32 is at least 2^31, beyond any index it is
            // checked against.
            Element::I32 => {
                self.read_into(range, out)?;
                out.par_iter_mut().with_min_len(1 << 16).for_each(|value| {
                    if *value > i32::MAX as u32 {
                        *value = u32::MAX;
                    }
                });
                Ok(())
            }
            _ => {
                let mut rest = out;
                for part in self.parts(range) {
                    let (out, after) = rest.split_at_mut((part.end - part.start) as usize);
                    out.copy_from_slice(&self.read_positions(part)?);
                    rest = after;
                }
                Ok(())
            }
        }
    }

    /// Whether the values are stored as floats.
    fn is_float(&self) -> bool {
        matches!(self.element(), Element::F32 | Element::F64)
    }

    /// Values `range` as `i64`, as the HDF5 library converts them.
    ///
    /// # Errors
    /// As [`StoredNumbers::read_positions`].
    fn read_i64(&self, range: Range<u64>) -> Result<Vec<i64>, CytoplexError> {
        self.read_map(range, |value| match value {
            Number::Int(value) => i64::try_from(value).unwrap_or(i64::MAX),
            Number::Float(value) => value as i64,
        })
    }

    /// Values `range` as `f64`, as the HDF5 library converts them.
    ///
    /// # Errors
    /// As [`StoredNumbers::read_positions`].
    fn read_f64(&self, range: Range<u64>) -> Result<Vec<f64>, CytoplexError> {
        self.read_map(range, |value| match value {
            Number::Int(value) => value as f64,
            Number::Float(value) => value,
        })
    }

    /// Values `range` as `f32`; `None` if one is finite but beyond the `f32` range.
    ///
    /// # Errors
    /// As [`StoredNumbers::read_positions`].
    fn read_f32(&self, range: Range<u64>) -> Result<Option<Vec<f32>>, CytoplexError> {
        if self.element() == Element::F32 {
            return self.read::<f32>(range).map(Some);
        }
        let wide = self.read_f64(range)?;
        let fits = wide
            .par_iter()
            .with_min_len(1 << 16)
            .all(|&value| !value.is_finite() || (value as f32).is_finite());
        Ok(fits.then(|| map(&wide, true, self.room(), |value| value as f32)))
    }

    /// [`StoredNumbers::read_f32`] into `out`, which has the range's length; false (and
    /// `out` holds anything) where that gives `None`.
    ///
    /// # Errors
    /// As [`StoredNumbers::read_positions`].
    fn read_f32_into(&self, range: Range<u64>, out: &mut [f32]) -> Result<bool, CytoplexError> {
        if self.element() == Element::F32 {
            return self.read_into(range, out).map(|()| true);
        }
        let mut rest = out;
        for part in self.parts(range) {
            let (out, after) = rest.split_at_mut((part.end - part.start) as usize);
            if self.element() == Element::F64 {
                // The usual case, converted without a second copy.
                let wide = self.read::<f64>(part)?;
                let fits = out
                    .par_iter_mut()
                    .zip(&wide)
                    .with_min_len(1 << 16)
                    .map(|(out, &value)| {
                        *out = value as f32;
                        !value.is_finite() || out.is_finite()
                    })
                    .reduce(|| true, |one, other| one & other);
                if !fits {
                    return Ok(false);
                }
                rest = after;
                continue;
            }
            let Some(values) = self.read_f32(part)? else {
                return Ok(false);
            };
            out.copy_from_slice(&values);
            rest = after;
        }
        Ok(true)
    }

    /// Values `range` as `u32`; `None` if one is not an integer from 0 to `u32::MAX`.
    ///
    /// # Errors
    /// As [`StoredNumbers::read_positions`].
    fn read_u32(&self, range: Range<u64>) -> Result<Option<Vec<u32>>, CytoplexError> {
        match self.element() {
            Element::U32 => self.read::<u32>(range).map(Some),
            Element::F32 | Element::F64 => Ok(None),
            _ => Ok(self
                .read_map(range, |value| match value {
                    Number::Int(value) => u32::try_from(value).ok(),
                    Number::Float(_) => None,
                })?
                .into_iter()
                .collect()),
        }
    }

    /// [`StoredNumbers::read_u32`] into `out`, as [`StoredNumbers::read_f32_into`].
    ///
    /// # Errors
    /// As [`StoredNumbers::read_positions`].
    fn read_u32_into(&self, range: Range<u64>, out: &mut [u32]) -> Result<bool, CytoplexError> {
        if self.element() == Element::U32 {
            return self.read_into(range, out).map(|()| true);
        }
        let mut rest = out;
        for part in self.parts(range) {
            let (out, after) = rest.split_at_mut((part.end - part.start) as usize);
            let Some(values) = self.read_u32(part)? else {
                return Ok(false);
            };
            out.copy_from_slice(&values);
            rest = after;
        }
        Ok(true)
    }

    /// Values `range`, each converted by `convert`.
    fn read_map<T: Send>(
        &self,
        range: Range<u64>,
        convert: impl Fn(Number) -> T + Sync,
    ) -> Result<Vec<T>, CytoplexError> {
        macro_rules! read {
            ($stored:ty, $number:expr) => {
                map(
                    &self.read::<$stored>(range)?,
                    self.on_pool(),
                    self.room(),
                    |value| convert($number(value)),
                )
            };
        }
        Ok(match self.element() {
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
}

/// The space of a vector for `entries` values that others of the run have `room` for: the
/// room, or, if it is too little, the room grown by quarters. Rows denser than their block's
/// mean pass the room of the densest block; at their exact sizes, each read would leave the
/// allocator a vector no other fits, and macOS keeps those (issue #69).
pub(crate) fn space_for(entries: usize, room: usize) -> usize {
    if room == 0 {
        return entries;
    }
    let mut space = room;
    while space < entries {
        space += space / REUSED_BUFFER_SPARE_DIVISOR + 1;
    }
    space
}

/// `values`, each converted by `convert`, in a vector with space for at least `room`.
fn map<N: Pod + Send + Sync, T: Send>(
    values: &[N],
    on_pool: bool,
    room: usize,
    convert: impl Fn(N) -> T + Sync,
) -> Vec<T> {
    let mut out = Vec::with_capacity(space_for(values.len(), room));
    if on_pool {
        out.par_extend(
            values
                .par_iter()
                .with_min_len(1 << 16)
                .map(|&value| convert(value)),
        );
    } else {
        out.extend(values.iter().map(|&value| convert(value)));
    }
    out
}

/// `numbers`, read into vectors with space for `room` values (issue #69): the allocator
/// reuses freed vectors of one size, and keeps those too small for the next read
/// (`LayerReader::densest_rows`).
pub(crate) struct WithRoom<'a, A> {
    pub numbers: &'a A,
    pub room: usize,
}

impl<A: StoredNumbers> StoredNumbers for WithRoom<'_, A> {
    fn element(&self) -> Element {
        self.numbers.element()
    }

    fn on_pool(&self) -> bool {
        self.numbers.on_pool()
    }

    fn chunk_len(&self) -> u64 {
        self.numbers.chunk_len()
    }

    fn check_range(&self, range: &Range<u64>) -> Result<(), CytoplexError> {
        self.numbers.check_range(range)
    }

    fn read_into<N: Pod + Send + Sync>(
        &self,
        range: Range<u64>,
        out: &mut [N],
    ) -> Result<(), CytoplexError> {
        self.numbers.read_into(range, out)
    }

    fn room(&self) -> usize {
        self.room
    }
}

#[cfg(test)]
mod tests {
    use super::space_for;

    #[test]
    fn vectors_that_pass_the_room_come_in_few_sizes() {
        assert_eq!(space_for(70, 0), 70, "no room known: what it needs");
        assert_eq!([0, 1, 100].map(|entries| space_for(entries, 100)), [100; 3]);
        assert_eq!([101, 126].map(|entries| space_for(entries, 100)), [126; 2]);
        let mut sizes: Vec<usize> = (101..=400).map(|entries| space_for(entries, 100)).collect();
        sizes.dedup();
        assert_eq!(sizes, [126, 158, 198, 248, 311, 389, 487]);
        assert_eq!(space_for(3, 1), 3);
    }
}
