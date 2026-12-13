//! Undo the HDF5 filters of one stored chunk, without the HDF5 library (task
//! 2.10).
//!
//! Does: say which filter pipelines can be undone here ([`ChunkFilter::of`]) and turn a
//! stored chunk's bytes back into its values' bytes ([`decode`]): deflate (gzip), LZF,
//! zstd and shuffle, each skipped where the chunk's filter mask says it was not applied.
//! Does not: read files, know element types, or undo any other filter (Fletcher-32,
//! blosc, bitshuffle, szip, n-bit, scale-offset); a dataset using one is left to the
//! caller. Fletcher-32 is left because its checksum must be checked, not dropped: the
//! HDF5 library does.
//!
//! It needs no lock, so chunks are decoded in parallel: the HDF5 library runs its own
//! filters under one process-wide lock.

use cytoplex_error::CytoplexError;
use flate2::{Decompress, FlushDecompress, Status};
use hdf5_metno::filters::Filter;

/// The registered HDF5 filter number of zstd.
const ZSTD_FILTER: i32 = 32015;

/// A filter [`decode`] undoes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ChunkFilter {
    Deflate,
    Lzf,
    Zstd,
    Shuffle,
}

impl ChunkFilter {
    /// The filter `filter` names, or `None` if [`decode`] cannot undo it.
    pub(crate) fn of(filter: &Filter) -> Option<Self> {
        match filter {
            Filter::Deflate(_) => Some(Self::Deflate),
            Filter::LZF => Some(Self::Lzf),
            Filter::Shuffle => Some(Self::Shuffle),
            Filter::User(ZSTD_FILTER, _) => Some(Self::Zstd),
            _ => None,
        }
    }
}

/// Undo `filters` (in the order they were applied on writing) on the `stored` bytes of a
/// chunk of `size` bytes with elements of `element` bytes. Bit `i` of `mask` set means
/// filter `i` was skipped for this chunk.
///
/// # Errors
/// `invalid` of what is wrong with the chunk: the caller names the dataset.
pub(crate) fn decode(
    mut stored: Vec<u8>,
    filters: &[ChunkFilter],
    mask: u32,
    element: usize,
    size: usize,
    invalid: &dyn Fn(&str) -> CytoplexError,
) -> Result<Vec<u8>, CytoplexError> {
    for (position, filter) in filters.iter().enumerate().rev() {
        if mask & (1 << position) != 0 {
            continue;
        }
        stored = match filter {
            ChunkFilter::Deflate => inflate(&stored, size, invalid)?,
            ChunkFilter::Lzf => {
                unpack_lzf(&stored, size).ok_or_else(|| invalid("its LZF stream is damaged"))?
            }
            ChunkFilter::Zstd => {
                let mut out = vec![0_u8; size];
                let written =
                    zstd_safe::decompress(out.as_mut_slice(), &stored).map_err(|code| {
                        invalid(&format!(
                            "zstd cannot read it ({})",
                            zstd_safe::get_error_name(code)
                        ))
                    })?;
                out.truncate(written);
                out
            }
            ChunkFilter::Shuffle => unshuffle(&stored, element),
        };
    }
    if stored.len() == size {
        Ok(stored)
    } else {
        Err(invalid(&format!(
            "it holds {} bytes, but a chunk has {size}",
            stored.len()
        )))
    }
}

/// A zlib stream of at most `size` bytes once inflated.
fn inflate(
    stored: &[u8],
    size: usize,
    invalid: &dyn Fn(&str) -> CytoplexError,
) -> Result<Vec<u8>, CytoplexError> {
    let mut out = vec![0_u8; size];
    let mut stream = Decompress::new(true);
    let status = stream
        .decompress(stored, &mut out, FlushDecompress::Finish)
        .map_err(|error| invalid(&format!("gzip cannot read it ({error})")))?;
    if status != Status::StreamEnd {
        return Err(invalid("its gzip stream does not end within the chunk"));
    }
    out.truncate(stream.total_out() as usize);
    Ok(out)
}

/// An LZF stream (LibLZF's format) of at most `size` bytes once unpacked; `None` if it
/// is damaged.
fn unpack_lzf(stored: &[u8], size: usize) -> Option<Vec<u8>> {
    let mut out: Vec<u8> = Vec::with_capacity(size);
    let mut at = 0;
    while let Some(&control) = stored.get(at) {
        at += 1;
        let control = usize::from(control);
        if control < 32 {
            // A run of control + 1 bytes, as they are.
            let run = stored.get(at..at + control + 1)?;
            if out.len() + run.len() > size {
                return None;
            }
            out.extend_from_slice(run);
            at += run.len();
            continue;
        }
        // A repeat of earlier output: 3 bits of length, 13 of distance.
        let mut length = control >> 5;
        if length == 7 {
            length += usize::from(*stored.get(at)?);
            at += 1;
        }
        let low = usize::from(*stored.get(at)?);
        at += 1;
        let distance = ((control & 0x1f) << 8) + low + 1;
        let length = length + 2;
        let from = out.len().checked_sub(distance)?;
        if out.len() + length > size {
            return None;
        }
        if distance >= length {
            out.extend_from_within(from..from + length);
        } else {
            // The repeat overlaps what it writes: byte by byte.
            for position in from..from + length {
                out.push(out[position]);
            }
        }
    }
    Some(out)
}

/// Undo shuffle: byte `b` of every element is stored together; trailing bytes that fill
/// no element are stored as they are.
fn unshuffle(stored: &[u8], element: usize) -> Vec<u8> {
    let count = stored.len() / element.max(1);
    if element <= 1 || count <= 1 {
        return stored.to_vec();
    }
    let mut out = vec![0_u8; stored.len()];
    for (byte, plane) in stored[..count * element].chunks_exact(count).enumerate() {
        for (value, &stored) in out[byte..].iter_mut().step_by(element).zip(plane) {
            *value = stored;
        }
    }
    out[count * element..].copy_from_slice(&stored[count * element..]);
    out
}

#[cfg(test)]
mod tests {
    use cytoplex_error::CytoplexError;

    use super::{ChunkFilter, decode, unpack_lzf};

    fn invalid(problem: &str) -> CytoplexError {
        CytoplexError::InvalidInput {
            path: "a.h5ad:/X/data".to_owned(),
            location: "a chunk".to_owned(),
            problem: problem.to_owned(),
            advice: "write it again".to_owned(),
        }
    }

    #[test]
    fn lzf_runs_and_overlapping_repeats() {
        // "ab" as a run of 2, then 6 bytes repeated from 2 back.
        let stored = [1, b'a', b'b', 4 << 5, 1];
        assert_eq!(unpack_lzf(&stored, 8).unwrap(), b"abababab");
        assert!(unpack_lzf(&stored, 7).is_none());
        // A repeat that reaches before the start, and a run cut short.
        assert!(unpack_lzf(&[4 << 5, 1], 8).is_none());
        assert!(unpack_lzf(&[3, b'a'], 8).is_none());
    }

    #[test]
    fn a_masked_filter_is_skipped() {
        let filters = [ChunkFilter::Shuffle, ChunkFilter::Deflate];
        // Shuffled [0x0201, 0x0403]: low bytes, then high bytes; deflate masked out.
        let stored = vec![1, 3, 2, 4];
        assert_eq!(
            decode(stored, &filters, 0b10, 2, 4, &invalid).unwrap(),
            [1, 2, 3, 4]
        );
        assert!(decode(vec![1, 2, 3], &filters, 0b11, 2, 4, &invalid).is_err());
        assert!(decode(vec![9; 4], &filters, 0, 2, 4, &invalid).is_err());
    }

    #[test]
    fn zstd_is_undone_and_damage_is_an_error() {
        let values = [7_u8; 64];
        let mut packed = vec![0_u8; 256];
        let written = zstd_safe::compress(packed.as_mut_slice(), &values, 3).unwrap();
        packed.truncate(written);
        let filters = [ChunkFilter::Zstd];
        assert_eq!(
            decode(packed, &filters, 0, 4, 64, &invalid).unwrap(),
            values
        );
        assert!(decode(vec![0; 9], &filters, 0, 4, 64, &invalid).is_err());
    }
}
