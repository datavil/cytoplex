//! The `empty_chunks` mark of an array: which chunks its writer left out because every
//! value is 0 (format.md §4.4, issue #68).
//!
//! Does: write the mark, and tell a chunk left out on purpose from one whose file was
//! lost, which Zarr reads as zeros too. A reader looks for a file only when all the
//! values it read from a chunk are 0.
//! Does not: check arrays without the mark (stores written before it), or a layer's
//! `data`, which never holds zeros (`OpenedLayer::check_data_present`).

use cytoplex_error::CytoplexError;
use serde_json::Value;
use zarrs::array::Array;
use zarrs::storage::ReadableStorageTraits;

use crate::zarr_arrays::{StoreArray, store_io};

/// The key under `attributes.cytoplex`.
const EMPTY_CHUNKS: &str = "empty_chunks";

/// Whether every value is the fill value 0, bit for bit (`-0.0` is not), as zarrs decides
/// which chunks to leave out.
pub(crate) fn all_fill<T: bytemuck::Pod>(values: &[T]) -> bool {
    bytemuck::cast_slice::<T, u8>(values)
        .iter()
        .all(|&byte| byte == 0)
}

/// Record in the metadata of `array` that its writer left out the chunks `empty` (numbers
/// along the first axis, increasing) and no others. Call it before the metadata is stored.
pub(crate) fn mark(array: &mut StoreArray, empty: &[u64]) {
    let cytoplex = array
        .attributes_mut()
        .entry("cytoplex")
        .or_insert_with(|| Value::Object(serde_json::Map::new()));
    if let Value::Object(cytoplex) = cytoplex {
        cytoplex.insert(EMPTY_CHUNKS.to_owned(), empty.into());
    }
}

/// [`mark`] `array`, which is written from `values` in chunks of `chunk_len` values.
pub(crate) fn mark_all<T: bytemuck::Pod>(array: &mut StoreArray, values: &[T], chunk_len: usize) {
    let empty: Vec<u64> = values
        .chunks(chunk_len.max(1))
        .zip(0..)
        .filter(|(chunk, _)| all_fill(chunk))
        .map(|(_, number)| number)
        .collect();
    mark(array, &empty);
}

/// What is wrong if the file of a chunk of `array` is missing, given `values`, read from
/// row `start` of the first axis on, in whole rows. `None` if no file is missing that the
/// mark does not list, or if the array has no mark.
///
/// # Errors
/// `CP-E110` if the storage cannot say whether a file exists.
pub(crate) fn find_lost<S, T>(
    array: &Array<S>,
    start: u64,
    values: &[T],
) -> Result<Option<String>, CytoplexError>
where
    S: ?Sized + ReadableStorageTraits + 'static,
    T: bytemuck::Pod,
{
    let mark = array
        .attributes()
        .get("cytoplex")
        .and_then(|cytoplex| cytoplex.get(EMPTY_CHUNKS))
        .and_then(Value::as_array);
    let Some(mark) = mark else { return Ok(None) };
    let mut first = vec![0; array.shape().len()];
    let chunk_rows = array
        .chunk_shape(&first)
        .ok()
        .and_then(|shape| shape.first().map(|size| size.get()))
        .unwrap_or(u64::MAX);
    let row_len = array.shape()[1..].iter().product::<u64>().max(1);
    let mut rest = values;
    let mut row = start;
    while !rest.is_empty() {
        let number = row / chunk_rows;
        let rows = chunk_rows - row % chunk_rows;
        let len = usize::try_from(rows.saturating_mul(row_len)).unwrap_or(usize::MAX);
        let (chunk, after) = rest.split_at(len.min(rest.len()));
        if all_fill(chunk) && !mark.iter().any(|empty| empty.as_u64() == Some(number)) {
            first[0] = number;
            let key = array.chunk_key(&first);
            let size = array
                .storage()
                .size_key(&key)
                .map_err(|error| store_io("read", key.as_str(), error))?;
            if size.is_none() {
                return Ok(Some(format!(
                    "the file '{key}' is missing, and the store does not list it as all 0"
                )));
            }
        }
        row += chunk.len() as u64 / row_len;
        rest = after;
    }
    Ok(None)
}
