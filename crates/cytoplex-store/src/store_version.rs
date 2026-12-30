//! The store's `format_version`, checked when a reader opens a store (format.md §3, §11).
//!
//! Does: read the root `zarr.json`, require `attributes.cytoplex.format_version`, and accept
//! exactly the `0.x` versions this cytoplex implements.
//! Does not: write the root group (see `store_writer`, task 2.5) or check `schema.json` (§8).

use cytoplex_error::CytoplexError;
use serde_json::Value;
use zarrs::storage::{ReadableStorageTraits, StoreKey};

use crate::zarr_arrays::store_io;

/// The `format_version` this cytoplex writes for a store without tissue images (format.md §3).
/// 0.3 adds `from_cells` on feature columns (§8, issue #16).
pub const FORMAT_VERSION: &str = "0.3";

/// The `format_version` of a store that holds tissue images, itself or in a modality (format.md
/// §6.1, §11, issue 97). Every other store stays [`FORMAT_VERSION`], so older readers open it.
pub const FORMAT_VERSION_0_4: &str = "0.4";

/// The `format_version` of task 10.4, which stores a layer's `indices` as `uint16` when the
/// feature blocks are at most 65,536 wide (§4.2), as every later one does.
pub const FORMAT_VERSION_0_2: &str = "0.2";

/// The first `format_version`: every layer's `indices` are `uint32` (format.md §4.2).
pub const FORMAT_VERSION_0_1: &str = "0.1";

/// The `format_version`s this cytoplex reads. While MAJOR is 0 a reader accepts exactly
/// the versions it implements (format.md §11).
pub const SUPPORTED_FORMAT_VERSIONS: &[&str] = &[
    FORMAT_VERSION_0_1,
    FORMAT_VERSION_0_2,
    FORMAT_VERSION,
    FORMAT_VERSION_0_4,
];

/// Widest feature block whose local indices a layer from 0.2 on stores as `uint16`
/// (format.md §4.2): local indices run from 0 to `G - 1`.
pub const MAX_U16_FEATURE_BLOCK_SIZE: u64 = 1 << 16;

/// The dtype of a layer's `indices` in a store of `format_version` `version` whose
/// feature blocks are `feature_block_size` wide (format.md §4.2): `uint16` from 0.2 on when
/// every local index fits, else `uint32`.
pub(crate) fn index_dtype(version: &str, feature_block_size: u64) -> zarrs::array::DataType {
    if version != FORMAT_VERSION_0_1 && feature_block_size <= MAX_U16_FEATURE_BLOCK_SIZE {
        zarrs::array::DataType::UInt16
    } else {
        zarrs::array::DataType::UInt32
    }
}

/// Check that `storage` holds a cytoplex store of a supported `format_version`.
///
/// `store` names the store in error messages. Returns the version found.
///
/// # Errors
/// - `CP-E116` if there is no root `zarr.json`, it is not a Zarr v3 group in JSON, or it
///   has no string `attributes.cytoplex.format_version` (format.md §3).
/// - `CP-E115` if the version is not one of [`SUPPORTED_FORMAT_VERSIONS`] (§11).
/// - `CP-E110` if the storage fails.
pub fn check_format_version<S: ?Sized + ReadableStorageTraits>(
    storage: &S,
    store: &str,
) -> Result<String, CytoplexError> {
    let not_a_store = |problem: &str| CytoplexError::NotAStore {
        store: store.to_owned(),
        problem: problem.to_owned(),
    };
    let key = StoreKey::new("zarr.json").map_err(|error| store_io("read", store, error))?;
    let bytes = storage
        .get(&key)
        .map_err(|error| store_io("read the root zarr.json of", store, error))?
        .ok_or_else(|| not_a_store("no root zarr.json"))?;
    let root: Value = serde_json::from_slice(&bytes)
        .map_err(|_| not_a_store("the root zarr.json is not valid JSON"))?;
    if root.get("zarr_format") != Some(&Value::from(3))
        || root.get("node_type") != Some(&Value::from("group"))
    {
        return Err(not_a_store("the root zarr.json is not a Zarr v3 group"));
    }
    let version = root
        .get("attributes")
        .and_then(|attributes| attributes.get("cytoplex"))
        .and_then(|cytoplex| cytoplex.get("format_version"))
        .and_then(Value::as_str)
        .ok_or_else(|| {
            not_a_store("the root zarr.json has no string attributes.cytoplex.format_version")
        })?;
    if !SUPPORTED_FORMAT_VERSIONS.contains(&version) {
        return Err(CytoplexError::UnsupportedFormatVersion {
            store: store.to_owned(),
            found: version.to_owned(),
            supported: SUPPORTED_FORMAT_VERSIONS
                .iter()
                .map(|&supported| supported.to_owned())
                .collect(),
        });
    }
    Ok(version.to_owned())
}
