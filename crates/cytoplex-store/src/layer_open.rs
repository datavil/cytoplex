//! Open one tiled sparse layer and check its cheap invariants (format.md §1.2, §4.2).
//!
//! Does: check the layer name and group kind, open the four arrays on any readable
//! Zarr storage, check their dtypes and shapes against the tile grid, and read and
//! check `tile_offsets` (format.md §4.7 step 1). Also says whether `data` its readers
//! read is there (§4.6).
//! Does not: read `indptr`, `indices` or `data` (see `layer_io` for a whole layer,
//! `tile_reader` for selected tiles), or check `format_version` (see `store_version`);
//! given the version, it checks the `indices` dtype the version implies (§4.2).

use std::sync::Arc;

use cytoplex_core::LayerDtype;
use cytoplex_error::CytoplexError;
use zarrs::array::{Array, DataType, ElementOwned};
use zarrs::group::Group;
use zarrs::storage::{ReadableStorageTraits, StoreKey};

use crate::empty_chunks::find_lost;
use crate::names::validate_member_name;
use crate::store_version::{MAX_U16_FEATURE_BLOCK_SIZE, index_dtype};
use crate::tile_decode::check_tile_offsets;
use crate::tiling::TileGrid;
use crate::value::LayerValue;
use crate::zarr_arrays::store_io;

/// Value of the layer group's `attributes.cytoplex.kind` (format.md §4.2).
pub(crate) const LAYER_KIND: &str = "tiled_csr";

/// The value dtype a layer stores (format.md §4.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueDtype {
    /// `float32`.
    F32,
    /// `uint32`.
    U32,
}

impl From<ValueDtype> for LayerDtype {
    fn from(dtype: ValueDtype) -> Self {
        match dtype {
            ValueDtype::F32 => Self::Float32,
            ValueDtype::U32 => Self::Uint32,
        }
    }
}

impl From<LayerDtype> for ValueDtype {
    fn from(dtype: LayerDtype) -> Self {
        match dtype {
            LayerDtype::Float32 => Self::F32,
            LayerDtype::Uint32 => Self::U32,
        }
    }
}

impl ValueDtype {
    /// The Zarr v3 dtype name, as `zarr.json` and `schema.json` write it.
    pub fn zarr_name(self) -> &'static str {
        match self {
            Self::F32 => f32::ZARR_DTYPE,
            Self::U32 => u32::ZARR_DTYPE,
        }
    }
}

/// An opened layer whose arrays passed the checks of [`open_layer`].
pub(crate) struct OpenedLayer<S: ?Sized> {
    /// The layer name.
    pub name: String,
    /// `indptr`, `uint32 [n_cell_blocks, n_feature_blocks, C + 1]`.
    pub indptr: Array<S>,
    /// `indices`, `uint16` or `uint32 [nnz]` (format.md §4.2).
    pub indices: Array<S>,
    /// Whether `indices` is `uint16` (format 0.2 with `G <= 65,536`); readers widen it
    /// to the CellBlock's `u32`.
    pub narrow_indices: bool,
    /// `data`, `float32` or `uint32 [nnz]`.
    pub data: Array<S>,
    /// The dtype of `data`.
    pub dtype: ValueDtype,
    /// `tile_offsets`, read whole and checked (`n_tiles + 1` values ending at nnz).
    pub tile_offsets: Vec<u64>,
}

impl<S: ?Sized> OpenedLayer<S> {
    /// Check that no shard of `indices` is gone (issue #68), given `values`, its entries
    /// from `start` on. Says nothing about a store without the `empty_chunks` mark.
    ///
    /// # Errors
    /// `CP-E107` naming the first such shard's file, `CP-E110` if the storage fails.
    pub(crate) fn check_indices_present(
        &self,
        start: u64,
        values: &[u32],
    ) -> Result<(), CytoplexError>
    where
        S: ReadableStorageTraits + 'static,
    {
        match find_lost(&self.indices, start, values)? {
            Some(problem) => Err(CytoplexError::CorruptLayer {
                layer: self.name.clone(),
                problem,
            }),
            None => Ok(()),
        }
    }

    /// Check that no shard of `data` is gone (issue #68), given `values`, its entries from
    /// `start` on. Zarr reads a missing shard as zeros, and a layer stores no zeros
    /// (format.md §4.6), so a shard whose entries read are all zero is missing or damaged.
    /// Looks at one value a shard, unless that is zero.
    ///
    /// # Errors
    /// `CP-E107` naming the first such shard's file.
    pub(crate) fn check_data_present<T: LayerValue>(
        &self,
        start: u64,
        values: &[T],
    ) -> Result<(), CytoplexError> {
        let shard_size = self
            .data
            .chunk_shape(&[0])
            .ok()
            .and_then(|shape| shape.first().map(|size| size.get()))
            .unwrap_or(u64::MAX);
        let mut rest = values;
        let mut at = start;
        while !rest.is_empty() {
            let shard = at / shard_size;
            let in_shard = usize::try_from(shard_size - at % shard_size).unwrap_or(usize::MAX);
            let (entries, after) = rest.split_at(in_shard.min(rest.len()));
            if entries.iter().all(|value| value.is_zero()) {
                return Err(CytoplexError::CorruptLayer {
                    layer: self.name.clone(),
                    problem: format!(
                        "entries {at} to {} of array data are all 0, and a layer stores no \
                         zeros: the file '{}' is missing or damaged",
                        at + entries.len() as u64 - 1,
                        self.data.chunk_key(&[shard])
                    ),
                });
            }
            at += entries.len() as u64;
            rest = after;
        }
        Ok(())
    }
}

/// Open layer `name` of the store in `storage`, laid out on `grid`.
///
/// `store` names the store in error messages. `version` is the store's checked
/// `format_version`, which fixes the `indices` dtype (format.md §4.2); `None` (a layer
/// written without a root group, `layer_io`) accepts the dtype any version allows for
/// the grid's feature blocks.
///
/// # Errors
/// - `CP-E102` if `name` breaks format.md §2.1.
/// - `CP-E107` if the group or an array breaks format.md §4.2 or `tile_offsets` breaks
///   §4.3.
/// - `CP-E109` if the store has no layer `name`.
/// - `CP-E110` if the storage fails.
pub(crate) fn open_layer<S: ?Sized + ReadableStorageTraits + 'static>(
    storage: &Arc<S>,
    store: &str,
    name: &str,
    grid: &TileGrid,
    version: Option<&str>,
) -> Result<OpenedLayer<S>, CytoplexError> {
    validate_member_name("layer", name)?;
    let group_path = format!("/layers/{name}");
    let group_key = StoreKey::new(format!("layers/{name}/zarr.json"))
        .map_err(|error| store_io("open", &group_path, error))?;
    let exists = storage
        .size_key(&group_key)
        .map_err(|error| store_io("open", &group_path, error))?;
    if exists.is_none() {
        // The storage layer holds no list of layers to suggest from; the plan checks
        // layer names first, with suggestions (task 8.2).
        return Err(CytoplexError::MissingMember {
            kind: "layer".to_owned(),
            name: name.to_owned(),
            store: store.to_owned(),
            suggestions: Box::default(),
        });
    }
    let corrupt = |problem: String| CytoplexError::CorruptLayer {
        layer: name.to_owned(),
        problem,
    };
    let group = Group::open(storage.clone(), &group_path)
        .map_err(|error| corrupt(format!("cannot open the layer group: {error}")))?;
    let kind = group
        .attributes()
        .get("cytoplex")
        .and_then(|cytoplex| cytoplex.get("kind"))
        .and_then(|kind| kind.as_str());
    if kind != Some(LAYER_KIND) {
        return Err(corrupt(format!(
            "attributes.cytoplex.kind is {kind:?}, not \"{LAYER_KIND}\""
        )));
    }
    let open = |array: &str, data_type: Option<DataType>, shape: Option<Vec<u64>>| {
        let opened = Array::open(storage.clone(), &format!("{group_path}/{array}"))
            .map_err(|error| corrupt(format!("cannot open array {array}: {error}")))?;
        if let Some(expected) = data_type
            && opened.data_type().to_string() != expected.to_string()
        {
            return Err(corrupt(format!(
                "array {array} has dtype {}, not {expected}",
                opened.data_type()
            )));
        }
        let found = opened.shape();
        let shape_ok = match &shape {
            Some(expected) => found == expected.as_slice(),
            None => found.len() == 1,
        };
        if !shape_ok {
            return Err(corrupt(format!(
                "array {array} has shape {found:?}, expected {}",
                shape.map_or("one dimension".to_owned(), |expected| format!(
                    "{expected:?}"
                ))
            )));
        }
        Ok(opened)
    };
    let indptr_shape = vec![
        grid.n_cell_blocks(),
        grid.n_feature_blocks(),
        grid.indptr_len(),
    ];
    let indptr = open("indptr", Some(DataType::UInt32), Some(indptr_shape))?;
    let tile_offsets = open(
        "tile_offsets",
        Some(DataType::UInt64),
        Some(vec![grid.n_tiles() + 1]),
    )?;
    let indices = open("indices", None, None)?;
    let stored_index = indices.data_type().to_string();
    let narrow_indices = if stored_index == DataType::UInt16.to_string() {
        true
    } else if stored_index == DataType::UInt32.to_string() {
        false
    } else {
        return Err(corrupt(format!(
            "array indices has dtype {stored_index}; a layer stores uint16 or uint32 indices"
        )));
    };
    let expected = match version {
        Some(version) => Some(index_dtype(version, grid.feature_block_size())),
        // Without a version, uint16 only where every local index fits.
        None if narrow_indices && grid.feature_block_size() > MAX_U16_FEATURE_BLOCK_SIZE => {
            Some(DataType::UInt32)
        }
        None => None,
    };
    if let Some(expected) = expected
        && expected.to_string() != stored_index
    {
        return Err(corrupt(format!(
            "array indices has dtype {stored_index}, not {expected} (format_version {}, feature blocks of {})",
            version.unwrap_or("unknown"),
            grid.feature_block_size()
        )));
    }
    let data = open("data", None, Some(indices.shape().to_vec()))?;
    let stored = data.data_type().to_string();
    let dtype = if stored == f32::ZARR_DTYPE {
        ValueDtype::F32
    } else if stored == u32::ZARR_DTYPE {
        ValueDtype::U32
    } else {
        return Err(corrupt(format!(
            "array data has dtype {stored}; a layer stores float32 or uint32"
        )));
    };

    // Check the entry count before reading entries, so a bad zarr.json cannot make a
    // reader allocate more than a dense matrix of the given shape.
    let nnz = indices.shape().first().copied().unwrap_or(0);
    if u128::from(nnz) > u128::from(grid.n_cells()) * u128::from(grid.n_features()) {
        return Err(corrupt(format!(
            "indices holds {nnz} entries, more than n_cells * n_features"
        )));
    }
    let offsets_array = tile_offsets;
    let tile_offsets: Vec<u64> = read_all(&offsets_array)?;
    if let Some(problem) = find_lost(&offsets_array, 0, &tile_offsets)? {
        return Err(corrupt(problem));
    }
    check_tile_offsets(name, grid, &tile_offsets, nnz)?;
    Ok(OpenedLayer {
        name: name.to_owned(),
        indptr,
        indices,
        narrow_indices,
        data,
        dtype,
        tile_offsets,
    })
}

/// Read a whole `indices` array as `u32`, widening a `uint16` one (format.md §4.2).
pub(crate) fn read_all_indices<S>(layer: &OpenedLayer<S>) -> Result<Vec<u32>, CytoplexError>
where
    S: ?Sized + ReadableStorageTraits + 'static,
{
    if layer.narrow_indices {
        let narrow: Vec<u16> = read_all(&layer.indices)?;
        Ok(narrow.into_iter().map(u32::from).collect())
    } else {
        read_all(&layer.indices)
    }
}

/// Read a whole array.
pub(crate) fn read_all<S, T>(array: &Array<S>) -> Result<Vec<T>, CytoplexError>
where
    S: ?Sized + ReadableStorageTraits + 'static,
    T: ElementOwned,
{
    array
        .retrieve_array_subset_elements(&array.subset_all())
        .map_err(|error| store_io("read", array.path().as_str(), error))
}
