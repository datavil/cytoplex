//! Write and read one whole tiled sparse layer, `layers/<name>` (format.md §4).
//!
//! Does: [`write_layer`] checks a CSR matrix, tiles it and writes the layer group and
//! its four arrays; [`read_layer`] reads them back, checks them and returns the CSR
//! matrix.
//! Does not: write the rest of a store (`schema.json`, tables, the root and `layers`
//! group `zarr.json`), write atomically or stream (see `store_writer`, task 2.5), or
//! read only some tiles (see `tile_reader`). A failed write can leave a partial layer
//! behind.

use std::path::Path;
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use zarrs::array::DataType;
use zarrs::array_subset::ArraySubset;
use zarrs::filesystem::FilesystemStore;
use zarrs::storage::{ReadableStorageTraits, StoreKey};

use crate::csr::CsrMatrix;
use crate::empty_chunks::mark_all;
use crate::layer_open::{LAYER_KIND, open_layer, read_all, read_all_indices};
use crate::names::{find_case_insensitive, validate_member_name};
use crate::store_storage::StoreStorage;
use crate::store_version::check_format_version;
use crate::tile_decode::decode_cell_block;
use crate::tile_encode::{RowSlice, TiledEntries, encode_cell_block};
use crate::tiling::{TileGrid, Tiling};
use crate::value::LayerValue;
use crate::write_options::LayerWriteOptions;
use crate::zarr_arrays::{
    LayerArrays, TILE_OFFSETS_CHUNK, store_1d, store_chunk, store_group, store_index_1d, store_io,
    store_metadata,
};

fn open_storage(store: &Path) -> Result<Arc<FilesystemStore>, CytoplexError> {
    FilesystemStore::new(store)
        .map(Arc::new)
        .map_err(|error| store_io("open store", &store.display().to_string(), error))
}

/// Write `matrix` as layer `name` of the store at `store` (format.md §4).
///
/// Zeros in `matrix.data` (and `-0.0`) are dropped, so the stored layer is canonical
/// CSR (format.md §4.6). `tiling` must be the store's tiling (format.md §4.1).
///
/// # Errors
/// - `CP-E102` if `name` breaks format.md §2.1.
/// - `CP-E103` if a layer of that name, ignoring case, already exists.
/// - `CP-E104` if a tile size or an option is out of range.
/// - `CP-E105` if the shape or tiling is above a limit of format.md §4.5.
/// - `CP-E106` if `matrix` is not valid CSR of its shape.
/// - `CP-E110` if the file system or zarrs fails.
pub fn write_layer<T: LayerValue>(
    store: &Path,
    name: &str,
    matrix: &CsrMatrix<T>,
    tiling: Tiling,
    options: &LayerWriteOptions,
) -> Result<(), CytoplexError> {
    validate_member_name("layer", name)?;
    options.validate()?;
    let grid = TileGrid::new(matrix.n_cells, matrix.n_features, tiling)?;
    matrix.validate(name)?;
    if let Some(existing) = find_case_insensitive(&store.join("layers"), name)? {
        return Err(CytoplexError::MemberExists {
            kind: "layer".to_owned(),
            name: name.to_owned(),
            existing,
        });
    }
    let nnz = matrix.data.iter().filter(|value| !value.is_zero()).count() as u64;

    let storage = open_storage(store)?;
    let group_path = format!("/layers/{name}");
    store_group(
        &storage,
        &group_path,
        Some(serde_json::json!({ "kind": LAYER_KIND })),
    )?;

    let arrays = LayerArrays {
        storage: &storage,
        group_path: &group_path,
        grid: &grid,
        nnz,
        options,
    };
    let indptr = arrays.indptr()?;
    let mut entries = TiledEntries::new();
    for block in 0..grid.n_cell_blocks() {
        let first = (block * grid.cell_block_size()) as usize;
        let rows = RowSlice {
            indptr: &matrix.indptr[first..=first + grid.rows(block) as usize],
            indices: &matrix.indices,
            data: &matrix.data,
        };
        let TiledEntries {
            tile_offsets,
            indices,
            data,
        } = &mut entries;
        let shard = encode_cell_block(&[rows], &grid, tile_offsets, |index, value| {
            indices.push(index);
            data.push(value);
            Ok(())
        })?;
        if grid.n_feature_blocks() > 0 {
            store_chunk(&indptr, &[block, 0, 0], &shard)?;
        }
    }
    let mut tile_offsets = arrays.tile_offsets()?;
    let mut indices = arrays.indices()?;
    let data = arrays.entries::<T>("data")?;
    let shard = options.nnz_shard_size;
    store_1d(&tile_offsets, &entries.tile_offsets, TILE_OFFSETS_CHUNK, 0)?;
    store_index_1d(&indices, &entries.indices, shard)?;
    store_1d(&data, &entries.data, shard, T::zero())?;
    mark_all(
        &mut tile_offsets,
        &entries.tile_offsets,
        TILE_OFFSETS_CHUNK as usize,
    );
    mark_all(&mut indices, &entries.indices, shard as usize);
    for array in [&indptr, &tile_offsets, &indices, &data] {
        store_metadata(array)?;
    }
    Ok(())
}

/// Read layer `name` of the store at `store` whole, as CSR (format.md §4).
///
/// `n_cells`, `n_features` and `tiling` come from the store's `schema.json` (§8); the
/// layer's arrays must agree with them. Every tile is checked (format.md §1.2, §4.3).
///
/// # Errors
/// - `CP-E102` if `name` breaks format.md §2.1.
/// - `CP-E104` or `CP-E105` if `tiling` or the shape is invalid.
/// - `CP-E115` or `CP-E116` if the store has a root `zarr.json` of an unsupported or
///   missing `format_version` (§3, §11).
/// - `CP-E107` if the layer breaks format.md §4, its `indices` dtype included (§4.2).
/// - `CP-E108` if the layer stores another value dtype than `T`.
/// - `CP-E109` if the store has no layer `name`.
/// - `CP-E110` if the file system or zarrs fails.
pub fn read_layer<T: LayerValue>(
    store: &Path,
    name: &str,
    n_cells: u64,
    n_features: u64,
    tiling: Tiling,
) -> Result<CsrMatrix<T>, CytoplexError> {
    validate_member_name("layer", name)?;
    let grid = TileGrid::new(n_cells, n_features, tiling)?;
    let storage = Arc::new(StoreStorage::open(store)?);
    let store_text = store.display().to_string();
    // A store with a root group has a version, which fixes the indices dtype; a layer
    // written alone (`write_layer`) has none, and any dtype valid for its grid reads.
    let root = StoreKey::new("zarr.json").map_err(|error| store_io("read", "zarr.json", error))?;
    let has_root = storage
        .size_key(&root)
        .map_err(|error| store_io("read", "zarr.json", error))?
        .is_some();
    let version = if has_root {
        Some(check_format_version(&*storage, &store_text)?)
    } else {
        None
    };
    let layer = open_layer(&storage, &store_text, name, &grid, version.as_deref())?;
    check_value_dtype::<T>(name, layer.data.data_type())?;
    let nnz = layer.indices.shape().first().copied().unwrap_or(0);
    let indices = read_all_indices(&layer)?;
    layer.check_indices_present(0, &indices)?;
    let data: Vec<T> = read_all(&layer.data)?;
    layer.check_data_present(0, &data)?;
    let entries = TiledEntries {
        tile_offsets: layer.tile_offsets,
        indices,
        data,
    };
    let indptr = layer.indptr;

    let mut out = CsrMatrix {
        n_cells,
        n_features,
        indptr: Vec::with_capacity(n_cells as usize + 1),
        indices: Vec::with_capacity(nnz as usize),
        data: Vec::with_capacity(nnz as usize),
    };
    out.indptr.push(0);
    for block in 0..grid.n_cell_blocks() {
        let shard: Vec<u32> = if grid.n_feature_blocks() == 0 {
            Vec::new()
        } else {
            let subset = ArraySubset::new_with_ranges(&[
                block..block + 1,
                0..grid.n_feature_blocks(),
                0..grid.indptr_len(),
            ]);
            indptr
                .retrieve_array_subset_elements(&subset)
                .map_err(|error| store_io("read", indptr.path().as_str(), error))?
        };
        decode_cell_block(name, &grid, block, &shard, &entries, &mut out)?;
    }
    Ok(out)
}

/// `CP-E108` if the stored value dtype is the other layer dtype, `CP-E107` if it is
/// not a layer dtype at all.
fn check_value_dtype<T: LayerValue>(layer: &str, stored: &DataType) -> Result<(), CytoplexError> {
    let stored = stored.to_string();
    if stored == T::ZARR_DTYPE {
        return Ok(());
    }
    if stored == f32::ZARR_DTYPE || stored == u32::ZARR_DTYPE {
        return Err(CytoplexError::LayerDtype {
            layer: layer.to_owned(),
            stored,
            requested: T::ZARR_DTYPE.to_owned(),
        });
    }
    Err(CytoplexError::CorruptLayer {
        layer: layer.to_owned(),
        problem: format!("array data has dtype {stored}; a layer stores float32 or uint32"),
    })
}
