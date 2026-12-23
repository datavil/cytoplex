//! Read a store's `schema.json` (format.md §8) as a `cytoplex_core::AtlasSchema`, and the
//! parts of it a reader needs before it opens a layer.
//!
//! Does: parse `schema.json` with serde into an [`AtlasSchema`] (unknown keys and wrong
//! types are `CP-E122`), check the tiling and the modality list (format.md §2.2), and
//! derive the [`StoreSchema`] view (tile grid, layers with their value dtype, the
//! `ordered` flag of every `Enum` column). A store with modalities has no matrix of its own:
//! what reads one refuses it (`CP-E131`), so its joint cells are never taken for the data.
//! Does not: check that `schema.json` agrees with the members it describes (each reader
//! checks what it opens: the tile reader the layer arrays, `read_table` the tables).

use std::path::Path;

use cytoplex_core::{AtlasSchema, ColumnDtype, ColumnSchema, member_name_problem};
use cytoplex_error::CytoplexError;

use crate::layer_open::ValueDtype;
use crate::modalities::modality_path;
use crate::old_names::StoreNames;
use crate::store_storage::StoreStorage;
use crate::store_version::check_format_version;
use crate::table_axis::TableAxis;
use crate::tiling::TileGrid;
use crate::zarr_arrays::store_io;

/// One `layers` entry of `schema.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct SchemaLayer {
    pub name: String,
    pub dtype: ValueDtype,
    pub nnz: u64,
}

/// What [`read_schema`] reads from `schema.json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StoreSchema {
    /// The tile grid: `n_cells`, `n_features` and `tiling`.
    pub grid: TileGrid,
    /// The layers, in `schema.json` order (sorted by name, §8).
    pub layers: Vec<SchemaLayer>,
    /// `Enum` columns with `ordered: true`.
    pub ordered: Vec<(TableAxis, String)>,
    /// Feature columns computed from the cells: with `from_cells` or `lineage` (§8).
    pub from_cells: Vec<String>,
    /// The layer recorded as the default, one of `layers` (§8).
    pub default_layer: Option<String>,
}

/// Read `schema.json` of the local store at `store`.
///
/// A store of format 0.1 or 0.2 is given today's names (format.md §11.2). Otherwise the
/// result equals the schema the store's writer wrote, and serializing it with
/// `serde_json::to_vec_pretty` gives the file's bytes back (without the final newline).
///
/// # Errors
/// - `CP-E110` if the file cannot be read.
/// - `CP-E122` if it is not JSON, a key is missing, unknown or of the wrong type, or it
///   lists modalities with a bad or repeated name, or features or layers beside them, or
///   its `default_layer` is none of its layers.
/// - `CP-E104`/`CP-E105` (from [`TileGrid::new`]) if the tiling is invalid.
pub fn read_atlas_schema(store: &Path) -> Result<AtlasSchema, CytoplexError> {
    read_atlas_schema_of(&StoreStorage::open(store)?, store)
}

/// [`read_atlas_schema`] of the open `storage`, which `store` names in errors.
pub(crate) fn read_atlas_schema_of(
    storage: &StoreStorage,
    store: &Path,
) -> Result<AtlasSchema, CytoplexError> {
    let store_text = store.display().to_string();
    let corrupt = |problem: String| CytoplexError::CorruptSchema {
        store: store_text.clone(),
        problem,
    };
    let bytes = storage
        .read("schema.json")
        .map_err(|error| store_io("read schema.json of", &store_text, error))?;
    let names = StoreNames::of_storage(storage);
    let parsed = match names {
        StoreNames::Features => serde_json::from_slice(&bytes),
        StoreNames::Genes => serde_json::from_slice(&bytes)
            .and_then(|schema| serde_json::from_value(names.current_schema(schema))),
    };
    let schema: AtlasSchema = parsed.map_err(|error| {
        let problem = if error.is_syntax() || error.is_eof() {
            format!("it is not valid JSON ({error})")
        } else {
            format!("it does not match the format ({error})")
        };
        corrupt(problem)
    })?;
    if !schema.modalities.is_empty()
        && let Some(problem) = modalities_problem(&schema)
    {
        return Err(corrupt(problem));
    }
    if let Some((_, name)) = schema.marked_cell_column() {
        return Err(corrupt(format!(
            "its cell column '{name}' has from_cells, which only feature columns can have"
        )));
    }
    if let Some(name) = schema.unknown_default_layer() {
        return Err(corrupt(format!(
            "its default_layer '{name}' is none of its layers"
        )));
    }
    TileGrid::new(schema.n_cells, schema.n_features, schema.tiling)?;
    Ok(schema)
}

/// What makes the modality list of `schema` one no store has (format.md §2.2). The names
/// become paths, so they are checked before any is opened.
fn modalities_problem(schema: &AtlasSchema) -> Option<String> {
    if schema.n_features != 0 || !schema.layers.is_empty() {
        return Some("it lists modalities, so it cannot have features or layers itself".to_owned());
    }
    for (position, entry) in schema.modalities.iter().enumerate() {
        let name = &entry.name;
        if let Some(rule) = member_name_problem(name) {
            return Some(format!("it lists a modality named '{name}': {rule}"));
        }
        if schema.modalities[..position]
            .iter()
            .any(|earlier| earlier.name.eq_ignore_ascii_case(name))
        {
            return Some(format!("it lists the modality '{name}' twice"));
        }
    }
    None
}

/// `CP-E131` if `schema`, of the store at `store`, has modalities.
fn check_one_modality(store: &Path, schema: &AtlasSchema) -> Result<(), CytoplexError> {
    let Some(first) = schema.modalities.first() else {
        return Ok(());
    };
    Err(CytoplexError::MultimodalStore {
        store: store.display().to_string(),
        modalities: schema
            .modalities
            .iter()
            .map(|entry| entry.name.clone())
            .collect(),
        folder: modality_path(store, &first.name).display().to_string(),
    })
}

/// Check that `store` is a local cytoplex store of a supported format version, then read
/// its `schema.json` (what a scan needs; reads no table or matrix).
///
/// # Errors
/// - `CP-E116`, `CP-E115` if `store` is not a cytoplex store of a supported version.
/// - `CP-E131` if it has modalities: each is a store to open on its own.
/// - As [`read_atlas_schema`] otherwise.
pub fn open_atlas_schema(store: &Path) -> Result<AtlasSchema, CytoplexError> {
    let store_text = store.display().to_string();
    let storage = StoreStorage::open(store)?;
    check_format_version(&storage, &store_text)?;
    let schema = read_atlas_schema_of(&storage, store)?;
    check_one_modality(store, &schema)?;
    Ok(schema)
}

/// Read `schema.json` of the store at `store` and derive the reader's view of it.
///
/// # Errors
/// As [`read_atlas_schema`], and `CP-E131` if the store has modalities.
pub(crate) fn read_schema(store: &Path) -> Result<StoreSchema, CytoplexError> {
    let schema = read_atlas_schema(store)?;
    check_one_modality(store, &schema)?;
    let grid = TileGrid::new(schema.n_cells, schema.n_features, schema.tiling)?;
    let layers = schema
        .layers
        .into_iter()
        .map(|layer| SchemaLayer {
            name: layer.name,
            dtype: layer.dtype.into(),
            nnz: layer.nnz,
        })
        .collect();
    let mut ordered = Vec::new();
    for (axis, table) in [
        (TableAxis::Cells, &schema.cells),
        (TableAxis::Features, &schema.features),
    ] {
        for column in &table.columns {
            if let ColumnDtype::Enum { ordered: true, .. } = column.dtype {
                ordered.push((axis, column.name.clone()));
            }
        }
    }
    let from_cells = schema
        .features
        .columns
        .into_iter()
        .filter(ColumnSchema::describes_cells)
        .map(|column| column.name)
        .collect();
    Ok(StoreSchema {
        grid,
        layers,
        ordered,
        from_cells,
        default_layer: schema.default_layer,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn write_schema(text: &str) -> (tempfile::TempDir, Result<StoreSchema, CytoplexError>) {
        let dir = tempfile::tempdir().unwrap();
        std::fs::write(dir.path().join("schema.json"), text).unwrap();
        let result = read_schema(dir.path());
        (dir, result)
    }

    const VALID: &str = r#"{"n_cells": 3, "n_features": 2,
        "tiling": {"cell_block_size": 4, "feature_block_size": 2},
        "cells": {"columns": [{"name": "cell_id", "dtype": "String"},
            {"name": "stage", "dtype": "Enum", "n_categories": 2, "ordered": true}]},
        "features": {"columns": [{"name": "feature_id", "dtype": "String"},
            {"name": "symbol", "dtype": "Enum", "n_categories": 2, "ordered": false}]},
        "layers": [{"name": "counts", "dtype": "uint32", "nnz": 4}],
        "embeddings": [], "graphs": []}"#;

    #[test]
    fn reads_grid_layers_and_ordered_flags() {
        let (_dir, schema) = write_schema(VALID);
        let schema = schema.unwrap();
        assert_eq!(schema.grid.n_cells(), 3);
        assert_eq!(schema.grid.n_features(), 2);
        assert_eq!(
            schema.layers,
            vec![SchemaLayer {
                name: "counts".to_owned(),
                dtype: ValueDtype::U32,
                nnz: 4
            }]
        );
        assert_eq!(schema.ordered, vec![(TableAxis::Cells, "stage".to_owned())]);
    }

    #[test]
    fn bad_schemas_are_e122() {
        for (text, needle) in [
            ("not json", "not valid JSON"),
            (
                &VALID.replace("\"n_features\": 2,", ""),
                "missing field `n_features`",
            ),
            (
                &VALID.replace("\"uint32\"", "\"int64\""),
                "unknown variant `int64`",
            ),
            (
                &VALID.replace("\"nnz\": 4", "\"nnz\": -1"),
                "invalid value: integer `-1`",
            ),
            (
                &VALID.replace("\"ordered\": true", "\"ordered\": 1"),
                "invalid type",
            ),
            (
                &VALID.replace("\"cell_block_size\": 4,", ""),
                "missing field `cell_block_size`",
            ),
            (
                &VALID.replace("\"n_features\": 2,", "\"n_features\": 2, \"extra\": 0,"),
                "unknown field `extra`",
            ),
            (
                &VALID.replace(
                    "\"ordered\": true",
                    "\"ordered\": true, \"from_cells\": true",
                ),
                "its cell column 'stage' has from_cells",
            ),
            (
                &VALID.replace(
                    "\"graphs\": []",
                    "\"graphs\": [], \"modalities\": [{\"name\": \"adt\", \"same_cells\": true}]",
                ),
                "it lists modalities, so it cannot have features or layers itself",
            ),
        ] {
            let (_dir, result) = write_schema(text);
            let error = result.unwrap_err();
            assert_eq!(error.code(), "CP-E122", "{error}");
            assert!(error.to_string().contains(needle), "{error}");
        }
    }

    #[test]
    fn missing_schema_is_e110() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(read_schema(dir.path()).unwrap_err().code(), "CP-E110");
    }
}
