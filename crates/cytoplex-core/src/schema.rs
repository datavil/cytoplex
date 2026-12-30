//! `AtlasSchema`: the typed model of what a store holds, read without the matrix
//! (format.md §8).
//!
//! Does: describe the axis lengths, tiling, the cell and feature tables (columns), layers
//! (name, dtype, nnz), embeddings (name, axis, width, dtype), graphs, images and modalities, and
//! (de)serialize them as `schema.json` with serde: keys in spec order, unknown keys
//! rejected. cytoplex-store writes and reads `schema.json` through these types only.
//! Does not: read files, or check that the schema agrees with the members it describes
//! (each cytoplex-store reader checks what it opens).

use std::path::Path;

use cytoplex_error::CytoplexError;
use serde::{Deserialize, Deserializer, Serialize};

use crate::member_name::member_name_problem;
use crate::schema_column::ColumnSchema;
use crate::schema_images::{ImageLibrarySchema, images_problem};

/// Default `cell_block_size` (`C`), chosen by task 10.4's benchmark (format.md §4.1).
pub const DEFAULT_CELL_BLOCK_SIZE: u64 = 4096;
/// Default `feature_block_size` (`G`), chosen by task 10.4's benchmark (format.md §4.1).
pub const DEFAULT_FEATURE_BLOCK_SIZE: u64 = 1024;

/// The tile sizes of a store: `C` cells by `G` features per tile (format.md §4.1).
///
/// The same for every layer of a store; recorded in `schema.json` `tiling` (§8).
/// [`Tiling::default`] gives the sizes task 10.4 benchmarked and chose.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tiling {
    /// `C`: cells per cell block.
    pub cell_block_size: u64,
    /// `G`: features per feature block.
    pub feature_block_size: u64,
}

impl Default for Tiling {
    fn default() -> Self {
        Self {
            cell_block_size: DEFAULT_CELL_BLOCK_SIZE,
            feature_block_size: DEFAULT_FEATURE_BLOCK_SIZE,
        }
    }
}

/// The two named axes (R4): rows are cells, columns are features.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Axis {
    /// One entry per cell.
    Cells,
    /// One entry per feature.
    Features,
}

/// The value dtype of a layer, by its Zarr name (format.md §4.2).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LayerDtype {
    /// `float32`.
    Float32,
    /// `uint32`.
    Uint32,
}

/// The value dtype of an embedding or a graph, by its Zarr name (format.md §6, §7).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum FloatDtype {
    /// `float32`.
    Float32,
    /// `float64`.
    Float64,
}

/// The columns of the cell or the feature table, ID column first (format.md §5, §8).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TableSchema {
    /// Every Parquet column, in Parquet order.
    pub columns: Vec<ColumnSchema>,
}

/// A tiled sparse layer (format.md §4).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LayerSchema {
    /// Layer name (format.md §2.1).
    pub name: String,
    /// Stored value dtype.
    pub dtype: LayerDtype,
    /// Stored entries.
    pub nnz: u64,
}

/// A dense embedding of the cells or features (format.md §6).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EmbeddingSchema {
    /// Embedding name (format.md §2.1).
    pub name: String,
    /// The axis its rows follow.
    pub axis: Axis,
    /// Number of components (columns), at least 1.
    pub width: u64,
    /// Stored value dtype.
    pub dtype: FloatDtype,
}

/// A sparse graph over one axis (format.md §7; v0 has cell graphs only).
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GraphSchema {
    /// Graph name (format.md §2.1).
    pub name: String,
    /// The axis of both its rows and columns.
    pub axis: Axis,
    /// Stored edge weight dtype.
    pub dtype: FloatDtype,
    /// Stored edges.
    pub nnz: u64,
}

/// A modality of a store with several (format.md §2.2, §8, from 0.3): its name and how its
/// cells relate to the root's. Everything else about it is in its own `schema.json`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModalityEntry {
    /// Modality name (format.md §2.1); its store is `modalities/<name>/`.
    pub name: String,
    /// Whether its cells are exactly the root's, in the same order.
    pub same_cells: bool,
}

/// Everything a store holds, read without the matrix: the contents of `schema.json`
/// (format.md §8).
///
/// Serializes to `schema.json`'s keys in spec order; deserializing rejects unknown keys,
/// `null` for optional keys and wrong types, so any accepted text writes back exactly
/// (same formatter). The one exception: an empty `images` or `modalities` list is accepted and
/// not written back, as a store without them has no such key. Member lists keep their
/// order (writers sort them by name, except `modalities`, §8).
///
/// # Examples
/// ```
/// use cytoplex_core::{AtlasSchema, ColumnDtype, ColumnSchema, TableSchema, Tiling};
///
/// let schema = AtlasSchema {
///     n_cells: 2,
///     n_features: 3,
///     tiling: Tiling::default(),
///     cells: TableSchema { columns: vec![ColumnSchema::new("cell_id", ColumnDtype::String)] },
///     features: TableSchema { columns: vec![ColumnSchema::new("feature_id", ColumnDtype::String)] },
///     layers: vec![],
///     default_layer: None,
///     embeddings: vec![],
///     graphs: vec![],
///     images: vec![],
///     modalities: vec![],
/// };
/// let text = serde_json::to_string(&schema).unwrap();
/// assert!(text.starts_with(r#"{"n_cells":2,"n_features":3,"tiling":"#));
/// assert_eq!(serde_json::from_str::<AtlasSchema>(&text).unwrap(), schema);
/// ```
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AtlasSchema {
    /// Number of cells (matrix rows).
    pub n_cells: u64,
    /// Number of features (matrix columns).
    pub n_features: u64,
    /// Tile sizes, the same for every layer.
    pub tiling: Tiling,
    /// The cell table, one row per cell.
    pub cells: TableSchema,
    /// The feature table, one row per feature.
    pub features: TableSchema,
    /// The tiled sparse layers.
    pub layers: Vec<LayerSchema>,
    /// The layer names without one are read from when the store is opened, one of `layers`
    /// (issue 80); `None` if the store records none, and then not written.
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    pub default_layer: Option<String>,
    /// The dense embeddings.
    pub embeddings: Vec<EmbeddingSchema>,
    /// The sparse graphs.
    pub graphs: Vec<GraphSchema>,
    /// The tissue images, by library (issue 97); empty for a store without any, and then not
    /// written.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub images: Vec<ImageLibrarySchema>,
    /// The modalities of a store with several, in the store's order; empty for any other
    /// store, and then not written.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub modalities: Vec<ModalityEntry>,
}

/// The value of an optional key: `null` is refused, so accepted text writes back as read.
fn present<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<String>, D::Error> {
    String::deserialize(deserializer).map(Some)
}

impl AtlasSchema {
    /// The recorded default layer, if it is none of the layers: no store has such a schema
    /// (format.md §8).
    pub fn unknown_default_layer(&self) -> Option<&str> {
        let name = self.default_layer.as_deref()?;
        (!self.layers.iter().any(|layer| layer.name == name)).then_some(name)
    }

    /// The position and name of the first cell column marked `from_cells`, which no store
    /// has: the mark is for feature columns (format.md §8).
    pub fn marked_cell_column(&self) -> Option<(usize, &str)> {
        let mut columns = self.cells.columns.iter().enumerate();
        columns
            .find(|(_, column)| column.from_cells)
            .map(|(position, column)| (position, column.name.as_str()))
    }

    /// The names of the modalities, in the store's order.
    pub fn modality_names(&self) -> Vec<String> {
        (self.modalities.iter())
            .map(|entry| entry.name.clone())
            .collect()
    }

    /// What makes the image list one no store has (format.md §6.1), as a clause that starts
    /// with "it"; `None` for a good or empty list. The names become paths.
    pub fn images_problem(&self) -> Option<String> {
        images_problem(&self.images)
    }

    /// The bytes of all images as a reader gets them.
    pub fn image_bytes(&self) -> u64 {
        let images = self.images.iter().flat_map(|library| &library.images);
        images.fold(0, |sum, image| sum.saturating_add(image.bytes()))
    }

    /// What makes the modality list one no store has (format.md §2.2), as a clause that
    /// starts with "it"; `None` for a good or empty list. The names become paths.
    pub fn modalities_problem(&self) -> Option<String> {
        if self.modalities.is_empty() {
            return None;
        }
        if self.n_features != 0 || !self.layers.is_empty() {
            return Some(
                "it lists modalities, so it cannot have features or layers itself".to_owned(),
            );
        }
        for (position, entry) in self.modalities.iter().enumerate() {
            let name = &entry.name;
            if let Some(rule) = member_name_problem(name) {
                return Some(format!("it lists a modality named '{name}': {rule}"));
            }
            if self.modalities[..position]
                .iter()
                .any(|earlier| earlier.name.eq_ignore_ascii_case(name))
            {
                return Some(format!("it lists the modality '{name}' twice"));
            }
        }
        None
    }

    /// The error for a modality `name` that the store at `store` does not have: `CP-E132`
    /// listing those it has, or `CP-E109` if it has none.
    pub fn unknown_modality(&self, name: &str, store: &str) -> CytoplexError {
        if self.modalities.is_empty() {
            return CytoplexError::MissingMember {
                kind: "modality".to_owned(),
                name: name.to_owned(),
                store: store.to_owned(),
                suggestions: Box::default(),
            };
        }
        CytoplexError::UnknownModality {
            name: name.to_owned(),
            store: store.to_owned(),
            modalities: self.modality_names(),
        }
    }

    /// Check that the store at `store`, which has this schema, has a matrix of its own.
    ///
    /// # Errors
    /// `CP-E131` listing its modalities if it has any: each has its own matrix.
    pub fn check_one_matrix(&self, store: &str) -> Result<(), CytoplexError> {
        let Some(first) = self.modalities.first() else {
            return Ok(());
        };
        let folder = Path::new(store).join("modalities").join(&first.name);
        Err(CytoplexError::MultimodalStore {
            store: store.to_owned(),
            modalities: self.modality_names(),
            modality: first.name.clone(),
            folder: folder.display().to_string(),
        })
    }
}
