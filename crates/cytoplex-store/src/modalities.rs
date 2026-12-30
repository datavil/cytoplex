//! Open a store with several modalities (format.md §2.2): equal modalities under
//! `modalities/<name>/`, each a complete store, and joint data at the root.
//!
//! Does: [`MultimodalStore::open`] checks the root and every modality it lists against
//! format.md §2.2 (`format_version`s that go together, one cell block size, no modality in a modality, a
//! complete store at each name) from their JSON files alone, and
//! [`MultimodalStore::cell_rows`] matches a modality's cells to the root's by `cell_id`.
//! [`join_ids`] gives the root's cell order.
//! Does not: read matrices, tables, embeddings or graphs. A modality is a store, so every
//! reader of this crate takes [`StoredModality::path`]; the root's joint members are read
//! with [`read_embedding`](crate::read_embedding), [`read_graph`](crate::read_graph) and
//! [`read_table`](crate::read_table) at the root's path. It is written by `StoreWriter`.

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};

use cytoplex_core::AtlasSchema;
use cytoplex_error::CytoplexError;

use crate::names::validate_member_name;
use crate::store_schema::read_atlas_schema;
use crate::store_storage::{StorePlace, StoreStorage};
use crate::store_version::{
    FORMAT_VERSION, FORMAT_VERSION_0_1, FORMAT_VERSION_0_2, FORMAT_VERSION_0_4,
    check_format_version,
};
use crate::table_axis::TableAxis;
use crate::table_io::read_ids;

/// The group that holds the modalities (format.md §2).
pub(crate) const MODALITIES: &str = "modalities";

/// The member kind of a modality in errors.
pub(crate) const MODALITY_KIND: &str = "modality";

/// The path of modality `name` in the store at `store`, a store of its own.
pub fn modality_path(store: &Path, name: &str) -> PathBuf {
    store.join(MODALITIES).join(name)
}

/// Check `names` as those of the modalities of one store, before anything is written.
///
/// # Errors
/// `CP-E102` for a name that breaks format.md §2.1, `CP-E103` for two that differ in case only.
pub fn check_modality_names(names: &[String]) -> Result<(), CytoplexError> {
    for (at, name) in names.iter().enumerate() {
        validate_member_name(MODALITY_KIND, name)?;
        let before = names[..at].iter();
        if let Some(existing) = before
            .into_iter()
            .find(|other| other.eq_ignore_ascii_case(name))
        {
            return Err(CytoplexError::MemberExists {
                kind: MODALITY_KIND.to_owned(),
                name: name.clone(),
                existing: existing.clone(),
            });
        }
    }
    Ok(())
}

/// One modality of an open store.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StoredModality {
    /// Its name (format.md §2.1).
    pub name: String,
    /// Its folder, a complete store that every reader of this crate opens; in a one-file store
    /// a path inside the file, which they open too.
    pub path: PathBuf,
    /// Whether its cells are exactly the root's, in the same order (format.md §8).
    pub same_cells: bool,
    /// Its own `schema.json`.
    pub schema: AtlasSchema,
}

/// A store and its modalities, checked but with no table or matrix read. An ordinary store
/// has none.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultimodalStore {
    path: PathBuf,
    schema: AtlasSchema,
    modalities: Vec<StoredModality>,
}

impl MultimodalStore {
    /// Open the local store at `store` and check every modality it lists.
    ///
    /// Folders in `modalities/` that the root's `schema.json` does not list are ignored
    /// (format.md §2).
    ///
    /// # Errors
    /// - `CP-E116`, `CP-E115` if `store` is not a cytoplex store of a supported version.
    /// - `CP-E122` if its `schema.json` is invalid, or a modality breaks format.md §2.2: it
    ///   is missing or incomplete, has a `format_version` the root's does not allow or another
    ///   cell block size than the root, has modalities itself, or its cell count does not fit the root's.
    /// - `CP-E110` if a file cannot be read.
    pub fn open(store: &Path) -> Result<Self, CytoplexError> {
        let version = store_version(store)?;
        let schema = read_atlas_schema(store)?;
        let corrupt = |problem: String| CytoplexError::CorruptSchema {
            store: store.display().to_string(),
            problem,
        };
        if !schema.modalities.is_empty()
            && [FORMAT_VERSION_0_1, FORMAT_VERSION_0_2].contains(&version.as_str())
        {
            return Err(corrupt(format!(
                "it lists modalities, which format_version {version} does not have"
            )));
        }
        let mut modalities = Vec::with_capacity(schema.modalities.len());
        for entry in &schema.modalities {
            let name = &entry.name;
            let path = modality_path(store, name);
            let found = match store_version(&path) {
                Ok(found) => found,
                Err(CytoplexError::NotAStore { problem, .. }) => {
                    return Err(corrupt(format!(
                        "its modality '{name}' is missing or incomplete ({problem})"
                    )));
                }
                Err(CytoplexError::UnsupportedFormatVersion { found, .. }) => found,
                Err(error) => return Err(error),
            };
            // A root is 0.4 as soon as one of its modalities holds images (format.md §11).
            let fits =
                found == version || (version == FORMAT_VERSION_0_4 && found == FORMAT_VERSION);
            if !fits {
                return Err(corrupt(format!(
                    "its modality '{name}' has format_version '{found}', not the root's '{version}'"
                )));
            }
            let modality = read_atlas_schema(&path)?;
            if !modality.modalities.is_empty() {
                return Err(corrupt(format!(
                    "its modality '{name}' lists modalities itself"
                )));
            }
            let (own, root) = (
                modality.tiling.cell_block_size,
                schema.tiling.cell_block_size,
            );
            if own != root {
                return Err(corrupt(format!(
                    "its modality '{name}' has cell_block_size {own}, not the root's {root}"
                )));
            }
            if modality.n_cells > schema.n_cells
                || (entry.same_cells && modality.n_cells != schema.n_cells)
            {
                return Err(corrupt(format!(
                    "its modality '{name}' (same_cells {}) has {} cells, but the root has {}",
                    entry.same_cells, modality.n_cells, schema.n_cells
                )));
            }
            modalities.push(StoredModality {
                name: name.clone(),
                path,
                same_cells: entry.same_cells,
                schema: modality,
            });
        }
        Ok(Self {
            path: store.to_path_buf(),
            schema,
            modalities,
        })
    }

    /// The root's `schema.json`: the joint cell table, embeddings and graphs.
    pub fn schema(&self) -> &AtlasSchema {
        &self.schema
    }

    /// The modalities, in the order the store lists them.
    pub fn modalities(&self) -> &[StoredModality] {
        &self.modalities
    }

    /// The modality `name`.
    ///
    /// # Errors
    /// `CP-E132` if the store has no modality named `name` (case-sensitive); `CP-E109` if it
    /// has none at all.
    pub fn modality(&self, name: &str) -> Result<&StoredModality, CytoplexError> {
        self.modalities
            .iter()
            .find(|modality| modality.name == name)
            .ok_or_else(|| {
                self.schema
                    .unknown_modality(name, &self.path.display().to_string())
            })
    }

    /// The root row of every cell of modality `name`, in the modality's cell order, matched
    /// by `cell_id` (format.md §2.2). Reads both ID columns, also for `same_cells`, which
    /// it checks.
    ///
    /// # Errors
    /// - Those of [`MultimodalStore::modality`].
    /// - `CP-E122` if a cell of the modality is not in the root's cell table, or
    ///   `same_cells` is true and the cells or their order differ.
    /// - `CP-E113`, `CP-E101` or `CP-E110` if an ID column cannot be read.
    pub fn cell_rows(&self, name: &str) -> Result<Vec<u64>, CytoplexError> {
        let modality = self.modality(name)?;
        let root = read_ids(&self.path, TableAxis::Cells, self.schema.n_cells)?;
        let cells = read_ids(&modality.path, TableAxis::Cells, modality.schema.n_cells)?;
        let corrupt = |problem: String| CytoplexError::CorruptSchema {
            store: self.path.display().to_string(),
            problem,
        };
        if modality.same_cells {
            if root != cells {
                return Err(corrupt(format!(
                    "its modality '{name}' has same_cells true, but its cells are not the \
                     root's in the same order"
                )));
            }
            return Ok((0..self.schema.n_cells).collect());
        }
        match_rows(&root, &cells, |cell| {
            corrupt(format!(
                "its modality '{name}' has cell '{cell}', which the root's cell table lacks"
            ))
        })
    }
}

/// The `format_version` of the local store at `store`, checked as [`check_format_version`].
fn store_version(store: &Path) -> Result<String, CytoplexError> {
    let store_text = store.display().to_string();
    if matches!(StorePlace::of(store), StorePlace::Folder(folder) if !folder.is_dir()) {
        return Err(CytoplexError::NotAStore {
            store: store_text,
            problem: "no such folder".to_owned(),
        });
    }
    let storage = StoreStorage::open(store)?;
    check_format_version(&storage, &store_text)
}

/// The row of `root` that holds each ID of `cells`.
///
/// # Errors
/// `lacks` of the first ID that `root` lacks.
pub(crate) fn match_rows(
    root: &[String],
    cells: &[String],
    lacks: impl Fn(&str) -> CytoplexError,
) -> Result<Vec<u64>, CytoplexError> {
    let rows: HashMap<&str, u64> = root.iter().map(String::as_str).zip(0..).collect();
    cells
        .iter()
        .map(|cell| rows.get(cell.as_str()).copied().ok_or_else(|| lacks(cell)))
        .collect()
}

/// The IDs of `modalities` joined in the root's order (format.md §2.2): the first one's
/// cells, then the cells each later one adds.
pub(crate) fn join_ids(modalities: Vec<Vec<String>>) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut joined = Vec::new();
    for id in modalities.into_iter().flatten() {
        if seen.insert(id.clone()) {
            joined.push(id);
        }
    }
    joined
}
