//! Tissue images in a `concat` (format.md §6.1, issue 97).
//!
//! Does: gather the libraries of all sources under names that differ ([`join_images`]), and
//! keep the cell column [`LIBRARY_ID`] in step, which says on which library a cell lies: a
//! source with one library and no such column gets it, a source without images has nulls there.
//! A name that several sources have becomes `<library>-<key>` in each, with the key of the
//! source as the label column has it. With the label column itself named [`LIBRARY_ID`], as
//! squidpy's users name it, a library takes the key alone, which is what that column holds.
//! Does not: touch sources of which none has images, or read pixels.

use std::collections::{BTreeMap, HashSet};

use cytoplex_core::library_name_problem;
use cytoplex_error::CytoplexError;
use polars::prelude::{
    ChunkFull, ChunkFullNull, Column, DataFrame, DataType, IntoColumn, NamedFrom, PolarsError,
    Series, StringChunked,
};

use crate::concat::Source;
use crate::image_io::ImageLibrary;

/// The cell column that names the image library of each cell (format.md §6.1).
const LIBRARY_ID: &str = "library_id";

/// The images of all `sources`, labelled by `keys` in the column `label`, taken out of them.
///
/// # Errors
/// `CP-E104` if the names still repeat with the keys, or if `label` is [`LIBRARY_ID`] and a
/// source has several libraries or a key is no library name.
pub(crate) fn join_images(
    sources: &mut [Source<'_>],
    keys: &[String],
    label: &str,
) -> Result<Vec<ImageLibrary>, CytoplexError> {
    if sources.iter().all(|source| source.images.is_empty()) {
        return Ok(Vec::new());
    }
    let mut holders: BTreeMap<String, usize> = BTreeMap::new();
    for library in sources.iter().flat_map(|source| &source.images) {
        *holders.entry(library.name.clone()).or_default() += 1;
    }
    let mut taken: HashSet<String> = HashSet::new();
    let mut joined = Vec::new();
    for (source, key) in sources.iter_mut().zip(keys) {
        let mut renamed: BTreeMap<String, String> = BTreeMap::new();
        let mut libraries = std::mem::take(&mut source.images);
        if label == LIBRARY_ID {
            // The label column replaces the source's own, so it has to name the libraries.
            if libraries.len() > 1 {
                return Err(CytoplexError::InvalidParameter {
                    parameter: "label".to_owned(),
                    value: LIBRARY_ID.to_owned(),
                    accepted: format!(
                        "another name, as the source '{key}' has {} image libraries and \
                         '{LIBRARY_ID}' says which of them a cell lies on",
                        libraries.len()
                    ),
                });
            }
            for library in &mut libraries {
                library.name.clone_from(key);
            }
        }
        for library in &mut libraries {
            if label != LIBRARY_ID && holders[&library.name] > 1 {
                let name = format!("{}-{}", library.name, key.replace(['/', '\0'], "_"));
                renamed.insert(std::mem::replace(&mut library.name, name.clone()), name);
            }
            if !taken.insert(library.name.clone()) || library_name_problem(&library.name).is_some()
            {
                return Err(CytoplexError::InvalidParameter {
                    parameter: "keys".to_owned(),
                    value: format!("'{key}', which names an image library '{}'", library.name),
                    accepted: "keys that give each image library a name of its own, of at most \
                               256 bytes and without '/' or control characters"
                        .to_owned(),
                });
            }
        }
        let only = match &libraries[..] {
            [library] => Some(library.name.as_str()),
            _ => None,
        };
        name_libraries(&mut source.cells, &renamed, only).map_err(|error| {
            CytoplexError::StoreIo {
                operation: "combine tables".to_owned(),
                path: "concat".to_owned(),
                detail: error.to_string(),
            }
        })?;
        joined.extend(libraries);
    }
    Ok(joined)
}

/// Rename the libraries in the column [`LIBRARY_ID`] of `cells`, or add it: `only` for every
/// cell, or nulls.
fn name_libraries(
    cells: &mut DataFrame,
    renamed: &BTreeMap<String, String>,
    only: Option<&str>,
) -> Result<(), PolarsError> {
    let Ok(column) = cells.column(LIBRARY_ID) else {
        let names = match only {
            Some(only) => StringChunked::full(LIBRARY_ID.into(), only, cells.height()),
            None => StringChunked::full_null(LIBRARY_ID.into(), cells.height()),
        };
        cells.with_column(names.into_column())?;
        return Ok(());
    };
    let is_text = matches!(
        column.dtype(),
        DataType::String | DataType::Enum(..) | DataType::Categorical(..)
    );
    if is_text && renamed.is_empty() {
        return Ok(());
    }
    // As text, which goes together with the names of the other sources.
    let text = column.cast(&DataType::String)?;
    let names: Vec<Option<&str>> = (text.str()?.iter())
        .map(|name| name.map(|name| renamed.get(name).map_or(name, String::as_str)))
        .collect();
    let names = Series::new(LIBRARY_ID.into(), names);
    cells.with_column(Column::from(names))?;
    Ok(())
}
