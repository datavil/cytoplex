//! `Atlas.to_anndata` (task 7.8): a plan's output as an `anndata.AnnData`, the input
//! scanpy and cellestial (cytoplex's plotting library) read.
//!
//! Does: check `var_names` and the cell embedding names before reading anything, run
//! the plan into a temporary `.h5ad` (5.9's sink, 2.7's export) and hand it to
//! `cytoplex._anndata.read`, which reads it with anndata and applies scanpy's names: cell
//! embeddings as `X_<name>` in `obsm` (`spatial` as it is), and optionally a feature column
//! as `var_names`.
//! Does not: give `Atlas` any `obs`/`var` access (R4), keep the file after returning,
//! or write anything cytoplex's stores do not hold (of `uns` only the name of the layer in `X`).

use std::collections::BTreeMap;
use std::sync::Arc;

use cytoplex_core::{Axis, ColumnDtype};
use cytoplex_error::CytoplexError;
use cytoplex_plan::{Plan, Returned, Sink};
use pyo3::prelude::*;

use crate::errors::to_py_err;

/// Each cell embedding's `obsm` key, by embedding name.
type ObsmKeys = BTreeMap<String, String>;

/// The prefix scanpy gives the cell embeddings in `obsm` (`X_pca`, `X_umap`).
const OBSM_PREFIX: &str = "X_";

/// The embedding of tissue coordinates, which scanpy, squidpy and cellestial look for in
/// `obsm` without the prefix (issue 100).
const SPATIAL: &str = "spatial";

/// Run `plan` and return its output as an `anndata.AnnData` (see `Atlas.to_anndata`).
///
/// # Errors
/// `CP-E215` for a `var_names` that is not a text feature column, `CP-E103` when two cell
/// embeddings would get the same `obsm` key, those of the sink (`CP-E215`, `CP-E401`,
/// `CP-E502`, `CP-E601`, a `KeyboardInterrupt`), `CP-E110` if the temporary folder
/// cannot be created, and `ModuleNotFoundError` without anndata (checked first).
pub fn to_anndata<'py>(
    py: Python<'py>,
    plan: &Arc<Plan>,
    var_names: Option<&str>,
    memory_limit: Option<&Bound<'_, PyAny>>,
    threads: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    plan.check_no_modalities("to_anndata")
        .map_err(|error| to_py_err(py, &error))?;
    if let Some(column) = var_names {
        check_var_names(plan, column).map_err(|error| to_py_err(py, &error))?;
    }
    let obsm_keys = obsm_keys(plan);
    // Fail before running when anndata is missing (it is not a cytoplex dependency).
    py.import("anndata")?;
    let folder = temporary_folder(py, "to_anndata")?;
    let target = folder.path().join("atlas.h5ad");
    crate::materialize::sink_returning(
        py,
        "to_anndata",
        plan,
        Sink::H5ad {
            path: target.display().to_string(),
        },
        false.into(),
        memory_limit,
        threads,
        progress,
        Returned::AnnData.memory(plan),
    )?;
    // anndata reads the whole file into memory; the folder is deleted on return.
    py.import("cytoplex._anndata")?
        .call_method1("read", (target.display().to_string(), obsm_keys, var_names))
}

/// A new temporary folder for `function`'s `.h5ad`, deleted when dropped. `CP-E110` if it
/// cannot be created.
pub(crate) fn temporary_folder(py: Python<'_>, function: &str) -> PyResult<tempfile::TempDir> {
    tempfile::Builder::new()
        .prefix("cytoplex-anndata-")
        .tempdir()
        .map_err(|error| {
            let error = CytoplexError::StoreIo {
                operation: format!("create a temporary folder for {function}()"),
                path: std::env::temp_dir().display().to_string(),
                detail: error.to_string(),
            };
            to_py_err(py, &error)
        })
}

/// `CP-E215` unless `column` is a `String` or `Enum` column of the plan's feature table.
fn check_var_names(plan: &Plan, column: &str) -> Result<(), CytoplexError> {
    let text_columns: Vec<&str> = plan
        .schema()
        .features
        .columns
        .iter()
        .filter(|schema| matches!(schema.dtype, ColumnDtype::String | ColumnDtype::Enum { .. }))
        .map(|schema| schema.name.as_str())
        .collect();
    if text_columns.contains(&column) {
        return Ok(());
    }
    let problem = match plan
        .schema()
        .features
        .columns
        .iter()
        .find(|schema| schema.name == column)
    {
        Some(schema) => format!(
            "feature column '{column}' holds {}, not text",
            schema.dtype.name()
        ),
        None => format!("the plan's feature table has no column '{column}'"),
    };
    let accepted = text_columns
        .iter()
        .map(|name| format!("'{name}'"))
        .collect::<Vec<_>>()
        .join(", ");
    Err(CytoplexError::InvalidArgument {
        function: "to_anndata".to_owned(),
        parameter: "var_names".to_owned(),
        value: format!("'{column}'"),
        problem,
        accepted: format!("None or a text feature column: {accepted}"),
    })
}

/// The `obsm` key of every cell embedding the plan outputs: `X_<name>`, or the name itself
/// for [`SPATIAL`], when it already starts with `X_`, or when another embedding has that key
/// (`pca` next to `X_pca`, as a scanned `.h5ad` may hold; issue 57).
fn obsm_keys(plan: &Plan) -> ObsmKeys {
    let names: Vec<&str> = plan
        .schema()
        .embeddings
        .iter()
        .filter(|embedding| embedding.axis == Axis::Cells)
        .map(|embedding| embedding.name.as_str())
        .collect();
    names
        .iter()
        .map(|name| ((*name).to_owned(), obsm_key(name, &names)))
        .collect()
}

/// scanpy's `obsm` key for the cell embedding `name`, one of `names`.
fn obsm_key(name: &str, names: &[&str]) -> String {
    let key = format!("{OBSM_PREFIX}{name}");
    if name == SPATIAL || name.starts_with(OBSM_PREFIX) || names.contains(&key.as_str()) {
        name.to_owned()
    } else {
        key
    }
}

#[cfg(test)]
mod tests {
    use super::obsm_key;

    #[test]
    fn obsm_keys_take_scanpy_prefix_once() {
        assert_eq!(obsm_key("pca", &[]), "X_pca");
        assert_eq!(obsm_key("umap", &[]), "X_umap");
        assert_eq!(obsm_key("X_pca", &[]), "X_pca");
        assert_eq!(obsm_key("pca", &["X_pca", "pca"]), "pca");
        assert_eq!(obsm_key("spatial", &[]), "spatial");
        assert_eq!(obsm_key("spatial_2", &[]), "X_spatial_2");
        // Case matters, as in anndata's keys.
        assert_eq!(obsm_key("x_pca", &[]), "X_x_pca");
    }
}
