//! Binding of `cytoplex.convert` (task 2.6).
//!
//! Does: turn the Python arguments into [`cytoplex_store::ConvertOptions`], run
//! [`cytoplex_store::convert`] with the GIL released, and raise its coded error or a
//! warning naming what was left out.
//! Does not: check paths or read anything itself; the docstring and the public
//! signature live in `python/cytoplex/_convert.py`.

use std::ffi::CString;
use std::path::PathBuf;

use cytoplex_store::{ConvertOptions, OnDuplicateIds, StoreLayout};
use pyo3::exceptions::PyUserWarning;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

use crate::errors::to_py_err;

/// Import `source` into a new cytoplex store at `target`.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (source, target, /, *, layer, raw_layer, on_duplicate_ids, symbol, modalities, layout, overwrite))]
#[allow(clippy::too_many_arguments)]
pub fn convert(
    py: Python<'_>,
    source: PathBuf,
    target: PathBuf,
    layer: Option<String>,
    raw_layer: Option<String>,
    on_duplicate_ids: &str,
    symbol: Option<String>,
    modalities: Option<Vec<(String, String)>>,
    layout: &str,
    overwrite: bool,
) -> PyResult<()> {
    let options = ConvertOptions {
        modalities,
        ..options(
            py,
            layer,
            raw_layer,
            on_duplicate_ids,
            symbol,
            layout,
            overwrite,
        )?
    };
    let left_out = py
        .detach(|| cytoplex_store::convert(&source, &target, &options))
        .map_err(|error| to_py_err(py, &error))?;
    // Two levels: the caller of the Python function `convert`.
    warn_left_out(py, &source.display().to_string(), &left_out, 2)
}

/// Raise one `UserWarning` that names the members of the AnnData `source` a store cannot
/// hold (issue 57), if there are any, `level` Python frames up.
pub(crate) fn warn_left_out(
    py: Python<'_>,
    source: &str,
    left_out: &[String],
    level: i32,
) -> PyResult<()> {
    if left_out.is_empty() {
        return Ok(());
    }
    let message = format!(
        "not imported from '{source}', as an atlas cannot hold them: {}",
        left_out.join(", ")
    );
    let message = CString::new(message.replace('\0', " ")).unwrap_or_default();
    PyErr::warn(py, &py.get_type::<PyUserWarning>(), &message, level)
}

/// The importer's options for the Python arguments (`CP-E104` for a bad
/// `on_duplicate_ids` or `layout`), shared with `from_anndata`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn options(
    py: Python<'_>,
    layer: Option<String>,
    raw_layer: Option<String>,
    on_duplicate_ids: &str,
    symbol: Option<String>,
    layout: &str,
    overwrite: bool,
) -> PyResult<ConvertOptions> {
    let on_duplicate_ids =
        OnDuplicateIds::parse(on_duplicate_ids).map_err(|error| to_py_err(py, &error))?;
    let layout = StoreLayout::parse(layout).map_err(|error| to_py_err(py, &error))?;
    Ok(ConvertOptions {
        layout,
        layer,
        raw_layer,
        on_duplicate_ids,
        symbol,
        overwrite,
        ..ConvertOptions::default()
    })
}
