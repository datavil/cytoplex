//! Binding of `cytoplex.convert` (task 2.6).
//!
//! Does: turn the Python arguments into [`cytoplex_store::ConvertOptions`], run
//! [`cytoplex_store::convert`] with the GIL released, and raise its coded error.
//! Does not: check paths or read anything itself; the docstring and the public
//! signature live in `python/cytoplex/_convert.py`.

use std::path::PathBuf;

use cytoplex_store::{ConvertOptions, OnDuplicateIds, StoreLayout};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

use crate::errors::to_py_err;

/// Import `source` into a new cytoplex store at `target`.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (source, target, /, *, layer, raw_layer, on_duplicate_ids, symbol, layout, overwrite))]
#[allow(clippy::too_many_arguments)]
pub fn convert(
    py: Python<'_>,
    source: PathBuf,
    target: PathBuf,
    layer: Option<String>,
    raw_layer: Option<String>,
    on_duplicate_ids: &str,
    symbol: Option<String>,
    layout: &str,
    overwrite: bool,
) -> PyResult<()> {
    let options = options(
        py,
        layer,
        raw_layer,
        on_duplicate_ids,
        symbol,
        layout,
        overwrite,
    )?;
    py.detach(|| cytoplex_store::convert(&source, &target, &options))
        .map_err(|error| to_py_err(py, &error))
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
