//! Binding of `cytoplex.concat` (task 2.9).
//!
//! Does: turn the Python arguments into [`cytoplex_store::ConcatOptions`], run
//! [`cytoplex_store::concat`] with the GIL released, and raise its coded error.
//! Does not: check paths or read anything itself; the docstring and the public
//! signature live in `python/cytoplex/_concat.py`.

use std::path::PathBuf;

use cytoplex_store::{ConcatOptions, ConvertOptions, Join, OnDuplicateIds, StoreLayout};
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

use crate::errors::to_py_err;

/// Combine `sources` into a new cytoplex store at `target`.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (sources, target, /, *, label, keys, join, layer, on_duplicate_ids, symbol, layout, overwrite))]
#[allow(clippy::too_many_arguments)]
pub fn concat(
    py: Python<'_>,
    sources: Vec<PathBuf>,
    target: PathBuf,
    label: String,
    keys: Option<Vec<String>>,
    join: &str,
    layer: Option<String>,
    on_duplicate_ids: &str,
    symbol: Option<String>,
    layout: &str,
    overwrite: bool,
) -> PyResult<()> {
    let join = Join::parse(join).map_err(|error| to_py_err(py, &error))?;
    let on_duplicate_ids =
        OnDuplicateIds::parse(on_duplicate_ids).map_err(|error| to_py_err(py, &error))?;
    let layout = StoreLayout::parse(layout).map_err(|error| to_py_err(py, &error))?;
    let options = ConcatOptions {
        label,
        keys,
        join,
        on_duplicate_ids,
        overwrite,
        convert: ConvertOptions {
            layer,
            on_duplicate_ids,
            symbol,
            layout,
            ..ConvertOptions::default()
        },
    };
    py.detach(|| cytoplex_store::concat(&sources, &target, &options))
        .map_err(|error| to_py_err(py, &error))
}
