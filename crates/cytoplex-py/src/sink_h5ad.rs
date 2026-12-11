//! Private binding `cytoplex._cytoplex.sink_h5ad` (task 2.7).
//!
//! Does: turn the Python arguments into [`cytoplex_store::SinkH5adOptions`], run
//! [`cytoplex_store::sink_h5ad`] with the GIL released, and raise its coded error.
//! Does not: define the public surface: `sink_h5ad()` becomes a terminal of the lazy
//! plan (user decision, Nov 7, 2026): `Atlas.sink_h5ad` since 7.3; this one stays
//! private, for tests.

use std::path::PathBuf;

use cytoplex_store::SinkH5adOptions;
use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

use crate::errors::to_py_err;

/// Export the store at `store` as an `.h5ad` file at `target`.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (store, target, /, *, x_layer, overwrite))]
pub fn sink_h5ad(
    py: Python<'_>,
    store: PathBuf,
    target: PathBuf,
    x_layer: Option<String>,
    overwrite: bool,
) -> PyResult<()> {
    let options = SinkH5adOptions {
        x_layer,
        overwrite,
        ..SinkH5adOptions::default()
    };
    py.detach(|| cytoplex_store::sink_h5ad(&store, &target, &options))
        .map_err(|error| to_py_err(py, &error))
}
