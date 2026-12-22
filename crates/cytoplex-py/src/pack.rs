//! Bindings of `cytoplex.pack` and `cytoplex.unpack` (issue 75).
//!
//! Does: run [`cytoplex_store::pack`] and [`cytoplex_store::unpack`] with the GIL released,
//! and raise their coded errors.
//! Does not: check paths or read anything itself; the docstrings and the public signatures
//! live in `python/cytoplex/_pack.py`.

use std::path::PathBuf;

use pyo3::prelude::*;
use pyo3_stub_gen::derive::*;

use crate::errors::to_py_err;

/// Write the store folder `source` as the one file `target`.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (source, target, /, *, overwrite))]
pub fn pack(py: Python<'_>, source: PathBuf, target: PathBuf, overwrite: bool) -> PyResult<()> {
    py.detach(|| cytoplex_store::pack(&source, &target, overwrite))
        .map_err(|error| to_py_err(py, &error))
}

/// Write the one-file store `source` as the folder `target`.
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (source, target, /, *, overwrite))]
pub fn unpack(py: Python<'_>, source: PathBuf, target: PathBuf, overwrite: bool) -> PyResult<()> {
    py.detach(|| cytoplex_store::unpack(&source, &target, overwrite))
        .map_err(|error| to_py_err(py, &error))
}
