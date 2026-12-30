//! `cytoplex.from_anndata` (issue 24): an `anndata.AnnData` in memory, written to a new
//! store.
//!
//! Does: check the arguments, have `cytoplex._anndata.write` write the object to a temporary
//! `.h5ad`, import that with [`cytoplex_store::convert`] and scan the store.
//! Does not: read the object's arrays itself (the store is written from the file), or keep
//! the file: its folder is deleted on return, on an error and on Ctrl-C.

use std::path::PathBuf;

use cytoplex_error::CytoplexError;
use cytoplex_store::{ConvertOptions, check_target};
use pyo3::exceptions::PyOSError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use pyo3_stub_gen::derive::*;

use crate::atlas::{Atlas, scan_store, wrong_type};
use crate::errors::to_py_err;
use crate::to_anndata::temporary_folder;

/// What the store records as the path of its source, and errors about the content name: the
/// temporary file is gone.
const RECORDED_PATH: &str = "<AnnData>";

/// Write an ``AnnData`` that is in memory to a new cytoplex store, and scan it.
///
/// The store holds what ``adata.write_h5ad(path)`` followed by ``convert(path, target)``
/// gives: ``X``, ``layers``, ``obs`` and ``var``, the arrays of ``obsm`` and ``varm`` as
/// embeddings, ``obsp`` as graphs, and ``raw.X`` with ``raw_layer``. What a store cannot hold,
/// such as a table in ``obsm`` or all of ``varp``, is left out and named in one
/// ``UserWarning``, as by ``convert``. Of ``uns`` the tissue images and scale factors in
/// ``uns["spatial"]`` and the name of ``X`` are imported. For
/// a file on disk use ``convert``, or ``scan`` it in place.
///
/// ``obs_names`` and ``var_names`` are the IDs, unless ``obs`` has a text column ``cell_id``
/// or ``var`` one named ``feature_id``: that column holds them then, as in the result of
/// ``Atlas.to_anndata(var_names="symbol")``. An index with a name of its own is then kept
/// as a column.
///
/// Parameters
/// ----------
/// adata : anndata.AnnData
///     The object to import. It is not changed.
/// target : str or os.PathLike[str]
///     Path of the new store. Required: an atlas always reads from a store
///     on disk.
/// layer : str, optional
///     Layer name of ``X``. Default: the name ``Atlas.to_anndata`` recorded in
///     ``uns["cytoplex_x_layer"]``, else ``"counts"``. The record is of the export: after
///     changing ``X``, name what it holds now. The object's ``layers`` keep their own names.
/// raw_layer : str, optional
///     Layer name of ``adata.raw.X``, which is the counts when ``X`` is normalized, as in
///     ``layer="lognorm", raw_layer="counts"``. ``raw`` must have the features of ``X`` in
///     the same order. Default: ``raw`` is not imported.
/// on_duplicate_ids : {"error", "suffix"}, default="error"
///     Repeated cell or feature IDs (``obs_names``, ``var_names``): ``"error"`` refuses the
///     object; ``"suffix"`` appends ``-1``, ``-2``, ... to later occurrences, as
///     ``AnnData.obs_names_make_unique`` does.
/// symbol : str, optional
///     The feature column (``var``) that holds the gene symbols, such as ``"feature_name"``
///     in CELLxGENE files. A copy of it becomes the ``symbol`` column, which
///     ``by="symbol"`` reads. Default: the object's own ``symbol`` column, if any.
/// layout : {"file", "folder"}, default="file"
///     ``"file"`` writes one ``.cpx`` file, which can be copied, sent and uploaded like
///     any file; ``"folder"`` a ``.cpx`` folder with the same content. ``scan`` reads both;
///     ``pack`` and ``unpack`` turn one into the other.
/// overwrite : bool, default=False
///     Replace an existing cytoplex store at ``target``, in either layout, once the new one is
///     complete.
///     Anything other than a cytoplex store is never replaced.
///
/// Returns
/// -------
/// Atlas
///     ``scan(target)``: a new plan on the store. The values were copied to disk, so later
///     changes to ``adata`` do not reach it.
///
/// Raises
/// ------
/// ExpressionError
///     ``CP-E205``: ``adata`` is not an ``AnnData`` (a path goes to ``convert``).
/// DuplicateIdError
///     ``CP-E101``: repeated IDs with ``on_duplicate_ids="error"``.
/// InputFileError
///     ``CP-E120``: an encoding or dtype that cannot be imported, or a
///     ``raw_layer`` for an object whose ``raw`` is missing or has other features than
///     ``X``;
///     ``CP-E121``: invalid
///     values, such as a negative count in an integer matrix.
/// StoreInputError
///     ``CP-E102``/``CP-E103`` for a bad layer name (an object that already has a
///     layer with the name of ``X``, such as ``counts``, needs another ``layer``, such as
///     ``layer="X"``), ``CP-E104`` for a
///     bad ``on_duplicate_ids`` or ``layout``, ``CP-E111``/``CP-E112`` for null IDs or bad columns (a
///     ``symbol`` that is missing, not text, or beside a ``symbol`` column too),
///     ``CP-E118`` if ``target`` exists and may not be replaced (checked first).
/// StoreIOError
///     ``CP-E110``: the temporary file or the store cannot be written.
/// ModuleNotFoundError
///     anndata is not installed (``pip install "cytoplex[plot]"``).
/// Exception
///     What ``AnnData.write_h5ad`` raises for an object it cannot write, such as a column
///     of mixed types, unchanged.
///
/// Notes
/// -----
/// The object first goes to a temporary ``.h5ad`` file, uncompressed, so the call needs
/// disk space for one more copy in the system's temporary folder (``TMPDIR`` chooses
/// another). The file is deleted when the call ends, also on an error or Ctrl-C. An error
/// about the content names the object and its member, as in ``<AnnData>:/obs/batch``.
///
/// An object backed by a file (``read_h5ad(path, backed="r")``) is read into memory
/// first; ``convert(path, target)`` streams it instead.
///
/// Examples
/// --------
/// >>> import tempfile
/// >>> from pathlib import Path
/// >>> import anndata, numpy, pandas
/// >>> adata = anndata.AnnData(
/// ...     numpy.array([[5, 0, 1], [0, 7, 0]]),
/// ...     obs=pandas.DataFrame(index=["AAAC-1", "AAAG-1"]),
/// ...     var=pandas.DataFrame(index=["CD3E", "CD4", "MS4A1"]),
/// ... )
/// >>> atlas = from_anndata(adata, Path(tempfile.mkdtemp()) / "pbmc.cpx")
/// >>> print(atlas)
/// SCAN "..." (2 cells x 3 features)
/// >>> atlas.pull("counts:CD4").to_list()
/// [0, 7]
#[gen_stub_pyfunction]
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (adata, target, *, layer=None, raw_layer=None, on_duplicate_ids="error", symbol=None, layout="file", overwrite=false))]
pub fn from_anndata(
    py: Python<'_>,
    #[gen_stub(override_type(type_repr = "anndata.AnnData", imports = ("anndata",)))] adata: &Bound<
        '_,
        PyAny,
    >,
    target: PathBuf,
    layer: Option<String>,
    raw_layer: Option<String>,
    #[gen_stub(override_type(type_repr = "typing.Literal['error', 'suffix']", imports = ("typing",)))]
    on_duplicate_ids: &str,
    symbol: Option<String>,
    #[gen_stub(override_type(type_repr = "typing.Literal['file', 'folder']", imports = ("typing",)))]
    layout: &str,
    overwrite: bool,
) -> PyResult<Atlas> {
    if !adata.is_instance(&py.import("anndata")?.getattr("AnnData")?)? {
        let error = wrong_type("from_anndata", "an anndata.AnnData", adata);
        return Err(to_py_err(py, &error));
    }
    let with_raw = raw_layer.is_some();
    let options = ConvertOptions {
        recorded_path: Some(RECORDED_PATH.to_owned()),
        ..crate::convert::options(
            py,
            layer,
            raw_layer,
            on_duplicate_ids,
            symbol,
            layout,
            overwrite,
        )?
    };
    // Before the temporary copy is written; the importer checks again.
    check_target(&target, overwrite).map_err(|error| to_py_err(py, &error))?;

    let folder = temporary_folder(py, "from_anndata")?;
    let source = folder.path().join("adata.h5ad");
    let arguments = PyDict::new(py);
    if with_raw {
        arguments.set_item("raw", true)?;
    }
    let written = py
        .import("cytoplex._anndata")?
        .call_method(
            "write",
            (adata, source.display().to_string()),
            Some(&arguments),
        )
        .map_err(|error| {
            if !error.is_instance_of::<PyOSError>(py) {
                return error;
            }
            let coded = CytoplexError::StoreIo {
                operation: "write the temporary file of from_anndata()".to_owned(),
                path: source.display().to_string(),
                detail: error.value(py).to_string(),
            };
            to_py_err(py, &coded)
        })?;
    let mut left_out: Vec<String> = written.extract()?;
    left_out.extend(
        py.detach(|| cytoplex_store::convert(&source, &target, &options))
            .map_err(|error| to_py_err(py, &error))?,
    );
    // Deleted before the scan, so no copy is left while the caller works with the atlas.
    drop(folder);
    crate::convert::warn_left_out(py, RECORDED_PATH, &left_out, 1)?;
    scan_store(py, target)
}
