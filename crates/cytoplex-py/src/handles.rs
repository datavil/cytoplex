//! The Python handles `Table`, `Matrix`, `Embedding`, `Graph` and `Modality` (task 3.6).
//!
//! Does: wrap the cytoplex-plan handles in frozen pyclasses with no constructor, no setter
//! and no method that mutates (R2); convert `names()`, `schema()` (the handle's part of
//! `schema.json`, format.md §8, as new dicts and lists) and `estimate()` to Python; give
//! each handle its fixed `to_*` terminals (task 7.3): they run the plan into a store
//! (`materialize.rs`; a bare scan is read in place), read the member and hand it over
//! as a new Polars, NumPy or SciPy object (`handoff.rs`), or a PyTorch tensor through
//! DLPack (task 9.5). An `Embedding`, dense by nature, also speaks the DLPack protocol
//! (`__dlpack__`, `__dlpack_device__`), a terminal for `torch.from_dlpack` and
//! `numpy.from_dlpack`. Every handle keeps the temporary store of a `collect()`ed
//! `Atlas` alive (7.2 Open (4)).
//! Does not: read data outside the terminals, or expose `__getitem__`,
//! `.X`, `obs`, `var` (R4), or `__array__` or `__dlpack__` on a `Matrix` (no implicit
//! dense array, R8: its dense output takes `max_bytes`).

use std::sync::Arc;

use cytoplex_core::{
    Axis, CellExpr, ColumnDtype, ColumnSchema, EmbeddingSchema, FeatureExpr, FloatDtype,
    GraphSchema, LayerDtype, LayerSchema, ModalitySchema, TableSchema,
};
use cytoplex_error::CytoplexError;
use cytoplex_plan::{Estimate, Member, Plan, Returned};
use cytoplex_store::{CsrMatrix, FloatValues, TableAxis};
use polars::prelude::{DataFrame, IntoColumn, NamedFrom, Series};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};
use pyo3_stub_gen::derive::*;

use crate::atlas::wrong_type;
use crate::batches::MatrixBatches;
use crate::data_access::{self, RunArgs};
use crate::errors::to_py_err;
use crate::handoff;
use crate::lazy_table;
use crate::materialize::{Materialized, materialize};
use crate::shuffled_batches::{Shuffle, ShuffledBatches};
use crate::terminal;

/// The temporary store of a `collect()`ed `Atlas`, shared by the handles taken from it.
type Collected = Option<Arc<tempfile::TempDir>>;

/// `to_shuffled_batches`' default `mix_blocks` (issue #36: measured in performance.md).
const DEFAULT_MIX_BLOCKS: u64 = 16;

/// The store holding the members `reads` of `plan`'s output (task 5.19), for the
/// terminal `method`, with the shared run arguments and what it returns.
#[allow(clippy::too_many_arguments)]
fn run(
    py: Python<'_>,
    method: &str,
    plan: &Arc<Plan>,
    reads: Vec<Member>,
    collected: &Collected,
    memory_limit: Option<&Bound<'_, PyAny>>,
    threads: Option<&Bound<'_, PyAny>>,
    progress: Option<&Bound<'_, PyAny>>,
    returned: &Returned,
) -> PyResult<Materialized> {
    materialize(
        py,
        method,
        plan,
        reads,
        collected.as_ref(),
        memory_limit,
        threads,
        progress,
        returned.memory(plan),
    )
}

fn axis_name(axis: Axis) -> &'static str {
    match axis {
        Axis::Cells => "cells",
        Axis::Features => "features",
    }
}

pub(crate) fn layer_dtype_name(dtype: LayerDtype) -> &'static str {
    match dtype {
        LayerDtype::Float32 => "float32",
        LayerDtype::Uint32 => "uint32",
    }
}

fn float_dtype_name(dtype: FloatDtype) -> &'static str {
    match dtype {
        FloatDtype::Float32 => "float32",
        FloatDtype::Float64 => "float64",
    }
}

/// A `columns` entry of `schema.json` (format.md §8), as a new dict.
fn column_dict<'py>(py: Python<'py>, column: &ColumnSchema) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("name", &column.name)?;
    dict.set_item("dtype", column.dtype.name())?;
    if let ColumnDtype::Enum {
        n_categories,
        ordered,
    } = column.dtype
    {
        // Labels of the plan have no number of categories before it runs.
        if let Some(n_categories) = n_categories {
            dict.set_item("n_categories", n_categories)?;
        }
        dict.set_item("ordered", ordered)?;
    }
    if let Some(lineage) = &column.lineage {
        let entry = PyDict::new(py);
        entry.set_item("layer", &lineage.layer)?;
        entry.set_item("node", &lineage.node)?;
        dict.set_item("lineage", entry)?;
    }
    Ok(dict)
}

/// A `cells` or `features` entry of `schema.json`, as a new dict.
fn table_dict<'py>(py: Python<'py>, table: &TableSchema) -> PyResult<Bound<'py, PyDict>> {
    let columns = PyList::empty(py);
    for column in &table.columns {
        columns.append(column_dict(py, column)?)?;
    }
    let dict = PyDict::new(py);
    dict.set_item("columns", columns)?;
    Ok(dict)
}

/// A `layers` entry of `schema.json`, as a new dict.
fn layer_dict<'py>(py: Python<'py>, layer: &LayerSchema) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("name", &layer.name)?;
    dict.set_item("dtype", layer_dtype_name(layer.dtype))?;
    dict.set_item("nnz", layer.nnz)?;
    Ok(dict)
}

/// An `embeddings` entry of `schema.json`, as a new dict.
fn embedding_dict<'py>(
    py: Python<'py>,
    embedding: &EmbeddingSchema,
) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("name", &embedding.name)?;
    dict.set_item("axis", axis_name(embedding.axis))?;
    dict.set_item("width", embedding.width)?;
    dict.set_item("dtype", float_dtype_name(embedding.dtype))?;
    Ok(dict)
}

/// A `graphs` entry of `schema.json`, as a new dict.
fn graph_dict<'py>(py: Python<'py>, graph: &GraphSchema) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("name", &graph.name)?;
    dict.set_item("axis", axis_name(graph.axis))?;
    dict.set_item("dtype", float_dtype_name(graph.dtype))?;
    dict.set_item("nnz", graph.nnz)?;
    Ok(dict)
}

/// A modality's schema (provisional, task 3.1), as a new dict.
fn modality_dict<'py>(py: Python<'py>, modality: &ModalitySchema) -> PyResult<Bound<'py, PyDict>> {
    let layers = PyList::empty(py);
    for layer in &modality.layers {
        layers.append(layer_dict(py, layer)?)?;
    }
    let dict = PyDict::new(py);
    dict.set_item("name", &modality.name)?;
    dict.set_item("n_features", modality.n_features)?;
    dict.set_item("features", table_dict(py, &modality.features)?)?;
    dict.set_item("layers", layers)?;
    Ok(dict)
}

/// The output schema of `plan` as a new dict shaped like `schema.json` (format.md §8),
/// for `Atlas.schema()` (task 8.3): `n_cells` and `n_features` are `None` when only
/// running the plan can tell them (after a filter on that axis); the members are as
/// the handles' `schema()` gives them (an `nnz` is then an upper bound). Also the plan's
/// `default_layer` (issue 48), `None` where `schema.json` leaves the key out.
pub fn atlas_schema_dict<'py>(py: Python<'py>, plan: &Plan) -> PyResult<Bound<'py, PyDict>> {
    let output = plan.output_schema();
    let schema = output.atlas();
    let tiling = PyDict::new(py);
    tiling.set_item("cell_block_size", schema.tiling.cell_block_size)?;
    tiling.set_item("feature_block_size", schema.tiling.feature_block_size)?;
    let layers = PyList::empty(py);
    for layer in &schema.layers {
        layers.append(layer_dict(py, layer)?)?;
    }
    let embeddings = PyList::empty(py);
    for embedding in &schema.embeddings {
        embeddings.append(embedding_dict(py, embedding)?)?;
    }
    let graphs = PyList::empty(py);
    for graph in &schema.graphs {
        graphs.append(graph_dict(py, graph)?)?;
    }
    let dict = PyDict::new(py);
    dict.set_item("n_cells", output.n_cells())?;
    dict.set_item("n_features", output.n_features())?;
    dict.set_item("tiling", tiling)?;
    dict.set_item("default_layer", plan.default_layer())?;
    dict.set_item("cells", table_dict(py, &schema.cells)?)?;
    dict.set_item("features", table_dict(py, &schema.features)?)?;
    dict.set_item("layers", layers)?;
    dict.set_item("embeddings", embeddings)?;
    dict.set_item("graphs", graphs)?;
    // A plan reads one modality, so it lists none (the store reader refuses a root).
    dict.set_item("modalities", PyList::empty(py))?;
    Ok(dict)
}

/// An [`Estimate`] as a new dict (`None` for what is not known).
fn estimate_dict<'py>(py: Python<'py>, estimate: Estimate) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    dict.set_item("n_rows", estimate.n_rows)?;
    dict.set_item("n_columns", estimate.n_columns)?;
    dict.set_item("nnz", estimate.nnz)?;
    dict.set_item("dense_bytes", estimate.dense_bytes)?;
    Ok(dict)
}

/// The cell or feature table of a plan: read-only and lazy.
///
/// Taken from ``Atlas.cells`` or ``Atlas.features``. It reads nothing: ``names()``,
/// ``schema()`` and ``estimate()`` answer from the schema read when the plan was built,
/// and the terminals ``to_polars()`` and ``lazy()`` run the plan (task 7.3). It has no
/// method that changes it or the plan (R2).
///
/// Examples
/// --------
/// >>> atlas = scan(store)
/// >>> atlas.cells
/// <Table cells: 2 rows x 1 columns>
#[gen_stub_pyclass(module = "cytoplex._cytoplex")]
#[pyclass(frozen, module = "cytoplex", name = "Table")]
pub struct PyTable {
    handle: cytoplex_plan::Table,
    collected: Collected,
}

impl PyTable {
    /// Wrap a cytoplex-plan table handle, keeping `collected` (the plan's `collect()`
    /// store, if any) alive.
    pub fn new(handle: cytoplex_plan::Table, collected: Collected) -> Self {
        Self { handle, collected }
    }

    /// The store holding this table, for the terminal `method`: the plan is run into a
    /// temporary store, unless it is a bare scan (task 7.3).
    fn store(
        &self,
        py: Python<'_>,
        method: &str,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Materialized> {
        // Every column of the table (the ID column always comes along).
        let reads = cytoplex_plan::all_members(self.handle.plan().schema())
            .into_iter()
            .filter(|member| match self.handle.axis() {
                Axis::Cells => matches!(member, Member::CellColumn(_)),
                Axis::Features => matches!(member, Member::FeatureColumn(_)),
            })
            .collect();
        run(
            py,
            method,
            self.handle.plan(),
            reads,
            &self.collected,
            memory_limit,
            threads,
            progress,
            &Returned::Table(self.handle.axis()),
        )
    }

    /// The whole table of `store` as a new Python Polars frame.
    fn frame<'py>(&self, py: Python<'py>, store: &Materialized) -> PyResult<Bound<'py, PyAny>> {
        let axis = self.table_axis();
        let frame = py
            .detach(|| store.source.table(axis))
            .map_err(|error| to_py_err(py, &error))?;
        handoff::to_polars(py, frame)
    }

    fn table_axis(&self) -> TableAxis {
        match self.handle.axis() {
            Axis::Cells => TableAxis::Cells,
            Axis::Features => TableAxis::Features,
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyTable {
    /// The column names, ID column first, in stored order.
    ///
    /// Returns
    /// -------
    /// list of str
    ///     A new list; reads no data.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).features.names()
    /// ['feature_id', 'symbol', 'feature_type']
    fn names(&self) -> Vec<String> {
        self.handle.names()
    }

    /// The column names, ID column first, as Polars' ``DataFrame.columns`` gives them:
    /// the same list as :meth:`names`.
    ///
    /// Returns
    /// -------
    /// list of str
    ///     A new list; reads no data.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).features.columns
    /// ['feature_id', 'symbol', 'feature_type']
    #[getter]
    fn columns(&self) -> Vec<String> {
        self.handle.names()
    }

    /// The table's entry in ``schema.json`` (format.md section 8).
    ///
    /// Returns
    /// -------
    /// dict
    ///     A new ``{"columns": [...]}`` dict, one dict per column with ``name`` and
    ///     ``dtype``, ``n_categories`` and ``ordered`` for an ``Enum`` column, and
    ///     ``lineage`` when the store records one. Labels the plan computes (``leiden``,
    ///     ``louvain``, ``metacells``) have no ``n_categories`` yet: only the run finds
    ///     it. Changing the dict changes nothing else.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).cells.schema()
    /// {'columns': [{'name': 'cell_id', 'dtype': 'String'}]}
    #[gen_stub(override_return_type(type_repr = "TableSchema", imports = ()))]
    fn schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        table_dict(py, self.handle.schema())
    }

    /// What the table looks like, from metadata alone (no data is read).
    ///
    /// Returns
    /// -------
    /// dict
    ///     A new dict: ``n_rows`` (cells or features), ``n_columns``, ``nnz`` (``None``)
    ///     and ``dense_bytes`` (``None``: string sizes are not in the schema). A value
    ///     not known without running the plan is ``None``. The cost estimate (bytes
    ///     read, peak memory) is task 4.6.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).features.estimate()
    /// {'n_rows': 3, 'n_columns': 3, 'nnz': None, 'dense_bytes': None}
    #[gen_stub(override_return_type(type_repr = "Estimate", imports = ()))]
    fn estimate<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        estimate_dict(py, self.handle.estimate())
    }

    /// One column of the table, as a Polars ``Series``.
    ///
    /// Runs the plan now, computing only this column (R1). ``atlas.features.pull("symbol")``
    /// is ``atlas.pull(feature_column("symbol"))`` with the series named ``symbol``. For the
    /// values of a gene, use ``Atlas.pull``.
    ///
    /// Parameters
    /// ----------
    /// column : str
    ///     The name of a column of this table, one of ``columns``.
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes
    ///     it. The result counts, at the most it can be: how many cells or features a
    ///     filter on data keeps is only known once it ran.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does
    ///     not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread while the plan runs.
    ///
    /// Returns
    /// -------
    /// polars.Series
    ///     A new series the caller owns (R2), named ``column``: one row per cell or
    ///     feature the plan keeps, in the order of ``to_polars()``. A stored text column is
    ///     an ``Enum``. Handed to Polars without a copy (the Arrow C stream interface).
    ///
    /// Raises
    /// ------
    /// ResolutionError
    ///     ``CP-E210``: the table has no such column, with close matches.
    /// ExpressionError
    ///     ``CP-E205``: ``column`` is not a ``str``.
    /// PlanError
    ///     ``CP-E215``: a ``memory_limit``, ``threads`` or ``progress`` that is not
    ///     accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).features.pull("symbol").to_list()
    /// ['CD3E', 'CD4', 'MS4A1']
    #[pyo3(signature = (column, /, *, memory_limit = None, threads = None, progress = None))]
    #[gen_stub(override_return_type(type_repr = "polars.Series", imports = ("polars",)))]
    fn pull<'py>(
        &self,
        py: Python<'py>,
        #[gen_stub(override_type(type_repr = "builtins.str", imports = ("builtins",)))]
        column: &Bound<'py, PyAny>,
        memory_limit: Option<&Bound<'py, PyAny>>,
        threads: Option<&Bound<'py, PyAny>>,
        progress: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let Ok(name) = column.cast::<PyString>() else {
            let error = wrong_type("Table.pull", "a str, the name of a column", column);
            return Err(to_py_err(py, &error));
        };
        let name = name.to_cow()?.into_owned();
        let plan = self.handle.plan();
        let args = RunArgs {
            memory_limit,
            threads,
            progress,
        };
        match self.handle.axis() {
            Axis::Cells => {
                let expression = CellExpr::column(name.clone());
                data_access::pull_cells(py, "Table.pull", plan, name, expression, args)
            }
            Axis::Features => {
                let expression = FeatureExpr::column(name.clone());
                data_access::pull_features_column(py, "Table.pull", plan, name, expression, args)
            }
        }
    }

    /// Run the plan and return the table as a Polars ``DataFrame``.
    ///
    /// The table after every step of the plan: its rows are the cells (or features) the
    /// plan keeps, in store order, and its columns those of ``names()``, computed
    /// columns included. A plan with steps is run first into a temporary store that
    /// holds only this table; a plain ``scan`` is read in place. The GIL is released
    /// while the plan runs; Ctrl-C cancels it cleanly.
    ///
    /// Parameters
    /// ----------
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes
    ///     it. The result counts, at the most it can be: how many cells or features a
    ///     filter on data keeps is only known once it ran.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does
    ///     not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread while the plan
    ///     runs; never for a plain ``scan``, which runs nothing.
    ///
    /// Returns
    /// -------
    /// polars.DataFrame
    ///     A copy the caller owns (R2): read from the store into new memory that is
    ///     handed to Polars without a further copy (the Arrow C stream interface), so
    ///     changing it never changes the store or a later read. String columns are
    ///     ``Enum``, as stored.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: a ``memory_limit``, ``threads`` or ``progress`` that is not
    ///     accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).features.to_polars()["feature_id"].to_list()
    /// ['ENSG01', 'ENSG02', 'ENSG03']
    #[pyo3(signature = (*, memory_limit = None, threads = None, progress = None))]
    #[gen_stub(override_return_type(type_repr = "polars.DataFrame", imports = ("polars",)))]
    fn to_polars<'py>(
        &self,
        py: Python<'py>,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let store = self.store(py, "Table.to_polars", memory_limit, threads, progress)?;
        self.frame(py, &store)
    }

    /// Run the plan and return the table as a Polars ``LazyFrame``.
    ///
    /// For the table of a plain ``scan`` of a store, or of a ``collect()``ed ``Atlas``,
    /// nothing but the table's schema is read now: each ``collect`` of the lazy frame
    /// reads the columns its query uses from the store, and only those, so the store must
    /// still be there, and the lazy frame cannot be pickled or serialized. Any other plan
    /// (or a scanned ``.h5ad`` file) runs now, as ``to_polars`` (its schema, such as the
    /// categories of an ``Enum`` column, is known only then), and the lazy query is over
    /// the result.
    ///
    /// Parameters
    /// ----------
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes
    ///     it. The result counts, at the most it can be: how many cells or features a
    ///     filter on data keeps is only known once it ran.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does
    ///     not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread while the plan
    ///     runs; never for a plain ``scan``, which runs nothing.
    ///
    /// Returns
    /// -------
    /// polars.LazyFrame
    ///     A new lazy frame; what it collects is a copy the caller owns (R2), handed
    ///     over as ``to_polars``'s.
    ///
    /// Raises
    /// ------
    /// CorruptStoreError
    ///     ``CP-E127``: the store was replaced since the scan. Also raised when the lazy
    ///     frame is collected.
    /// PlanError
    ///     ``CP-E215``: a ``memory_limit``, ``threads`` or ``progress`` that is not
    ///     accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).cells.lazy().select("cell_id").collect()["cell_id"].to_list()
    /// ['AAAC-1', 'AAAG-1']
    #[pyo3(signature = (*, memory_limit = None, threads = None, progress = None))]
    #[gen_stub(override_return_type(type_repr = "polars.LazyFrame", imports = ("polars",)))]
    fn lazy<'py>(
        &self,
        py: Python<'py>,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let store = self.store(py, "Table.lazy", memory_limit, threads, progress)?;
        if store.is_scanned_store() {
            let plan = Arc::clone(self.handle.plan());
            return lazy_table::lazy_frame(py, store, plan, self.table_axis());
        }
        self.frame(py, &store)?.call_method0("lazy")
    }

    /// One line, from metadata only.
    fn __repr__(&self) -> String {
        let estimate = self.handle.estimate();
        format!(
            "<Table {}: {} rows x {} columns>",
            axis_name(self.handle.axis()),
            count(estimate.n_rows),
            count(estimate.n_columns),
        )
    }
}

/// A count for `repr`, `?` when not known without running the plan.
fn count(value: Option<u64>) -> String {
    value.map_or_else(|| "?".to_owned(), |value| value.to_string())
}

/// A layer of a plan, a sparse cells x features matrix: read-only and lazy.
///
/// Taken from ``Atlas.layer(name)``. It reads nothing: ``names()``, ``schema()`` and
/// ``estimate()`` answer from metadata, and the terminals ``to_scipy()``,
/// ``to_batches(n_cells=...)``, ``to_shuffled_batches(n_cells=..., seed=...)`` and
/// ``to_dense(max_bytes=...)`` run the plan (task 7.3). There is no implicit dense
/// array (R8): no ``__array__``, and dense output only through ``to_dense``. It has
/// no method that changes it or the plan (R2).
///
/// Examples
/// --------
/// >>> scan(store).layer("counts")
/// <Matrix 'counts': 2 cells x 3 features, nnz 3, uint32>
#[gen_stub_pyclass(module = "cytoplex._cytoplex")]
#[pyclass(frozen, module = "cytoplex", name = "Matrix")]
pub struct PyMatrix {
    handle: cytoplex_plan::Matrix,
    collected: Collected,
}

/// A layer read whole, or a batch of its cells, in its stored value dtype.
pub(crate) enum Layer {
    Float32(CsrMatrix<f32>),
    Uint32(CsrMatrix<u32>),
}

impl PyMatrix {
    /// Wrap a cytoplex-plan matrix handle, keeping `collected` (the plan's `collect()`
    /// store, if any) alive.
    pub fn new(handle: cytoplex_plan::Matrix, collected: Collected) -> Self {
        Self { handle, collected }
    }

    /// Run the plan and read the layer whole (task 7.3). With `max_bytes`, a dense
    /// copy larger than it is refused (`CP-E402`) before the layer is read.
    #[allow(clippy::too_many_arguments)]
    fn read(
        &self,
        py: Python<'_>,
        method: &str,
        max_bytes: Option<u64>,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Layer> {
        let store = run(
            py,
            method,
            self.handle.plan(),
            vec![Member::Layer(self.handle.schema().name.clone())],
            &self.collected,
            memory_limit,
            threads,
            progress,
            &match max_bytes {
                Some(_) => Returned::Dense(self.handle.schema().name.clone()),
                None => Returned::Member(Member::Layer(self.handle.schema().name.clone())),
            },
        )?;
        let name = self.handle.schema().name.as_str();
        let dtype = self.handle.schema().dtype;
        py.detach(|| {
            let schema = store.source.schema()?;
            let (n_cells, n_features, tiling) = (schema.n_cells, schema.n_features, schema.tiling);
            // Both layer dtypes are 4 bytes a value.
            let bytes = handoff::dense_bytes::<u32>(n_cells, n_features);
            if let Some(max_bytes) = max_bytes
                && bytes > u128::from(max_bytes)
            {
                return Err(handoff::dense_too_large(
                    method,
                    n_cells,
                    n_features,
                    bytes,
                    format!("max_bytes is {max_bytes}"),
                ));
            }
            Ok(match dtype {
                LayerDtype::Float32 => {
                    Layer::Float32(store.source.layer(name, n_cells, n_features, tiling)?)
                }
                LayerDtype::Uint32 => {
                    Layer::Uint32(store.source.layer(name, n_cells, n_features, tiling)?)
                }
            })
        })
        .map_err(|error: CytoplexError| to_py_err(py, &error))
    }

    /// Run the plan and densify the layer into a new NumPy array within `max_bytes`
    /// (R8), for `to_dense` and `to_torch`: refused (`CP-E402`) before the plan runs
    /// when the size is known from metadata, else before the layer is read.
    fn dense<'py>(
        &self,
        py: Python<'py>,
        method: &str,
        max_bytes: &Bound<'_, PyAny>,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let max_bytes = crate::chain::integer(py, method, "max_bytes", max_bytes, 0)?;
        let estimate = self.handle.estimate();
        if let (Some(rows), Some(columns), Some(bytes)) =
            (estimate.n_rows, estimate.n_columns, estimate.dense_bytes)
            && bytes > u128::from(max_bytes)
        {
            let error = handoff::dense_too_large(
                method,
                rows,
                columns,
                bytes,
                format!("max_bytes is {max_bytes}"),
            );
            return Err(to_py_err(py, &error));
        }
        match self.read(py, method, Some(max_bytes), memory_limit, threads, progress)? {
            Layer::Float32(matrix) => handoff::to_dense(py, method, &matrix, max_bytes),
            Layer::Uint32(matrix) => handoff::to_dense(py, method, &matrix, max_bytes),
        }
    }

    /// Run the plan for batches of `n_cells` cells, with `mix_blocks` blocks held for
    /// shuffled ones (0 in the stored order), into the store they are read from.
    // One parameter per argument of the terminals that call it.
    #[allow(clippy::too_many_arguments)]
    fn batches(
        &self,
        py: Python<'_>,
        method: &str,
        n_cells: u64,
        mix_blocks: u64,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Materialized> {
        // Before the run: a missing SciPy fails early, and a Ctrl-C while NumPy is first
        // imported is a KeyboardInterrupt here, but a panic inside the numpy crate.
        py.import("scipy.sparse")?;
        let plan = self.handle.plan();
        let layer = self.handle.schema();
        let reads = vec![Member::Layer(layer.name.clone())];
        // Only a limit needs to know how dense a batch may be.
        let densest_block_percent = match terminal::memory_limit(py, method, memory_limit)? {
            Some(_) => py
                .detach(|| terminal::densest_scanned_percent(plan, reads.clone()))
                .map_err(|error| to_py_err(py, &error))?,
            None => 100,
        };
        run(
            py,
            method,
            plan,
            reads,
            &self.collected,
            memory_limit,
            threads,
            progress,
            &Returned::Batches {
                layer: layer.name.clone(),
                n_cells,
                densest_block_percent,
                mix_blocks,
            },
        )
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyMatrix {
    /// The column names: the feature IDs, in stored order.
    ///
    /// Returns
    /// -------
    /// list of str
    ///     A new list, read from the feature table when the plan was built. After
    ///     a feature ``filter``, the features that may remain: which ones is known only
    ///     when the plan runs, and ``estimate()`` gives ``n_columns`` as ``None``.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).layer("counts").names()
    /// ['ENSG01', 'ENSG02', 'ENSG03']
    fn names(&self) -> Vec<String> {
        self.handle.names().to_vec()
    }

    /// The layer's entry in ``schema.json`` (format.md section 8).
    ///
    /// Returns
    /// -------
    /// dict
    ///     A new dict with ``name``, ``dtype`` (``"float32"`` or ``"uint32"``) and
    ///     ``nnz``. Changing it changes nothing else.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).layer("counts").schema()
    /// {'name': 'counts', 'dtype': 'uint32', 'nnz': 3}
    #[gen_stub(override_return_type(type_repr = "LayerSchema", imports = ()))]
    fn schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        layer_dict(py, self.handle.schema())
    }

    /// What the matrix looks like, from metadata alone (no data is read).
    ///
    /// Returns
    /// -------
    /// dict
    ///     A new dict: ``n_rows`` (cells), ``n_columns`` (features), ``nnz`` (stored
    ///     entries) and ``dense_bytes`` (what ``to_dense`` would allocate). A value not
    ///     known without running the plan is ``None``. The cost estimate (bytes read,
    ///     peak memory) is task 4.6.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).layer("counts").estimate()
    /// {'n_rows': 2, 'n_columns': 3, 'nnz': 3, 'dense_bytes': 24}
    #[gen_stub(override_return_type(type_repr = "Estimate", imports = ()))]
    fn estimate<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        estimate_dict(py, self.handle.estimate())
    }

    /// Run the plan and return the matrix as a SciPy CSR matrix.
    ///
    /// The layer after every step of the plan: the cells and features the plan keeps, in
    /// store order. A plan with steps is run first into a temporary store that holds
    /// only this layer; a plain ``scan`` is read in place. The GIL is released
    /// while the plan runs; Ctrl-C cancels it cleanly.
    ///
    /// Parameters
    /// ----------
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes
    ///     it. The result counts, at the most it can be: how many cells or features a
    ///     filter on data keeps is only known once it ran.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does
    ///     not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread while the plan
    ///     runs; never for a plain ``scan``, which runs nothing.
    ///
    /// Returns
    /// -------
    /// scipy.sparse.csr_matrix
    ///     Cells x features in the layer's stored dtype (``float32`` or ``uint32``), with
    ///     sorted indices and no stored zeros, ``int32`` index arrays (``int64`` when
    ///     ``nnz`` or the features need them); a copy the caller owns (R2): the arrays
    ///     hold memory read from the store, handed to NumPy without a further copy
    ///     (one index array is converted to SciPy's dtype).
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: a ``memory_limit``, ``threads`` or ``progress`` that is not
    ///     accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    ///
    /// Examples
    /// --------
    /// >>> matrix = scan(store).layer("counts").to_scipy()
    /// >>> matrix.shape, matrix.dtype, matrix.nnz
    /// ((2, 3), dtype('uint32'), 3)
    #[pyo3(signature = (*, memory_limit = None, threads = None, progress = None))]
    #[gen_stub(override_return_type(type_repr = "scipy.sparse.csr_matrix", imports = ("scipy.sparse",)))]
    fn to_scipy<'py>(
        &self,
        py: Python<'py>,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        match self.read(py, "Matrix.to_scipy", None, memory_limit, threads, progress)? {
            Layer::Float32(matrix) => handoff::to_scipy(py, matrix),
            Layer::Uint32(matrix) => handoff::to_scipy(py, matrix),
        }
    }

    /// Run the plan and return an iterator over the matrix in batches of cells.
    ///
    /// For code that needs the values but not all of them at once. Each batch is a SciPy
    /// CSR matrix of the next ``n_cells`` cells; stacked, the batches equal
    /// ``to_scipy()``. Row 0 of the first batch is the first of ``Atlas.cell_ids()``, so
    /// counting rows matches them to cells. A matrix without cells gives no batch.
    ///
    /// The plan runs once, in this call, before the first batch. A plan with steps
    /// writes this layer (and the IDs) to a temporary store in the system's temporary
    /// folder, so it needs disk space for the layer; a plain ``scan``, and the result of
    /// ``collect()``, write nothing and are read in place. The iterator then reads one
    /// stored block of cells at a time, when a batch needs it. The temporary store is
    /// deleted with the last batch, on an error, or when the iterator is dropped, such as
    /// by leaving the loop early.
    ///
    /// Parameters
    /// ----------
    /// n_cells : int
    ///     Cells per batch, 1 or more; the last batch may have fewer. Any size works; a
    ///     multiple of the store's cell block (4096 cells by default) copies least.
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call and the iterator may add to the process, as
    ///     ``Atlas.collect`` takes it: the run, one stored block of cells and one batch
    ///     (beside the one before it), not the whole matrix. Batches you keep are yours
    ///     and do not count. A batch is taken to be at most as dense as the scanned
    ///     layer's densest block of cells.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The batches do
    ///     not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread while the plan
    ///     runs; never for a plain ``scan``, which runs nothing.
    ///
    /// Returns
    /// -------
    /// collections.abc.Iterator of scipy.sparse.csr_matrix
    ///     Each batch cells x features, with every feature, in the layer's stored dtype
    ///     (``float32`` or ``uint32``), with sorted indices and no stored zeros; a copy
    ///     the caller owns (R2). The iterator goes over the matrix once.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: an ``n_cells``, ``memory_limit``, ``threads`` or ``progress`` that
    ///     is not accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan and a batch cannot fit within ``memory_limit``; raised
    ///     before anything runs.
    /// CorruptStoreError
    ///     ``CP-E127``: the store changed since the ``scan``, or, from the iterator,
    ///     between two batches.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    ///
    /// Examples
    /// --------
    /// >>> matrix = scan(store).layer("counts")
    /// >>> [batch.shape for batch in matrix.to_batches(n_cells=1)]
    /// [(1, 3), (1, 3)]
    /// >>> sum(int(batch.sum()) for batch in matrix.to_batches(n_cells=4096))
    /// 13
    #[pyo3(signature = (*, n_cells, memory_limit = None, threads = None, progress = None))]
    #[gen_stub(override_return_type(type_repr = "collections.abc.Iterator[scipy.sparse.csr_matrix]", imports = ("collections.abc", "scipy.sparse")))]
    fn to_batches(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] n_cells: &Bound<
            '_,
            PyAny,
        >,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<MatrixBatches> {
        let method = "Matrix.to_batches";
        let n_cells = crate::chain::integer(py, method, "n_cells", n_cells, 1)?;
        let store = self.batches(py, method, n_cells, 0, memory_limit, threads, progress)?;
        let (plan, layer) = (self.handle.plan(), self.handle.schema());
        py.detach(|| MatrixBatches::open(store, plan.schema(), &layer.name, layer.dtype, n_cells))
            .map_err(|error| to_py_err(py, &error))
    }

    /// Run the plan and return an iterator over the matrix in shuffled batches of cells.
    ///
    /// For training a model by stochastic gradient descent on data larger than memory.
    /// Each item is a batch and the numbers of its rows: a SciPy CSR matrix of ``n_cells``
    /// cells drawn at random, and their positions in ``Atlas.cell_ids()``, to look up
    /// labels pulled once from the cell table. Every cell comes exactly once per epoch.
    ///
    /// The stored blocks of cells (4096 cells by default) are read in a random order, and
    /// each cell is drawn from ``mix_blocks`` blocks' worth of cells held in memory. That
    /// is a full shuffle only if the store has no more blocks than that. Cells stored next
    /// to each other, such as those of one sample, otherwise stay together to a degree:
    /// the more of the blocks are held, the closer a batch is to a random one
    /// (docs/guide/training.md has numbers, and a PyTorch data set).
    ///
    /// The plan runs once, in this call, before the first batch, as in ``to_batches``. A
    /// plan with steps would run again for each epoch: ``collect()`` it first, and make
    /// the batches from the result.
    ///
    /// Parameters
    /// ----------
    /// n_cells : int
    ///     Cells per batch, 1 or more; the last batch may have fewer.
    /// seed : int
    ///     Seed of the order (the same arguments give the same batches).
    /// epoch : int or None, default=None
    ///     The pass over the cells, 0 or more; ``None`` for 0. Each epoch of a seed has its
    ///     own order.
    /// mix_blocks : int or None, default=None
    ///     The blocks' worth of cells each cell is drawn from, 1 or more; ``None`` for 16
    ///     (65,536 cells). More blocks mix better and take more memory: up to 1.5 times
    ///     that many blocks of this layer, and a few blocks more.
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call and the iterator may add to the process, as
    ///     ``to_batches`` takes it, with the cells held to draw from. It does not change
    ///     the batches: if it is too small, lower ``mix_blocks``.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The batches do
    ///     not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread while the plan
    ///     runs; never for a plain ``scan``, which runs nothing.
    ///
    /// Returns
    /// -------
    /// collections.abc.Iterator of (scipy.sparse.csr_matrix, numpy.ndarray)
    ///     Each batch as ``to_batches`` gives it, and the ``int64`` positions of its rows;
    ///     copies the caller owns (R2). The iterator goes over the matrix once.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: an argument that is not accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan, the cells held and a batch cannot fit within
    ///     ``memory_limit``; raised before anything runs.
    /// CorruptStoreError
    ///     ``CP-E127``: the store changed since the ``scan``, or, from the iterator,
    ///     between two batches.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store)
    /// >>> cell_ids = atlas.cell_ids()
    /// >>> batches = atlas.layer("counts").to_shuffled_batches(n_cells=1, seed=0)
    /// >>> sorted((cell_ids[rows].to_list(), int(batch.sum())) for batch, rows in batches)
    /// [(['AAAC-1'], 6), (['AAAG-1'], 7)]
    #[pyo3(signature = (*, n_cells, seed, epoch = None, mix_blocks = None, memory_limit = None, threads = None, progress = None))]
    #[gen_stub(override_return_type(type_repr = "collections.abc.Iterator[tuple[scipy.sparse.csr_matrix, numpy.typing.NDArray[numpy.int64]]]", imports = ("collections.abc", "scipy.sparse", "numpy.typing", "numpy")))]
    // One parameter per Python argument.
    #[allow(clippy::too_many_arguments)]
    fn to_shuffled_batches(
        &self,
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] n_cells: &Bound<
            '_,
            PyAny,
        >,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] seed: &Bound<
            '_,
            PyAny,
        >,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] epoch: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))]
        mix_blocks: Option<&Bound<'_, PyAny>>,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<ShuffledBatches> {
        let method = "Matrix.to_shuffled_batches";
        let integer = |parameter, value: Option<&Bound<'_, PyAny>>, minimum, default| {
            value.map_or(Ok(default), |value| {
                crate::chain::integer(py, method, parameter, value, minimum)
            })
        };
        let n_cells = integer("n_cells", Some(n_cells), 1, 0)?;
        let shuffle = Shuffle {
            seed: integer("seed", Some(seed), 0, 0)?,
            epoch: integer("epoch", epoch, 0, 0)?,
            mix_blocks: integer("mix_blocks", mix_blocks, 1, DEFAULT_MIX_BLOCKS)?,
        };
        let store = self.batches(
            py,
            method,
            n_cells,
            shuffle.mix_blocks,
            memory_limit,
            threads,
            progress,
        )?;
        let (plan, layer) = (self.handle.plan(), self.handle.schema());
        py.detach(|| {
            ShuffledBatches::open(
                store,
                plan.schema(),
                &layer.name,
                layer.dtype,
                n_cells,
                shuffle,
            )
        })
        .map_err(|error| to_py_err(py, &error))
    }

    /// Run the plan and return the matrix as a dense NumPy array, if it fits.
    ///
    /// The only way to get a dense matrix (R8): absent entries become 0 (R9). When the
    /// size is known from metadata (``estimate()["dense_bytes"]``) it is checked
    /// before the plan runs; otherwise (after a filter) once the plan has run, before
    /// the layer is read.
    ///
    /// Parameters
    /// ----------
    /// max_bytes : int
    ///     The largest array, in bytes, the caller accepts. Required: there is no
    ///     default, so densifying is always a stated choice. ``estimate()["dense_bytes"]``
    ///     gives the size without reading the matrix.
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes
    ///     it. The result counts, at the most it can be: how many cells or features a
    ///     filter on data keeps is only known once it ran.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does
    ///     not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread while the plan
    ///     runs; never for a plain ``scan``, which runs nothing.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     Cells x features, C order, in the layer's stored dtype (``float32`` or
    ///     ``uint32``); a copy the caller owns (R2): densified once into new memory,
    ///     handed to NumPy without a further copy.
    ///
    /// Raises
    /// ------
    /// MemoryLimitError
    ///     ``CP-E402``: the array is larger than ``max_bytes``, or cannot be
    ///     allocated. ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// PlanError
    ///     ``CP-E215``: a ``max_bytes`` that is not an int of 0 or more, or a
    ///     ``memory_limit``, ``threads`` or ``progress`` that is not accepted.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).layer("counts").to_dense(max_bytes=1024)
    /// array([[5, 0, 1],
    ///        [0, 7, 0]], dtype=uint32)
    /// >>> scan(store).layer("counts").to_dense(max_bytes=8)
    /// Traceback (most recent call last):
    /// ...
    /// cytoplex.errors.MemoryLimitError: CP-E402: 'Matrix.to_dense' cannot allocate a dense 2 x 3 array of 24 bytes: max_bytes is 8...
    #[pyo3(signature = (*, max_bytes, memory_limit = None, threads = None, progress = None))]
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.float32 | numpy.uint32]", imports = ("numpy.typing", "numpy")))]
    fn to_dense<'py>(
        &self,
        py: Python<'py>,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] max_bytes: &Bound<
            '_,
            PyAny,
        >,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.dense(
            py,
            "Matrix.to_dense",
            max_bytes,
            memory_limit,
            threads,
            progress,
        )
    }

    /// Run the plan and return the matrix as a dense PyTorch tensor on ``device``, if
    /// it fits.
    ///
    /// As ``to_dense``, then ``torch.from_dlpack(array).to(device=device)`` (task 9.5):
    /// on the CPU the tensor shares the memory cytoplex densified into, through DLPack (no
    /// further copy); any other device gets one more copy, from the host, made by
    /// PyTorch (cytoplex's results are on the host). ``max_bytes`` is required as for
    /// ``to_dense`` (R8). Needs ``torch`` installed.
    ///
    /// Parameters
    /// ----------
    /// device : str
    ///     A device PyTorch accepts, such as ``"cpu"``, ``"cuda"``, ``"cuda:1"`` or
    ///     ``"mps"``. Required (R7: the device is always an argument).
    /// max_bytes : int
    ///     The largest array, in bytes, the caller accepts, as ``to_dense`` takes it.
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes
    ///     it. The result counts, at the most it can be: how many cells or features a
    ///     filter on data keeps is only known once it ran.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does
    ///     not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread while the plan
    ///     runs; never for a plain ``scan``, which runs nothing.
    ///
    /// Returns
    /// -------
    /// torch.Tensor
    ///     Cells x features in the layer's stored dtype (``torch.float32`` or
    ///     ``torch.uint32``), on ``device``; a copy the caller owns (R2).
    ///
    /// Raises
    /// ------
    /// MemoryLimitError
    ///     ``CP-E402``: the array is larger than ``max_bytes``, or cannot be
    ///     allocated. ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// PlanError
    ///     ``CP-E215``: a ``max_bytes`` that is not an int of 0 or more, or a
    ///     ``memory_limit``, ``threads`` or ``progress`` that is not accepted.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    /// ModuleNotFoundError
    ///     ``torch`` is not installed.
    /// RuntimeError
    ///     PyTorch's own error (or ``AssertionError``, as PyTorch raises it) for a
    ///     ``device`` it does not know or that is not available, checked before the
    ///     plan runs.
    ///
    /// Examples
    /// --------
    /// >>> scan(store).layer("counts").to_torch(device="cpu", max_bytes=1024).shape  # doctest: +SKIP
    /// torch.Size([2, 3])
    #[pyo3(signature = (*, device, max_bytes, memory_limit = None, threads = None, progress = None))]
    fn to_torch<'py>(
        &self,
        py: Python<'py>,
        device: &str,
        #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] max_bytes: &Bound<
            '_,
            PyAny,
        >,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let torch = handoff::torch_on(py, device)?;
        let array = self.dense(
            py,
            "Matrix.to_torch",
            max_bytes,
            memory_limit,
            threads,
            progress,
        )?;
        handoff::to_torch(py, &torch, array, device)
    }

    /// One line, from metadata only.
    fn __repr__(&self) -> String {
        let estimate = self.handle.estimate();
        let schema = self.handle.schema();
        format!(
            "<Matrix '{}': {} cells x {} features, nnz {}, {}>",
            schema.name,
            count(estimate.n_rows),
            count(estimate.n_columns),
            count(estimate.nnz),
            layer_dtype_name(schema.dtype),
        )
    }
}

/// An embedding of a plan, a dense array with one row per cell or feature: read-only and
/// lazy.
///
/// Taken from ``Atlas.embedding(name)``. It reads nothing: ``names()``, ``schema()``
/// and ``estimate()`` answer from metadata, and the terminals ``to_numpy()`` and
/// ``to_torch(device=...)`` run the plan (task 7.3). An embedding is stored dense, so ``to_numpy()`` densifies nothing (R8). It has no method that changes it or the plan (R2).
///
/// It speaks the DLPack protocol (task 9.5): ``torch.from_dlpack(embedding)`` or
/// ``numpy.from_dlpack(embedding)`` runs the plan with the default arguments (as
/// ``to_numpy()``) and takes the result without a copy. Use ``to_numpy`` or
/// ``to_torch`` to pass ``memory_limit``, ``threads`` or ``progress``.
///
/// Examples
/// --------
/// >>> scan(store_with_members).embedding("X_pca")
/// <Embedding 'X_pca': 2 cells x 2 components, float32>
#[gen_stub_pyclass(module = "cytoplex._cytoplex")]
#[pyclass(frozen, module = "cytoplex", name = "Embedding")]
pub struct PyEmbedding {
    handle: cytoplex_plan::Embedding,
    collected: Collected,
}

impl PyEmbedding {
    /// Wrap a cytoplex-plan embedding handle, keeping `collected` (the plan's `collect()`
    /// store, if any) alive.
    pub fn new(handle: cytoplex_plan::Embedding, collected: Collected) -> Self {
        Self { handle, collected }
    }

    /// Run the plan and read the embedding.
    fn read(
        &self,
        py: Python<'_>,
        method: &str,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<cytoplex_store::Embedding> {
        let store = run(
            py,
            method,
            self.handle.plan(),
            vec![Member::Embedding(self.handle.schema().name.clone())],
            &self.collected,
            memory_limit,
            threads,
            progress,
            &Returned::Member(Member::Embedding(self.handle.schema().name.clone())),
        )?;
        let name = self.handle.schema().name.as_str();
        py.detach(|| store.source.embedding(name))
            .map_err(|error| to_py_err(py, &error))
    }

    /// Run the plan and read the embedding as a new rows x components NumPy array.
    fn array<'py>(
        &self,
        py: Python<'py>,
        method: &str,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let embedding = self.read(py, method, memory_limit, threads, progress)?;
        let (rows, width) = (embedding.n_rows(), embedding.width);
        match embedding.values {
            FloatValues::F32(values) => handoff::to_array2(py, rows, width, values),
            FloatValues::F64(values) => handoff::to_array2(py, rows, width, values),
        }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyEmbedding {
    /// The column names: ``<embedding>:<component>`` for each component, from 0.
    ///
    /// Returns
    /// -------
    /// list of str
    ///     A new list; reads no data. For a cell embedding these are the full names
    ///     ``col(...)`` accepts (docs/col_names.md).
    ///
    /// Examples
    /// --------
    /// >>> scan(store_with_members).embedding("X_pca").names()
    /// ['X_pca:0', 'X_pca:1']
    fn names(&self) -> Vec<String> {
        self.handle.names()
    }

    /// The embedding's entry in ``schema.json`` (format.md section 8).
    ///
    /// Returns
    /// -------
    /// dict
    ///     A new dict with ``name``, ``axis`` (``"cells"`` or ``"features"``), ``width``
    ///     and ``dtype`` (``"float32"`` or ``"float64"``). Changing it changes nothing
    ///     else.
    ///
    /// Examples
    /// --------
    /// >>> scan(store_with_members).embedding("X_pca").schema()
    /// {'name': 'X_pca', 'axis': 'cells', 'width': 2, 'dtype': 'float32'}
    #[gen_stub(override_return_type(type_repr = "EmbeddingSchema", imports = ()))]
    fn schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        embedding_dict(py, self.handle.schema())
    }

    /// What the embedding looks like, from metadata alone (no data is read).
    ///
    /// Returns
    /// -------
    /// dict
    ///     A new dict: ``n_rows`` (cells or features), ``n_columns`` (components), ``nnz``
    ///     (``None``: it is dense) and ``dense_bytes`` (what ``to_numpy`` would
    ///     allocate). A value not known without running the plan is ``None``.
    ///
    /// Examples
    /// --------
    /// >>> scan(store_with_members).embedding("X_pca").estimate()
    /// {'n_rows': 2, 'n_columns': 2, 'nnz': None, 'dense_bytes': 16}
    #[gen_stub(override_return_type(type_repr = "Estimate", imports = ()))]
    fn estimate<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        estimate_dict(py, self.handle.estimate())
    }

    /// Run the plan and return the embedding as a NumPy array.
    ///
    /// The embedding after every step of the plan: one row per cell (or feature) the
    /// plan keeps, in store order. It is stored dense, so this densifies nothing (R8).
    ///
    /// Parameters
    /// ----------
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes
    ///     it. The result counts, at the most it can be: how many cells or features a
    ///     filter on data keeps is only known once it ran.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does
    ///     not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread while the plan
    ///     runs; never for a plain ``scan``, which runs nothing.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     Rows x components, C order, in the stored dtype; a copy the caller owns
    ///     (R2): read from the store into new memory, handed to NumPy without a
    ///     further copy.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: a ``memory_limit``, ``threads`` or ``progress`` that is not
    ///     accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).log1p(layer="counts", into="log1p").pca(layer="log1p", into="X_pca", n_components=1, seed=0)
    /// >>> array = atlas.embedding("X_pca").to_numpy()
    /// >>> array.shape, array.dtype
    /// ((2, 1), dtype('float32'))
    #[pyo3(signature = (*, memory_limit = None, threads = None, progress = None))]
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.float32 | numpy.float64]", imports = ("numpy.typing", "numpy")))]
    fn to_numpy<'py>(
        &self,
        py: Python<'py>,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        self.array(py, "Embedding.to_numpy", memory_limit, threads, progress)
    }

    /// How much of the variance each component of a PCA holds, as a Polars ``DataFrame``.
    ///
    /// scanpy's ``uns["pca"]["variance"]`` and ``["variance_ratio"]``, for an elbow plot.
    /// A ``pca`` in the plan runs; one written by ``sink_zarr`` or held by ``collect`` is
    /// read. Cells filtered after the ``pca`` do not change the values.
    ///
    /// Parameters
    /// ----------
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes it.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does
    ///     not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread while the plan
    ///     runs; never for a plain ``scan``, which runs nothing.
    ///
    /// Returns
    /// -------
    /// polars.DataFrame
    ///     A new frame with one row per component: ``component`` (from 0, as in
    ///     ``names()``), ``variance`` and ``variance_ratio``, its share of the total
    ///     variance of the features used (``NaN`` if that is 0).
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: the embedding is not the cell embedding of a ``pca``, or was saved
    ///     by cytoplex 0.2.0 or older, which kept no variances; or a ``memory_limit``,
    ///     ``threads`` or ``progress`` that is not accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).log1p(layer="counts", into="log1p").pca(layer="log1p", into="X_pca", n_components=1, seed=0)
    /// >>> atlas.embedding("X_pca").variance_ratio().columns
    /// ['component', 'variance', 'variance_ratio']
    #[pyo3(signature = (*, memory_limit = None, threads = None, progress = None))]
    #[gen_stub(override_return_type(type_repr = "polars.DataFrame", imports = ("polars",)))]
    fn variance_ratio<'py>(
        &self,
        py: Python<'py>,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let method = "Embedding.variance_ratio";
        let embedding = self.read(py, method, memory_limit, threads, progress)?;
        let Some(pca) = embedding.pca else {
            let error = terminal::invalid(
                method,
                "embedding",
                format!("{:?}", embedding.name),
                "it holds no variances: it is not the cell embedding of a pca or an lsi, or cytoplex 0.2.0 or older saved it",
                "the embedding a pca step writes, such as atlas.pca(...).embedding('X_pca')",
            );
            return Err(to_py_err(py, &error));
        };
        let components: Vec<u32> = (0_u32..).take(pca.variance.len()).collect();
        let columns = vec![
            Series::new("component".into(), components).into_column(),
            Series::new("variance".into(), pca.variance).into_column(),
            Series::new("variance_ratio".into(), pca.variance_ratio).into_column(),
        ];
        let frame = DataFrame::new_infer_height(columns).map_err(|error| {
            let error = CytoplexError::StoreIo {
                operation: "build the frame".to_owned(),
                path: embedding.name.clone(),
                detail: error.to_string(),
            };
            to_py_err(py, &error)
        })?;
        handoff::to_polars(py, frame)
    }

    /// Run the plan and return the embedding as a PyTorch tensor on ``device``.
    ///
    /// As ``to_numpy``, then ``torch.from_dlpack(array).to(device=device)`` (task
    /// 9.5): on the CPU the tensor shares the memory cytoplex read the embedding into,
    /// through DLPack (no further copy); any other device gets one more copy, from the
    /// host, made by PyTorch (cytoplex's results are on the host). Needs ``torch``
    /// installed.
    ///
    /// Parameters
    /// ----------
    /// device : str
    ///     A device PyTorch accepts, such as ``"cpu"``, ``"cuda"``, ``"cuda:1"`` or
    ///     ``"mps"``. Required (R7: the device is always an argument).
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes
    ///     it. The result counts, at the most it can be: how many cells or features a
    ///     filter on data keeps is only known once it ran.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does
    ///     not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread while the plan
    ///     runs; never for a plain ``scan``, which runs nothing.
    ///
    /// Returns
    /// -------
    /// torch.Tensor
    ///     Rows x components in the stored dtype, on ``device``; a copy the caller
    ///     owns (R2).
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: a ``memory_limit``, ``threads`` or ``progress`` that is not
    ///     accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    /// ModuleNotFoundError
    ///     ``torch`` is not installed.
    /// RuntimeError
    ///     PyTorch's own error (or ``AssertionError``, as PyTorch raises it) for a
    ///     ``device`` it does not know or that is not available, checked before the
    ///     plan runs.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).log1p(layer="counts", into="log1p").pca(layer="log1p", into="X_pca", n_components=1, seed=0)
    /// >>> atlas.embedding("X_pca").to_torch(device="cpu").shape  # doctest: +SKIP
    /// torch.Size([2, 1])
    #[pyo3(signature = (*, device, memory_limit = None, threads = None, progress = None))]
    fn to_torch<'py>(
        &self,
        py: Python<'py>,
        device: &str,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let torch = handoff::torch_on(py, device)?;
        let array = self.array(py, "Embedding.to_torch", memory_limit, threads, progress)?;
        handoff::to_torch(py, &torch, array, device)
    }

    /// Run the plan and export the embedding as a DLPack capsule (task 9.5).
    ///
    /// The DLPack protocol's producer side, called by ``torch.from_dlpack(embedding)``
    /// or ``numpy.from_dlpack(embedding)``, not by hand. It runs the plan as
    /// ``to_numpy()`` with the default arguments and exports that new array through
    /// NumPy's ``__dlpack__``: the consumer takes over the memory cytoplex read the
    /// embedding into, without a copy. Each call runs the plan again.
    ///
    /// Parameters
    /// ----------
    /// stream : int or None, default=None
    ///     The consumer's stream; ``None`` on the CPU, where cytoplex's results are.
    /// max_version : tuple of (int, int) or None, default=None
    ///     The highest DLPack version the consumer reads; ``None`` for the legacy
    ///     unversioned capsule.
    /// dl_device : tuple of (int, int) or None, default=None
    ///     The device the consumer asks for; only the CPU, ``(1, 0)``, is accepted.
    /// copy : bool or None, default=None
    ///     ``True`` to force a copy, ``False`` to refuse one, ``None`` for none
    ///     unless needed (never on the CPU).
    ///
    /// Returns
    /// -------
    /// CapsuleType
    ///     A DLPack capsule (``"dltensor"``, or ``"dltensor_versioned"`` when
    ///     ``max_version`` allows 1.0) of a rows x components, C-order array in the
    ///     stored dtype on the CPU; the consumer owns it (R2).
    ///
    /// Raises
    /// ------
    /// BufferError
    ///     ``dl_device`` names a device other than the CPU (NumPy's own error: another
    ///     class before NumPy 2.4).
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within the default memory limit.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    ///
    /// Examples
    /// --------
    /// >>> import numpy as np
    /// >>> atlas = scan(store).log1p(layer="counts", into="log1p").pca(layer="log1p", into="X_pca", n_components=1, seed=0)
    /// >>> np.from_dlpack(atlas.embedding("X_pca")).shape
    /// (2, 1)
    #[pyo3(signature = (*, stream = None, max_version = None, dl_device = None, copy = None))]
    #[gen_stub(override_return_type(type_repr = "typing_extensions.CapsuleType", imports = ("typing_extensions",)))]
    fn __dlpack__<'py>(
        &self,
        py: Python<'py>,
        #[gen_stub(override_type(type_repr = "builtins.int | None", imports = ()))] stream: Option<
            &Bound<'_, PyAny>,
        >,
        #[gen_stub(override_type(type_repr = "tuple[builtins.int, builtins.int] | None", imports = ()))]
        max_version: Option<&Bound<'_, PyAny>>,
        #[gen_stub(override_type(type_repr = "tuple[builtins.int, builtins.int] | None", imports = ()))]
        dl_device: Option<&Bound<'_, PyAny>>,
        copy: Option<bool>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let array = self.array(py, "Embedding.__dlpack__", None, None, None)?;
        // Only the arguments the consumer gave, so NumPy applies its own defaults.
        let keywords = PyDict::new(py);
        keywords.set_item("stream", stream)?;
        // NumPy before 2.1 takes only `stream` (issue 71). It exports the unversioned
        // capsule, which every consumer must accept, and the array is new: a copy already.
        // Another device is passed on, for NumPy to refuse.
        let on_cpu = dl_device.map_or(Ok(true), |device| device.eq(self.__dlpack_device__()))?;
        if on_cpu && !crate::handoff::version_at_least(py, "numpy", (2, 1))? {
            return array.call_method("__dlpack__", (), Some(&keywords));
        }
        for (name, value) in [("max_version", max_version), ("dl_device", dl_device)] {
            if let Some(value) = value {
                keywords.set_item(name, value)?;
            }
        }
        if let Some(copy) = copy {
            keywords.set_item("copy", copy)?;
        }
        array.call_method("__dlpack__", (), Some(&keywords))
    }

    /// The device of the DLPack export: the CPU, from metadata only (task 9.5).
    ///
    /// Returns
    /// -------
    /// tuple of (int, int)
    ///     ``(1, 0)``: DLPack's ``kDLCPU`` and device 0. cytoplex's results are on the
    ///     host, also for a plan whose steps ran on a GPU.
    ///
    /// Examples
    /// --------
    /// >>> scan(store_with_members).embedding("X_pca").__dlpack_device__()
    /// (1, 0)
    fn __dlpack_device__(&self) -> (u8, u8) {
        // DLPack's `DLDeviceType::kDLCPU` is 1.
        (1, 0)
    }

    /// One line, from metadata only.
    fn __repr__(&self) -> String {
        let estimate = self.handle.estimate();
        let schema = self.handle.schema();
        format!(
            "<Embedding '{}': {} {} x {} components, {}>",
            schema.name,
            count(estimate.n_rows),
            axis_name(schema.axis),
            count(estimate.n_columns),
            float_dtype_name(schema.dtype),
        )
    }
}

/// A graph of a plan, a sparse cells x cells matrix of edge weights: read-only and
/// lazy.
///
/// Taken from ``Atlas.graph(name)``. It reads nothing: ``names()``, ``schema()`` and
/// ``estimate()`` answer from metadata, and the terminals ``to_scipy()`` and
/// ``to_edges()`` run the plan (task 7.3). It has no
/// method that changes it or the plan (R2).
///
/// Examples
/// --------
/// >>> scan(store_with_members).graph("connectivities")
/// <Graph 'connectivities': 2 x 2 cells, nnz 3, float32>
#[gen_stub_pyclass(module = "cytoplex._cytoplex")]
#[pyclass(frozen, module = "cytoplex", name = "Graph")]
pub struct PyGraph {
    handle: cytoplex_plan::Graph,
    collected: Collected,
}

impl PyGraph {
    /// Wrap a cytoplex-plan graph handle, keeping `collected` (the plan's `collect()`
    /// store, if any) alive.
    pub fn new(handle: cytoplex_plan::Graph, collected: Collected) -> Self {
        Self { handle, collected }
    }

    /// Run the plan and read the graph whole.
    fn read(
        &self,
        py: Python<'_>,
        method: &str,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<cytoplex_store::Graph> {
        let store = run(
            py,
            method,
            self.handle.plan(),
            vec![Member::Graph(self.handle.schema().name.clone())],
            &self.collected,
            memory_limit,
            threads,
            progress,
            &Returned::Member(Member::Graph(self.handle.schema().name.clone())),
        )?;
        let name = self.handle.schema().name.as_str();
        py.detach(|| store.source.graph(name))
            .map_err(|error| to_py_err(py, &error))
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyGraph {
    /// The column names of its edge list (``to_edges()``).
    ///
    /// Returns
    /// -------
    /// list of str
    ///     A new list: ``['source', 'target', 'weight']``.
    ///
    /// Examples
    /// --------
    /// >>> scan(store_with_members).graph("connectivities").names()
    /// ['source', 'target', 'weight']
    fn names(&self) -> Vec<String> {
        self.handle.names()
    }

    /// The graph's entry in ``schema.json`` (format.md section 8).
    ///
    /// Returns
    /// -------
    /// dict
    ///     A new dict with ``name``, ``axis`` (``"cells"``), ``dtype`` (``"float32"``
    ///     or ``"float64"``) and ``nnz``. Changing it changes nothing else.
    ///
    /// Examples
    /// --------
    /// >>> scan(store_with_members).graph("connectivities").schema()
    /// {'name': 'connectivities', 'axis': 'cells', 'dtype': 'float32', 'nnz': 3}
    #[gen_stub(override_return_type(type_repr = "GraphSchema", imports = ()))]
    fn schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        graph_dict(py, self.handle.schema())
    }

    /// What the graph looks like, from metadata alone (no data is read).
    ///
    /// Returns
    /// -------
    /// dict
    ///     A new dict: ``n_rows`` and ``n_columns`` (cells), ``nnz`` (stored edges)
    ///     and ``dense_bytes`` (a dense cells x cells array). A value not known
    ///     without running the plan is ``None``.
    ///
    /// Examples
    /// --------
    /// >>> scan(store_with_members).graph("connectivities").estimate()
    /// {'n_rows': 2, 'n_columns': 2, 'nnz': 3, 'dense_bytes': 16}
    #[gen_stub(override_return_type(type_repr = "Estimate", imports = ()))]
    fn estimate<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        estimate_dict(py, self.handle.estimate())
    }

    /// Run the plan and return the graph as a SciPy CSR matrix.
    ///
    /// Parameters
    /// ----------
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes
    ///     it. The result counts, at the most it can be: how many cells or features a
    ///     filter on data keeps is only known once it ran.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does
    ///     not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread while the plan
    ///     runs; never for a plain ``scan``, which runs nothing.
    ///
    /// Returns
    /// -------
    /// scipy.sparse.csr_matrix
    ///     Cells x cells edge weights in the stored dtype; a copy the caller owns
    ///     (R2), handed over as ``Matrix.to_scipy``'s. A stored edge may weigh 0
    ///     (format.md section 7).
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: a ``memory_limit``, ``threads`` or ``progress`` that is not
    ///     accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).log1p(layer="counts", into="log1p").pca(layer="log1p", into="X_pca", n_components=1, seed=0).neighbors("X_pca", n_neighbors=2)
    /// >>> graph = atlas.graph("distances").to_scipy()
    /// >>> graph.shape, graph.dtype
    /// ((2, 2), dtype('float32'))
    #[pyo3(signature = (*, memory_limit = None, threads = None, progress = None))]
    #[gen_stub(override_return_type(type_repr = "scipy.sparse.csr_matrix", imports = ("scipy.sparse",)))]
    fn to_scipy<'py>(
        &self,
        py: Python<'py>,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let graph = self.read(py, "Graph.to_scipy", memory_limit, threads, progress)?;
        let n_cells = graph.n_cells();
        let cytoplex_store::Graph {
            indptr,
            indices,
            weights,
            ..
        } = graph;
        match weights {
            FloatValues::F32(data) => handoff::to_scipy(
                py,
                CsrMatrix {
                    n_cells,
                    n_features: n_cells,
                    indptr,
                    indices,
                    data,
                },
            ),
            FloatValues::F64(data) => handoff::to_scipy(
                py,
                CsrMatrix {
                    n_cells,
                    n_features: n_cells,
                    indptr,
                    indices,
                    data,
                },
            ),
        }
    }

    /// Run the plan and return the edges as a Polars ``DataFrame``.
    ///
    /// Parameters
    /// ----------
    /// memory_limit : str or int or None, default=None
    ///     The most memory this call may add to the process, as ``Atlas.collect`` takes
    ///     it. The result counts, at the most it can be: how many cells or features a
    ///     filter on data keeps is only known once it ran.
    /// threads : int or None, default=None
    ///     Threads that run the plan; ``None`` for one per CPU core. The result does
    ///     not depend on it (R11).
    /// progress : callable or None, default=None
    ///     Called as ``progress(done, total)`` on the calling thread while the plan
    ///     runs; never for a plain ``scan``, which runs nothing.
    ///
    /// Returns
    /// -------
    /// polars.DataFrame
    ///     One row per stored edge, row by row: ``source`` and ``target`` are cell
    ///     positions (``UInt32``, rows of ``cells.to_polars()`` and of ``to_scipy()``)
    ///     and ``weight`` the stored weight (``Float32`` or ``Float64``); a copy the
    ///     caller owns (R2), handed over as ``Table.to_polars``'s.
    ///
    /// Raises
    /// ------
    /// PlanError
    ///     ``CP-E215``: a ``memory_limit``, ``threads`` or ``progress`` that is not
    ///     accepted.
    /// MemoryLimitError
    ///     ``CP-E401``: the plan cannot run within ``memory_limit``.
    /// NotImplementedYetError
    ///     ``CP-E601``: the plan has a step the executor does not run yet.
    ///
    /// Examples
    /// --------
    /// >>> atlas = scan(store).log1p(layer="counts", into="log1p").pca(layer="log1p", into="X_pca", n_components=1, seed=0).neighbors("X_pca", n_neighbors=2)
    /// >>> atlas.graph("distances").to_edges().columns
    /// ['source', 'target', 'weight']
    #[pyo3(signature = (*, memory_limit = None, threads = None, progress = None))]
    #[gen_stub(override_return_type(type_repr = "polars.DataFrame", imports = ("polars",)))]
    fn to_edges<'py>(
        &self,
        py: Python<'py>,
        memory_limit: Option<&Bound<'_, PyAny>>,
        threads: Option<&Bound<'_, PyAny>>,
        progress: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let graph = self.read(py, "Graph.to_edges", memory_limit, threads, progress)?;
        let frame = handoff::edges(graph).map_err(|error| to_py_err(py, &error))?;
        handoff::to_polars(py, frame)
    }

    /// One line, from metadata only.
    fn __repr__(&self) -> String {
        let estimate = self.handle.estimate();
        let schema = self.handle.schema();
        format!(
            "<Graph '{}': {} x {} {}, nnz {}, {}>",
            schema.name,
            count(estimate.n_rows),
            count(estimate.n_columns),
            axis_name(schema.axis),
            count(estimate.nnz),
            float_dtype_name(schema.dtype),
        )
    }
}

/// A modality of a plan, a second feature space on the same cells: read-only and lazy.
///
/// Taken from ``Atlas.modality(name)``. Provisional: ``scan`` reads one modality at a
/// time (the folder ``modalities/<name>`` of a store with several is a store), so no
/// atlas has one yet. It has no method that changes it or the plan (R2).
///
/// Examples
/// --------
/// >>> scan(store).modality("adt")
/// Traceback (most recent call last):
/// ...
/// cytoplex.errors.MissingMemberError: CP-E109: no modality named 'adt' in the store at '...'...
#[gen_stub_pyclass(module = "cytoplex._cytoplex")]
#[pyclass(frozen, module = "cytoplex", name = "Modality")]
pub struct PyModality {
    handle: cytoplex_plan::Modality,
}

impl PyModality {
    /// Wrap a cytoplex-plan modality handle.
    pub fn new(handle: cytoplex_plan::Modality) -> Self {
        Self { handle }
    }
}

#[gen_stub_pymethods]
#[pymethods]
impl PyModality {
    /// The names of its layers.
    ///
    /// Returns
    /// -------
    /// list of str
    ///     A new list; reads no data.
    fn names(&self) -> Vec<String> {
        self.handle.names()
    }

    /// The modality's schema (provisional, as no atlas has one yet).
    ///
    /// Returns
    /// -------
    /// dict
    ///     A new dict with ``name``, ``n_features``, ``features`` (a table entry) and
    ///     ``layers`` (layer entries). Changing it changes nothing else.
    #[gen_stub(override_return_type(type_repr = "ModalitySchema", imports = ()))]
    fn schema<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        modality_dict(py, self.handle.schema())
    }

    /// What the modality looks like, from metadata alone (no data is read).
    ///
    /// Returns
    /// -------
    /// dict
    ///     A new dict: ``n_rows`` (cells), ``n_columns`` (features), ``nnz`` and
    ///     ``dense_bytes`` (``None``).
    #[gen_stub(override_return_type(type_repr = "Estimate", imports = ()))]
    fn estimate<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        estimate_dict(py, self.handle.estimate())
    }

    /// One line, from metadata only.
    fn __repr__(&self) -> String {
        let estimate = self.handle.estimate();
        format!(
            "<Modality '{}': {} cells x {} features>",
            self.handle.schema().name,
            count(estimate.n_rows),
            count(estimate.n_columns),
        )
    }
}

#[cfg(test)]
mod tests {
    use pyo3::PyClass;
    use pyo3::pyclass::boolean_struct::True;

    use super::{PyEmbedding, PyGraph, PyMatrix, PyModality, PyTable};

    fn frozen<T: PyClass<Frozen = True>>() {}

    /// Every handle is a frozen pyclass: PyO3 then refuses setters and `&mut self`
    /// methods at compile time (R2). This fails to compile if one is not frozen.
    #[test]
    fn handles_are_frozen() {
        frozen::<PyTable>();
        frozen::<PyMatrix>();
        frozen::<PyEmbedding>();
        frozen::<PyGraph>();
        frozen::<PyModality>();
    }
}
