//! The QC metric constructors: `total_counts`, `genes_detected`, `total_counts_in`,
//! `percent_counts_in` (task 6.1) and `percent_counts_in_top_genes` (task 6.22), each a
//! `CellExpr` leaf, `cells_detected`, `gene_total_counts`, `gene_mean_counts` and
//! `percent_dropout`, each a `GeneExpr` leaf (task 6.13), and `is_outlier`, a boolean
//! `CellExpr` flagging values far from their group's median (task 6.22).
//!
//! Does: build `cytoplex_core::CellExpr::qc`, `GeneExpr::qc` and `CellExpr::is_outlier`
//! leaves, taking the gene set of the two gene-set metrics as a `GeneExpr` and the
//! expression `is_outlier` judges as a `CellExpr` (`CP-E205` for anything else).
//! Does not: check the layer or the gene set's columns (`Atlas.resolve` and the plan
//! do, at build), or compute the metrics (`cytoplex-algo`'s `qc`, when a plan reads them).

use cytoplex_core::{CellExpr, GeneExpr, GeneQcMetric, OutlierSide, QcMetric};
use cytoplex_error::CytoplexError;
use pyo3::exceptions::PyOverflowError;
use pyo3::prelude::*;
use pyo3::types::PyString;
use pyo3_stub_gen::derive::*;

use crate::atlas::wrong_type;
use crate::chain;
use crate::errors::to_py_err;
use crate::expr::{PyCellExpr, PyGeneExpr};

/// The QC leaf of `metric` on `layer`.
fn qc(py: Python<'_>, layer: Option<&str>, metric: QcMetric) -> PyResult<PyCellExpr> {
    CellExpr::qc(layer.map(str::to_owned), metric)
        .map(PyCellExpr::from_core)
        .map_err(|error| to_py_err(py, &error))
}

/// The gene set `genes` given to `function`: a `GeneExpr` (`CP-E205` otherwise).
fn gene_set(py: Python<'_>, function: &str, genes: &Bound<'_, PyAny>) -> PyResult<GeneExpr> {
    match genes.cast::<PyGeneExpr>() {
        Ok(genes) => Ok(genes.get().core().clone()),
        Err(_) => Err(to_py_err(
            py,
            &wrong_type(function, "a boolean GeneExpr", genes),
        )),
    }
}

/// Each cell's total count: the sum of its values over every gene, as a ``CellExpr``.
///
/// scanpy's ``total_counts`` (``scanpy.pp.calculate_qc_metrics``), computed when a
/// plan reads it, over the genes present then, so it never goes stale. Summed in
/// ``float64`` (scanpy: ``float32``).
///
/// Parameters
/// ----------
/// layer : str or None, default=None
///     The layer to sum. ``None`` reads the plan's default layer
///     (``Atlas.with_default_layer``).
///
/// Returns
/// -------
/// CellExpr
///     A numeric expression that reads nothing until a plan using it runs.
///
/// Examples
/// --------
/// >>> total_counts(layer="counts") > 500
/// total_counts(layer='counts') > 500
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (*, layer = None))]
#[gen_stub(override_return_type(type_repr = "CellExpr[Numeric]", imports = ()))]
pub fn total_counts(py: Python<'_>, layer: Option<&str>) -> PyResult<PyCellExpr> {
    qc(py, layer, QcMetric::TotalCounts)
}

/// Each cell's number of genes with a non-zero value, as a ``CellExpr``.
///
/// scanpy's ``n_genes_by_counts`` (``scanpy.pp.calculate_qc_metrics``), computed when
/// a plan reads it, over the genes present then, so it never goes stale.
///
/// Parameters
/// ----------
/// layer : str or None, default=None
///     The layer to count in. ``None`` reads the plan's default layer
///     (``Atlas.with_default_layer``).
///
/// Returns
/// -------
/// CellExpr
///     A numeric (``UInt32``) expression that reads nothing until a plan using it runs.
///
/// Examples
/// --------
/// >>> genes_detected(layer="counts") >= 200
/// genes_detected(layer='counts') >= 200
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (*, layer = None))]
#[gen_stub(override_return_type(type_repr = "CellExpr[Numeric]", imports = ()))]
pub fn genes_detected(py: Python<'_>, layer: Option<&str>) -> PyResult<PyCellExpr> {
    qc(py, layer, QcMetric::GenesDetected)
}

/// Each cell's total count over a gene set, as a ``CellExpr``.
///
/// scanpy's ``total_counts_<qc_var>`` (``scanpy.pp.calculate_qc_metrics``), computed
/// when a plan reads it, over the genes present then, so it never goes stale. Summed
/// in ``float64`` (scanpy: ``float32``).
///
/// Parameters
/// ----------
/// genes : GeneExpr
///     The gene set: a boolean expression on gene-table columns, such as
///     ``gene_column('symbol').str.starts_with('MT-')``. A gene where it is null is
///     not in the set. Checked when the plan is built.
/// layer : str or None, default=None
///     The layer to sum. ``None`` reads the plan's default layer
///     (``Atlas.with_default_layer``).
///
/// Returns
/// -------
/// CellExpr
///     A numeric expression that reads nothing until a plan using it runs.
///
/// Raises
/// ------
/// ExpressionError
///     ``CP-E205`` if ``genes`` is not a ``GeneExpr`` or not boolean (a column of
///     unknown dtype is checked when the plan is built, as is an expression that
///     reads matrix values).
///
/// Examples
/// --------
/// >>> total_counts_in(gene_column("symbol").str.starts_with("MT-"))
/// total_counts_in(gene_column('symbol').str.starts_with('MT-'))
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (genes, /, *, layer = None))]
#[gen_stub(override_return_type(type_repr = "CellExpr[Numeric]", imports = ()))]
pub fn total_counts_in(
    py: Python<'_>,
    #[gen_stub(override_type(type_repr = "_GeneExprBoolean", imports = ()))] genes: &Bound<
        '_,
        PyAny,
    >,
    layer: Option<&str>,
) -> PyResult<PyCellExpr> {
    let genes = gene_set(py, "total_counts_in", genes)?;
    qc(py, layer, QcMetric::TotalCountsIn { genes })
}

/// Each cell's percentage of counts in a gene set, as a ``CellExpr``.
///
/// scanpy's ``pct_counts_<qc_var>`` (``scanpy.pp.calculate_qc_metrics``):
/// ``total_counts_in(genes) / total_counts() * 100``, ``NaN`` for a cell without
/// counts. Computed when a plan reads it, over the genes present then, so it never
/// goes stale; in ``float64`` (scanpy: ``float32``).
///
/// Parameters
/// ----------
/// genes : GeneExpr
///     The gene set: a boolean expression on gene-table columns, such as
///     ``gene_column('symbol').str.starts_with('MT-')``. A gene where it is null is
///     not in the set. Checked when the plan is built.
/// layer : str or None, default=None
///     The layer to sum. ``None`` reads the plan's default layer
///     (``Atlas.with_default_layer``).
///
/// Returns
/// -------
/// CellExpr
///     A numeric expression that reads nothing until a plan using it runs.
///
/// Raises
/// ------
/// ExpressionError
///     ``CP-E205`` if ``genes`` is not a ``GeneExpr`` or not boolean (a column of
///     unknown dtype is checked when the plan is built, as is an expression that
///     reads matrix values).
///
/// Examples
/// --------
/// >>> mitochondrial = gene_column("symbol").str.starts_with("MT-")
/// >>> percent_counts_in(mitochondrial, layer="counts") < 5
/// percent_counts_in(gene_column('symbol').str.starts_with('MT-'), layer='counts') < 5
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (genes, /, *, layer = None))]
#[gen_stub(override_return_type(type_repr = "CellExpr[Numeric]", imports = ()))]
pub fn percent_counts_in(
    py: Python<'_>,
    #[gen_stub(override_type(type_repr = "_GeneExprBoolean", imports = ()))] genes: &Bound<
        '_,
        PyAny,
    >,
    layer: Option<&str>,
) -> PyResult<PyCellExpr> {
    let genes = gene_set(py, "percent_counts_in", genes)?;
    qc(py, layer, QcMetric::PercentCountsIn { genes })
}

/// Each cell's share of its counts in its ``n`` highest genes, in percent, as a
/// ``CellExpr``.
///
/// scanpy's ``pct_counts_in_top_<n>_genes`` (``scanpy.pp.calculate_qc_metrics(...,
/// percent_top=(n,))``): the sum of the cell's ``n`` highest values over its total
/// count, times 100, computed when a plan reads it, over the genes present then, so it
/// never goes stale. Summed in ``float64``. A cell with ``n`` or fewer genes
/// detected has all its counts in its top ``n`` (scanpy raises when ``n`` exceeds the
/// number of genes); a cell without counts gets ``NaN``, as scanpy's ``0 / 0``.
///
/// Parameters
/// ----------
/// n : int
///     How many of the cell's highest values to sum, 1 or more (scanpy's
///     ``percent_top`` entries, one expression each).
/// layer : str or None, default=None
///     The layer to read. ``None`` reads the plan's default layer
///     (``Atlas.with_default_layer``).
///
/// Returns
/// -------
/// CellExpr
///     A numeric expression that reads nothing until a plan using it runs.
///
/// Raises
/// ------
/// PlanError
///     ``CP-E215`` if ``n`` is below 1 or above ``2**64 - 1``.
///
/// Examples
/// --------
/// >>> percent_counts_in_top_genes(50, layer="counts") < 60
/// percent_counts_in_top_genes(50, layer='counts') < 60
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (n, /, *, layer = None))]
#[gen_stub(override_return_type(type_repr = "CellExpr[Numeric]", imports = ()))]
pub fn percent_counts_in_top_genes(
    py: Python<'_>,
    #[gen_stub(override_type(type_repr = "builtins.int", imports = ()))] n: &Bound<'_, PyAny>,
    layer: Option<&str>,
) -> PyResult<PyCellExpr> {
    // An int outside `u64` is refused as 0 is; a value that is not an int stays Python's
    // `TypeError`.
    let n = match n.extract::<u64>() {
        Ok(n) => n,
        Err(error) if error.is_instance_of::<PyOverflowError>(py) => {
            let error = chain::refuse(
                "percent_counts_in_top_genes",
                "n",
                n,
                "it is negative or above 2^64 - 1",
                "an integer, 1 or more",
            )?;
            return Err(to_py_err(py, &error));
        }
        Err(error) => return Err(error),
    };
    qc(py, layer, QcMetric::PercentCountsInTopGenes { n })
}

/// Whether each cell's value of ``expr`` is an outlier: more than ``n_mads`` median
/// absolute deviations from the median, as a boolean ``CellExpr``.
///
/// The median and the MAD are taken over the cells reaching the step that reads the
/// flag (one pass over them before the step), per group of the cell column ``by``.
/// A value is an outlier when it is below ``median - n_mads * mad`` or above
/// ``median + n_mads * mad`` (strictly), with ``mad = constant * median(|x - median|)``.
/// This is scater's ``isOutlier(x, nmads=n_mads, type=side, batch=by)`` with
/// ``constant=1.4826`` (R's ``mad``), and the scanpy workflow of the single-cell best
/// practices book (``is_outlier(adata, metric, nmads)``, scipy's
/// ``median_abs_deviation``) with the default ``constant=1``. Null and ``NaN`` values
/// are left out of the medians and get a null flag, as do cells whose group is null
/// (scater: ``NA``). A filter keeps only true rows (R9), so
/// ``atlas.filter(~is_outlier(...))`` also drops cells with a null flag.
///
/// Parameters
/// ----------
/// expr : CellExpr
///     The numeric cell expression to judge, such as ``total_counts().log1p()``. It
///     may not hold ``is_outlier`` itself.
/// n_mads : float
///     How many MADs from the median a value must lie, 0 or more (the book uses 5,
///     and 3 for the mitochondrial share; scater's default is 3).
/// by : str or None, default=None
///     A cell column (such as the sample) whose groups each get their own median and
///     MAD (scater's ``batch``). ``None`` takes one median over every cell.
/// side : {"both", "lower", "higher"}, default="both"
///     Which values count: both tails, or only values below (``"lower"``) or above
///     (``"higher"``) the median (scater's ``type``).
/// constant : float, default=1.0
///     The MAD's scale factor, above 0: ``1.0`` is scipy's ``median_abs_deviation``
///     (the book), ``1.4826`` is R's ``mad`` (scater).
///
/// Returns
/// -------
/// CellExpr
///     A boolean expression that reads nothing until a plan using it runs.
///
/// Raises
/// ------
/// ExpressionError
///     ``CP-E205`` if ``expr`` is not a ``CellExpr``, not numeric, or holds
///     ``is_outlier``.
/// PlanError
///     ``CP-E215`` if ``n_mads`` is negative or not finite, or ``constant`` is not a
///     finite number above 0.
/// ResolutionError
///     ``CP-E214`` if ``side`` is not ``"both"``, ``"lower"`` or ``"higher"``.
///
/// Examples
/// --------
/// >>> is_outlier(total_counts().log1p(), 5, by="sample")
/// is_outlier(total_counts().log1p(), 5.0, by='sample')
/// >>> mitochondrial = gene_column("symbol").str.starts_with("MT-")
/// >>> is_outlier(percent_counts_in(mitochondrial), 3, side="higher", constant=1.4826)
/// is_outlier(percent_counts_in(gene_column('symbol').str.starts_with('MT-')), 3.0, side='higher', constant=1.4826)
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (expr, n_mads, /, *, by = None, side = "both", constant = 1.0))]
#[gen_stub(override_return_type(type_repr = "CellExpr[Boolean]", imports = ()))]
pub fn is_outlier(
    py: Python<'_>,
    #[gen_stub(override_type(type_repr = "_CellExprNumeric", imports = ()))] expr: &Bound<
        '_,
        PyAny,
    >,
    n_mads: f64,
    by: Option<&str>,
    #[gen_stub(override_type(type_repr = "typing.Literal[\"both\", \"lower\", \"higher\"]", imports = ("typing",)))]
    side: &str,
    constant: f64,
) -> PyResult<PyCellExpr> {
    let input = match expr.cast::<PyCellExpr>() {
        Ok(expr) => expr.get().core().clone(),
        Err(_) => {
            return Err(to_py_err(
                py,
                &wrong_type("is_outlier", "a numeric CellExpr", expr),
            ));
        }
    };
    let Some(side) = OutlierSide::from_name(side) else {
        let error = CytoplexError::InvalidChoice {
            function: "is_outlier".to_owned(),
            parameter: "side".to_owned(),
            value: PyString::new(py, side).repr()?.to_string(),
            accepted: vec!["both".to_owned(), "lower".to_owned(), "higher".to_owned()],
        };
        return Err(to_py_err(py, &error));
    };
    CellExpr::is_outlier(&input, n_mads, by.map(str::to_owned), side, constant)
        .map(PyCellExpr::from_core)
        .map_err(|error| to_py_err(py, &error))
}

/// The per-gene QC leaf of `metric` on `layer` (task 6.13).
fn gene_qc(layer: Option<&str>, metric: GeneQcMetric) -> PyGeneExpr {
    PyGeneExpr::from_core(GeneExpr::qc(layer.map(str::to_owned), metric))
}

/// Each gene's number of cells with a non-zero value, as a ``GeneExpr``.
///
/// scanpy's ``n_cells_by_counts`` (``scanpy.pp.calculate_qc_metrics``), computed when
/// a plan reads it, over the cells present then (one pass over them), so it never goes
/// stale. ``atlas.filter(cells_detected() >= 3)`` is scanpy's
/// ``filter_genes(min_cells=3)``.
///
/// Parameters
/// ----------
/// layer : str or None, default=None
///     The layer to count in. ``None`` reads the plan's default layer
///     (``Atlas.with_default_layer``).
///
/// Returns
/// -------
/// GeneExpr
///     A numeric (``UInt32``) expression that reads nothing until a plan using it runs.
///
/// Examples
/// --------
/// >>> cells_detected(layer="counts") >= 3
/// cells_detected(layer='counts') >= 3
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (*, layer = None))]
#[gen_stub(override_return_type(type_repr = "GeneExpr[Numeric]", imports = ()))]
pub fn cells_detected(layer: Option<&str>) -> PyGeneExpr {
    gene_qc(layer, GeneQcMetric::CellsDetected)
}

/// Each gene's total count: the sum of its values over every cell, as a ``GeneExpr``.
///
/// scanpy's per-gene ``total_counts`` (``scanpy.pp.calculate_qc_metrics``), computed
/// when a plan reads it, over the cells present then (one pass over them), so it never
/// goes stale. Summed in ``float64`` (scanpy: ``float32``). scanpy's
/// ``log1p_total_counts`` is ``gene_total_counts().log1p()``.
///
/// Parameters
/// ----------
/// layer : str or None, default=None
///     The layer to sum. ``None`` reads the plan's default layer
///     (``Atlas.with_default_layer``).
///
/// Returns
/// -------
/// GeneExpr
///     A numeric expression that reads nothing until a plan using it runs.
///
/// Examples
/// --------
/// >>> gene_total_counts(layer="counts").log1p()
/// gene_total_counts(layer='counts').log1p()
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (*, layer = None))]
#[gen_stub(override_return_type(type_repr = "GeneExpr[Numeric]", imports = ()))]
pub fn gene_total_counts(layer: Option<&str>) -> PyGeneExpr {
    gene_qc(layer, GeneQcMetric::TotalCounts)
}

/// Each gene's mean value over every cell, as a ``GeneExpr``.
///
/// scanpy's ``mean_counts`` (``scanpy.pp.calculate_qc_metrics``):
/// ``gene_total_counts() / <number of cells>``, zeros included, ``NaN`` without
/// cells. Computed when a plan reads it, over the cells present then (one pass over
/// them), so it never goes stale; in ``float64`` (scanpy: ``float32``). scanpy's
/// ``log1p_mean_counts`` is ``gene_mean_counts().log1p()``.
///
/// Parameters
/// ----------
/// layer : str or None, default=None
///     The layer to average. ``None`` reads the plan's default layer
///     (``Atlas.with_default_layer``).
///
/// Returns
/// -------
/// GeneExpr
///     A numeric expression that reads nothing until a plan using it runs.
///
/// Examples
/// --------
/// >>> gene_mean_counts(layer="counts") > 0.1
/// gene_mean_counts(layer='counts') > 0.1
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (*, layer = None))]
#[gen_stub(override_return_type(type_repr = "GeneExpr[Numeric]", imports = ()))]
pub fn gene_mean_counts(layer: Option<&str>) -> PyGeneExpr {
    gene_qc(layer, GeneQcMetric::MeanCounts)
}

/// Each gene's percentage of cells without a value, as a ``GeneExpr``.
///
/// scanpy's ``pct_dropout_by_counts`` (``scanpy.pp.calculate_qc_metrics``):
/// ``(1 - cells_detected() / <number of cells>) * 100``, ``NaN`` without cells.
/// Computed when a plan reads it, over the cells present then (one pass over them),
/// so it never goes stale.
///
/// Parameters
/// ----------
/// layer : str or None, default=None
///     The layer to count in. ``None`` reads the plan's default layer
///     (``Atlas.with_default_layer``).
///
/// Returns
/// -------
/// GeneExpr
///     A numeric expression that reads nothing until a plan using it runs.
///
/// Examples
/// --------
/// >>> percent_dropout(layer="counts") < 99
/// percent_dropout(layer='counts') < 99
#[gen_stub_pyfunction]
#[pyfunction]
#[pyo3(signature = (*, layer = None))]
#[gen_stub(override_return_type(type_repr = "GeneExpr[Numeric]", imports = ()))]
pub fn percent_dropout(layer: Option<&str>) -> PyGeneExpr {
    gene_qc(layer, GeneQcMetric::PercentDropout)
}
