//! The empty droplets of `normalize_dsb` (issue #61): run a plan on the raw matrix for the
//! background of each protein, and read that frame back.
//!
//! Does: cut the raw plan to the proteins of the cells' atlas, leave out its cells and the
//! droplets outside the range of counts, fold the rest into means and standard deviations as
//! they stream by; copy the columns `feature_id`, `mean` and `std` of a `polars.DataFrame`
//! once.
//! Does not: check the values or find the features in the plan (the plan does).

use std::collections::HashSet;
use std::ffi::CString;
use std::mem::size_of;
use std::sync::Arc;

use cytoplex_core::{Axis, BinaryOp, CellExpr, Literal, QcMetric};
use cytoplex_error::CytoplexError;
use cytoplex_exec::{DsbBackground, ExecuteOptions, Pipeline};
use cytoplex_plan::{Member, Output, Plan, Returned};
use cytoplex_store::CellBlock;
use polars::prelude::{DataFrame, IntoColumn, NamedFrom, Series};
use pyo3::exceptions::PyUserWarning;
use pyo3::prelude::*;

use crate::atlas::wrong_type;
use crate::data_access::{
    RunArgs, axis_ids_staged, count_within, polars_error, present_features, refuse,
};
use crate::errors::to_py_err;
use crate::handoff;
use crate::join_frame::{dtype_name, text};
use crate::run::run_with;
use crate::terminal::{self, invalid};

const METHOD: &str = "normalize_dsb";
const FUNCTION: &str = "Atlas.dsb_background";

/// Which droplets are empty: those with counts from `min_counts` to below `max_counts`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct EmptyRange {
    pub(crate) min_counts: f64,
    pub(crate) max_counts: f64,
}

/// The background of each feature of `cells` (or of `raw`) in the empty droplets of `raw`, as
/// a frame: `feature_id`, `mean`, `std` and `n_droplets`.
///
/// # Errors
/// `CP-E215` for a range that holds nothing, a feature of `cells` that `raw` lacks, cells
/// that are not in the store of `raw` and fewer than 2 empty droplets; any error of a run.
pub(crate) fn background<'py>(
    py: Python<'py>,
    raw: &Arc<Plan>,
    cells: Option<&Arc<Plan>>,
    layer: Option<&str>,
    range: EmptyRange,
    args: RunArgs<'_, 'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let EmptyRange {
        min_counts,
        max_counts,
    } = range;
    // Polars orders NaN above every number, so every droplet would pass.
    if min_counts.is_nan() || min_counts < 0.0 {
        let problem = "a droplet cannot have fewer counts than this";
        let accepted = "a number of at least 0, such as 32";
        return Err(refuse(
            py,
            FUNCTION,
            "min_counts",
            &min_counts.to_string(),
            problem,
            accepted,
        ));
    }
    if max_counts.is_nan() || max_counts <= min_counts {
        let problem = "an empty droplet has at least min_counts and fewer counts than this";
        let accepted = "a number above min_counts, such as 1000";
        return Err(refuse(
            py,
            FUNCTION,
            "max_counts",
            &max_counts.to_string(),
            problem,
            accepted,
        ));
    }
    let to_py = |error: CytoplexError| to_py_err(py, &error);
    let layer = raw.input_layer("dsb_background", layer).map_err(to_py)?;
    let mut limit = terminal::memory_limit(py, FUNCTION, args.memory_limit)?;
    let mut droplets = Arc::clone(raw);
    if let Some(cells) = cells {
        let checked = terminal::Limit::Checked(limit);
        // The features a filter on data leaves are known only from a run.
        let (ids, features, memory) = axis_ids_staged(py, FUNCTION, cells, args, checked)?;
        check_features(raw, &features).map_err(to_py)?;
        droplets = droplets.select_features(features).map_err(to_py)?;
        // The IDs move from that frame into the filter that names them.
        let named = ids.len() as u64 * size_of::<Literal>() as u64;
        limit = limit.map(|limit| limit.beside(memory.saturating_add(named)));
        let n_cells = ids.len();
        let first = ids.first().cloned();
        let ids: Arc<[Literal]> = ids.into_iter().map(Literal::String).collect();
        let is_cell = CellExpr::column("cell_id").is_in(ids).map_err(to_py)?;
        // Cells named in another way would all count as droplets. A filter of `raw` may have
        // taken the cells out already, so they are looked for in the store.
        if let Some(first) = first
            && raw.root().is_stored()
        {
            let scan = std::iter::successors(Some(raw), |plan| plan.input()).last();
            let found = (scan.unwrap_or(raw))
                .filter_cells(&is_cell)
                .map_err(to_py)?;
            let checked = terminal::Limit::Checked(limit);
            let n_found = count_within(py, FUNCTION, &found, Axis::Cells, args, checked)?;
            if n_found == 0 {
                let value = format!("({n_cells} cells, the first '{first}')");
                let problem = "no cell_id of it is in the raw store, so its cells would count \
                               as empty droplets";
                let accepted = "the cells of the same sample, with the same cell_id as in the \
                                raw matrix, or None if no droplet of this plan holds a cell";
                return Err(refuse(py, FUNCTION, "cells", &value, problem, accepted));
            }
            if n_found < n_cells as u64 {
                let message = format!(
                    "{FUNCTION}: {} of the {n_cells} cells are not in the raw store by their \
                     cell_id. If they are in it by another name, they may count as empty droplets",
                    n_cells as u64 - n_found
                );
                let message = CString::new(message).unwrap_or_default();
                PyErr::warn(py, &py.get_type::<PyUserWarning>(), &message, 1)?;
            }
        }
        droplets = (is_cell.not())
            .and_then(|other| droplets.filter_cells(&other))
            .map_err(to_py)?;
    }
    let droplets = in_range(&droplets, &layer, range).map_err(to_py)?;

    let (background, ids) = fold_droplets(
        py,
        FUNCTION,
        &droplets,
        layer,
        terminal::Limit::Checked(limit),
        args,
        3,
        |background: &mut Option<DsbBackground>, layer, values| {
            background
                .get_or_insert_with(|| DsbBackground::new(values.n_features() as usize))
                .fold(layer, values)
        },
    )?;
    let background = background
        .filter(|background| background.n_droplets() >= 2)
        .ok_or_else(|| {
            let value = max_counts.to_string();
            let problem = format!(
                "fewer than 2 droplets are empty: have at least min_counts={min_counts} counts, \
                 fewer than max_counts and are none of the cells"
            );
            let accepted = "a scan of the raw (unfiltered) matrix, or a wider range of counts";
            refuse(py, FUNCTION, "max_counts", &value, &problem, accepted)
        })?;
    let n_droplets = vec![background.n_droplets(); ids.len()];
    let frame = DataFrame::new_infer_height(vec![
        Series::new("feature_id".into(), ids).into_column(),
        Series::new("mean".into(), background.means()).into_column(),
        Series::new("std".into(), background.stds()).into_column(),
        Series::new("n_droplets".into(), n_droplets).into_column(),
    ])
    .map_err(|error| polars_error(py, raw, &error))?;
    handoff::to_polars(py, frame)
}

/// `CP-E215` if one of `cells`, the features of the cells' plan, is not one of `raw`.
fn check_features(raw: &Plan, cells: &[String]) -> Result<(), CytoplexError> {
    let known: HashSet<&str> = raw.features().iter().map(String::as_str).collect();
    let mut missing = (cells.iter()).filter(|id| !known.contains(id.as_str()));
    let Some(first) = missing.next() else {
        return Ok(());
    };
    let problem = format!(
        "{} of its {} features are not in the raw plan, such as '{first}'",
        missing.count() + 1,
        cells.len()
    );
    Err(invalid(
        FUNCTION,
        "cells",
        format!("({} features)", cells.len()),
        &problem,
        "the proteins of the cells alone, with the same feature_id as in the raw matrix",
    ))
}

/// Run `droplets` and give the blocks of `layer` to `fold` in stream order: what it made of
/// them (`None` without a block), and the features they have. `columns` is the number of
/// feature columns the caller returns, for the memory limit.
#[allow(clippy::too_many_arguments)]
pub(crate) fn fold_droplets<T: Send + 'static>(
    py: Python<'_>,
    function: &str,
    droplets: &Arc<Plan>,
    layer: String,
    limit: terminal::Limit<'_, '_>,
    args: RunArgs<'_, '_>,
    columns: usize,
    mut fold: impl FnMut(&mut Option<T>, &str, &CellBlock) -> Result<(), CytoplexError> + Send + 'static,
) -> PyResult<(Option<T>, Vec<String>)> {
    let returned = Returned::Columns(Axis::Features, columns).memory(droplets);
    let output = Output::members(droplets, vec![Member::Layer(layer.clone())])
        .map_err(|error| to_py_err(py, &error))?;
    let run = terminal::output_run_arguments(
        py,
        function,
        output,
        limit,
        args.threads,
        args.progress,
        returned,
    )?;
    let (folded, features) = run_with(
        py,
        &run.physical,
        run.threads,
        args.progress,
        move |pipeline: &Pipeline, options: ExecuteOptions| {
            let mut stream = pipeline.run(options)?;
            let mut folded = None;
            while let Some(block) = stream.next() {
                let block = block?;
                if let Some(values) = block.layers.get(&layer) {
                    fold(&mut folded, &layer, values)?;
                }
                stream.recycle(block);
            }
            Ok((folded, stream.features().cloned()))
        },
    )?;
    let ids = present_features(&run.staged.plan, features.as_ref());
    Ok((folded, ids))
}

/// `chosen`, or a `total` that is negative, infinite or NaN (which Polars orders above every
/// number): such a droplet holds a value that is no count, so it stays for that value to be
/// refused instead of the droplet missing unseen.
pub(crate) fn or_no_count(chosen: &CellExpr, total: &CellExpr) -> Result<CellExpr, CytoplexError> {
    let infinite = Literal::Float(f64::INFINITY);
    let above = CellExpr::binary(total.clone(), BinaryOp::GtEq, infinite)?;
    let below = CellExpr::binary(total.clone(), BinaryOp::Lt, Literal::Float(0.0))?;
    let no_count = CellExpr::binary(above, BinaryOp::Or, below)?;
    CellExpr::binary(chosen.clone(), BinaryOp::Or, no_count)
}

/// `plan` with only the droplets whose counts of `layer` are in `range`, and those
/// [`or_no_count`] keeps for [`DsbBackground::fold`] to refuse.
fn in_range(plan: &Arc<Plan>, layer: &str, range: EmptyRange) -> Result<Arc<Plan>, CytoplexError> {
    let total = CellExpr::qc(Some(layer.to_owned()), QcMetric::TotalCounts)?;
    let some = CellExpr::binary(
        total.clone(),
        BinaryOp::GtEq,
        Literal::Float(range.min_counts),
    )?;
    let few = CellExpr::binary(
        total.clone(),
        BinaryOp::Lt,
        Literal::Float(range.max_counts),
    )?;
    let empty = CellExpr::binary(some, BinaryOp::And, few)?;
    plan.filter_cells(&or_no_count(&empty, &total)?)
}

/// The feature IDs, means and standard deviations of the frame [`background`] gives.
///
/// # Errors
/// `CP-E205` for anything but a `polars.DataFrame`; `CP-E215` for a missing column, one of
/// another type or a null.
pub(crate) fn columns(
    py: Python<'_>,
    background: &Bound<'_, PyAny>,
) -> PyResult<(Vec<String>, Vec<f64>, Vec<f64>)> {
    let refuse = |name: &str, problem: &str| {
        let accepted = "the frame dsb_background() gives: the text column 'feature_id' and the \
                        numbers 'mean' and 'std', without nulls";
        let value = format!("'{name}'");
        to_py_err(py, &invalid(METHOD, "background", value, problem, accepted))
    };
    let polars = py.import("polars")?;
    if !background.is_instance(&polars.getattr("DataFrame")?)? {
        let error = wrong_type(METHOD, "a polars.DataFrame", background);
        return Err(to_py_err(py, &error));
    }
    let names: Vec<String> = background.getattr("columns")?.extract()?;
    let column = |name: &str| {
        if names.iter().any(|found| found == name) {
            background.call_method1("get_column", (name,))
        } else {
            Err(refuse(name, "the frame has no such column"))
        }
    };
    let ids = column("feature_id")?;
    let dtype = dtype_name(&ids)?;
    if !matches!(dtype.as_str(), "String" | "Categorical" | "Enum") {
        let problem = format!("it has dtype {dtype}, not text");
        return Err(refuse("feature_id", &problem));
    }
    let ids = text(py, &ids)?
        .into_iter()
        .collect::<Option<Vec<String>>>()
        .ok_or_else(|| refuse("feature_id", "it holds a null"))?;
    let numbers = |name: &str| -> PyResult<Vec<f64>> {
        let values = column(name)?;
        let numeric = values.getattr("dtype")?.call_method0("is_numeric")?;
        if !numeric.extract::<bool>()? {
            return Err(refuse(name, "it does not hold numbers"));
        }
        values
            .call_method1("cast", (polars.getattr("Float64")?,))?
            .call_method0("to_list")?
            .extract::<Vec<Option<f64>>>()?
            .into_iter()
            .collect::<Option<Vec<f64>>>()
            .ok_or_else(|| refuse(name, "it holds a null"))
    };
    Ok((ids, numbers("mean")?, numbers("std")?))
}
