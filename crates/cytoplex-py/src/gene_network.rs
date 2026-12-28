//! Read the Polars frame of `score_gene_sets`, `over_representation` and `gsea`: a network of
//! gene sets (issues #37, #92).
//!
//! Does: copy the columns `source`, `target` and, if there, `weight` of a
//! `polars.DataFrame` once, as rows; warn of listed genes that are no feature.
//! Does not: find the targets among the features, or check pairs and weights (the plan
//! does).

use std::ffi::CString;

use cytoplex_plan::NetworkRow;
use pyo3::exceptions::PyUserWarning;
use pyo3::prelude::*;

use crate::atlas::wrong_type;
use crate::errors::to_py_err;
use crate::join_frame::{dtype_name, text};
use crate::terminal::invalid;

const METHOD: &str = "score_gene_sets";

/// The genes a warning names.
const SHOWN_GENES: usize = 10;

/// The rows of `network`.
///
/// # Errors
/// `CP-E205` for anything but a `polars.DataFrame`; `CP-E215` for a missing `source` or
/// `target` column, one that is not text, a `weight` that is not a number, or a null.
pub(crate) fn rows(py: Python<'_>, network: &Bound<'_, PyAny>) -> PyResult<Vec<NetworkRow>> {
    let accepted = "a frame with the text columns 'source' (the set) and 'target' (the \
                    feature) and, if the sets have weights, the numbers 'weight', without \
                    nulls";
    let refuse = |value: &str, problem: &str| {
        to_py_err(
            py,
            &invalid(METHOD, "network", value.to_owned(), problem, accepted),
        )
    };
    let (sources, targets) = labels(py, METHOD, network, accepted)?;
    let names: Vec<String> = network.getattr("columns")?.extract()?;
    let weights = if names.iter().any(|name| name == "weight") {
        let series = network.call_method1("get_column", ("weight",))?;
        if !series
            .getattr("dtype")?
            .call_method0("is_numeric")?
            .extract::<bool>()?
        {
            return Err(refuse("'weight'", "it does not hold numbers"));
        }
        let float = py.import("polars")?.getattr("Float64")?;
        series
            .call_method1("cast", (float,))?
            .call_method0("to_list")?
            .extract::<Vec<Option<f64>>>()?
            .into_iter()
            .collect::<Option<Vec<f64>>>()
            .ok_or_else(|| refuse("'weight'", "it holds a null"))?
    } else {
        vec![1.0; sources.len()]
    };
    Ok(sources
        .into_iter()
        .zip(targets)
        .zip(weights)
        .map(|((source, target), weight)| (source, target, weight))
        .collect())
}

/// The columns `source` and `target` of `network`, given to `method`.
///
/// # Errors
/// `CP-E205` for anything but a `polars.DataFrame`; `CP-E215`, which says to pass
/// `accepted`, for a missing column, one that is not text, or a null.
pub(crate) fn labels(
    py: Python<'_>,
    method: &str,
    network: &Bound<'_, PyAny>,
    accepted: &str,
) -> PyResult<(Vec<String>, Vec<String>)> {
    if !network.is_instance(&py.import("polars")?.getattr("DataFrame")?)? {
        let error = wrong_type(method, "a polars.DataFrame", network);
        return Err(to_py_err(py, &error));
    }
    let column = |name| text_column(py, method, "network", network, name, accepted);
    Ok((column("source")?, column("target")?))
}

/// The text column `name` of the frame given as argument `parameter` of `method`.
///
/// # Errors
/// `CP-E215`, which says to pass `accepted`, for a missing column, one that is not text, or a
/// null.
pub(crate) fn text_column(
    py: Python<'_>,
    method: &str,
    parameter: &str,
    frame: &Bound<'_, PyAny>,
    name: &str,
    accepted: &str,
) -> PyResult<Vec<String>> {
    let refuse = |problem: &str| {
        let value = format!("'{name}'");
        to_py_err(py, &invalid(method, parameter, value, problem, accepted))
    };
    let names: Vec<String> = frame.getattr("columns")?.extract()?;
    if !names.iter().any(|found| found == name) {
        return Err(refuse("the frame has no such column"));
    }
    let series = frame.call_method1("get_column", (name,))?;
    let dtype = dtype_name(&series)?;
    if !matches!(dtype.as_str(), "String" | "Categorical" | "Enum") {
        return Err(refuse(&format!("it has dtype {dtype}, not text")));
    }
    text(py, &series)?
        .into_iter()
        .collect::<Option<Vec<String>>>()
        .ok_or_else(|| refuse("it holds a null"))
}

/// Raise a `UserWarning` that names the genes `method` ignores, as scanpy warns.
pub(crate) fn warn_ignored(py: Python<'_>, method: &str, missing: &[String]) -> PyResult<()> {
    if missing.is_empty() {
        return Ok(());
    }
    let mut shown = missing
        .iter()
        .take(SHOWN_GENES)
        .map(|name| format!("'{name}'"))
        .collect::<Vec<_>>()
        .join(", ");
    if missing.len() > SHOWN_GENES {
        shown.push_str(&format!(", ... {} more", missing.len() - SHOWN_GENES));
    }
    let message = format!(
        "{method} ignores {} genes that are no features of the plan: {shown}",
        missing.len()
    );
    let message = CString::new(message.replace('\0', " ")).unwrap_or_default();
    PyErr::warn(py, &py.get_type::<PyUserWarning>(), &message, 1)
}
