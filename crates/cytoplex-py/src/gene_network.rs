//! Read the Polars frame of `score_gene_sets`: a network of gene sets (issue #37).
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
    let refuse = |value: String, problem: &str| {
        let accepted = "a frame with the text columns 'source' (the set) and 'target' (the \
                        feature) and, if the sets have weights, the numbers 'weight', without \
                        nulls";
        to_py_err(py, &invalid(METHOD, "network", value, problem, accepted))
    };
    if !network.is_instance(&py.import("polars")?.getattr("DataFrame")?)? {
        let error = wrong_type(METHOD, "a polars.DataFrame", network);
        return Err(to_py_err(py, &error));
    }
    let names: Vec<String> = network.getattr("columns")?.extract()?;
    let column = |name: &str| network.call_method1("get_column", (name,));
    let labels = |name: &str| -> PyResult<Vec<String>> {
        if !names.iter().any(|found| found == name) {
            return Err(refuse(format!("'{name}'"), "the frame has no such column"));
        }
        let series = column(name)?;
        let dtype = dtype_name(&series)?;
        if !matches!(dtype.as_str(), "String" | "Categorical" | "Enum") {
            let problem = format!("it has dtype {dtype}, not text");
            return Err(refuse(format!("'{name}'"), &problem));
        }
        text(py, &series)?
            .into_iter()
            .collect::<Option<Vec<String>>>()
            .ok_or_else(|| refuse(format!("'{name}'"), "it holds a null"))
    };
    let (sources, targets) = (labels("source")?, labels("target")?);
    let weights = if names.iter().any(|name| name == "weight") {
        let series = column("weight")?;
        if !series
            .getattr("dtype")?
            .call_method0("is_numeric")?
            .extract::<bool>()?
        {
            return Err(refuse("'weight'".to_owned(), "it does not hold numbers"));
        }
        let float = py.import("polars")?.getattr("Float64")?;
        series
            .call_method1("cast", (float,))?
            .call_method0("to_list")?
            .extract::<Vec<Option<f64>>>()?
            .into_iter()
            .collect::<Option<Vec<f64>>>()
            .ok_or_else(|| refuse("'weight'".to_owned(), "it holds a null"))?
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
