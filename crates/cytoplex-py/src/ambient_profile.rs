//! Read the Polars frame of `remove_ambient`: the ambient profile (issue #39).
//!
//! Does: copy the columns `feature_id` and `counts` of a `polars.DataFrame` once.
//! Does not: check the values or find the features in the plan (the plan does).

use pyo3::prelude::*;

use crate::atlas::wrong_type;
use crate::errors::to_py_err;
use crate::join_frame::{dtype_name, text};
use crate::terminal::invalid;

const METHOD: &str = "remove_ambient";

/// The feature IDs and counts of `profile`.
///
/// # Errors
/// `CP-E205` for anything but a `polars.DataFrame`; `CP-E215` for a missing column, one of
/// another type or a null.
pub(crate) fn columns(
    py: Python<'_>,
    profile: &Bound<'_, PyAny>,
) -> PyResult<(Vec<String>, Vec<f64>)> {
    let refuse = |name: &str, problem: &str| {
        let accepted = "the frame ambient_profile() gives: the text column 'feature_id' and the \
                        numbers 'counts', without nulls";
        let value = format!("'{name}'");
        to_py_err(py, &invalid(METHOD, "profile", value, problem, accepted))
    };
    let polars = py.import("polars")?;
    if !profile.is_instance(&polars.getattr("DataFrame")?)? {
        let error = wrong_type(METHOD, "a polars.DataFrame", profile);
        return Err(to_py_err(py, &error));
    }
    let names: Vec<String> = profile.getattr("columns")?.extract()?;
    let column = |name: &str| {
        if names.iter().any(|found| found == name) {
            profile.call_method1("get_column", (name,))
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
    let counts = column("counts")?;
    let numeric = counts.getattr("dtype")?.call_method0("is_numeric")?;
    if !numeric.extract::<bool>()? {
        return Err(refuse("counts", "it does not hold numbers"));
    }
    let counts = counts
        .call_method1("cast", (polars.getattr("Float64")?,))?
        .call_method0("to_list")?
        .extract::<Vec<Option<f64>>>()?
        .into_iter()
        .collect::<Option<Vec<f64>>>()
        .ok_or_else(|| refuse("counts", "it holds a null"))?;
    Ok((ids, counts))
}
