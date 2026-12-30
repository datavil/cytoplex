//! Python arguments of the chain methods (task 7.2) turned into the plan's types.
//!
//! Does: map the string options (`per`, `flavor`, `metric`, `search`, `method`, `correction`,
//! `device`) to their enums and check int, float and list arguments (before PyO3's
//! own conversion, which raises uncoded `TypeError`/`OverflowError`), each refusal a `CP-E215`
//! naming the method, the argument and what is accepted (R10).
//! Does not: build plan nodes (`cytoplex_plan::Plan` does, with its own checks).

use cytoplex_algo::{DifferentialTest, PValueCorrection, ShareTransform};
use cytoplex_error::CytoplexError;
use cytoplex_plan::{
    CellTypeScores, ClrPer, GeneSetMethod, HvgFlavor, Metric, NeighborSearch, TsneInit, UmapInit,
};

use pyo3::prelude::*;
use pyo3::types::{PyBool, PyFloat, PyInt, PyList, PyMapping, PyString, PyTuple};

use crate::errors::to_py_err;
use crate::terminal::invalid;

/// Pick the enum value `value` names among `choices`, or `CP-E215`.
fn choose<T: Copy>(
    function: &str,
    parameter: &str,
    value: &str,
    choices: &[(&str, T)],
) -> Result<T, CytoplexError> {
    choices
        .iter()
        .find(|(name, _)| *name == value)
        .map(|(_, choice)| *choice)
        .ok_or_else(|| {
            let accepted = choices
                .iter()
                .map(|(name, _)| format!("'{name}'"))
                .collect::<Vec<_>>()
                .join(", ");
            invalid(
                function,
                parameter,
                format!("'{value}'"),
                "it is not one of the choices",
                &format!("one of {accepted}"),
            )
        })
}

/// `per` of `normalize_clr`.
pub fn clr_per(value: &str) -> Result<ClrPer, CytoplexError> {
    choose(
        "normalize_clr",
        "per",
        value,
        &[("cell", ClrPer::Cell), ("feature", ClrPer::Feature)],
    )
}

/// `flavor` of `highly_variable_genes`.
pub fn hvg_flavor(value: &str) -> Result<HvgFlavor, CytoplexError> {
    choose(
        "highly_variable_genes",
        "flavor",
        value,
        &[
            ("seurat", HvgFlavor::Seurat),
            ("cell_ranger", HvgFlavor::CellRanger),
            ("seurat_v3", HvgFlavor::SeuratV3),
            ("pearson_residuals", HvgFlavor::PearsonResiduals),
        ],
    )
}

/// `init` of `umap`.
pub fn umap_init(value: &str) -> Result<UmapInit, CytoplexError> {
    choose(
        "umap",
        "init",
        value,
        &[
            ("spectral", UmapInit::Spectral),
            ("random", UmapInit::Random),
        ],
    )
}

/// `init` of `tsne`.
pub fn tsne_init(value: &str) -> Result<TsneInit, CytoplexError> {
    choose(
        "tsne",
        "init",
        value,
        &[("pca", TsneInit::Pca), ("random", TsneInit::Random)],
    )
}

/// `metric` of `function` (`neighbors`, `tsne`).
pub fn metric(function: &str, value: &str) -> Result<Metric, CytoplexError> {
    choose(
        function,
        "metric",
        value,
        &[("euclidean", Metric::Euclidean), ("cosine", Metric::Cosine)],
    )
}

/// `search` of `function` (`neighbors`, `tsne`).
pub fn search(function: &str, value: &str) -> Result<NeighborSearch, CytoplexError> {
    choose(
        function,
        "search",
        value,
        &[
            ("exact", NeighborSearch::Exact),
            ("approximate", NeighborSearch::Approximate),
        ],
    )
}

/// `method` of `score_gene_sets`, with the arguments only `aucell` takes.
pub fn gene_set_method(
    value: &str,
    n_up: Option<u64>,
    seed: u64,
) -> Result<GeneSetMethod, CytoplexError> {
    choose(
        "score_gene_sets",
        "method",
        value,
        &[
            ("ulm", GeneSetMethod::Ulm),
            ("aucell", GeneSetMethod::Aucell { n_up, seed }),
        ],
    )
}

/// `scores` of `annotate_cell_types`.
pub fn cell_type_scores(value: &str) -> Result<CellTypeScores, CytoplexError> {
    choose(
        "annotate_cell_types",
        "scores",
        value,
        &[
            ("probability", CellTypeScores::Probability),
            ("decision", CellTypeScores::Decision),
        ],
    )
}

/// `method` of `rank_genes_groups`.
pub fn differential_test(value: &str) -> Result<DifferentialTest, CytoplexError> {
    choose(
        "rank_genes_groups",
        "method",
        value,
        &[
            ("t-test", DifferentialTest::TTest),
            ("wilcoxon", DifferentialTest::Wilcoxon),
        ],
    )
}

/// `method` of `differential_expression`: only `"deseq2"` for now.
pub fn differential_expression_method(value: &str) -> Result<(), CytoplexError> {
    choose(
        "differential_expression",
        "method",
        value,
        &[("deseq2", ())],
    )
}

/// `method` of `differential_expression_along`: only `"spline"` for now.
pub fn differential_expression_along_method(value: &str) -> Result<(), CytoplexError> {
    choose(
        "differential_expression_along",
        "method",
        value,
        &[("spline", ())],
    )
}

/// `method` of `differential_abundance`: only `"propeller"` for now.
pub fn differential_abundance_method(value: &str) -> Result<(), CytoplexError> {
    choose(
        "differential_abundance",
        "method",
        value,
        &[("propeller", ())],
    )
}

/// `transform` of `differential_abundance`.
pub fn share_transform(value: &str) -> Result<ShareTransform, CytoplexError> {
    choose(
        "differential_abundance",
        "transform",
        value,
        &[
            ("logit", ShareTransform::Logit),
            ("arcsine", ShareTransform::Arcsine),
        ],
    )
}

/// `correction` of `rank_genes_groups`.
pub fn correction(value: &str) -> Result<PValueCorrection, CytoplexError> {
    choose(
        "rank_genes_groups",
        "correction",
        value,
        &[
            ("benjamini-hochberg", PValueCorrection::BenjaminiHochberg),
            ("bonferroni", PValueCorrection::Bonferroni),
        ],
    )
}

/// A list-of-str argument whose default is the empty tuple: holds the Python object
/// as given (checked later by [`strings`], for a coded refusal), or none for the
/// default; the stub shows the default as `()`.
pub struct StringsArgument(Option<Py<PyAny>>);

impl StringsArgument {
    /// The default: no item.
    pub const EMPTY: Self = Self(None);

    /// The items, or `CP-E215` (as [`strings`]) for anything but a list of str.
    pub fn strings(
        &self,
        py: Python<'_>,
        function: &str,
        parameter: &str,
    ) -> PyResult<Vec<String>> {
        match &self.0 {
            Some(value) => strings(py, function, parameter, value.bind(py)),
            None => Ok(Vec::new()),
        }
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for StringsArgument {
    type Error = PyErr;

    fn extract(value: pyo3::Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        Ok(Self(Some(value.to_owned().unbind())))
    }
}

impl pyo3_stub_gen::PyStubType for StringsArgument {
    fn type_output() -> pyo3_stub_gen::TypeInfo {
        let mut info = <Vec<String> as pyo3_stub_gen::PyStubType>::type_input();
        info.name = "collections.abc.Sequence[builtins.str]".to_owned();
        info.import.insert("collections.abc".into());
        info
    }
}

/// The stub's default: the empty tuple.
impl<'py> IntoPyObject<'py> for StringsArgument {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Self::Output> {
        match self.0 {
            Some(value) => Ok(value.into_bound(py)),
            None => Ok(PyTuple::empty(py).into_any()),
        }
    }
}

/// The items of a Python mapping of `str` to `str`, in its order: `CP-E215` for anything
/// else.
pub fn string_pairs(
    py: Python<'_>,
    function: &str,
    parameter: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<Vec<(String, String)>> {
    let accepted = "a dict of str to str";
    let Ok(mapping) = value.cast::<PyMapping>() else {
        let error = refuse(function, parameter, value, "it is not a mapping", accepted)?;
        return Err(to_py_err(py, &error));
    };
    let mut pairs = Vec::new();
    for item in mapping.items()? {
        let Ok(pair) = item.extract::<(String, String)>() else {
            let problem = "a key and its value are not both str";
            let error = refuse(function, parameter, &item, problem, accepted)?;
            return Err(to_py_err(py, &error));
        };
        pairs.push(pair);
    }
    Ok(pairs)
}

/// `CP-E215` for `value`, given as argument `parameter` of `function`.
pub fn refuse(
    function: &str,
    parameter: &str,
    value: &Bound<'_, PyAny>,
    problem: &str,
    accepted: &str,
) -> PyResult<CytoplexError> {
    Ok(invalid(
        function,
        parameter,
        value.repr()?.to_string(),
        problem,
        accepted,
    ))
}

/// A count or seed given as a Python int of at least `minimum` (and at most
/// `2^64 - 1`): `CP-E215` for anything else, `bool` included.
pub fn integer(
    py: Python<'_>,
    function: &str,
    parameter: &str,
    value: &Bound<'_, PyAny>,
    minimum: u64,
) -> PyResult<u64> {
    let accepted = format!("an int of {minimum} or more");
    let problem = if value.is_instance_of::<PyBool>() || !value.is_instance_of::<PyInt>() {
        "it is not an int"
    } else {
        match value.extract::<u64>() {
            Ok(number) if number >= minimum => return Ok(number),
            Ok(_) => "it is too small",
            Err(_) => "it is negative or above 2^64 - 1",
        }
    };
    let error = refuse(function, parameter, value, problem, &accepted)?;
    Err(to_py_err(py, &error))
}

/// [`integer`] for an optional argument.
pub fn optional_integer(
    py: Python<'_>,
    function: &str,
    parameter: &str,
    value: Option<&Bound<'_, PyAny>>,
    minimum: u64,
) -> PyResult<Option<u64>> {
    value
        .filter(|value| !value.is_none())
        .map(|value| integer(py, function, parameter, value, minimum))
        .transpose()
}

/// Leiden's iterations where none are given: about the modularity of scanpy's two on the
/// graphs of issue #115, in a fraction of the time of running until no cell moves.
const LEIDEN_ITERATIONS: u64 = 3;

/// The limit on Leiden's iterations: an int of at least 1, `None` for the default, or -1
/// (no limit, returned as `None`). `CP-E215` for anything else, `bool` included.
pub fn n_iterations(
    py: Python<'_>,
    function: &str,
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<u64>> {
    let Some(value) = value.filter(|value| !value.is_none()) else {
        return Ok(Some(LEIDEN_ITERATIONS));
    };
    let is_int = value.is_instance_of::<PyInt>() && !value.is_instance_of::<PyBool>();
    let problem = if !is_int {
        "it is not an int"
    } else {
        match value.extract::<i64>() {
            Ok(-1) => return Ok(None),
            Ok(number) if number >= 1 => return Ok(Some(number.unsigned_abs())),
            Ok(_) => "it is neither -1 nor at least 1",
            Err(_) => "it is out of range",
        }
    };
    let accepted = "an int of 1 or more, or -1 to repeat until no cell moves";
    let error = refuse(function, "n_iterations", value, problem, accepted)?;
    Err(to_py_err(py, &error))
}

/// A number given as a Python int or float (not `bool`), or `None`: `CP-E215` for
/// anything else. Its range is the plan's to check.
pub fn optional_float(
    py: Python<'_>,
    function: &str,
    parameter: &str,
    value: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<f64>> {
    let Some(value) = value.filter(|value| !value.is_none()) else {
        return Ok(None);
    };
    if !value.is_instance_of::<PyBool>()
        && (value.is_instance_of::<PyInt>() || value.is_instance_of::<PyFloat>())
        && let Ok(number) = value.extract::<f64>()
    {
        return Ok(Some(number));
    }
    let error = refuse(
        function,
        parameter,
        value,
        "it is not a number",
        "an int or a float, or None",
    )?;
    Err(to_py_err(py, &error))
}

/// A cell column and some of its labels, given as a tuple or list `(column, [label, ...])`:
/// `CP-E215` for anything else (a single `str` of labels is one label, not a list).
pub fn column_and_groups(
    py: Python<'_>,
    function: &str,
    parameter: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<(String, Vec<String>)> {
    if (value.is_instance_of::<PyTuple>() || value.is_instance_of::<PyList>())
        && value.len()? == 2
        && let Ok(column) = value.get_item(0)?.cast::<PyString>()
    {
        let groups = strings(py, function, parameter, &value.get_item(1)?)?;
        return Ok((column.to_cow()?.into_owned(), groups));
    }
    let error = refuse(
        function,
        parameter,
        value,
        "it is not a column name and a list of its labels",
        "a tuple such as (\"leiden\", [\"3\"])",
    )?;
    Err(to_py_err(py, &error))
}

/// A list of names given as a Python sequence of `str` (a `str` itself is refused, it
/// is one name): `CP-E215` for anything else.
pub fn strings(
    py: Python<'_>,
    function: &str,
    parameter: &str,
    value: &Bound<'_, PyAny>,
) -> PyResult<Vec<String>> {
    let accepted = "a list or tuple of str";
    if !value.is_instance_of::<PyString>()
        && let Ok(items) = value.try_iter()
    {
        let mut names = Vec::new();
        for item in items {
            let item = item?;
            match item.cast::<PyString>() {
                Ok(name) => names.push(name.to_cow()?.into_owned()),
                Err(_) => {
                    let error =
                        refuse(function, parameter, &item, "an item is not a str", accepted)?;
                    return Err(to_py_err(py, &error));
                }
            }
        }
        return Ok(names);
    }
    let problem = if value.is_instance_of::<PyString>() {
        "it is one str, not a list of them"
    } else {
        "it is not a list of str"
    };
    let error = refuse(function, parameter, value, problem, accepted)?;
    Err(to_py_err(py, &error))
}
