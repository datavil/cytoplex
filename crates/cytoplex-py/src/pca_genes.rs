//! The `genes=` argument of `Atlas.pca` (issue #73): `"auto"` (the default), `None` or a
//! boolean `GeneExpr`.
//!
//! Does: take the argument from Python ([`PcaGenes`]) and turn `"auto"` into the genes it
//! stands for on the plan, when the step is built ([`PcaGenes::resolve`], through
//! `Plan::pca_auto_genes`). Converts back to Python only so the generated stub shows the default (`'auto'`).
//! Does not: check the expression (`Plan::pca` does) or keep `"auto"` in the plan: the
//! plan records the resolved genes, as if typed.

use std::sync::Arc;

use cytoplex_core::GeneExpr;
use cytoplex_plan::Plan;
use pyo3::prelude::*;
use pyo3::types::PyString;
use pyo3::{Borrowed, IntoPyObjectExt};

use crate::atlas::wrong_type;
use crate::errors::to_py_err;
use crate::expr::PyGeneExpr;

/// The word that asks for scanpy's default gene set.
const AUTO: &str = "auto";

/// What `pca(genes=...)` was given.
#[derive(Debug, Clone)]
pub enum PcaGenes {
    /// `"auto"`: the column `highly_variable` when the plan has it, else every gene.
    Auto,
    /// `None`: every gene.
    Every,
    /// A boolean `GeneExpr`: the genes where it holds.
    Only(GeneExpr),
}

impl PcaGenes {
    /// The gene set to pass to `Plan::pca` on `plan`: `None` for every gene.
    pub fn resolve(self, plan: &Arc<Plan>) -> Option<GeneExpr> {
        match self {
            Self::Auto => plan.pca_auto_genes(),
            Self::Every => None,
            Self::Only(genes) => Some(genes),
        }
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for PcaGenes {
    type Error = PyErr;

    fn extract(object: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        if object.is_none() {
            return Ok(Self::Every);
        }
        if let Ok(genes) = object.cast::<PyGeneExpr>() {
            return Ok(Self::Only(genes.get().core().clone()));
        }
        if let Ok(text) = object.cast::<PyString>()
            && text.to_str().is_ok_and(|text| text == AUTO)
        {
            return Ok(Self::Auto);
        }
        let error = wrong_type(
            "pca",
            "'auto', a boolean GeneExpr or None",
            &object.to_owned(),
        );
        Err(to_py_err(object.py(), &error))
    }
}

impl pyo3_stub_gen::PyStubType for PcaGenes {
    fn type_output() -> pyo3_stub_gen::TypeInfo {
        let mut info = pyo3_stub_gen::TypeInfo::unqualified(
            "_GeneExprBoolean | typing.Literal['auto'] | None",
        );
        info.import.insert("typing".into());
        info
    }
}

impl<'py> IntoPyObject<'py> for PcaGenes {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            Self::Auto => AUTO.into_bound_py_any(py),
            Self::Every => Ok(py.None().into_bound(py)),
            Self::Only(genes) => PyGeneExpr::from_core(genes).into_bound_py_any(py),
        }
    }
}
