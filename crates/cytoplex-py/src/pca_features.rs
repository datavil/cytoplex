//! The `features=` argument of `Atlas.pca` (issue #73) and `Atlas.velocity` (issue #90): `"auto"` (the default), `None` or a
//! boolean `FeatureExpr`.
//!
//! Does: take the argument from Python ([`PcaFeatures`]) and turn `"auto"` into the
//! features it stands for on the plan, when the step is built ([`PcaFeatures::resolve`],
//! through
//! `Plan::pca_auto_features`). Converts back to Python only so the generated stub shows the
//! default (`'auto'`). Does not: check the expression (`Plan::pca` does) or keep `"auto"`
//! in the plan: the plan records the resolved features, as if typed.

use std::sync::Arc;

use cytoplex_core::FeatureExpr;
use cytoplex_plan::Plan;
use pyo3::prelude::*;
use pyo3::types::PyString;
use pyo3::{Borrowed, IntoPyObjectExt};

use crate::atlas::wrong_type;
use crate::errors::to_py_err;
use crate::expr::{AnyExpr, PyFeatureExpr};

/// The word that asks for scanpy's default feature set.
const AUTO: &str = "auto";

/// What `pca(features=...)` was given.
#[derive(Debug, Clone)]
pub enum PcaFeatures {
    /// `"auto"`: the column `highly_variable` when the plan has it, else every feature.
    Auto,
    /// `None`: every feature.
    Every,
    /// A boolean `FeatureExpr`: the features where it holds.
    Only(FeatureExpr),
}

impl PcaFeatures {
    /// The feature set to pass to `Plan::pca` on `plan`: `None` for every feature.
    pub fn resolve(self, plan: &Arc<Plan>) -> Option<FeatureExpr> {
        match self {
            Self::Auto => plan.pca_auto_features(),
            Self::Every => None,
            Self::Only(features) => Some(features),
        }
    }
}

impl PcaFeatures {
    /// The argument `object` of `method`.
    fn read(object: Borrowed<'_, '_, PyAny>, method: &str) -> PyResult<Self> {
        if object.is_none() {
            return Ok(Self::Every);
        }
        if let Some(features) = AnyExpr::feature(&object) {
            return Ok(Self::Only(features));
        }
        if let Ok(text) = object.cast::<PyString>()
            && text.to_str().is_ok_and(|text| text == AUTO)
        {
            return Ok(Self::Auto);
        }
        let error = wrong_type(
            method,
            "'auto', a boolean FeatureExpr or None",
            &object.to_owned(),
        );
        Err(to_py_err(object.py(), &error))
    }
}

/// [`PcaFeatures`] as `velocity` takes them: its errors name that method.
#[derive(Debug, Clone)]
pub struct VelocityFeatures(pub PcaFeatures);

impl<'a, 'py> FromPyObject<'a, 'py> for PcaFeatures {
    type Error = PyErr;

    fn extract(object: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        Self::read(object, "pca")
    }
}

impl<'a, 'py> FromPyObject<'a, 'py> for VelocityFeatures {
    type Error = PyErr;

    fn extract(object: Borrowed<'a, 'py, PyAny>) -> PyResult<Self> {
        PcaFeatures::read(object, "velocity").map(Self)
    }
}

impl pyo3_stub_gen::PyStubType for VelocityFeatures {
    fn type_output() -> pyo3_stub_gen::TypeInfo {
        PcaFeatures::type_output()
    }
}

impl<'py> IntoPyObject<'py> for VelocityFeatures {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        self.0.into_pyobject(py)
    }
}

impl pyo3_stub_gen::PyStubType for PcaFeatures {
    fn type_output() -> pyo3_stub_gen::TypeInfo {
        let mut info = pyo3_stub_gen::TypeInfo::unqualified(
            "_FeatureExprBoolean | _ColExprBoolean | typing.Literal['auto'] | None",
        );
        info.import.insert("typing".into());
        info
    }
}

impl<'py> IntoPyObject<'py> for PcaFeatures {
    type Target = PyAny;
    type Output = Bound<'py, PyAny>;
    type Error = PyErr;

    fn into_pyobject(self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        match self {
            Self::Auto => AUTO.into_bound_py_any(py),
            Self::Every => Ok(py.None().into_bound(py)),
            Self::Only(features) => PyFeatureExpr::from_core(features).into_bound_py_any(py),
        }
    }
}
