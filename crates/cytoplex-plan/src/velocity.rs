//! `velocity`: RNA velocities from the steady-state model (issue #90).
//!
//! Does: hold the arguments of scVelo's `tl.velocity(mode="deterministic")` that change a
//! result: the two layers of moments, the percentile of the cells a feature's degradation
//! rate is fitted on, the two limits of the velocity genes and the features that may be
//! ones. Checks them against a plan, and names what is written: the layer `into`
//! (`float32`) and the feature columns `<into>_gamma`, `<into>_r2` and `<into>_genes`
//! ([`Velocity::columns`], scVelo's names). The layer does not become the one later steps
//! read by default.
//! Does not: fit anything (cytoplex-exec's `velocity.rs`), or offer scVelo's stochastic and
//! dynamical models, an offset, or a fit on some groups (deviations.md).

use std::fmt;
use std::sync::Arc;

use cytoplex_core::{
    Axis, ColumnDtype, ColumnSchema, ExprDtype, FeatureExpr, LayerDtype, LayerSchema,
};
use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::cross_cell::{CrossCellOp, feature_set_json};
use crate::names::MemberGroup;
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;

const METHOD: &str = "velocity";

/// The statistics passes of a `velocity`: the features' maxima and sums, the values above
/// the percentile, then the sums of the fit.
pub const VELOCITY_PASSES: u32 = 3;

/// The parameters of [`Plan::velocity`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Velocity {
    /// The layer of the spliced moments.
    pub spliced: String,
    /// The layer of the unspliced moments.
    pub unspliced: String,
    /// The layer written; the feature columns are named after it.
    pub into: String,
    /// A feature's rate is fitted on the cells at or above this percentile of its two
    /// moments, each divided by its largest and added up (scVelo's `perc`).
    pub percentile: f64,
    /// A velocity gene's fit explains more than this share of the variance.
    pub min_r2: f64,
    /// A velocity gene's rate is above this.
    pub min_ratio: f64,
    /// The features that may be velocity genes (scVelo's `use_highly_variable`): a boolean
    /// predicate on feature-table columns, `None` for every feature.
    #[serde(with = "feature_set_json", default)]
    pub features: Option<FeatureExpr>,
}

/// scVelo's defaults.
impl Default for Velocity {
    fn default() -> Self {
        Self {
            spliced: "Ms".to_owned(),
            unspliced: "Mu".to_owned(),
            into: "velocity".to_owned(),
            percentile: 95.0,
            min_r2: 0.01,
            min_ratio: 0.01,
            features: None,
        }
    }
}

/// The feature columns a `velocity` into layer `into` writes: the rate, the share of the
/// variance its line explains, and whether it is a velocity gene.
pub fn velocity_columns(into: &str) -> [String; 3] {
    ["gamma", "r2", "genes"].map(|suffix| format!("{into}_{suffix}"))
}

impl Velocity {
    /// The feature columns written.
    pub fn columns(&self) -> [ColumnSchema; 3] {
        let [gamma, r2, genes] = velocity_columns(&self.into);
        [
            ColumnSchema::new(gamma, ColumnDtype::Float64),
            ColumnSchema::new(r2, ColumnDtype::Float64),
            ColumnSchema::new(genes, ColumnDtype::Boolean),
        ]
        .map(ColumnSchema::computed_from_cells)
    }

    pub(crate) fn output_schema(&self, input: &PlanSchema) -> PlanSchema {
        let nnz = |name: &str| input.layer(name).map_or(0, |layer| layer.nnz);
        let layer = LayerSchema {
            name: self.into.clone(),
            dtype: LayerDtype::Float32,
            // A bound: a value where one of the moments has one, unless they cancel out.
            nnz: nnz(&self.spliced).saturating_add(nnz(&self.unspliced)).min(
                input
                    .axis_len_bound(Axis::Cells)
                    .saturating_mul(input.axis_len_bound(Axis::Features)),
            ),
        };
        (self.columns().into_iter())
            .fold(input.clone(), |schema, column| {
                schema.with_column(Axis::Features, column)
            })
            .with_layer(layer, false)
    }
}

/// The arguments as `explain` prints them.
impl fmt::Display for Velocity {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "{:?}, {:?} -> {:?} percentile={} min_r2={} min_ratio={}",
            self.spliced, self.unspliced, self.into, self.percentile, self.min_r2, self.min_ratio
        )?;
        if let Some(features) = &self.features {
            write!(formatter, " features={features}")?;
        }
        Ok(())
    }
}

impl Plan {
    /// This plan with each cell's velocity per feature as the layer `params.into`, and the
    /// features' rates, fits and flags as feature columns ([`Velocity::columns`]).
    ///
    /// # Errors
    /// `CP-E109` for a layer the plan does not have; `CP-E215` for the same layer twice, a
    /// percentile outside `[0, 100]`, a limit that is not finite or an `into` that is no
    /// valid layer name or gives no valid column names; any error of [`Plan::resolve`] for
    /// `params.features`, and `CP-E205` if it is not a boolean expression on feature-table
    /// columns alone; `CP-E216` if this plan ends in a sink.
    pub fn velocity(self: &Arc<Self>, mut params: Velocity) -> Result<Arc<Self>, CytoplexError> {
        self.check_open(METHOD)?;
        self.check_two_layers(METHOD, &params.spliced, &params.unspliced)?;
        self.check_member_name(
            METHOD,
            "into",
            &params.into,
            MemberGroup::Layers,
            &params.into,
        )?;
        for column in velocity_columns(&params.into) {
            Self::check_column_name(METHOD, "into", Axis::Features, &column)?;
        }
        if !(0.0..=100.0).contains(&params.percentile) {
            return Err(Self::invalid_argument(
                METHOD,
                "percentile",
                &params.percentile.to_string(),
                "it is a percentage of the cells",
                "a float from 0 (every cell) to 100, such as 95.0",
            ));
        }
        for (parameter, value) in [("min_r2", params.min_r2), ("min_ratio", params.min_ratio)] {
            if !value.is_finite() {
                return Err(Self::invalid_argument(
                    METHOD,
                    parameter,
                    &value.to_string(),
                    "it is not finite",
                    "a finite float, such as 0.01",
                ));
            }
        }
        params.features = match &params.features {
            Some(features) => Some(self.resolve_feature_set(METHOD, features)?),
            None => None,
        };
        self.cross_cell(CrossCellOp::Velocity { params })
    }

    /// `features`, the feature set of `method`, resolved against this plan (R6).
    ///
    /// # Errors
    /// Any error of [`Plan::resolve`]; `CP-E205` if it is not a boolean expression on
    /// feature-table columns alone.
    pub(crate) fn resolve_feature_set(
        &self,
        method: &str,
        features: &FeatureExpr,
    ) -> Result<FeatureExpr, CytoplexError> {
        let features = self.resolve(features)?;
        if features.dtype() == ExprDtype::Boolean && features.is_metadata_only() {
            return Ok(features);
        }
        let got = if features.dtype() == ExprDtype::Boolean {
            "a boolean expression that reads matrix or embedding values".to_owned()
        } else {
            format!("a {} expression", features.dtype().name())
        };
        Err(CytoplexError::ExpressionOperand {
            operation: format!("{method}(features=...)"),
            accepted: "a boolean expression on feature-table columns, such as \
                       feature_column('highly_variable') (store anything else as a feature \
                       column with with_features first)"
                .to_owned(),
            got,
            operand: features.to_string(),
        })
    }
}
