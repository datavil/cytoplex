//! Analytic Pearson residuals (issue #40, plan 6.23): the parameters of their null model, and
//! the step `normalize_pearson_residuals`.
//!
//! Does: hold `theta` and `clip` as scanpy's `experimental.pp` means them, checked when the
//! step is built, for `normalize_pearson_residuals` and for `highly_variable_genes` with
//! flavour `pearson_residuals`.
//! Does not: compute anything (cytoplex-exec's `pearson.rs`), or check that the layer holds
//! counts (only the data shows it).

use std::fmt;
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::cross_cell::CrossCellOp;
use crate::names::MemberGroup;
use crate::plan::Plan;

/// The null model residuals are taken from: a count with mean `mu = cell total x feature
/// total / total` and variance `mu + mu^2 / theta`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct PearsonResiduals {
    /// The overdispersion shared by every feature. An infinite one (a Poisson model) is held
    /// as [`f64::MAX`], which gives the same residuals and has a form in JSON.
    pub theta: f64,
    /// Residuals are clipped to `[-clip, clip]`; `None` for the square root of the number
    /// of cells. An infinite one is held as [`f64::MAX`], too.
    pub clip: Option<f64>,
}

impl PearsonResiduals {
    /// scanpy's `theta`.
    pub const DEFAULT_THETA: f64 = 100.0;

    /// The parameters as `method` takes them.
    ///
    /// # Errors
    /// `CP-E215` for a `theta` that is not positive or a `clip` that is negative (or NaN).
    pub fn new(method: &str, theta: f64, clip: Option<f64>) -> Result<Self, CytoplexError> {
        if theta.is_nan() || theta <= 0.0 {
            return Err(Plan::invalid_argument(
                method,
                "theta",
                &theta.to_string(),
                "the overdispersion of Pearson residuals is positive",
                "a positive float (scanpy's default is 100; inf is a Poisson model)",
            ));
        }
        if let Some(clip) = clip
            && (clip.is_nan() || clip < 0.0)
        {
            return Err(Plan::invalid_argument(
                method,
                "clip",
                &clip.to_string(),
                "residuals are clipped to [-clip, clip]",
                "a float of at least 0, or None for the square root of the number of cells",
            ));
        }
        Ok(Self {
            theta: theta.min(f64::MAX),
            clip: clip.map(|clip| clip.min(f64::MAX)),
        })
    }
}

impl Default for PearsonResiduals {
    fn default() -> Self {
        Self {
            theta: Self::DEFAULT_THETA,
            clip: None,
        }
    }
}

/// `theta=100`, and ` clip=10` if it is set.
impl fmt::Display for PearsonResiduals {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let number = |value: f64| {
            if value == f64::MAX {
                "inf".to_owned()
            } else {
                value.to_string()
            }
        };
        write!(formatter, "theta={}", number(self.theta))?;
        match self.clip {
            Some(clip) => write!(formatter, " clip={}", number(clip)),
            None => Ok(()),
        }
    }
}

impl Plan {
    /// This plan with the analytic Pearson residuals of the counts in `layer` (or the
    /// default layer) as layer `into`: `(count - mu) / sqrt(mu + mu^2 / theta)`, clipped, with
    /// the totals over the cells and features that reach the step. Every feature with a count
    /// has a residual in every cell, so the layer is dense, as a centred `scale`'s.
    ///
    /// # Errors
    /// `CP-E109` and `CP-E211` for the layer as [`Plan::scale`]; those of
    /// [`PearsonResiduals::new`]; `CP-E215` for an `into` that breaks format.md §2.1 or
    /// differs from a layer of the plan only in case; `CP-E216` if this plan ends in a sink.
    pub fn normalize_pearson_residuals(
        self: &Arc<Self>,
        layer: Option<&str>,
        into: &str,
        theta: f64,
        clip: Option<f64>,
    ) -> Result<Arc<Self>, CytoplexError> {
        let method = "normalize_pearson_residuals";
        self.check_open(method)?;
        let layer = self.input_layer(method, layer)?;
        self.check_member_name(method, "into", into, MemberGroup::Layers, into)?;
        self.cross_cell(CrossCellOp::NormalizePearsonResiduals {
            layer,
            into: into.to_owned(),
            residuals: PearsonResiduals::new(method, theta, clip)?,
        })
    }
}
