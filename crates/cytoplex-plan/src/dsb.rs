//! dsb normalization of protein counts (issue #61): the background of empty droplets, the
//! isotype controls, and the step `normalize_dsb`.
//!
//! Does: hold each protein's mean and standard deviation in the empty droplets by value (as
//! `remove_ambient` holds its profile), whether the noise of each cell is removed, and the
//! isotype controls that noise is estimated with; check them against a plan
//! ([`Plan::normalize_dsb`]). Without that removal the step needs no other cell; with it one
//! pass over the cells comes first.
//! Does not: read empty droplets (`Atlas.dsb_background` runs a plan on the raw matrix), fit
//! or subtract anything (cytoplex-exec's `dsb.rs`), or offer the options of the R package
//! that change its method (deviations.md).

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::cross_cell::CrossCellOp;
use crate::names::MemberGroup;
use crate::plan::Plan;
use crate::select_features::quoted;

const METHOD: &str = "normalize_dsb";

/// What dsb adds to every count before the logarithm: the value its authors chose for
/// protein counts, and the default of the R package and of muon.
pub const DSB_PSEUDOCOUNT: f64 = 10.0;

/// The fewest proteins a mixture of two normal distributions is fitted to.
pub const DSB_MIN_FEATURES: usize = 3;

/// The parameters of [`Plan::normalize_dsb`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Dsb {
    /// The background's feature IDs.
    pub feature_ids: Arc<[String]>,
    /// Each one's mean of `ln(count + 10)` over the empty droplets.
    pub means: Arc<[f64]>,
    /// Each one's standard deviation of it (`n - 1`).
    pub stds: Arc<[f64]>,
    /// Whether the noise of each cell is removed (the "step II" of the paper).
    pub denoise: bool,
    /// The feature IDs of the isotype controls.
    pub isotype_controls: Arc<[String]>,
}

impl fmt::Display for Dsb {
    /// The arguments as `explain` prints them.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "background={} features denoise={}",
            self.feature_ids.len(),
            self.denoise
        )?;
        if self.isotype_controls.is_empty() {
            return Ok(());
        }
        let controls: Vec<String> = self.isotype_controls.iter().map(|id| quoted(id)).collect();
        write!(formatter, " isotype_controls=[{}]", controls.join(", "))
    }
}

impl Plan {
    /// This plan with the dsb values of `layer` (or the layer of the chain) as layer `into`:
    /// `(ln(count + 10) - mean) / std` of each protein's background and, with
    /// `params.denoise`, less what the noise of each cell explains, as the R package `dsb`.
    ///
    /// # Errors
    /// `CP-E109` and `CP-E211` for the layer as [`Plan::scale`]; `CP-E210` and `CP-E203` for
    /// an isotype control that is no feature of this plan; `CP-E215` for a background that
    /// lacks a feature of the plan, repeats one, has values that are not finite or no
    /// variation for one, for a control given twice or without `denoise`, for fewer than
    /// [`DSB_MIN_FEATURES`] features to denoise with, and for a name that is not valid;
    /// `CP-E216` if this plan ends in a sink.
    pub fn normalize_dsb(
        self: &Arc<Self>,
        layer: Option<&str>,
        into: &str,
        params: Dsb,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.check_open(METHOD)?;
        let layer = self.input_layer(METHOD, layer)?;
        self.check_member_name(METHOD, "into", into, MemberGroup::Layers, into)?;
        self.check_background(&params)?;
        self.check_isotype_controls(&params)?;
        if params.denoise && (1..DSB_MIN_FEATURES).contains(&self.features().len()) {
            return Err(too_few_features(self.features().len()));
        }
        self.cross_cell(CrossCellOp::NormalizeDsb {
            layer,
            into: into.to_owned(),
            params,
        })
    }

    fn check_background(&self, params: &Dsb) -> Result<(), CytoplexError> {
        let refuse = |value: &str, problem: &str| {
            Err(Self::invalid_argument(
                METHOD,
                "background",
                value,
                problem,
                "the frame dsb_background() gives for the raw matrix of the same sample",
            ))
        };
        let (ids, n) = (&params.feature_ids, params.feature_ids.len());
        if n != params.means.len() || n != params.stds.len() {
            return refuse(
                &format!("({n} features)"),
                &format!(
                    "it has {} means and {} standard deviations",
                    params.means.len(),
                    params.stds.len()
                ),
            );
        }
        let mut found: HashMap<&str, f64> = HashMap::with_capacity(n);
        for ((id, &mean), &std) in ids.iter().zip(&*params.means).zip(&*params.stds) {
            if !(mean.is_finite() && std.is_finite() && std >= 0.0) {
                return refuse(
                    &quoted(id),
                    &format!("its mean is {mean} and its standard deviation {std}"),
                );
            }
            if found.insert(id, std).is_some() {
                return refuse(&quoted(id), "the feature is there twice");
            }
        }
        let missing = first_and_count(
            self.features()
                .iter()
                .filter(|id| !found.contains_key(id.as_str())),
        );
        if let Some((id, n_missing)) = missing {
            return refuse(
                &format!("({n} features)"),
                &format!(
                    "{n_missing} features of the plan are not in it, such as {}",
                    quoted(id)
                ),
            );
        }
        let constant: Vec<String> = (self.features().iter())
            .filter(|id| found.get(id.as_str()) == Some(&0.0))
            .map(|id| quoted(id))
            .collect();
        if !constant.is_empty() {
            const SHOWN: usize = 5;
            let more = constant.len().saturating_sub(SHOWN);
            let mut names = constant[..constant.len() - more].join(", ");
            if more > 0 {
                names.push_str(&format!(", ... {more} more"));
            }
            return Err(Self::invalid_argument(
                METHOD,
                "background",
                &format!("[{names}]"),
                "every empty droplet has the same count of these features, so there is no \
                 background variation to divide by",
                "features that vary in the empty droplets: take these out before this step, \
                 or give dsb_background() more droplets (min_counts, max_counts)",
            ));
        }
        Ok(())
    }

    fn check_isotype_controls(&self, params: &Dsb) -> Result<(), CytoplexError> {
        let mut seen = HashSet::new();
        for id in params.isotype_controls.iter() {
            if !self.state().feature_ids.contains(id) {
                return Err(CytoplexError::UnknownName {
                    kind: "feature".to_owned(),
                    name: id.clone(),
                    expression: format!(
                        "{METHOD}(..., isotype_controls=[..., {}, ...])",
                        quoted(id)
                    ),
                    problem: "no feature of the plan has this feature_id".to_owned(),
                    suggestions: self.resolver().feature_suggestions(id).into(),
                });
            }
            if let Some(removed_by) = self.state().removed_features.removed_by(id) {
                return Err(CytoplexError::RemovedFeature {
                    feature: id.clone(),
                    removed_by: removed_by.to_owned(),
                });
            }
            if !seen.insert(id) {
                return Err(Self::invalid_argument(
                    METHOD,
                    "isotype_controls",
                    &quoted(id),
                    "it is listed more than once",
                    "a list of distinct feature IDs",
                ));
            }
        }
        if !params.denoise && !params.isotype_controls.is_empty() {
            return Err(Self::invalid_argument(
                METHOD,
                "isotype_controls",
                &format!("({} features)", params.isotype_controls.len()),
                "they only serve to remove the noise of each cell, and denoise is False",
                "None with denoise=False, or denoise=True",
            ));
        }
        Ok(())
    }
}

/// The first of `items` and how many there are.
fn first_and_count<'a>(mut items: impl Iterator<Item = &'a String>) -> Option<(&'a str, usize)> {
    let first = items.next()?;
    Some((first, 1 + items.count()))
}

/// The refusal to find the noise of a cell with `n_features` proteins.
pub fn too_few_features(n_features: usize) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: METHOD.to_owned(),
        parameter: "denoise".to_owned(),
        value: "True".to_owned(),
        problem: format!(
            "the background of a cell is found among its proteins, and only {n_features} reach \
             the step"
        ),
        accepted: format!("denoise=False, or at least {DSB_MIN_FEATURES} features"),
    }
}
