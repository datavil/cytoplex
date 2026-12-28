//! The parameters of ambient RNA removal: SoupX's correction of counts (issue #39).
//!
//! Does: hold the ambient profile (the counts of each feature in empty droplets), the cell
//! column of the clusters, the contamination fraction (given, or estimated when the plan
//! runs as SoupX's `autoEstCont`) and what is written: a `float32` layer of corrected counts
//! and a `Float64` cell column of the fraction; check them against a plan
//! ([`Plan::remove_ambient`]).
//! Does not: read empty droplets (`Atlas.ambient_profile` runs a plan on the raw matrix),
//! estimate or subtract anything (cytoplex-exec's `ambient_rna.rs`).

use std::collections::{HashMap, HashSet};
use std::fmt;
use std::sync::Arc;

use cytoplex_core::{Axis, CellExpr, ColumnDtype, ColumnSchema, ExprNode, Source};
use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::cross_cell::CrossCellOp;
use crate::names::MemberGroup;
use crate::plan::Plan;

const METHOD: &str = "remove_ambient";

/// The most passes over the counts that find how the soup of a cluster is shared among its
/// cells. Each pass is a Newton step on an increasing, concave, piecewise linear function,
/// taken from below. Along such steps the product of the remaining soup and the slope falls
/// at least fourfold, so 40 of them cover 80 powers of 2: the 47 of a relative precision of
/// 1e-14 and 33 for the range of the cells' totals. 7 or 8 are usual.
pub const AMBIENT_MAX_SHARE_PASSES: u32 = 40;

/// Every statistics pass: the clusters' sums, the tests of the marker features (skipped with
/// a given contamination), then the shares.
pub const AMBIENT_PASSES: u32 = 2 + AMBIENT_MAX_SHARE_PASSES;

/// The parameters of [`Plan::remove_ambient`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AmbientRna {
    /// The profile's feature IDs.
    pub feature_ids: Arc<[String]>,
    /// Each one's counts in the empty droplets.
    pub ambient_counts: Arc<[f64]>,
    /// The cell column of the clusters.
    pub clusters: String,
    /// The fraction of every cell's counts that is ambient; `None` estimates it.
    pub contamination: Option<f64>,
    /// The `Float64` cell column of the fraction used.
    pub contamination_into: String,
}

impl AmbientRna {
    /// The cell column written.
    pub fn columns(&self) -> [ColumnSchema; 1] {
        [ColumnSchema::new(
            self.contamination_into.clone(),
            ColumnDtype::Float64,
        )]
    }

    /// Check that the profile has the features `ids`, and a count for one of them.
    ///
    /// # Errors
    /// `CP-E215` naming what is missing.
    pub fn check_features(&self, ids: &[String]) -> Result<(), CytoplexError> {
        let found: HashMap<&str, f64> = (self.feature_ids.iter().map(String::as_str))
            .zip(self.ambient_counts.iter().copied())
            .collect();
        let mut total = 0.0;
        let (mut n_missing, mut missing) = (0_u64, None);
        for id in ids {
            match found.get(id.as_str()) {
                Some(count) => total += count,
                None => {
                    n_missing += 1;
                    missing = missing.or(Some(id));
                }
            }
        }
        let refuse = |problem: &str| {
            Err(refuse_profile(
                &format!("({} features)", self.feature_ids.len()),
                problem,
            ))
        };
        if let Some(id) = missing {
            return refuse(&format!(
                "{n_missing} features of the plan are not in it, such as '{id}'"
            ));
        }
        if !total.is_finite() {
            return refuse("its counts add up to more than a float holds");
        }
        // Without features there is no soup to share.
        if total <= 0.0 && !ids.is_empty() {
            return refuse("no feature of the plan has a count in it");
        }
        Ok(())
    }
}

fn refuse_profile(value: &str, problem: &str) -> CytoplexError {
    Plan::invalid_argument(
        METHOD,
        "profile",
        value,
        problem,
        "the frame ambient_profile() gives for the raw matrix of the same sample",
    )
}

impl fmt::Display for AmbientRna {
    /// The arguments as `explain` prints them.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "clusters={:?} contamination=", self.clusters)?;
        match self.contamination {
            Some(contamination) => write!(formatter, "{contamination}")?,
            None => formatter.write_str("auto")?,
        }
        write!(
            formatter,
            " -> {:?} profile={} features",
            self.contamination_into,
            self.feature_ids.len()
        )
    }
}

impl Plan {
    /// This plan with the counts of `layer` (or the layer of the chain) less the ambient
    /// ones as layer `into`, and the contamination fraction as the cell column
    /// `params.contamination_into`: SoupX's `autoEstCont` (without a given fraction) and
    /// `adjustCounts(method = "subtraction")` over the clusters.
    ///
    /// # Errors
    /// `CP-E109` and `CP-E211` for the layer as [`Plan::scale`]; any error of
    /// [`Plan::resolve`] for the clusters' column; `CP-E215` for a contamination outside
    /// `[0, 1]`, a profile that lacks a feature of the plan, repeats one, has a count that
    /// is negative or not finite or none that is positive, or an output name that is not
    /// valid; `CP-E216` if this plan ends in a sink.
    pub fn remove_ambient(
        self: &Arc<Self>,
        layer: Option<&str>,
        into: &str,
        mut params: AmbientRna,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.check_open(METHOD)?;
        let layer = self.input_layer(METHOD, layer)?;
        self.check_member_name(METHOD, "into", into, MemberGroup::Layers, into)?;
        Self::check_column_name(
            METHOD,
            "contamination_into",
            Axis::Cells,
            &params.contamination_into,
        )?;
        let resolved = self.resolve(&CellExpr::column(&params.clusters))?;
        if let ExprNode::Source(Source::Column { name }) = resolved.node().as_ref() {
            params.clusters = name.clone();
        }
        if let Some(contamination) = params.contamination
            && !(0.0..=1.0).contains(&contamination)
        {
            return Err(Self::invalid_argument(
                METHOD,
                "contamination",
                &contamination.to_string(),
                "it is the fraction of a cell's counts that is ambient",
                "a float from 0 to 1, or None to estimate it",
            ));
        }
        self.check_ambient_profile(&params)?;
        self.cross_cell(CrossCellOp::RemoveAmbient {
            layer,
            into: into.to_owned(),
            params,
        })
    }

    fn check_ambient_profile(&self, params: &AmbientRna) -> Result<(), CytoplexError> {
        let refuse = |value: &str, problem: &str| Err(refuse_profile(value, problem));
        let (ids, counts) = (&params.feature_ids, &params.ambient_counts);
        if ids.len() != counts.len() {
            return refuse(
                &format!("{} features", ids.len()),
                &format!("it has {} counts", counts.len()),
            );
        }
        let mut found: HashSet<&str> = HashSet::with_capacity(ids.len());
        for (id, &count) in ids.iter().zip(counts.iter()) {
            if !(count.is_finite() && count >= 0.0) {
                return refuse(
                    &format!("'{id}'"),
                    &format!("its count is {count}, not a finite number of at least 0"),
                );
            }
            if !found.insert(id) {
                return refuse(&format!("'{id}'"), "the feature is there twice");
            }
        }
        // After a filter on data, which features are left is known only when the plan runs.
        if self.output_schema().axis_len(Axis::Features).is_none() {
            return Ok(());
        }
        params.check_features(self.features())
    }
}
