//! The node that keeps the features named by ID, in the order given.
//!
//! Does: hold the feature IDs, each checked when built: a feature of the store (`CP-E210`),
//! not removed upstream (`CP-E203`), named once (`CP-E215`). Changes the feature axis:
//! its output schema has exactly that many features, every layer `nnz` becomes a bound,
//! and every other feature is added to `Plan::removed_features`, so reading it later raises
//! `CP-E203` at plan build (R9). Stored derived cell columns are stale downstream
//! (`CP-E301`). Per-cell: a projection, each cell keeps its values of these features.
//! Symbols are resolved to IDs when the node is built (R6): the plan holds IDs only.
//! Does not: check against an earlier filter on data, whose kept features are known only when the
//! plan runs (the executor raises `CP-E203` for a selected feature it dropped).

use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

use cytoplex_core::Axis;
use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::node::{CellScope, LogicalNode, Transform};
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;

/// How many IDs an `explain` line lists before it says how many more there are.
const SHOWN_IDS: usize = 5;

/// Keeps the features named by ID, in the order given.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelectFeatures {
    feature_ids: Arc<[String]>,
}

impl SelectFeatures {
    /// The selected feature IDs, in output order.
    pub fn feature_ids(&self) -> &[String] {
        &self.feature_ids
    }
}

impl LogicalNode for SelectFeatures {
    fn name(&self) -> &'static str {
        "SELECT_FEATURES"
    }

    fn method(&self) -> &'static str {
        "select_features"
    }

    fn changes_axis(&self) -> Option<Axis> {
        Some(Axis::Features)
    }

    fn cell_scope(&self) -> CellScope {
        CellScope::PerCell
    }

    fn describe(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write_ids(formatter, &self.feature_ids)
    }
}

impl Transform for SelectFeatures {
    fn output_schema(&self, input: &PlanSchema) -> PlanSchema {
        let n_features = self.feature_ids.len() as u64;
        input
            .clone()
            .with_axis_changed(Axis::Features, Some(n_features), n_features)
    }

    fn selects_features(&self) -> Option<&Arc<[String]>> {
        Some(&self.feature_ids)
    }
}

/// `['a', 'b', ...]`, listing at most [`SHOWN_IDS`] and then how many more.
pub(crate) fn write_ids(formatter: &mut fmt::Formatter<'_>, ids: &[String]) -> fmt::Result {
    formatter.write_str("[")?;
    for (position, id) in ids.iter().take(SHOWN_IDS).enumerate() {
        if position > 0 {
            formatter.write_str(", ")?;
        }
        write!(formatter, "{}", quoted(id))?;
    }
    if ids.len() > SHOWN_IDS {
        write!(formatter, ", ... {} more", ids.len() - SHOWN_IDS)?;
    }
    formatter.write_str("]")
}

/// `id` as a Python string literal (single quotes, as expressions render them).
pub(crate) fn quoted(id: &str) -> String {
    format!("'{}'", id.replace('\\', "\\\\").replace('\'', "\\'"))
}

/// `CP-E215` if `ids` names one ID twice.
pub(crate) fn check_unique(
    method: &str,
    parameter: &str,
    ids: &[String],
) -> Result<(), CytoplexError> {
    let mut seen = HashSet::with_capacity(ids.len());
    match ids.iter().find(|id| !seen.insert(id.as_str())) {
        Some(repeated) => Err(CytoplexError::InvalidArgument {
            function: method.to_owned(),
            parameter: parameter.to_owned(),
            value: format!("[..., {}, ...]", quoted(repeated)),
            problem: format!("{} is listed more than once", quoted(repeated)),
            accepted: "a list of distinct IDs".to_owned(),
        }),
        None => Ok(()),
    }
}

impl Plan {
    /// This plan keeping only the features `feature_ids`, in that order (a new plan; `self`
    /// is unchanged). Every other feature is removed: reading it downstream raises
    /// `CP-E203`, and stored derived cell columns are stale (`CP-E301`).
    ///
    /// # Errors
    /// `CP-E210` for an ID that is no feature of the store; `CP-E203` for a feature removed
    /// upstream; `CP-E215` for an ID listed twice; `CP-E216` if this plan ends in a
    /// sink; `CP-E131` for the joint level of a store with modalities.
    pub fn select_features(
        self: &Arc<Self>,
        feature_ids: impl IntoIterator<Item = String>,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.check_open("select_features")?;
        self.check_one_matrix()?;
        let feature_ids: Arc<[String]> = feature_ids.into_iter().collect();
        check_unique("select_features", "feature_ids", &feature_ids)?;
        let state = self.state();
        for feature_id in feature_ids.iter() {
            if !state.feature_ids.contains(feature_id) {
                return Err(CytoplexError::UnknownName {
                    kind: "feature".to_owned(),
                    name: feature_id.clone(),
                    expression: format!("select_features([..., {}, ...])", quoted(feature_id)),
                    problem: "no feature of the store has this feature_id".to_owned(),
                    suggestions: self.resolver().feature_suggestions(feature_id).into(),
                });
            }
            if let Some(removed_by) = state.removed_features.removed_by(feature_id) {
                return Err(CytoplexError::RemovedFeature {
                    feature: feature_id.clone(),
                    removed_by: removed_by.to_owned(),
                });
            }
        }
        Ok(self.extend(SelectFeatures { feature_ids }, Self::SelectFeatures))
    }

    /// This plan keeping only the features whose symbols are `symbols`, in that order;
    /// otherwise as [`Plan::select_features`].
    ///
    /// # Errors
    /// `CP-E204` for a symbol several features share, listing them; `CP-E210` for one no
    /// feature has, or a store without a text `symbol` column; and those of
    /// [`Plan::select_features`].
    pub fn select_features_by_symbol(
        self: &Arc<Self>,
        symbols: impl IntoIterator<Item = String>,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.check_open("select_features")?;
        self.check_one_matrix()?;
        let symbols: Vec<String> = symbols.into_iter().collect();
        check_unique("select_features", "feature_ids", &symbols)?;
        let resolver = self.resolver();
        let feature_ids = symbols
            .iter()
            .map(|symbol| {
                let call = format!(
                    "select_features([..., {}, ...], by='symbol')",
                    quoted(symbol)
                );
                resolver.feature_id_of_symbol(symbol, &call)
            })
            .collect::<Result<Vec<String>, CytoplexError>>()?;
        self.select_features(feature_ids)
    }
}
