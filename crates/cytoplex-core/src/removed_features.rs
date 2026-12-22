//! The features a plan has removed, and the node that removed each (task 3.7, R9).
//!
//! Does: record, for each feature ID removed upstream, the plan node that removed it, so
//! the resolver can refuse a later read of that feature with `CP-E203` when the plan is
//! built.
//! Does not: decide which features a node removes (the plan nodes do, task 4.1), or know
//! features removed by a filter on data (`filter_features(feature_column(...) > ...)`):
//! which features such a filter keeps is known only when the plan runs, so the executor
//! reports those reads (task 5.x) with the same error.

use std::collections::HashMap;
use std::fmt;

/// Feature IDs removed earlier in a plan, each with the node that removed it.
#[derive(Clone, Default, PartialEq, Eq)]
pub struct RemovedFeatures {
    removed_by: HashMap<String, String>,
}

impl RemovedFeatures {
    /// No feature removed.
    pub fn new() -> Self {
        Self::default()
    }

    /// Record that `removed_by` (a plan node, as messages name it: `select_features`)
    /// removed each of `feature_ids`. A feature recorded already keeps its first node, so
    /// record nodes from the scan downward: the upstream node is the one that removed it.
    pub fn insert(&mut self, feature_ids: impl IntoIterator<Item = String>, removed_by: &str) {
        for feature_id in feature_ids {
            self.removed_by
                .entry(feature_id)
                .or_insert_with(|| removed_by.to_owned());
        }
    }

    /// The node that removed `feature_id`, or `None` if it was not removed.
    pub fn removed_by(&self, feature_id: &str) -> Option<&str> {
        self.removed_by.get(feature_id).map(String::as_str)
    }

    /// The number of removed features.
    pub fn len(&self) -> usize {
        self.removed_by.len()
    }

    /// Whether no feature was removed.
    pub fn is_empty(&self) -> bool {
        self.removed_by.is_empty()
    }
}

/// The count only: a filter can remove tens of thousands of features.
impl fmt::Debug for RemovedFeatures {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "RemovedFeatures({} features)",
            self.removed_by.len()
        )
    }
}
