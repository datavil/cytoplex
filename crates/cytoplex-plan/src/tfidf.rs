//! TF-IDF of an accessibility matrix (issue #46): the parameters, and the step `tfidf`.
//!
//! Does: hold muon's parameters (`atac.pp.tfidf`), checked when the step is built.
//! Does not: compute anything (cytoplex-exec's `tfidf.rs`), or check that the layer holds
//! finite values of at least 0 (only the data shows it).

use std::fmt;
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::cross_cell::CrossCellOp;
use crate::names::MemberGroup;
use crate::plan::Plan;

/// How `tfidf` weighs a count: `tf = count / cell total x scale_factor` times
/// `idf = cells / feature total`, each as it is or as its `log1p`.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Tfidf {
    /// What each cell's fraction of counts is multiplied by.
    pub scale_factor: f64,
    /// Take `log1p` of the term frequency.
    pub log_tf: bool,
    /// Take `log1p` of the inverse document frequency.
    pub log_idf: bool,
    /// Take `log1p` of the product; only without the other two.
    pub log_tfidf: bool,
}

impl Default for Tfidf {
    /// muon's defaults.
    fn default() -> Self {
        Self {
            scale_factor: 1e4,
            log_tf: true,
            log_idf: true,
            log_tfidf: false,
        }
    }
}

/// `scale_factor=10000 log_tf=true log_idf=true log_tfidf=false`.
impl fmt::Display for Tfidf {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "scale_factor={} log_tf={} log_idf={} log_tfidf={}",
            self.scale_factor, self.log_tf, self.log_idf, self.log_tfidf
        )
    }
}

impl Plan {
    /// This plan with the TF-IDF of `layer` (or the default layer) as layer `into`, with the
    /// totals over the cells and features that reach the step. A zero stays 0, so the layer
    /// is as sparse as its input.
    ///
    /// # Errors
    /// `CP-E109` and `CP-E211` for the layer as [`Plan::scale`]; `CP-E215` for a
    /// `scale_factor` that is not a positive finite number, `log_tfidf` with `log_tf` or
    /// `log_idf`, or an `into` that breaks format.md §2.1 or differs from a layer of the plan
    /// only in case; `CP-E216` if this plan ends in a sink.
    pub fn tfidf(
        self: &Arc<Self>,
        layer: Option<&str>,
        into: &str,
        weights: Tfidf,
    ) -> Result<Arc<Self>, CytoplexError> {
        let method = "tfidf";
        self.check_open(method)?;
        let layer = self.input_layer(method, layer)?;
        self.check_member_name(method, "into", into, MemberGroup::Layers, into)?;
        Self::check_positive(method, "scale_factor", weights.scale_factor)?;
        if weights.log_tfidf && (weights.log_tf || weights.log_idf) {
            return Err(Self::invalid_argument(
                method,
                "log_tfidf",
                "True",
                "the logarithm of the product is taken instead of those of its terms",
                "log_tfidf=True with log_tf=False and log_idf=False, or log_tfidf=False",
            ));
        }
        self.cross_cell(CrossCellOp::Tfidf {
            layer,
            into: into.to_owned(),
            weights,
        })
    }
}
