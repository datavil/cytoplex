//! Latent semantic indexing (issue #46): the parameters, and the step `lsi`.
//!
//! Does: hold what `lsi` (muon's `atac.tl.lsi`) takes beyond a `pca`, checked when the step
//! is built: a truncated SVD of a layer that is not centred, usually of a `tfidf`.
//! Does not: compute anything (cytoplex-exec's `pca.rs` with means of 0, and its `lsi.rs`).

use std::sync::Arc;

use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::cross_cell::CrossCellOp;
use crate::plan::Plan;

/// What `lsi` writes of its singular vectors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lsi {
    /// Scale each component to mean 0 and standard deviation 1 over the cells; without it
    /// they are the left singular vectors, each of length 1.
    pub scale_embeddings: bool,
    /// Leave the first component out (it mostly follows each cell's depth), so one fewer
    /// than computed is written.
    pub drop_first: bool,
}

impl Lsi {
    /// The components computed that are not written.
    pub fn dropped(self) -> u64 {
        u64::from(self.drop_first)
    }
}

impl Plan {
    /// This plan with the truncated SVD of `layer` (or the default layer), not centred, as
    /// the cell embedding `into`, and the right singular vectors as the feature embedding
    /// `<into>_loadings`. `n_components` as [`Plan::pca`]'s; `seed` is required (R7).
    ///
    /// # Errors
    /// Those of [`Plan::pca`] for the same arguments; `CP-E215` for `drop_first` with fewer
    /// than 2 components.
    pub fn lsi(
        self: &Arc<Self>,
        layer: Option<&str>,
        into: &str,
        n_components: Option<u64>,
        seed: u64,
        output: Lsi,
    ) -> Result<Arc<Self>, CytoplexError> {
        let method = "lsi";
        self.check_open(method)?;
        let layer = self.input_layer(method, layer)?;
        self.check_decomposition(method, into, n_components)?;
        if output.drop_first && n_components == Some(1) {
            return Err(Self::invalid_argument(
                method,
                "n_components",
                "1",
                "drop_first=True leaves out the only component",
                "an int of at least 2, or drop_first=False",
            ));
        }
        self.cross_cell(CrossCellOp::Lsi {
            layer,
            into: into.to_owned(),
            n_components,
            seed,
            output,
        })
    }
}
