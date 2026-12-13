//! How a plan reads an `.h5ad` file it scans directly (task 2.10).
//!
//! Does: hold the two arguments `scan` shares with `convert`, the layer name of `X` and
//! what happens to repeated IDs ([`OnDuplicateIds`]), as the plan and its JSON keep them.
//! Does not: open or read the file (cytoplex-store does).

use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

/// What happens to IDs that occur more than once in an imported or scanned file.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OnDuplicateIds {
    /// Refuse the input with `CP-E101` before reading any matrix.
    #[default]
    Error,
    /// Append `-1`, `-2`, ... to the second and later occurrences, skipping suffixes
    /// that are already IDs (anndata's `make_index_unique` with `join="-"`).
    Suffix,
}

impl OnDuplicateIds {
    /// Parse the Python argument: `"error"` or `"suffix"`.
    ///
    /// # Errors
    /// `CP-E104` for any other value.
    pub fn parse(value: &str) -> Result<Self, CytoplexError> {
        match value {
            "error" => Ok(Self::Error),
            "suffix" => Ok(Self::Suffix),
            other => Err(CytoplexError::InvalidParameter {
                parameter: "on_duplicate_ids".to_owned(),
                value: other.to_owned(),
                accepted: "'error' or 'suffix'".to_owned(),
            }),
        }
    }
}

/// How a scanned `.h5ad` file is read as an atlas: the arguments of `convert` that say
/// what its store would hold.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct H5adScan {
    /// The layer name of `X`; `layers/*` keep their own names.
    pub layer: String,
    /// What happens to repeated cell or gene IDs.
    pub on_duplicate_ids: OnDuplicateIds,
}

impl Default for H5adScan {
    /// `convert`'s defaults.
    fn default() -> Self {
        Self {
            layer: "counts".to_owned(),
            on_duplicate_ids: OnDuplicateIds::default(),
        }
    }
}
