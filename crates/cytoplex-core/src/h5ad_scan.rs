//! How a plan reads an `.h5ad` file it scans directly (task 2.10).
//!
//! Does: hold the two arguments `scan` shares with `convert`, the layer name of `X` and
//! what happens to repeated IDs ([`OnDuplicateIds`]), and which version of the file was
//! scanned ([`FileStamp`], task 2.11), as the plan and its JSON keep them.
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

/// What tells a file from an edited or replaced one without reading it (task 2.11).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FileStamp {
    /// Its length.
    pub bytes: u64,
    /// When it was last written to, in nanoseconds since the Unix epoch; `None` where
    /// the file system does not say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modified_ns: Option<i64>,
}

impl FileStamp {
    /// Whether `other` may be the same version of the file: the same length, and the
    /// same time where both have one.
    pub fn matches(&self, other: &Self) -> bool {
        self.bytes == other.bytes
            && match (self.modified_ns, other.modified_ns) {
                (Some(left), Some(right)) => left == right,
                _ => true,
            }
    }
}

/// How a scanned `.h5ad` file is read as an atlas: the arguments of `convert` that say
/// what its store would hold, and which version of the file it is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct H5adScan {
    /// The layer name of `X`; `layers/*` keep their own names.
    pub layer: String,
    /// What happens to repeated cell or feature IDs.
    pub on_duplicate_ids: OnDuplicateIds,
    /// The layer name of `raw/X` (issue 34); not read, and left out of the JSON, when `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub raw_layer: Option<String>,
    /// The feature column read as `symbol` too (issue 32); left out of the JSON when
    /// `None`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub symbol: Option<String>,
    /// The file as it was when scanned: a run on another version is refused. `None`
    /// (a plan saved without it) checks nothing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub file: Option<FileStamp>,
}

impl Default for H5adScan {
    /// `convert`'s defaults, for any version of the file.
    fn default() -> Self {
        Self {
            layer: "counts".to_owned(),
            on_duplicate_ids: OnDuplicateIds::default(),
            raw_layer: None,
            symbol: None,
            file: None,
        }
    }
}
