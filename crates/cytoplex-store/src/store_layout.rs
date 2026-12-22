//! The two forms of a local store: one `.cpx` file or a folder (format.md §14).
//!
//! Does: name them for every writer, and read the name a caller gives.
//! Does not: write either form (see `store_writer`).

use cytoplex_error::CytoplexError;

/// The form a store is written in. Both hold the same files with the same bytes.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum StoreLayout {
    /// A folder.
    #[default]
    Folder,
    /// One file: an uncompressed zip of the folder's files.
    File,
}

impl StoreLayout {
    /// The layout called `name`: `file` or `folder`.
    ///
    /// # Errors
    /// `CP-E104` for any other name.
    pub fn parse(name: &str) -> Result<Self, CytoplexError> {
        match name {
            "file" => Ok(Self::File),
            "folder" => Ok(Self::Folder),
            _ => Err(CytoplexError::InvalidParameter {
                parameter: "layout".to_owned(),
                value: format!("'{name}'"),
                accepted: "'file' (one .cpx file) or 'folder' (a .cpx folder)".to_owned(),
            }),
        }
    }
}
