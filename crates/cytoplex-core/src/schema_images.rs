//! The tissue images of a store as its schema lists them (format.md §6.1, §8, issue 97).
//!
//! Does: name each library (a tissue section, the name scanpy and squidpy give it) with the
//! folder that holds it, and each of its images with shape and dtype; say what makes such a
//! list one no store has ([`images_problem`]).
//! Does not: hold pixels, scales or spot diameters (they are in the images' own metadata).

use serde::{Deserialize, Deserializer, Serialize};

use crate::member_name::member_name_problem;

/// The most rows or columns of an image (format.md §6.1).
pub const MAX_IMAGE_SIDE: u64 = 1 << 17;

/// The most values of an image, its channels included (format.md §6.1).
pub const MAX_IMAGE_VALUES: u64 = 1 << 36;

/// Longest library name in bytes (format.md §6.1).
pub const MAX_LIBRARY_NAME_BYTES: usize = 256;

/// The dtype of the pixels a reader gets, by its Zarr name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ImageDtype {
    /// `uint8`, 0 to 255.
    Uint8,
    /// `float32`.
    Float32,
}

impl ImageDtype {
    /// The dtype as Zarr and NumPy name it.
    pub fn name(self) -> &'static str {
        match self {
            Self::Uint8 => "uint8",
            Self::Float32 => "float32",
        }
    }

    /// Bytes per value.
    pub fn size(self) -> u64 {
        match self {
            Self::Uint8 => 1,
            Self::Float32 => 4,
        }
    }
}

/// One image of a library.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageSchema {
    /// Image name (format.md §2.1), such as `hires`.
    pub name: String,
    /// Rows, columns and, unless the image is grey without a channel axis, channels.
    pub shape: Vec<u64>,
    /// The dtype a reader gets.
    pub dtype: ImageDtype,
}

impl ImageSchema {
    /// The bytes of its pixels as a reader gets them.
    pub fn bytes(&self) -> u64 {
        (self.shape.iter()).fold(self.dtype.size(), |bytes, &side| bytes.saturating_mul(side))
    }
}

/// A library, that is one tissue section, and its images.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ImageLibrarySchema {
    /// The name as the user knows it, any text ([`library_name_problem`]).
    pub name: String,
    /// The folder of the library in `images/`, if its name cannot be one.
    #[serde(
        default,
        deserialize_with = "present",
        skip_serializing_if = "Option::is_none"
    )]
    pub folder: Option<String>,
    /// Its images; empty for a library of which only the scales are known.
    pub images: Vec<ImageSchema>,
}

impl ImageLibrarySchema {
    /// The name of its folder in `images/`.
    pub fn folder(&self) -> &str {
        self.folder.as_deref().unwrap_or(&self.name)
    }
}

/// The value of an optional key: `null` is refused, so accepted text writes back as read.
fn present<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<String>, D::Error> {
    String::deserialize(deserializer).map(Some)
}

/// The rule a library name breaks, or `None`: it is a key of `uns["spatial"]`, so it has to be
/// one an AnnData file can hold.
pub fn library_name_problem(name: &str) -> Option<String> {
    if name.is_empty() {
        return Some("the name is empty".to_owned());
    }
    if name.len() > MAX_LIBRARY_NAME_BYTES {
        return Some(format!(
            "it is {} bytes long, more than {MAX_LIBRARY_NAME_BYTES}",
            name.len()
        ));
    }
    if name.contains(['/', '\0']) || name == "." || name == ".." {
        return Some("'/', the NUL character, '.' and '..' are not allowed".to_owned());
    }
    None
}

/// Why `shape` is not that of an image a store can hold, or `None`.
pub fn image_shape_problem(shape: &[u64]) -> Option<String> {
    let is_image = matches!(*shape, [_, _] | [_, _, 1 | 3 | 4]);
    if !is_image {
        return Some(format!(
            "its shape is {shape:?}, not rows x columns or rows x columns x 1, 3 or 4 channels"
        ));
    }
    if shape.contains(&0) {
        return Some(format!("its shape is {shape:?}, so it has no pixels"));
    }
    let values = shape
        .iter()
        .try_fold(1_u64, |all, &side| all.checked_mul(side));
    if shape[..2].iter().any(|&side| side > MAX_IMAGE_SIDE)
        || values.is_none_or(|values| values > MAX_IMAGE_VALUES)
    {
        return Some(format!(
            "its shape is {shape:?}, more than {MAX_IMAGE_SIDE} rows or columns or \
             {MAX_IMAGE_VALUES} values"
        ));
    }
    None
}

/// What makes `libraries` a list no store has (format.md §6.1), as a clause that starts with
/// "it"; `None` for a good or empty list. The names become paths.
pub fn images_problem(libraries: &[ImageLibrarySchema]) -> Option<String> {
    for (position, library) in libraries.iter().enumerate() {
        let (name, folder) = (&library.name, library.folder());
        if let Some(rule) = library_name_problem(name) {
            return Some(format!("it lists an image library named '{name}': {rule}"));
        }
        if let Some(rule) = member_name_problem(folder) {
            return Some(format!(
                "it lists the image library '{name}' in the folder '{folder}': {rule}"
            ));
        }
        if (libraries[..position].iter())
            .any(|other| other.name == *name || other.folder().eq_ignore_ascii_case(folder))
        {
            return Some(format!(
                "it lists the image library '{name}' or its folder '{folder}' twice"
            ));
        }
        for (at, image) in library.images.iter().enumerate() {
            let image_name = &image.name;
            let problem = member_name_problem(image_name)
                .or_else(|| image_shape_problem(&image.shape))
                .or_else(|| {
                    (library.images[..at].iter())
                        .any(|other| other.name.eq_ignore_ascii_case(image_name))
                        .then(|| "the name is there twice".to_owned())
                });
            if let Some(problem) = problem {
                return Some(format!(
                    "it lists the image '{image_name}' of library '{name}': {problem}"
                ));
            }
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;

    fn library(name: &str, folder: Option<&str>, shape: &[u64]) -> ImageLibrarySchema {
        ImageLibrarySchema {
            name: name.to_owned(),
            folder: folder.map(str::to_owned),
            images: vec![ImageSchema {
                name: "hires".to_owned(),
                shape: shape.to_vec(),
                dtype: ImageDtype::Uint8,
            }],
        }
    }

    #[test]
    fn good_lists_have_no_problem() {
        let lists = [
            vec![],
            vec![library("a", None, &[2, 3]), library("b", None, &[2, 3, 4])],
            vec![library("slice 1 (left)", Some("library_1"), &[1, 1, 1])],
        ];
        for list in lists {
            assert_eq!(images_problem(&list), None);
        }
    }

    #[test]
    fn bad_lists_are_named() {
        let mut twice = library("a", None, &[2, 3]);
        twice.images.push(ImageSchema {
            name: "HIRES".to_owned(),
            ..twice.images[0].clone()
        });
        for (list, needle) in [
            (vec![library("a b", None, &[2, 3])], "folder 'a b'"),
            (vec![library("../x", Some("x"), &[2, 3])], "not allowed"),
            (vec![library("x", Some(".."), &[2, 3])], "folder '..'"),
            (
                vec![library("a", None, &[2, 3]), library("A", None, &[2, 3])],
                "twice",
            ),
            (vec![library("a", None, &[2, 3, 2])], "channels"),
            (vec![library("a", None, &[0, 3])], "no pixels"),
            (vec![library("a", None, &[u64::MAX, u64::MAX])], "more than"),
            (
                vec![library("a", None, &[1 << 17, 1 << 17, 4, 1])],
                "channels",
            ),
            (
                vec![library("a", None, &[1 << 17, (1 << 17) + 1])],
                "more than",
            ),
            (vec![twice], "there twice"),
        ] {
            let problem = images_problem(&list).unwrap();
            assert!(problem.contains(needle), "{problem}");
        }
    }
}
