//! Tissue images of an AnnData input (issue 97): `uns/spatial/<library>/images/<image>` and
//! `uns/spatial/<library>/scalefactors/<key>`, the layout scanpy and squidpy write.
//!
//! Does: say from the metadata alone which images and scale factors a store can hold and which
//! it cannot ([`plan_images`], used by `convert` and `scan`, so both offer the same ones), and
//! read a part of an image ([`FileImage::window`]). `uint8` and `float32` stay so; `float64` is
//! rounded to `float32`.
//! Does not: read anything else of `uns` (what a library holds besides is named as left out).
//!
//! Memory: whole rows of the part of an image that is read, enough of them that each chunk of
//! the file is decoded about once: at most [`MOST_BAND_BYTES`], or 512 rows if those take more.

use std::collections::BTreeMap;
use std::ops::Range;

use cytoplex_core::{
    ImageDtype, ImageSchema, image_shape_problem, library_name_problem, member_name_problem,
};
use cytoplex_error::CytoplexError;

use crate::image_io::{IMAGE_CHUNK, Image, ImageLibrary, Pixel, cut, length};
use crate::import_file::{ElementKind, InputArray, InputFile, element_kind};
use crate::import_h5;

/// Where scanpy and squidpy keep tissue images.
const SPATIAL: &str = "uns/spatial";

/// The most bytes of an image held at once. A chunk of the file that decodes to more is not read.
const MOST_BAND_BYTES: u64 = 1 << 30;

/// The images of an input, and what of `uns/spatial` a store cannot hold, each as its path and
/// why.
pub(crate) struct ImagePlan {
    pub libraries: Vec<ImageLibrary>,
    pub left_out: Vec<String>,
}

/// The tissue images of `file`. Reads metadata and scale factors only.
///
/// # Errors
/// `CP-E110` if the file cannot be read.
pub(crate) fn plan_images(file: &InputFile) -> Result<ImagePlan, CytoplexError> {
    let mut plan = ImagePlan {
        libraries: Vec::new(),
        left_out: Vec::new(),
    };
    if !file.exists(SPATIAL) {
        return Ok(plan);
    }
    if file.find_group(SPATIAL)?.is_none() {
        plan.left_out
            .push(format!("{SPATIAL} (it is not a group of libraries)"));
        return Ok(plan);
    }
    for name in file.member_names(SPATIAL)? {
        let member = format!("{SPATIAL}/{name}");
        if file.find_group(&member)?.is_none() {
            plan.left_out
                .push(format!("{member} (it is not an image library)"));
            continue;
        }
        if let Some(rule) = library_name_problem(&name) {
            plan.left_out
                .push(format!("{member} (not a valid name: {rule})"));
            continue;
        }
        let library = plan_library(file, name, &member, &mut plan.left_out)?;
        plan.libraries.push(library);
    }
    Ok(plan)
}

fn plan_library(
    file: &InputFile,
    name: String,
    member: &str,
    left_out: &mut Vec<String>,
) -> Result<ImageLibrary, CytoplexError> {
    let mut images: Vec<Image> = Vec::new();
    let mut scale_factors = BTreeMap::new();
    for part in file.member_names(member)? {
        let group = format!("{member}/{part}");
        let known = part == "images" || part == "scalefactors";
        if !known || file.find_group(&group)?.is_none() {
            left_out.push(format!(
                "{group} (only images and scale factors are stored)"
            ));
            continue;
        }
        for key in file.member_names(&group)? {
            let path = format!("{group}/{key}");
            if part == "scalefactors" {
                match scale_factor(file, &path)? {
                    Planned::Stored(number) => {
                        scale_factors.insert(key, number);
                    }
                    Planned::LeftOut(problem) => left_out.push(format!("{path} ({problem})")),
                }
                continue;
            }
            let taken = images
                .iter()
                .find(|other| other.schema().name.eq_ignore_ascii_case(&key));
            let problem = member_name_problem(&key)
                .map(|rule| format!("not a valid name: {rule}"))
                .or_else(|| taken.map(|other| format!("{} has that name", other.schema().name)));
            let image = match problem {
                Some(problem) => Planned::LeftOut(problem),
                None => plan_image(file, &name, key, &path)?,
            };
            match image {
                Planned::Stored(image) => images.push(image),
                Planned::LeftOut(problem) => left_out.push(format!("{path} ({problem})")),
            }
        }
    }
    Ok(ImageLibrary {
        name,
        scale_factors,
        images,
    })
}

/// What becomes of a member of the file.
enum Planned<T> {
    Stored(T),
    /// A store cannot hold it, for this reason.
    LeftOut(String),
}

/// `found`, with an array that is not supported as the reason to leave its member out.
fn or_reason<T>(found: Result<T, CytoplexError>) -> Result<Planned<T>, CytoplexError> {
    match found {
        Ok(found) => Ok(Planned::Stored(found)),
        Err(CytoplexError::UnsupportedInput { problem, .. }) => Ok(Planned::LeftOut(problem)),
        Err(error) => Err(error),
    }
}

/// The number at `member`.
fn scale_factor(file: &InputFile, member: &str) -> Result<Planned<f64>, CytoplexError> {
    let array = match or_reason(file.array(member, "store scale factors as numbers"))? {
        Planned::Stored(array) => array,
        Planned::LeftOut(problem) => return Ok(Planned::LeftOut(problem)),
    };
    let kind = match or_reason(element_kind(file, member, &array))? {
        Planned::Stored((kind, _)) => kind,
        Planned::LeftOut(problem) => return Ok(Planned::LeftOut(problem)),
    };
    let is_number = matches!(
        kind,
        ElementKind::Signed(_) | ElementKind::Unsigned(_) | ElementKind::Float(4 | 8)
    );
    if !is_number || !array.shape().is_empty() {
        return Ok(Planned::LeftOut("it is not one number".to_owned()));
    }
    let value = match &array {
        InputArray::Hdf5(dataset) => import_h5::read_scalar(file, member, dataset)?,
        InputArray::Zarr(array) => array.read_scalar()?,
    };
    if !value.is_finite() {
        return Ok(Planned::LeftOut(format!(
            "it is {value}, not a finite number"
        )));
    }
    Ok(Planned::Stored(value))
}

/// The image at `member`, called `name`, of `library`.
fn plan_image(
    file: &InputFile,
    library: &str,
    name: String,
    member: &str,
) -> Result<Planned<Image>, CytoplexError> {
    let array = match or_reason(file.array(member, "store images as dense arrays"))? {
        Planned::Stored(array) => array,
        Planned::LeftOut(problem) => return Ok(Planned::LeftOut(problem)),
    };
    let (kind, dtype_name) = match or_reason(element_kind(file, member, &array))? {
        Planned::Stored(found) => found,
        Planned::LeftOut(problem) => return Ok(Planned::LeftOut(problem)),
    };
    let dtype = match kind {
        ElementKind::Unsigned(1) => ImageDtype::Uint8,
        ElementKind::Float(4 | 8) => ImageDtype::Float32,
        _ => {
            return Ok(Planned::LeftOut(format!(
                "its values are {dtype_name}, not uint8 or float32"
            )));
        }
    };
    let shape = array.shape();
    if let Some(problem) = image_shape_problem(&shape) {
        return Ok(Planned::LeftOut(problem));
    }
    let chunk = match &array {
        InputArray::Hdf5(dataset) => dataset
            .chunk()
            .map(|chunk| chunk.iter().map(|&side| side as u64).collect::<Vec<u64>>()),
        InputArray::Zarr(array) => Some(array.chunk_shape().to_vec()),
    };
    // Chunks are decoded whole: their size is checked before any is.
    let value_bytes = match kind {
        ElementKind::Float(bytes) => bytes as u64,
        _ => 1,
    };
    if let Some(chunk) = &chunk
        && (chunk.iter()).fold(value_bytes, |all, &side| all.saturating_mul(side)) > MOST_BAND_BYTES
    {
        return Ok(Planned::LeftOut(format!(
            "its chunks of {chunk:?} are larger than can be read"
        )));
    }
    let mut band_rows = (chunk.as_ref()).map(|chunk| chunk[0].next_multiple_of(IMAGE_CHUNK));
    let row_bytes = shape[1..]
        .iter()
        .fold(dtype.size(), |all, &side| all.saturating_mul(side));
    if band_rows.is_some_and(|rows| rows.min(shape[0]).saturating_mul(row_bytes) > MOST_BAND_BYTES)
    {
        band_rows = Some(IMAGE_CHUNK);
    }
    let schema = ImageSchema { name, shape, dtype };
    let image = FileImage {
        file: file.at_group(""),
        member: member.to_owned(),
        array,
        band_rows,
    };
    Ok(Planned::Stored(Image::of_file(library, schema, image)))
}

/// An image of a file. It keeps the file open.
pub(crate) struct FileImage {
    file: InputFile,
    member: String,
    array: InputArray,
    /// Rows read at once, a multiple of [`IMAGE_CHUNK`]; `None` for an image that lies in the file
    /// in one piece, of which any part can be read.
    band_rows: Option<u64>,
}

/// The part of an image that was read last, kept while windows are cut out of it.
pub(crate) struct Band<T> {
    rows: Range<u64>,
    values: Vec<T>,
}

impl<T> Default for Band<T> {
    fn default() -> Self {
        Self {
            rows: 0..0,
            values: Vec::new(),
        }
    }
}

impl FileImage {
    /// The pixels at `at_rows` and `at_columns`, which lie in the region `(rows, columns)` that
    /// `band` is used for, in one row of store chunks.
    ///
    /// # Errors
    /// `CP-E110` if the file cannot be read, `CP-E121` for a damaged chunk of a Zarr folder.
    pub(crate) fn window<T: Pixel>(
        &self,
        band: &mut Band<T>,
        (rows, columns): &(Range<u64>, Range<u64>),
        at_rows: &Range<u64>,
        at_columns: &Range<u64>,
    ) -> Result<Vec<T>, CytoplexError> {
        let Some(band_rows) = self.band_rows else {
            return self.region(at_rows, at_columns);
        };
        if at_rows.start < band.rows.start || at_rows.end > band.rows.end {
            // Freed first, so two are never held.
            band.values = Vec::new();
            let next = (at_rows.start / band_rows + 1) * band_rows;
            band.rows = at_rows.start..next.min(rows.end);
            band.values = self.region(&band.rows, columns)?;
        }
        let shape = self.array.shape();
        let channels = shape.get(2).copied().unwrap_or(1);
        let window = (
            at_rows.start - band.rows.start..at_rows.end - band.rows.start,
            at_columns.start - columns.start..at_columns.end - columns.start,
        );
        cut(
            &band.values,
            length(columns.end - columns.start)?,
            length(channels)?,
            window,
        )
    }

    fn region<T: Pixel>(
        &self,
        rows: &Range<u64>,
        columns: &Range<u64>,
    ) -> Result<Vec<T>, CytoplexError> {
        let mut ranges = vec![rows.clone(), columns.clone()];
        if let Some(&channels) = self.array.shape().get(2) {
            ranges.push(0..channels);
        }
        match &self.array {
            InputArray::Hdf5(dataset) => {
                import_h5::read_region(&self.file, &self.member, dataset, &ranges)
            }
            InputArray::Zarr(array) => T::of_zarr(array, &ranges),
        }
    }
}
