//! Tissue images (format.md §6.1, issue 97): `images/<library>/<image>`, chunked Zarr arrays
//! with their scale, and the spot diameter and other scales of a library.
//!
//! Does: open the images of a store from their metadata alone ([`read_image_libraries`]),
//! read any region of one ([`Image::read`]) and write images from any source
//! ([`write_images`]: another store, or an AnnData, see `import_images`), one chunk in memory at
//! a time. A `float32` image of which every value is a multiple of 1/255, as image readers give
//! 8-bit pictures, is stored as `uint8` with `divisor` 255 and read back bit for bit.
//! Every chunk is stored, also one that is all 0: a missing one is damage, found before the
//! memory for the pixels is taken.
//! Does not: resize or convert images, or say which cells lie on which image (the cell column
//! `library_id` does, format.md §6.1).

use std::collections::BTreeMap;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use bytemuck::Pod;
use cytoplex_core::{
    ImageDtype, ImageLibrarySchema, ImageSchema, image_shape_problem, library_name_problem,
    member_name_problem,
};
use cytoplex_error::CytoplexError;
use hdf5_metno::H5Type;
use serde_json::{Map, Value, json};
use zarrs::array::codec::{BytesCodec, CodecOptions, ZstdCodec};
use zarrs::array::{Array, ArrayBuilder, ArrayError, DataType, Element, ElementOwned, FillValue};
use zarrs::group::Group;

use crate::commit_check::CommitCheck;
use crate::import_images::{Band, FileImage};
use crate::import_zarr::ZarrArray;
use crate::names::validate_member_name;
use crate::store_schema::read_atlas_schema_of;
use crate::store_storage::StoreStorage;
use crate::stored_numbers::Element as StoredElement;
use crate::write_options::LayerWriteOptions;
use crate::zarr_arrays::{StoreArray, store_group, store_io, store_metadata};

/// The group that holds the images (format.md §2).
pub(crate) const IMAGES: &str = "images";

/// Rows and columns of a chunk (format.md §6.1).
pub(crate) const IMAGE_CHUNK: u64 = 512;

/// What the bytes of an 8-bit picture are divided by to get its `float32` values.
const DIVISOR: u8 = 255;

/// scanpy's name of the spot diameter among a library's scale factors.
const SPOT_DIAMETER: &str = "spot_diameter_fullres";

/// The member kind of an image in errors.
const IMAGE_KIND: &str = "image";

/// scanpy's name of the scale of image `name` among its library's scale factors.
fn scale_key(name: &str) -> String {
    format!("tissue_{name}_scalef")
}

/// Pixels in row order, the channels of a pixel next to each other.
#[derive(Debug, Clone, PartialEq)]
pub enum ImagePixels {
    /// `uint8`.
    U8(Vec<u8>),
    /// `float32`.
    F32(Vec<f32>),
}

/// One tissue section: its images, none of them read, and its scale factors.
pub struct ImageLibrary {
    /// The name, any text an AnnData file can hold as a key.
    pub name: String,
    /// The scale factors under scanpy's names: `tissue_<image>_scalef`, what a coordinate of
    /// `obsm["spatial"]` is multiplied with to get the pixel of that image;
    /// `spot_diameter_fullres`; and any others the section has.
    pub scale_factors: BTreeMap<String, f64>,
    /// The images, sorted by name.
    pub images: Vec<Image>,
}

impl ImageLibrary {
    /// What a coordinate is multiplied with to get the pixel of the image `name`.
    pub fn scale(&self, name: &str) -> Option<f64> {
        self.scale_factors.get(&scale_key(name)).copied()
    }

    /// The diameter of a spot, in coordinates.
    pub fn spot_diameter(&self) -> Option<f64> {
        self.scale_factors.get(SPOT_DIAMETER).copied()
    }

    /// The images in the order of a store's schema.
    pub(crate) fn sorted_images(&self) -> Vec<&Image> {
        let mut images: Vec<&Image> = self.images.iter().collect();
        images.sort_by(|left, right| left.schema.name.cmp(&right.schema.name));
        images
    }

    /// The image `name`.
    ///
    /// # Errors
    /// `CP-E109` if the library has none, with close names; `store` is where it was looked for.
    pub fn image(&self, name: &str, store: &str) -> Result<&Image, CytoplexError> {
        let names = self.images.iter().map(|image| image.schema.name.as_str());
        (self.images.iter())
            .find(|image| image.schema.name == name)
            .ok_or_else(|| CytoplexError::MissingMember {
                kind: format!("image of library '{}'", self.name),
                name: name.to_owned(),
                store: store.to_owned(),
                suggestions: cytoplex_core::suggest(name, names).into(),
            })
    }
}

/// One image, not read yet.
pub struct Image {
    /// Its library, for errors.
    library: String,
    schema: ImageSchema,
    source: Pixels,
}

/// Where the pixels of an image are.
enum Pixels {
    /// `divided`: stored as `uint8` and read as `float32` (format.md §6.1).
    Store {
        array: Box<StoreArray>,
        divided: bool,
    },
    File(FileImage),
}

/// A region of an image: rows and columns.
type Region = (Range<u64>, Range<u64>);

/// What takes the stored values of one region after another.
type EachValues<'a, T> = &'a mut dyn FnMut(Region, &[T]) -> Result<(), CytoplexError>;

/// What takes the pixels of one region after another.
type EachPart<'a> = &'a mut dyn FnMut(Region, ImagePixels) -> Result<(), CytoplexError>;

impl Image {
    /// An image in an AnnData file.
    pub(crate) fn of_file(library: &str, schema: ImageSchema, file: FileImage) -> Self {
        Self {
            library: library.to_owned(),
            schema,
            source: Pixels::File(file),
        }
    }

    /// Its name, shape and the dtype [`Image::read`] gives.
    pub fn schema(&self) -> &ImageSchema {
        &self.schema
    }

    /// Rows and columns.
    fn sides(&self) -> (u64, u64) {
        (self.schema.shape[0], self.schema.shape[1])
    }

    /// Values per pixel.
    fn channels(&self) -> u64 {
        self.schema.shape.get(2).copied().unwrap_or(1)
    }

    /// The pixels at `rows` and `columns`; only the chunks that hold them are read. `check`
    /// runs before each and stops the read with its error.
    ///
    /// # Errors
    /// - `CP-E104` if the region is empty or reaches beyond the image.
    /// - `CP-E126` if a chunk of a store is missing or damaged, `CP-E110` if the store or file
    ///   cannot be read; that of `check`.
    pub fn read(
        &self,
        rows: Range<u64>,
        columns: Range<u64>,
        check: CommitCheck<'_>,
    ) -> Result<ImagePixels, CytoplexError> {
        let (height, width) = self.sides();
        if rows.is_empty() || columns.is_empty() || rows.end > height || columns.end > width {
            return Err(CytoplexError::InvalidParameter {
                parameter: format!("region of image '{}'", self.schema.name),
                value: format!("rows {rows:?}, columns {columns:?}"),
                accepted: format!("a part of its {height} rows and {width} columns"),
            });
        }
        self.check_chunks(&rows, &columns)?;
        let region = (rows, columns);
        Ok(match (&self.source, self.schema.dtype) {
            (Pixels::Store { divided: true, .. }, _) => {
                let bytes = self.gather::<u8>(&region, check)?;
                ImagePixels::F32(bytes.into_iter().map(divided).collect())
            }
            (_, ImageDtype::Uint8) => ImagePixels::U8(self.gather(&region, check)?),
            (_, ImageDtype::Float32) => ImagePixels::F32(self.gather(&region, check)?),
        })
    }

    /// The stored values of `region`, put together from its chunks.
    fn gather<T: Pixel>(
        &self,
        region: &Region,
        check: CommitCheck<'_>,
    ) -> Result<Vec<T>, CytoplexError> {
        let (rows, columns) = region;
        let channels = self.channels();
        let line = length((columns.end - columns.start) * channels)?;
        let total = length(rows.end - rows.start)?.saturating_mul(line);
        let mut out: Vec<T> = Vec::new();
        out.try_reserve_exact(total)
            .map_err(|_| CytoplexError::LimitExceeded {
                quantity: format!("bytes of image '{}'", self.schema.name),
                value: (total * size_of::<T>()) as u64,
                limit: 0,
                advice: "read a part of it with crop".to_owned(),
            })?;
        out.resize(total, T::zeroed());
        self.each_window::<T>(region, check, &mut |(at_rows, at_columns), values| {
            let from = length((at_columns.end - at_columns.start) * channels)?;
            let left = length((at_columns.start - columns.start) * channels)?;
            for (row, source) in values.chunks_exact(from).enumerate() {
                let start = (length(at_rows.start - rows.start)? + row) * line + left;
                out[start..start + from].copy_from_slice(source);
            }
            Ok(())
        })?;
        Ok(out)
    }

    /// Give `each` the stored values of every part of `region` that one chunk of a store holds,
    /// row by row of chunks. `check` runs before each.
    fn each_window<T: Pixel>(
        &self,
        region: &Region,
        check: CommitCheck<'_>,
        each: EachValues<'_, T>,
    ) -> Result<(), CytoplexError> {
        let channels = length(self.channels())?;
        let mut band = Band::default();
        for at_rows in chunk_parts(&region.0) {
            for at_columns in chunk_parts(&region.1) {
                check()?;
                match &self.source {
                    Pixels::Store { array, .. } => {
                        let chunk = self.chunk::<T>(
                            array,
                            at_rows.start / IMAGE_CHUNK,
                            at_columns.start / IMAGE_CHUNK,
                        )?;
                        let window = (
                            at_rows.start % IMAGE_CHUNK..part_end(&at_rows),
                            at_columns.start % IMAGE_CHUNK..part_end(&at_columns),
                        );
                        let values = cut(&chunk, length(IMAGE_CHUNK)?, channels, window)?;
                        each((at_rows.clone(), at_columns), &values)?;
                    }
                    Pixels::File(file) => {
                        let values = file.window(&mut band, region, &at_rows, &at_columns)?;
                        each((at_rows.clone(), at_columns), &values)?;
                    }
                }
            }
        }
        Ok(())
    }

    /// The values of chunk `(row, column)`, whole.
    fn chunk<T: Pixel>(
        &self,
        array: &StoreArray,
        row: u64,
        column: u64,
    ) -> Result<Vec<T>, CytoplexError> {
        let at = self.chunk_at(row, column);
        self.check_size::<T>(array, &at)?;
        // Each is read on its own, so there is nothing to spread.
        let serial = CodecOptions::builder().concurrent_target(1).build();
        let values = array
            .retrieve_chunk_elements_opt::<T>(&at, &serial)
            .map_err(|error| match error {
                ArrayError::StorageError(error) => store_io("read", array.path().as_str(), error),
                error => self.corrupt(format!("chunk {at:?} is damaged: {error}")),
            })?;
        Ok(values)
    }

    /// `CP-E126` if chunk `at` says it decodes to another size than a chunk has: the memory for
    /// it is taken by what it says.
    fn check_size<T: Pixel>(&self, array: &StoreArray, at: &[u64]) -> Result<(), CytoplexError> {
        let key = array.chunk_key(at);
        // Longest header of a zstd frame.
        let head = (array.storage())
            .read_head(key.as_str(), 18)
            .map_err(|error| store_io("read", key.as_str(), error))?;
        let shape = chunk_shape(&self.schema.shape);
        let expected = shape.iter().product::<u64>() * size_of::<T>() as u64;
        match zstd_safe::get_frame_content_size(&head) {
            Ok(Some(bytes)) if bytes == expected => Ok(()),
            _ => Err(self.corrupt(format!(
                "the file '{key}' does not hold {expected} bytes of pixels"
            ))),
        }
    }

    /// The indices of the chunk at `(row, column)`.
    fn chunk_at(&self, row: u64, column: u64) -> Vec<u64> {
        let mut at = vec![row, column];
        at.resize(self.schema.shape.len(), 0);
        at
    }

    /// `CP-E126` if the file of a chunk of the region is missing. Nothing to check for a file.
    fn check_chunks(&self, rows: &Range<u64>, columns: &Range<u64>) -> Result<(), CytoplexError> {
        let Pixels::Store { array, .. } = &self.source else {
            return Ok(());
        };
        for row in chunk_parts(rows) {
            for column in chunk_parts(columns) {
                let at = self.chunk_at(row.start / IMAGE_CHUNK, column.start / IMAGE_CHUNK);
                let key = array.chunk_key(&at);
                if !array.storage().has(key.as_str()) {
                    return Err(self.corrupt(format!("the file '{key}' is missing")));
                }
            }
        }
        Ok(())
    }

    fn corrupt(&self, problem: String) -> CytoplexError {
        corrupt(&self.library, &self.schema.name, problem)
    }

    /// Whether the pixels are to be stored as `uint8` though they read as `float32`: every value
    /// is one of 0/255 to 255/255. An image of a file is read for it, up to the first that is not.
    fn fits_bytes(&self, check: CommitCheck<'_>) -> Result<bool, CytoplexError> {
        match &self.source {
            Pixels::Store { divided, .. } => Ok(*divided),
            Pixels::File(_) if self.schema.dtype == ImageDtype::Uint8 => Ok(false),
            Pixels::File(_) => {
                let (height, width) = self.sides();
                let mut fits = true;
                let region = (0..height, 0..width);
                let seen = self.each_window::<f32>(&region, check, &mut |_, values| {
                    if values.iter().all(|&value| to_byte(value).is_some()) {
                        return Ok(());
                    }
                    fits = false;
                    Err(self.corrupt("not bytes".to_owned())) // Ends the loop; dropped below.
                });
                if fits {
                    seen?;
                }
                Ok(fits)
            }
        }
    }

    /// Give `each` the whole image as a reader gets it, one chunk's part at a time, for a writer.
    pub(crate) fn each_part(
        &self,
        check: CommitCheck<'_>,
        each: EachPart<'_>,
    ) -> Result<(), CytoplexError> {
        let (height, width) = self.sides();
        let region = (0..height, 0..width);
        self.check_chunks(&region.0, &region.1)?;
        match (&self.source, self.schema.dtype) {
            (Pixels::Store { divided: true, .. }, _) => {
                self.each_window::<u8>(&region, check, &mut |at, values| {
                    let values = values.iter().map(|&value| divided(value)).collect();
                    each(at, ImagePixels::F32(values))
                })
            }
            (_, ImageDtype::Uint8) => self.each_window::<u8>(&region, check, &mut |at, values| {
                each(at, ImagePixels::U8(values.to_vec()))
            }),
            (_, ImageDtype::Float32) => {
                self.each_window::<f32>(&region, check, &mut |at, values| {
                    each(at, ImagePixels::F32(values.to_vec()))
                })
            }
        }
    }

    /// Write the image to `path` of `storage` with its `scale`.
    fn write(
        &self,
        storage: &Arc<StoreStorage>,
        path: &str,
        scale: Option<f64>,
        check: CommitCheck<'_>,
    ) -> Result<(), CytoplexError> {
        let (height, width) = self.sides();
        let region = (0..height, 0..width);
        self.check_chunks(&region.0, &region.1)?;
        let divided = self.fits_bytes(check)?;
        let array = self.create(storage, path, scale, divided)?;
        match (divided, &self.source, self.schema.dtype) {
            (true, Pixels::File(_), _) => {
                self.each_window::<f32>(&region, check, &mut |at, values| {
                    // The first pass found a byte for each.
                    let bytes: Vec<u8> = (values.iter())
                        .map(|&value| to_byte(value).unwrap_or(0))
                        .collect();
                    self.store_part(&array, &at, &bytes)
                })?;
            }
            (true, ..) | (_, _, ImageDtype::Uint8) => {
                self.each_window::<u8>(&region, check, &mut |at, values| {
                    self.store_part(&array, &at, values)
                })?;
            }
            _ => self.each_window::<f32>(&region, check, &mut |at, values| {
                self.store_part(&array, &at, values)
            })?,
        }
        store_metadata(&array)
    }

    /// The new array at `path` for the image.
    fn create(
        &self,
        storage: &Arc<StoreStorage>,
        path: &str,
        scale: Option<f64>,
        divided: bool,
    ) -> Result<StoreArray, CytoplexError> {
        let mut described = Map::new();
        if divided {
            described.insert("divisor".to_owned(), DIVISOR.into());
        }
        if let Some(scale) = scale {
            described.insert("scale".to_owned(), json!(scale));
        }
        let mut attributes = Map::new();
        attributes.insert("cytoplex".to_owned(), Value::Object(described));
        let (dtype, fill) = if divided || self.schema.dtype == ImageDtype::Uint8 {
            (DataType::UInt8, FillValue::from(0_u8))
        } else {
            (DataType::Float32, FillValue::from(0.0_f32))
        };
        let shape = &self.schema.shape;
        let level = LayerWriteOptions::default().zstd_level;
        ArrayBuilder::new(shape.clone(), chunk_shape(shape), dtype, fill)
            .array_to_bytes_codec(Arc::new(BytesCodec::little()))
            .bytes_to_bytes_codecs(vec![Arc::new(ZstdCodec::new(level, false))])
            .dimension_names(Some(["y", "x", "channel"][..shape.len()].to_vec()))
            .attributes(attributes)
            .build(storage.clone(), path)
            .map_err(|error| store_io("create array", path, error))
    }

    /// Write the part `at` of the image as its chunk of `array`, filled up with 0.
    fn store_part<T: Pixel>(
        &self,
        array: &StoreArray,
        (rows, columns): &Region,
        values: &[T],
    ) -> Result<(), CytoplexError> {
        let channels = length(self.channels())?;
        let side = length(IMAGE_CHUNK)?;
        let line = length(columns.end - columns.start)? * channels;
        let mut chunk = vec![T::zeroed(); side * side * channels];
        for (target, source) in chunk
            .chunks_exact_mut(side * channels)
            .zip(values.chunks_exact(line))
        {
            target[..line].copy_from_slice(source);
        }
        let at = self.chunk_at(rows.start / IMAGE_CHUNK, columns.start / IMAGE_CHUNK);
        // Also a chunk of zeros is stored, so one that is missing was lost.
        let options = CodecOptions::builder()
            .concurrent_target(1)
            .store_empty_chunks(true)
            .build();
        array
            .store_chunk_elements_opt(&at, &chunk, &options)
            .map_err(|error| store_io("write chunk of", array.path().as_str(), error))
    }
}

/// A type pixels are stored in.
pub(crate) trait Pixel: Pod + Element + ElementOwned + H5Type {
    /// The values of a Zarr array of an AnnData in `ranges`.
    fn of_zarr(array: &ZarrArray, ranges: &[Range<u64>]) -> Result<Vec<Self>, CytoplexError>;
}

impl Pixel for u8 {
    fn of_zarr(array: &ZarrArray, ranges: &[Range<u64>]) -> Result<Vec<Self>, CytoplexError> {
        array.read_region(ranges)
    }
}

impl Pixel for f32 {
    fn of_zarr(array: &ZarrArray, ranges: &[Range<u64>]) -> Result<Vec<Self>, CytoplexError> {
        if array.element != Some(StoredElement::F64) {
            return array.read_region(ranges);
        }
        let wide = array.read_region::<f64>(ranges)?;
        #[allow(clippy::cast_possible_truncation)] // Rounded, as documented.
        Ok(wide.into_iter().map(|value| value as f32).collect())
    }
}

/// The value of an 8-bit pixel in a `float32` picture.
fn divided(byte: u8) -> f32 {
    f32::from(byte) / f32::from(DIVISOR)
}

/// The byte that [`divided`] gives exactly `value` for, bit for bit (`-0.0` has none).
fn to_byte(value: f32) -> Option<u8> {
    let scaled = (value * f32::from(DIVISOR)).round();
    if !(0.0..=255.0).contains(&scaled) {
        return None;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let byte = scaled as u8;
    (divided(byte).to_bits() == value.to_bits()).then_some(byte)
}

/// `n` as a length in memory.
pub(crate) fn length(n: u64) -> Result<usize, CytoplexError> {
    usize::try_from(n).map_err(|error| store_io("read", "an image", error))
}

/// The parts of `range` that one chunk each holds.
fn chunk_parts(range: &Range<u64>) -> impl Iterator<Item = Range<u64>> + use<> {
    let Range { start, end } = *range;
    (start / IMAGE_CHUNK..end.div_ceil(IMAGE_CHUNK))
        .map(move |chunk| start.max(chunk * IMAGE_CHUNK)..end.min((chunk + 1) * IMAGE_CHUNK))
}

/// Where `part`, inside one chunk, ends in it.
fn part_end(part: &Range<u64>) -> u64 {
    part.start % IMAGE_CHUNK + (part.end - part.start)
}

/// The values of `window` cut out of rows of `width` pixels.
pub(crate) fn cut<T: Pod>(
    values: &[T],
    width: usize,
    channels: usize,
    (rows, columns): Region,
) -> Result<Vec<T>, CytoplexError> {
    let (left, right) = (length(columns.start)?, length(columns.end)?);
    let (top, bottom) = (length(rows.start)?, length(rows.end)?);
    let mut out = Vec::with_capacity((bottom - top) * (right - left) * channels);
    for row in top..bottom {
        let start = row * width * channels;
        out.extend_from_slice(&values[start + left * channels..start + right * channels]);
    }
    Ok(out)
}

/// The chunk shape of an image of `shape`: the channels are never split.
fn chunk_shape(shape: &[u64]) -> Vec<u64> {
    let mut chunk = shape.to_vec();
    chunk[..2].fill(IMAGE_CHUNK);
    chunk
}

fn corrupt(library: &str, image: &str, problem: String) -> CytoplexError {
    CytoplexError::CorruptMember {
        kind: IMAGE_KIND.to_owned(),
        name: format!("{library}/{image}"),
        problem,
    }
}

/// Open the images of the local store at `store`, in the order of its schema. Reads metadata
/// only.
///
/// # Errors
/// `CP-E126` if the metadata of a library or image is missing, breaks format.md §6.1 or
/// disagrees with `schema.json`; `CP-E110` or `CP-E122` if the store or its schema cannot be read.
pub fn read_image_libraries(store: &Path) -> Result<Vec<ImageLibrary>, CytoplexError> {
    let storage = StoreStorage::open(store)?;
    let schema = read_atlas_schema_of(&storage, store)?;
    let storage = Arc::new(storage);
    (schema.images.iter())
        .map(|library| open_library(&storage, library))
        .collect()
}

fn open_library(
    storage: &Arc<StoreStorage>,
    entry: &ImageLibrarySchema,
) -> Result<ImageLibrary, CytoplexError> {
    let path = format!("/{IMAGES}/{}", entry.folder());
    let bad = |problem: String| CytoplexError::CorruptMember {
        kind: "image library".to_owned(),
        name: entry.name.clone(),
        problem,
    };
    let group = Group::open(Arc::clone(storage), &path)
        .map_err(|error| bad(format!("cannot open the group: {error}")))?;
    let described = group.attributes().get("cytoplex");
    let mut scale_factors = BTreeMap::new();
    if let Some(value) = described.and_then(|cytoplex| cytoplex.get("scale_factors")) {
        let factors = value
            .as_object()
            .ok_or_else(|| bad("its scale_factors are no object".to_owned()))?;
        for (key, value) in factors {
            let number = value
                .as_f64()
                .ok_or_else(|| bad(format!("its scale factor '{key}' is no number")))?;
            scale_factors.insert(key.clone(), number);
        }
    }
    if let Some(value) = described.and_then(|cytoplex| cytoplex.get("spot_diameter")) {
        let number = value
            .as_f64()
            .ok_or_else(|| bad("its spot_diameter is no number".to_owned()))?;
        scale_factors.insert(SPOT_DIAMETER.to_owned(), number);
    }
    let mut images = Vec::with_capacity(entry.images.len());
    for image in &entry.images {
        let (image, scale) = open_image(storage, &entry.name, &path, image)?;
        if let Some(scale) = scale {
            scale_factors.insert(scale_key(&image.schema.name), scale);
        }
        images.push(image);
    }
    Ok(ImageLibrary {
        name: entry.name.clone(),
        scale_factors,
        images,
    })
}

/// The image `entry` of the library at `group`, and its scale.
fn open_image(
    storage: &Arc<StoreStorage>,
    library: &str,
    group: &str,
    entry: &ImageSchema,
) -> Result<(Image, Option<f64>), CytoplexError> {
    let bad = |problem: String| corrupt(library, &entry.name, problem);
    let array = Array::open(Arc::clone(storage), &format!("{group}/{}", entry.name))
        .map_err(|error| bad(format!("cannot open the array: {error}")))?;
    if array.shape() != entry.shape {
        return Err(bad(format!(
            "the array has shape {:?}, but schema.json gives {:?}",
            array.shape(),
            entry.shape
        )));
    }
    // Known before a chunk is decoded: what it may take in memory.
    let first = vec![0; entry.shape.len()];
    let chunk: Option<Vec<u64>> =
        (array.chunk_shape(&first).ok()).map(|shape| shape.iter().map(|side| side.get()).collect());
    let expected = chunk_shape(&entry.shape);
    if chunk.as_ref() != Some(&expected) {
        return Err(bad(format!(
            "the array has chunks of {chunk:?}, not {expected:?}"
        )));
    }
    let described = array.attributes().get("cytoplex");
    let divisor = described.and_then(|cytoplex| cytoplex.get("divisor"));
    let is_bytes = *array.data_type() == DataType::UInt8;
    let divided = match (entry.dtype, divisor) {
        (ImageDtype::Uint8, None) if is_bytes => false,
        (ImageDtype::Float32, None) if *array.data_type() == DataType::Float32 => false,
        (ImageDtype::Float32, Some(value))
            if is_bytes && value.as_u64() == Some(DIVISOR.into()) =>
        {
            true
        }
        _ => {
            return Err(bad(format!(
                "the array has dtype {} and divisor {divisor:?}, but schema.json gives {}",
                array.data_type(),
                entry.dtype.name()
            )));
        }
    };
    let scale = match described.and_then(|cytoplex| cytoplex.get("scale")) {
        None => None,
        Some(value) => Some(
            value
                .as_f64()
                .ok_or_else(|| bad("its scale is no number".to_owned()))?,
        ),
    };
    let image = Image {
        library: library.to_owned(),
        schema: entry.clone(),
        source: Pixels::Store {
            array: Box::new(array),
            divided,
        },
    };
    Ok((image, scale))
}

/// Write `libraries` to `storage` and give their entry of `schema.json`, sorted by name.
/// `check` runs before every chunk and stops with its error. One chunk of pixels is in memory,
/// and of an AnnData the rows its own chunks are read in.
///
/// # Errors
/// - `CP-E102`, `CP-E103`, `CP-E104` for names, shapes or scale factors a store cannot have.
/// - `CP-E126` if the store the images come from is damaged, `CP-E110` if something cannot be
///   read or written; that of `check`.
pub(crate) fn write_images(
    storage: &Arc<StoreStorage>,
    libraries: &[ImageLibrary],
    check: CommitCheck<'_>,
) -> Result<Vec<ImageLibrarySchema>, CytoplexError> {
    if libraries.is_empty() {
        return Ok(Vec::new());
    }
    let mut entries = Vec::with_capacity(libraries.len());
    for (library, entry) in checked_libraries(libraries)? {
        let path = format!("/{IMAGES}/{}", entry.folder());
        let mut rest = library.scale_factors.clone();
        for image in library.sorted_images() {
            let name = &image.schema.name;
            let scale = rest.remove(&scale_key(name));
            image.write(storage, &format!("{path}/{name}"), scale, check)?;
        }
        let mut described = Map::new();
        if let Some(diameter) = rest.remove(SPOT_DIAMETER) {
            described.insert("spot_diameter".to_owned(), json!(diameter));
        }
        if !rest.is_empty() {
            described.insert("scale_factors".to_owned(), json!(rest));
        }
        store_group(storage, &path, Some(Value::Object(described)))?;
        entries.push(entry);
    }
    store_group(storage, &format!("/{IMAGES}"), None)?;
    Ok(entries)
}

/// `libraries` sorted by name, each with its entry of `schema.json`.
///
/// # Errors
/// `CP-E102`, `CP-E103`, `CP-E104` for names, shapes or scale factors a store cannot have.
pub(crate) fn checked_libraries(
    libraries: &[ImageLibrary],
) -> Result<Vec<(&ImageLibrary, ImageLibrarySchema)>, CytoplexError> {
    let mut sorted: Vec<&ImageLibrary> = libraries.iter().collect();
    sorted.sort_by(|left, right| left.name.cmp(&right.name));
    check_libraries(&sorted)?;
    let folders = folder_names(&sorted);
    let entry = |(library, folder): (&'_ ImageLibrary, String)| ImageLibrarySchema {
        folder: (folder != library.name).then_some(folder),
        name: library.name.clone(),
        images: (library.sorted_images().into_iter())
            .map(|image| image.schema.clone())
            .collect(),
    };
    Ok((sorted.into_iter().zip(folders))
        .map(|(library, folder)| (library, entry((library, folder))))
        .collect())
}

/// Check the sorted `libraries` against format.md §6.1.
fn check_libraries(libraries: &[&ImageLibrary]) -> Result<(), CytoplexError> {
    let twice = |kind: &str, name: &str, existing: &str| CytoplexError::MemberExists {
        kind: kind.to_owned(),
        name: name.to_owned(),
        existing: existing.to_owned(),
    };
    for (position, library) in libraries.iter().enumerate() {
        let name = &library.name;
        if let Some(rule) = library_name_problem(name) {
            return Err(CytoplexError::InvalidMemberName {
                kind: "image library".to_owned(),
                name: name.clone(),
                rule,
            });
        }
        if position > 0 && libraries[position - 1].name == *name {
            return Err(twice("image library", name, name));
        }
        if let Some((key, value)) =
            (library.scale_factors.iter()).find(|(_, value)| !value.is_finite())
        {
            return Err(CytoplexError::InvalidParameter {
                parameter: format!("scale factor '{key}' of image library '{name}'"),
                value: value.to_string(),
                accepted: "a finite number".to_owned(),
            });
        }
        for (at, image) in library.images.iter().enumerate() {
            let schema = &image.schema;
            validate_member_name(IMAGE_KIND, &schema.name)?;
            if let Some(other) = (library.images[..at].iter())
                .find(|other| other.schema.name.eq_ignore_ascii_case(&schema.name))
            {
                return Err(twice(IMAGE_KIND, &schema.name, &other.schema.name));
            }
            if let Some(problem) = image_shape_problem(&schema.shape) {
                return Err(CytoplexError::InvalidParameter {
                    parameter: format!("image '{}' of library '{name}'", schema.name),
                    value: problem,
                    accepted: "an image format.md section 6.1 describes".to_owned(),
                });
            }
        }
    }
    Ok(())
}

/// The folder of each of the sorted `libraries`: its name if a member can have it and no earlier
/// one does, ignoring case, else `library_<n>` with its place in the list, or the next free number.
fn folder_names(libraries: &[&ImageLibrary]) -> Vec<String> {
    let mut taken: Vec<String> = Vec::with_capacity(libraries.len());
    let own: Vec<Option<String>> = libraries
        .iter()
        .map(|library| {
            let folder = library.name.to_ascii_lowercase();
            if member_name_problem(&library.name).is_some() || taken.contains(&folder) {
                return None;
            }
            taken.push(folder);
            Some(library.name.clone())
        })
        .collect();
    own.into_iter()
        .enumerate()
        .map(|(position, own)| {
            own.unwrap_or_else(|| {
                let mut number = position + 1;
                while taken.contains(&format!("library_{number}")) {
                    number += 1;
                }
                let folder = format!("library_{number}");
                taken.push(folder.clone());
                folder
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_byte_divided_by_255_is_found_again() {
        for byte in 0..=255 {
            assert_eq!(to_byte(divided(byte)), Some(byte));
            let next = f32::from_bits(divided(byte).to_bits() + 1);
            assert_eq!(to_byte(next), None);
        }
        for value in [
            -0.0,
            f32::NAN,
            f32::INFINITY,
            -1.0 / 255.0,
            1.5,
            256.0 / 255.0,
        ] {
            assert_eq!(to_byte(value), None, "{value}");
        }
    }

    #[test]
    fn names_no_folder_can_have_get_one() {
        let libraries: Vec<ImageLibrary> = ["A", "Slice 1", "a", "library_3", "né"]
            .into_iter()
            .map(|name| ImageLibrary {
                name: name.to_owned(),
                scale_factors: BTreeMap::new(),
                images: Vec::new(),
            })
            .collect();
        let sorted: Vec<&ImageLibrary> = libraries.iter().collect();
        assert_eq!(
            folder_names(&sorted),
            ["A", "library_2", "library_4", "library_3", "library_5"]
        );
    }

    #[test]
    fn a_range_is_cut_at_the_chunks() {
        let parts = |range| chunk_parts(&range).collect::<Vec<_>>();
        assert_eq!(parts(5..512), vec![5..512; 1]);
        assert_eq!(parts(5..1030), [5..512, 512..1024, 1024..1030]);
        assert_eq!(parts(600..601), vec![600..601; 1]);
    }
}
