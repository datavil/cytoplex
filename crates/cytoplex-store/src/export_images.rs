//! Tissue images in an `.h5ad` or `.h5mu` file (format.md §12, issue 97): `uns["spatial"]` in
//! the layout scanpy and squidpy read.
//!
//! Does: write each library as `uns/spatial/<library>` with its `images` (dense arrays, rows x
//! columns x channels, of the dtype a reader of the store gets) and its `scalefactors` under
//! scanpy's names, one chunk of an image in memory at a time.
//! Does not: write anything for an atlas without images, so its file stays as it was.

use cytoplex_core::ImageDtype;
use cytoplex_error::CytoplexError;

use crate::commit_check::CommitCheck;
use crate::export_h5::H5Out;
use crate::image_io::{Image, ImageLibrary, ImagePixels, checked_libraries, length};

/// anndata's encoding of a dictionary.
const DICT: (&str, &str) = ("dict", "0.1.0");

/// Write `libraries` under `uns/spatial`; `uns` exists. `check` runs before each chunk.
///
/// # Errors
/// `CP-E102`, `CP-E103` or `CP-E104` for names, shapes or scale factors no store has; those of
/// [`Image::read`], `CP-E110` if a write fails, that of `check`.
pub(crate) fn write_spatial(
    out: &H5Out,
    libraries: &[ImageLibrary],
    check: CommitCheck<'_>,
) -> Result<(), CytoplexError> {
    if libraries.is_empty() {
        return Ok(());
    }
    out.group("uns/spatial", DICT)?;
    for (library, entry) in checked_libraries(libraries)? {
        let member = format!("uns/spatial/{}", entry.name);
        out.group(&member, DICT)?;
        // Both are always there: scanpy and squidpy look them up.
        out.group(&format!("{member}/images"), DICT)?;
        for image in library.sorted_images() {
            write_image(
                out,
                &format!("{member}/images/{}", image.schema().name),
                image,
                check,
            )?;
        }
        out.group(&format!("{member}/scalefactors"), DICT)?;
        for (key, value) in &library.scale_factors {
            out.number(&format!("{member}/scalefactors/{key}"), *value)?;
        }
    }
    Ok(())
}

fn write_image(
    out: &H5Out,
    member: &str,
    image: &Image,
    check: CommitCheck<'_>,
) -> Result<(), CytoplexError> {
    let shape = (image.schema().shape.iter())
        .map(|&side| length(side))
        .collect::<Result<Vec<usize>, _>>()?;
    let dataset = match image.schema().dtype {
        ImageDtype::Uint8 => out.array::<u8>(member, &shape)?,
        ImageDtype::Float32 => out.array::<f32>(member, &shape)?,
    };
    image.each_part(check, &mut |(rows, columns), pixels| {
        let mut ranges = vec![rows, columns];
        if let Some(&channels) = shape.get(2) {
            ranges.push(0..channels as u64);
        }
        match pixels {
            ImagePixels::U8(values) => out.write_region(member, &dataset, &ranges, values),
            ImagePixels::F32(values) => out.write_region(member, &dataset, &ranges, values),
        }
    })
}
