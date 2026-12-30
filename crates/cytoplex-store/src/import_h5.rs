//! HDF5 access for the `.h5ad` and 10x `.h5` importers (task 2.6).
//!
//! Does: open files, read string attributes, string datasets (variable or fixed
//! length, in chunks), numeric slices as `f64` or `i64`, and 1-d columns as Polars
//! series of their own dtype; turn HDF5 failures into coded errors naming the member.
//! Does not: know the anndata or 10x layouts (see `import_h5ad`, `import_10x`).
//!
//! HDF5 is the static library bundled by `hdf5-metno` (user decision, Nov 7, 2026;
//! memory/hdf5_static_build.md).

use std::ops::Range;
use std::path::Path;

use cytoplex_error::CytoplexError;
use hdf5::types::{FixedAscii, FixedUnicode, TypeDescriptor, VarLenAscii, VarLenUnicode};
use hdf5::{Container, Dataset, File, H5Type, Location};
use hdf5_metno as hdf5;

use crate::import_file::{ElementKind, InputFile, READ_CHUNK};

/// Longest fixed-length string read (bytes).
const MAX_FIXED_STRING: usize = 4096;

/// Open the file at `path` read-only; messages call it `text`.
///
/// # Errors
/// `CP-E120` if it is not HDF5.
pub(crate) fn open(path: &Path, text: &str) -> Result<File, CytoplexError> {
    File::open(path).map_err(|error| CytoplexError::UnsupportedInput {
        path: text.to_owned(),
        problem: format!("it is not a readable HDF5 file ({error})"),
        accepted:
            "pass an .h5ad file written by anndata, an .h5mu file written by mudata or a 10x \
                   .h5 file written by Cell Ranger"
                .to_owned(),
    })
}

/// A string attribute (variable or fixed length), or `None` if absent or not a
/// scalar string.
pub(crate) fn attr_string(location: &Location, name: &str) -> Option<String> {
    scalar_string(&*location.attr(name).ok()?)
}

/// The string of a scalar attribute or dataset (variable or fixed length), or `None` if it
/// is not one.
pub(crate) fn scalar_string(attribute: &Container) -> Option<String> {
    if !attribute.is_scalar() {
        return None;
    }
    match attribute.dtype().ok()?.to_descriptor().ok()? {
        TypeDescriptor::VarLenUnicode => attribute
            .read_scalar::<VarLenUnicode>()
            .ok()
            .and_then(|text| utf8(text.as_bytes())),
        TypeDescriptor::VarLenAscii => attribute
            .read_scalar::<VarLenAscii>()
            .ok()
            .and_then(|text| utf8(text.as_bytes())),
        TypeDescriptor::FixedAscii(size) | TypeDescriptor::FixedUnicode(size)
            if size <= MAX_FIXED_STRING =>
        {
            attribute
                .read_scalar::<FixedUnicode<MAX_FIXED_STRING>>()
                .ok()
                .and_then(|text| String::from_utf8(text.as_bytes().to_vec()).ok())
        }
        _ => None,
    }
}

/// A 1-d string array attribute; an empty array of any dtype gives no strings
/// (h5py writes an empty `column-order` as `float64`). `None` if absent or not strings.
pub(crate) fn attr_strings(location: &Location, name: &str) -> Option<Vec<String>> {
    let attribute = location.attr(name).ok()?;
    if attribute.is_scalar() {
        return attr_string(location, name).map(|text| vec![text]);
    }
    if attribute.size() == 0 {
        return Some(Vec::new());
    }
    match attribute.dtype().ok()?.to_descriptor().ok()? {
        TypeDescriptor::VarLenUnicode => attribute
            .read_raw::<VarLenUnicode>()
            .ok()?
            .iter()
            .map(|text| utf8(text.as_bytes()))
            .collect(),
        TypeDescriptor::VarLenAscii => attribute
            .read_raw::<VarLenAscii>()
            .ok()?
            .iter()
            .map(|text| utf8(text.as_bytes()))
            .collect(),
        _ => None,
    }
}

/// Bytes as a string if they are UTF-8 (hdf5-metno's `as_str` does not check).
fn utf8(bytes: &[u8]) -> Option<String> {
    std::str::from_utf8(bytes).ok().map(str::to_owned)
}

/// A boolean attribute (`numpy.bool_` is an HDF5 enum), or `None`.
pub(crate) fn attr_bool(location: &Location, name: &str) -> Option<bool> {
    location.attr(name).ok()?.read_scalar::<bool>().ok()
}

/// An integer attribute, `absent` if there is none, or `None` if it is something else.
pub(crate) fn attr_i64(location: &Location, name: &str, absent: i64) -> Option<i64> {
    let names = location.attr_names().ok()?;
    if !names.iter().any(|found| found == name) {
        return Some(absent);
    }
    let attribute = location.attr(name).ok()?;
    match attribute.dtype().ok()?.to_descriptor().ok()? {
        TypeDescriptor::Integer(_) | TypeDescriptor::Unsigned(_) => {
            attribute.read_scalar::<i64>().ok()
        }
        _ => None,
    }
}

/// A 1-d integer attribute such as `shape`, or `None`.
pub(crate) fn attr_u64s(location: &Location, name: &str) -> Option<Vec<u64>> {
    location.attr(name).ok()?.read_raw::<u64>().ok()
}

/// The type descriptor of `dataset`.
fn descriptor(
    file: &InputFile,
    member: &str,
    dataset: &Dataset,
) -> Result<TypeDescriptor, CytoplexError> {
    dataset
        .dtype()
        .and_then(|dtype| dtype.to_descriptor())
        .map_err(|error| {
            file.unsupported(
                member,
                &format!("its dtype is not supported ({error})"),
                "store values as booleans, integers, float32, float64 or strings",
            )
        })
}

/// What the elements of `dataset` are, and their name for messages.
///
/// # Errors
/// `CP-E120` for a dtype HDF5 cannot describe.
pub(crate) fn element_kind(
    file: &InputFile,
    member: &str,
    dataset: &Dataset,
) -> Result<(ElementKind, String), CytoplexError> {
    let descriptor = descriptor(file, member, dataset)?;
    let kind = match &descriptor {
        TypeDescriptor::Boolean => ElementKind::Boolean,
        TypeDescriptor::Integer(size) => ElementKind::Signed(*size as usize),
        TypeDescriptor::Unsigned(size) => ElementKind::Unsigned(*size as usize),
        TypeDescriptor::Float(size) => ElementKind::Float(*size as usize),
        TypeDescriptor::VarLenUnicode
        | TypeDescriptor::VarLenAscii
        | TypeDescriptor::FixedAscii(_)
        | TypeDescriptor::FixedUnicode(_) => ElementKind::Text,
        _ => ElementKind::Other,
    };
    Ok((kind, descriptor.to_string()))
}

/// Every string of a 1-d string dataset of `length`, read in chunks.
///
/// # Errors
/// `CP-E120` if it does not hold strings or a fixed length is above 4096 bytes,
/// `CP-E121` if a fixed-length string is not UTF-8, `CP-E110` if a read fails.
pub(crate) fn read_strings(
    file: &InputFile,
    member: &str,
    dataset: &Dataset,
    length: usize,
) -> Result<Vec<String>, CytoplexError> {
    let accepted = "store strings as HDF5 strings (h5py writes these)";
    let mut strings = Vec::with_capacity(length);
    match descriptor(file, member, dataset)? {
        TypeDescriptor::VarLenUnicode => {
            read_chunks::<VarLenUnicode>(file, member, dataset, length, &mut |texts| {
                for text in texts {
                    let position = strings.len();
                    strings.push(decode_utf8(file, member, text.as_bytes(), position)?);
                }
                Ok(())
            })?;
        }
        TypeDescriptor::VarLenAscii => {
            read_chunks::<VarLenAscii>(file, member, dataset, length, &mut |texts| {
                for text in texts {
                    let position = strings.len();
                    strings.push(decode_utf8(file, member, text.as_bytes(), position)?);
                }
                Ok(())
            })?;
        }
        TypeDescriptor::FixedAscii(size) => {
            read_fixed::<FixedAscii<64>, FixedAscii<MAX_FIXED_STRING>>(
                file,
                member,
                dataset,
                length,
                size,
                &mut strings,
                |text| text.as_bytes(),
                |text| text.as_bytes(),
            )?;
        }
        TypeDescriptor::FixedUnicode(size) => {
            read_fixed::<FixedUnicode<64>, FixedUnicode<MAX_FIXED_STRING>>(
                file,
                member,
                dataset,
                length,
                size,
                &mut strings,
                |text| text.as_bytes(),
                |text| text.as_bytes(),
            )?;
        }
        other => {
            return Err(file.unsupported(
                member,
                &format!("it holds {other} values, not strings"),
                accepted,
            ));
        }
    }
    Ok(strings)
}

/// String `position` of `member` from its bytes, or `CP-E121` if not UTF-8.
fn decode_utf8(
    file: &InputFile,
    member: &str,
    bytes: &[u8],
    position: usize,
) -> Result<String, CytoplexError> {
    String::from_utf8(bytes.to_vec()).map_err(|_| CytoplexError::InvalidInput {
        path: file.label(member),
        location: format!("element {position}"),
        problem: "the string is not valid UTF-8".to_owned(),
        advice: "write strings as UTF-8".to_owned(),
    })
}

/// Fixed-length strings, read through the short type when they fit it (less memory).
#[allow(clippy::too_many_arguments)]
fn read_fixed<Short: H5Type, Long: H5Type>(
    file: &InputFile,
    member: &str,
    dataset: &Dataset,
    length: usize,
    size: usize,
    strings: &mut Vec<String>,
    short_bytes: fn(&Short) -> &[u8],
    long_bytes: fn(&Long) -> &[u8],
) -> Result<(), CytoplexError> {
    let decode = |bytes: &[u8], position: usize| decode_utf8(file, member, bytes, position);
    if size <= 64 {
        read_chunks::<Short>(file, member, dataset, length, &mut |texts| {
            for text in texts {
                let position = strings.len();
                strings.push(decode(short_bytes(text), position)?);
            }
            Ok(())
        })
    } else if size <= MAX_FIXED_STRING {
        // 4096 elements of 4096 bytes: a 16 MiB buffer.
        read_chunks_sized::<Long>(file, member, dataset, length, 1 << 12, &mut |texts| {
            for text in texts {
                let position = strings.len();
                strings.push(decode(long_bytes(text), position)?);
            }
            Ok(())
        })
    } else {
        Err(file.unsupported(
            member,
            &format!("its strings are {size} bytes long, above the {MAX_FIXED_STRING}-byte limit"),
            "store long strings as variable-length strings",
        ))
    }
}

/// Read `0..length` of a 1-d dataset in chunks of [`READ_CHUNK`] elements.
fn read_chunks<T: H5Type>(
    file: &InputFile,
    member: &str,
    dataset: &Dataset,
    length: usize,
    visit: &mut dyn FnMut(&[T]) -> Result<(), CytoplexError>,
) -> Result<(), CytoplexError> {
    read_chunks_sized(file, member, dataset, length, READ_CHUNK, visit)
}

fn read_chunks_sized<T: H5Type>(
    file: &InputFile,
    member: &str,
    dataset: &Dataset,
    length: usize,
    chunk: usize,
    visit: &mut dyn FnMut(&[T]) -> Result<(), CytoplexError>,
) -> Result<(), CytoplexError> {
    let mut start = 0;
    while start < length {
        let end = (start + chunk).min(length);
        let values = read_slice::<T>(file, member, dataset, start..end)?;
        visit(&values)?;
        start = end;
    }
    Ok(())
}

/// The error of a failed read of `dataset`: `CP-E120` if a filter it is compressed with is
/// not built in, else `CP-E110`. The library's message for the former is about a folder for
/// plugins.
fn read_failed(
    file: &InputFile,
    member: &str,
    dataset: &Dataset,
    error: &hdf5::Error,
) -> CytoplexError {
    let unknown = dataset
        .filters()
        .into_iter()
        .find(|filter| !filter.is_available());
    match unknown {
        Some(filter) => file.unsupported(
            member,
            &format!(
                "it is compressed with HDF5 filter {}, which is not read",
                filter.id()
            ),
            "save the file again with compression=\"gzip\" or \"lzf\", or without compression",
        ),
        None => file.read_error(member, error),
    }
}

/// Elements `range` of a 1-d dataset, converted to `T` by HDF5 (empty ranges read
/// nothing).
pub(crate) fn read_slice<T: H5Type>(
    file: &InputFile,
    member: &str,
    dataset: &Dataset,
    range: Range<usize>,
) -> Result<Vec<T>, CytoplexError> {
    if range.is_empty() {
        return Ok(Vec::new());
    }
    dataset
        .read_slice_1d::<T, _>(range)
        .map(|values| values.into_raw_vec_and_offset().0)
        .map_err(|error| read_failed(file, member, dataset, &error))
}

/// Rows `rows` of a 2-d dataset of `width` columns as `f64`, booleans as 0 and 1.
///
/// # Errors
/// `CP-E110` if the read fails.
pub(crate) fn read_rows(
    file: &InputFile,
    member: &str,
    dataset: &Dataset,
    boolean: bool,
    rows: Range<usize>,
    width: usize,
) -> Result<Vec<f64>, CytoplexError> {
    let slab = (rows, 0..width);
    if boolean {
        dataset
            .read_slice_2d::<bool, _>(slab)
            .map(|array| array.iter().copied().map(f64::from).collect())
            .map_err(|error| read_failed(file, member, dataset, &error))
    } else {
        dataset
            .read_slice_2d::<f64, _>(slab)
            // HDF5 fills the array in C order: take its buffer, no copy.
            .map(|array| array.into_raw_vec_and_offset().0)
            .map_err(|error| read_failed(file, member, dataset, &error))
    }
}

/// The one number of a dataset of no dimensions, converted to `f64` by HDF5.
///
/// # Errors
/// `CP-E110` if the read fails.
pub(crate) fn read_scalar(
    file: &InputFile,
    member: &str,
    dataset: &Dataset,
) -> Result<f64, CytoplexError> {
    dataset
        .read_scalar::<f64>()
        .map_err(|error| read_failed(file, member, dataset, &error))
}

/// The values of a 2-d or 3-d dataset in `ranges`, one per dimension, in row order, converted
/// to `T` by HDF5.
///
/// # Errors
/// `CP-E110` if the read fails, `CP-E120` for a filter that is not read.
pub(crate) fn read_region<T: H5Type>(
    file: &InputFile,
    member: &str,
    dataset: &Dataset,
    ranges: &[Range<u64>],
) -> Result<Vec<T>, CytoplexError> {
    let sides: Vec<hdf5::SliceOrIndex> = (ranges.iter())
        .map(|range| (range.start as usize..range.end as usize).into())
        .collect();
    dataset
        .read_slice::<T, _, ndarray::IxDyn>(hdf5::Hyperslab::from(sides))
        .map(|array| array.into_raw_vec_and_offset().0)
        .map_err(|error| read_failed(file, member, dataset, &error))
}

/// Whether `dataset` holds booleans (h5py stores `numpy.bool_` as an HDF5 enum).
pub(crate) fn is_boolean(dataset: &Dataset) -> bool {
    dataset
        .dtype()
        .and_then(|dtype| dtype.to_descriptor())
        .is_ok_and(|descriptor| descriptor == TypeDescriptor::Boolean)
}
