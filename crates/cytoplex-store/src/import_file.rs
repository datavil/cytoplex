//! An importer input that holds named groups and arrays: an HDF5 file, or a Zarr folder
//! (issue 76).
//!
//! Does: give the importers one view of both ([`InputFile`]: groups, arrays, attributes,
//! element types, and reads converted to the type asked for), so the anndata rules
//! (`import_h5ad`) and the matrix readers (`import_h5_matrix`) are written once; coded
//! errors that name the member.
//! Does not: know the anndata or 10x layouts, or how either kind is stored (`import_h5`,
//! `import_zarr`).

use std::borrow::Cow;
use std::fmt::Display;
use std::ops::Range;
use std::path::Path;
use std::sync::Arc;

use cytoplex_core::FileStamp;
use cytoplex_error::CytoplexError;
use hdf5_metno::{Dataset, File, Group, H5Type, Location};
use polars::prelude::{NamedFrom, Series};
use serde_json::{Map, Value};

use crate::h5_chunks::path_stamp;
use crate::import_h5;
use crate::import_zarr::{ZarrArray, ZarrFolder, folder_stamp};
use crate::layer_open::ValueDtype;
use crate::stored_numbers::{Element, StoredNumbers};

/// Elements read per call for strings and scans: bounds the read buffers.
pub(crate) const READ_CHUNK: usize = 1 << 20;

/// An open input and the path messages give for it.
pub(crate) struct InputFile {
    tree: Arc<Tree>,
    /// The group that members are looked up in, such as `mod/rna`; empty for the root.
    base: String,
    pub path: String,
}

enum Tree {
    Hdf5(File),
    Zarr(ZarrFolder),
}

/// A group of an input.
pub(crate) enum InputGroup {
    Hdf5(Group),
    Zarr(Map<String, Value>),
}

/// An array of an input.
pub(crate) enum InputArray {
    Hdf5(Dataset),
    Zarr(Box<ZarrArray>),
}

/// The [`FileStamp`] of the `.h5ad` file or Zarr folder now at `path`.
///
/// # Errors
/// `CP-E110` if there is none, or it cannot be looked up.
pub(crate) fn input_stamp(path: &Path) -> Result<FileStamp, CytoplexError> {
    if path.is_dir() {
        folder_stamp(path)
    } else {
        path_stamp(path)
    }
}

impl InputFile {
    /// Open `path` read-only.
    ///
    /// # Errors
    /// `CP-E110` if it is missing or cannot be read, `CP-E120` if a file is not HDF5.
    pub(crate) fn open(path: &Path) -> Result<Self, CytoplexError> {
        Self::open_as(path, path.display().to_string())
    }

    /// Open `path` read-only; messages call it `text`.
    ///
    /// # Errors
    /// As [`Self::open`].
    pub(crate) fn open_as(path: &Path, text: String) -> Result<Self, CytoplexError> {
        Self::open_with(path, text, true)
    }

    /// As [`Self::open`], for a caller that holds a lock while it reads: nothing is read on
    /// the rayon pool (see [`ZarrFolder::open`]).
    ///
    /// # Errors
    /// As [`Self::open`].
    pub(crate) fn open_on_this_thread(path: &Path) -> Result<Self, CytoplexError> {
        Self::open_with(path, path.display().to_string(), false)
    }

    fn open_with(path: &Path, text: String, parallel: bool) -> Result<Self, CytoplexError> {
        let metadata = std::fs::metadata(path).map_err(|error| CytoplexError::StoreIo {
            operation: "open input".to_owned(),
            path: text.clone(),
            detail: error.to_string(),
        })?;
        let tree = if metadata.is_dir() {
            Tree::Zarr(ZarrFolder::open(path, &text, parallel)?)
        } else {
            Tree::Hdf5(import_h5::open(path, &text)?)
        };
        Ok(Self {
            tree: Arc::new(tree),
            base: String::new(),
            path: text,
        })
    }

    /// The same input seen from its group `member`: that is the root of what is read
    /// through it. Messages still give whole paths.
    pub(crate) fn at_group(&self, member: &str) -> Self {
        Self {
            tree: Arc::clone(&self.tree),
            base: self.place(member).into_owned(),
            path: self.path.clone(),
        }
    }

    /// Where `member` is in the whole input.
    fn place<'a>(&self, member: &'a str) -> Cow<'a, str> {
        if self.base.is_empty() {
            return Cow::Borrowed(member);
        }
        Cow::Owned(match member.trim_start_matches('/') {
            "" => self.base.clone(),
            inside => format!("{}/{inside}", self.base),
        })
    }

    /// The HDF5 file, if the input is one.
    pub(crate) fn hdf5(&self) -> Option<&File> {
        match &*self.tree {
            Tree::Hdf5(file) => Some(file),
            Tree::Zarr(_) => None,
        }
    }

    /// `path:/member`, the label of a member in messages.
    pub(crate) fn label(&self, member: &str) -> String {
        format!(
            "{}:/{}",
            self.path,
            self.place(member).trim_start_matches('/')
        )
    }

    /// Whether `member` exists (any kind).
    pub(crate) fn exists(&self, member: &str) -> bool {
        let member = &*self.place(member);
        match &*self.tree {
            Tree::Hdf5(file) => file.link_exists(member),
            // One whose metadata cannot be read is there: opening it says what is wrong.
            Tree::Zarr(folder) => !matches!(folder.node(member), Ok(None)),
        }
    }

    /// The group at `member` (`/` for the root).
    ///
    /// # Errors
    /// `CP-E120` if it is missing or not a group, `CP-E110` if it cannot be read.
    pub(crate) fn group(&self, member: &str, accepted: &str) -> Result<InputGroup, CytoplexError> {
        self.find_group(member)?
            .ok_or_else(|| self.unsupported(member, "it is missing or not a group", accepted))
    }

    /// The group at `member`, or `None` if there is none.
    ///
    /// # Errors
    /// `CP-E110` if it cannot be read.
    pub(crate) fn find_group(&self, member: &str) -> Result<Option<InputGroup>, CytoplexError> {
        let member = &*self.place(member);
        Ok(match &*self.tree {
            Tree::Hdf5(file) => file.group(member).ok().map(InputGroup::Hdf5),
            Tree::Zarr(folder) => folder
                .node(member)?
                .filter(|node| !node.is_array)
                .map(|node| InputGroup::Zarr(node.attributes)),
        })
    }

    /// The array at `member`.
    ///
    /// # Errors
    /// `CP-E120` if it is missing or not an array, else those of [`Self::find_array`].
    pub(crate) fn array(&self, member: &str, accepted: &str) -> Result<InputArray, CytoplexError> {
        self.find_array(member)?
            .ok_or_else(|| self.unsupported(member, "it is missing or not a dataset", accepted))
    }

    /// The array at `member`, or `None` if there is none.
    ///
    /// # Errors
    /// `CP-E110` if it cannot be read, `CP-E120` for a Zarr codec or dtype that is not
    /// supported.
    pub(crate) fn find_array(&self, member: &str) -> Result<Option<InputArray>, CytoplexError> {
        let member = &*self.place(member);
        match &*self.tree {
            Tree::Hdf5(file) => Ok(file.dataset(member).ok().map(InputArray::Hdf5)),
            Tree::Zarr(folder) => folder
                .node(member)?
                .filter(|node| node.is_array)
                .map(|node| {
                    folder
                        .array(member, node.attributes)
                        .map(|array| InputArray::Zarr(Box::new(array)))
                })
                .transpose(),
        }
    }

    /// The names of the members of the group `member`, sorted.
    ///
    /// # Errors
    /// `CP-E110` if they cannot be read.
    pub(crate) fn member_names(&self, member: &str) -> Result<Vec<String>, CytoplexError> {
        let place = &*self.place(member);
        match &*self.tree {
            Tree::Hdf5(file) => file
                .group(place)
                .and_then(|group| group.member_names())
                .map_err(|error| self.read_error(member, error)),
            Tree::Zarr(folder) => folder.member_names(place),
        }
    }

    /// A `CP-E120` error about `member`.
    pub(crate) fn unsupported(&self, member: &str, problem: &str, accepted: &str) -> CytoplexError {
        CytoplexError::UnsupportedInput {
            path: self.label(member),
            problem: problem.to_owned(),
            accepted: accepted.to_owned(),
        }
    }

    /// A `CP-E110` error for a failed read of `member`.
    pub(crate) fn read_error(&self, member: &str, error: impl Display) -> CytoplexError {
        CytoplexError::StoreIo {
            operation: "read input".to_owned(),
            path: self.label(member),
            detail: error.to_string(),
        }
    }
}

/// The attributes of a group or array.
pub(crate) enum Attributes<'a> {
    Hdf5(&'a Location),
    Zarr(&'a Map<String, Value>),
}

/// A group or an array.
pub(crate) trait Attributed {
    fn attributes(&self) -> Attributes<'_>;
}

impl Attributed for InputGroup {
    fn attributes(&self) -> Attributes<'_> {
        match self {
            Self::Hdf5(group) => Attributes::Hdf5(group),
            Self::Zarr(attributes) => Attributes::Zarr(attributes),
        }
    }
}

impl Attributed for InputArray {
    fn attributes(&self) -> Attributes<'_> {
        match self {
            Self::Hdf5(dataset) => Attributes::Hdf5(dataset),
            Self::Zarr(array) => Attributes::Zarr(&array.attributes),
        }
    }
}

/// A string attribute, or `None` if absent or not a string.
pub(crate) fn attr_string(node: &impl Attributed, name: &str) -> Option<String> {
    match node.attributes() {
        Attributes::Hdf5(location) => import_h5::attr_string(location, name),
        Attributes::Zarr(attributes) => attributes.get(name)?.as_str().map(str::to_owned),
    }
}

/// An attribute that lists strings (one string counts as a list of it), or `None` if absent
/// or not strings.
pub(crate) fn attr_strings(node: &impl Attributed, name: &str) -> Option<Vec<String>> {
    match node.attributes() {
        Attributes::Hdf5(location) => import_h5::attr_strings(location, name),
        Attributes::Zarr(attributes) => match attributes.get(name)? {
            Value::String(text) => Some(vec![text.clone()]),
            Value::Array(values) => values
                .iter()
                .map(|value| value.as_str().map(str::to_owned))
                .collect(),
            _ => None,
        },
    }
}

/// A boolean attribute, or `None`.
pub(crate) fn attr_bool(node: &impl Attributed, name: &str) -> Option<bool> {
    match node.attributes() {
        Attributes::Hdf5(location) => import_h5::attr_bool(location, name),
        Attributes::Zarr(attributes) => attributes.get(name)?.as_bool(),
    }
}

/// An integer attribute, `absent` if there is none, or `None` if it is something else.
pub(crate) fn attr_i64(node: &impl Attributed, name: &str, absent: i64) -> Option<i64> {
    match node.attributes() {
        Attributes::Hdf5(location) => import_h5::attr_i64(location, name, absent),
        Attributes::Zarr(attributes) => match attributes.get(name) {
            Some(value) => value.as_i64(),
            None => Some(absent),
        },
    }
}

/// An attribute that lists integers, such as `shape`, or `None`.
pub(crate) fn attr_u64s(node: &impl Attributed, name: &str) -> Option<Vec<u64>> {
    match node.attributes() {
        Attributes::Hdf5(location) => import_h5::attr_u64s(location, name),
        Attributes::Zarr(attributes) => attributes
            .get(name)?
            .as_array()?
            .iter()
            .map(Value::as_u64)
            .collect(),
    }
}

/// The string of an array of no dimensions, or `None` if it is not one.
pub(crate) fn scalar_string(array: &InputArray) -> Option<String> {
    match array {
        InputArray::Hdf5(dataset) => import_h5::scalar_string(dataset),
        InputArray::Zarr(array) if array.shape.is_empty() && array.text => {
            array.read_texts().ok()?.pop()
        }
        InputArray::Zarr(_) => None,
    }
}

/// What the elements of an array are.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ElementKind {
    Boolean,
    /// Bytes per value.
    Signed(usize),
    Unsigned(usize),
    Float(usize),
    Text,
    Other,
}

impl InputArray {
    pub(crate) fn shape(&self) -> Vec<u64> {
        match self {
            Self::Hdf5(dataset) => dataset.shape().iter().map(|&n| n as u64).collect(),
            Self::Zarr(array) => array.shape.clone(),
        }
    }

    /// The number of elements.
    pub(crate) fn size(&self) -> u64 {
        self.shape().iter().product()
    }

    /// Whether it holds booleans (h5py stores `numpy.bool_` as an HDF5 enum).
    pub(crate) fn is_boolean(&self) -> bool {
        match self {
            Self::Hdf5(dataset) => import_h5::is_boolean(dataset),
            Self::Zarr(array) => array.boolean,
        }
    }
}

/// What the elements of `array` are, and their name for messages.
///
/// # Errors
/// `CP-E120` for a dtype HDF5 cannot describe.
pub(crate) fn element_kind(
    file: &InputFile,
    member: &str,
    array: &InputArray,
) -> Result<(ElementKind, String), CytoplexError> {
    match array {
        InputArray::Hdf5(dataset) => import_h5::element_kind(file, member, dataset),
        InputArray::Zarr(array) => {
            let kind = match array.element {
                _ if array.boolean => ElementKind::Boolean,
                _ if array.text => ElementKind::Text,
                Some(Element::F32 | Element::F64) => ElementKind::Float(array.element().size()),
                Some(Element::U8 | Element::U16 | Element::U32 | Element::U64) => {
                    ElementKind::Unsigned(array.element().size())
                }
                Some(_) => ElementKind::Signed(array.element().size()),
                None => ElementKind::Other,
            };
            Ok((kind, array.dtype_name()))
        }
    }
}

/// The 1-d length of `array`, or `CP-E120` if it is not 1-d.
pub(crate) fn length_1d(
    file: &InputFile,
    member: &str,
    array: &InputArray,
) -> Result<u64, CytoplexError> {
    match array.shape().as_slice() {
        [length] => Ok(*length),
        shape => Err(file.unsupported(
            member,
            &format!("it has shape {shape:?}, not one dimension"),
            "store one value per cell or feature",
        )),
    }
}

/// Whether `array` holds `float64` values.
pub(crate) fn is_float64(
    file: &InputFile,
    member: &str,
    array: &InputArray,
) -> Result<bool, CytoplexError> {
    Ok(element_kind(file, member, array)?.0 == ElementKind::Float(8))
}

/// Every string of a 1-d array of strings.
///
/// # Errors
/// `CP-E120` if it does not hold strings or a fixed length is above 4096 bytes,
/// `CP-E121` if a string is not UTF-8, `CP-E110` if a read fails.
pub(crate) fn read_strings(
    file: &InputFile,
    member: &str,
    array: &InputArray,
) -> Result<Vec<String>, CytoplexError> {
    match array {
        InputArray::Hdf5(dataset) => {
            let length = length_1d(file, member, array)? as usize;
            import_h5::read_strings(file, member, dataset, length)
        }
        InputArray::Zarr(zarr) => {
            length_1d(file, member, array)?;
            if !zarr.text {
                return Err(file.unsupported(
                    member,
                    &format!("it holds {} values, not strings", zarr.dtype_name()),
                    "store strings as variable-length UTF-8 (anndata writes these)",
                ));
            }
            zarr.check_table_length()?;
            zarr.read_texts()
        }
    }
}

/// A type numbers are read as. HDF5 converts them itself; for a Zarr array, `i64` and `f64`
/// take any number, the others only their own type.
pub(crate) trait InputNumber: H5Type + Copy {
    /// Elements `range` of `array`.
    ///
    /// # Errors
    /// Those of [`StoredNumbers::read`], or `CP-E121` for another type.
    fn of_zarr(array: &ZarrArray, range: Range<u64>) -> Result<Vec<Self>, CytoplexError>;
}

impl InputNumber for i64 {
    fn of_zarr(array: &ZarrArray, range: Range<u64>) -> Result<Vec<Self>, CytoplexError> {
        array.read_i64(range)
    }
}

impl InputNumber for f64 {
    fn of_zarr(array: &ZarrArray, range: Range<u64>) -> Result<Vec<Self>, CytoplexError> {
        array.read_f64(range)
    }
}

impl InputNumber for bool {
    fn of_zarr(array: &ZarrArray, range: Range<u64>) -> Result<Vec<Self>, CytoplexError> {
        if !array.boolean {
            return Err(array.not_of_type("bool"));
        }
        Ok(array
            .read::<u8>(range)?
            .into_iter()
            .map(|value| value != 0)
            .collect())
    }
}

macro_rules! own_type_only {
    ($($number:ty => $element:ident),*) => {$(
        impl InputNumber for $number {
            fn of_zarr(array: &ZarrArray, range: Range<u64>) -> Result<Vec<Self>, CytoplexError> {
                if array.element != Some(Element::$element) {
                    return Err(array.not_of_type(stringify!($number)));
                }
                array.read(range)
            }
        }
    )*};
}
own_type_only!(i8 => I8, i16 => I16, i32 => I32, u8 => U8, u16 => U16, u32 => U32, u64 => U64, f32 => F32);

/// Elements `range` of a 1-d array as `T` (empty ranges read nothing).
///
/// # Errors
/// `CP-E110` if a read fails, `CP-E121` for a damaged chunk.
pub(crate) fn read_slice<T: InputNumber>(
    file: &InputFile,
    member: &str,
    array: &InputArray,
    range: Range<usize>,
) -> Result<Vec<T>, CytoplexError> {
    if range.is_empty() {
        return Ok(Vec::new());
    }
    match array {
        InputArray::Hdf5(dataset) => import_h5::read_slice(file, member, dataset, range),
        InputArray::Zarr(array) => T::of_zarr(array, range.start as u64..range.end as u64),
    }
}

/// Rows `rows` of a 2-d array of `width` columns as `f64`, row after row, booleans as 0 and
/// 1 (`boolean`: [`InputArray::is_boolean`], asked once by the caller).
///
/// # Errors
/// As [`read_slice`].
pub(crate) fn read_rows(
    file: &InputFile,
    member: &str,
    array: &InputArray,
    boolean: bool,
    rows: Range<usize>,
    width: usize,
) -> Result<Vec<f64>, CytoplexError> {
    if width == 0 || rows.is_empty() {
        return Ok(Vec::new());
    }
    match array {
        InputArray::Hdf5(dataset) => {
            import_h5::read_rows(file, member, dataset, boolean, rows, width)
        }
        InputArray::Zarr(array) => {
            array.read_f64((rows.start * width) as u64..(rows.end * width) as u64)
        }
    }
}

/// Every element of a 1-d array as `T`.
///
/// # Errors
/// As [`read_slice`], and `CP-E120` if it is not 1-d.
pub(crate) fn read_all<T: InputNumber>(
    file: &InputFile,
    member: &str,
    array: &InputArray,
) -> Result<Vec<T>, CytoplexError> {
    let length = length_1d(file, member, array)? as usize;
    if let InputArray::Zarr(array) = array {
        array.check_table_length()?;
    }
    read_slice(file, member, array, 0..length)
}

/// A 1-d numeric or boolean array as a series of its own dtype; `missing[i]` true makes
/// row `i` null (anndata's nullable arrays).
///
/// # Errors
/// `CP-E120` for other dtypes (strings, compounds, `float16`), `CP-E110` if a read
/// fails.
pub(crate) fn numeric_series(
    file: &InputFile,
    member: &str,
    name: &str,
    array: &InputArray,
    missing: Option<&[bool]>,
) -> Result<Series, CytoplexError> {
    let (kind, text) = element_kind(file, member, array)?;
    Ok(match kind {
        ElementKind::Boolean => typed::<bool>(file, member, name, array, missing)?,
        ElementKind::Signed(1) => typed::<i8>(file, member, name, array, missing)?,
        ElementKind::Signed(2) => typed::<i16>(file, member, name, array, missing)?,
        ElementKind::Signed(4) => typed::<i32>(file, member, name, array, missing)?,
        ElementKind::Signed(8) => typed::<i64>(file, member, name, array, missing)?,
        ElementKind::Unsigned(1) => typed::<u8>(file, member, name, array, missing)?,
        ElementKind::Unsigned(2) => typed::<u16>(file, member, name, array, missing)?,
        ElementKind::Unsigned(4) => typed::<u32>(file, member, name, array, missing)?,
        ElementKind::Unsigned(8) => typed::<u64>(file, member, name, array, missing)?,
        ElementKind::Float(4) => typed::<f32>(file, member, name, array, missing)?,
        ElementKind::Float(8) => typed::<f64>(file, member, name, array, missing)?,
        _ => {
            return Err(file.unsupported(
                member,
                &format!("it holds {text} values"),
                "store numeric columns as booleans, integers, float32 or float64",
            ));
        }
    })
}

fn typed<T>(
    file: &InputFile,
    member: &str,
    name: &str,
    array: &InputArray,
    missing: Option<&[bool]>,
) -> Result<Series, CytoplexError>
where
    T: InputNumber,
    Series: NamedFrom<Vec<T>, [T]> + NamedFrom<Vec<Option<T>>, [Option<T>]>,
{
    let values = read_all::<T>(file, member, array)?;
    Ok(match missing {
        None => Series::new(name.into(), values),
        Some(missing) => Series::new(
            name.into(),
            values
                .iter()
                .zip(missing)
                .map(|(&value, &is_missing)| (!is_missing).then_some(value))
                .collect::<Vec<Option<T>>>(),
        ),
    })
}

/// Elements `range` of a 1-d matrix value array as `f64`, booleans as 0 and 1
/// (`boolean`: [`InputArray::is_boolean`], asked once by the caller).
///
/// # Errors
/// As [`read_slice`].
pub(crate) fn read_values(
    file: &InputFile,
    member: &str,
    array: &InputArray,
    boolean: bool,
    range: Range<usize>,
) -> Result<Vec<f64>, CytoplexError> {
    if boolean {
        let values = read_slice::<bool>(file, member, array, range)?;
        Ok(values.into_iter().map(f64::from).collect())
    } else {
        read_slice::<f64>(file, member, array, range)
    }
}

/// The layer dtype of a numeric matrix array: integers become `uint32`, as do booleans (0
/// and 1), floats `float32` (format.md §4.2, deviations.md).
///
/// # Errors
/// `CP-E120` for strings and other dtypes.
pub(crate) fn matrix_dtype(
    file: &InputFile,
    member: &str,
    array: &InputArray,
) -> Result<ValueDtype, CytoplexError> {
    match element_kind(file, member, array)? {
        (ElementKind::Boolean | ElementKind::Signed(_) | ElementKind::Unsigned(_), _) => {
            Ok(ValueDtype::U32)
        }
        (ElementKind::Float(_), _) => Ok(ValueDtype::F32),
        (_, text) => Err(file.unsupported(
            member,
            &format!("matrix values are {text}"),
            "store matrix values as integers or booleans (imported as uint32) or floats (imported as float32)",
        )),
    }
}
