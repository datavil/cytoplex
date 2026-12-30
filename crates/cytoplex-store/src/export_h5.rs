//! HDF5 writing helpers for exports (task 2.7): groups, anndata encoding attributes,
//! string and numeric datasets, each failure as a coded error naming the member.
//!
//! Does: wrap an `hdf5-metno` file being written with the target path for messages, and
//! write the element kinds anndata's h5py writer produces: variable-length UTF-8
//! strings, numeric and boolean (h5py's `int8` enum) arrays, scalar and array
//! attributes. [`H5Out::part`] writes one group of the file as if it were a file of its own,
//! for the AnnData in a MuData (issue 59).
//! Does not: know the anndata layout (see `export_h5ad`, `export_h5ad_table`).

use std::borrow::Cow;
use std::ops::Range;
use std::path::Path;
use std::str::FromStr;

use cytoplex_error::CytoplexError;
use hdf5_metno::types::VarLenUnicode;
use hdf5_metno::{Dataset, File, Group, H5Type, Location};

/// The bytes before the HDF5 part of a MuData file, which name its format.
pub(crate) const MUDATA_HEADER_BYTES: u64 = 512;

/// An HDF5 file being written, and the target path its messages name.
pub(crate) struct H5Out {
    pub file: File,
    /// The modality whose group `mod/<name>` the members are written in, if not the whole file.
    modality: Option<String>,
    /// The final target path (not the temporary file), for messages.
    pub target: String,
}

impl H5Out {
    /// Create (truncate) the HDF5 file at `path`; messages name `target`.
    ///
    /// The file is written without HDF5 file locking. HDF5 opens files without
    /// close-on-exec and `flock`s them, so a child process the host starts while the
    /// file is open inherits the descriptor and, with it, the writer's exclusive lock:
    /// the lock then outlives the writer, and opening the renamed target fails with
    /// `errno 35` (EAGAIN) until the child exits. `path` is a temporary file with a
    /// random name that only this writer opens, so the lock guards nothing.
    ///
    /// No object records its creation and modification times (the root through the file
    /// creation list, the groups in [`H5Out::group`]; hdf5-metno's datasets record none
    /// either, as h5py's), so the same store exports to the same bytes (format.md
    /// §10.3, task 8.7).
    ///
    /// # Errors
    /// `CP-E110` if it cannot be created.
    pub(crate) fn create(path: &Path, target: &Path) -> Result<Self, CytoplexError> {
        Self::create_after(0, path, target)
    }

    /// [`H5Out::create`] with `header` bytes left free before the HDF5 part: 0, or a power of
    /// two from 512.
    ///
    /// # Errors
    /// Those of [`H5Out::create`].
    pub(crate) fn create_after(
        header: u64,
        path: &Path,
        target: &Path,
    ) -> Result<Self, CytoplexError> {
        let target = target.display().to_string();
        let file = File::with_options()
            .with_fapl(|fapl| fapl.file_locking(false))
            .with_fcpl(|fcpl| fcpl.obj_track_times(false).userblock(header))
            .create(path)
            .map_err(|error| CytoplexError::StoreIo {
                operation: "create".to_owned(),
                path: target.clone(),
                detail: error.to_string(),
            })?;
        Ok(Self {
            file,
            modality: None,
            target,
        })
    }

    /// The group `mod/<modality>` of this file, written as a file of its own is: the caller's
    /// members are inside it. Creates nothing; [`H5Out::root`] creates the group.
    pub(crate) fn part(&self, modality: &str) -> Self {
        Self {
            file: self.file.clone(),
            modality: Some(modality.to_owned()),
            target: self.target.clone(),
        }
    }

    /// Whether this is a part of a file ([`H5Out::part`]).
    pub(crate) fn is_part(&self) -> bool {
        self.modality.is_some()
    }

    /// Where `member` is in the whole file.
    pub(crate) fn place<'a>(&self, member: &'a str) -> Cow<'a, str> {
        match &self.modality {
            None => Cow::Borrowed(member),
            Some(name) if member.is_empty() => Cow::Owned(format!("mod/{name}")),
            Some(name) => Cow::Owned(format!("mod/{name}/{member}")),
        }
    }

    /// Give what is written its encoding: the file, or the new group of a part.
    pub(crate) fn root(&self, encoding: (&str, &str)) -> Result<(), CytoplexError> {
        if self.is_part() {
            self.group("", encoding).map(|_| ())
        } else {
            self.encode("", &self.file, encoding)
        }
    }

    /// Close the file, or this handle on it if it is a part.
    ///
    /// # Errors
    /// `CP-E110` if what was written cannot be completed.
    pub(crate) fn close(self) -> Result<(), CytoplexError> {
        if self.is_part() {
            return Ok(());
        }
        let Self { file, target, .. } = self;
        file.close().map_err(|error| CytoplexError::StoreIo {
            operation: "close".to_owned(),
            path: target,
            detail: error.to_string(),
        })
    }

    /// `CP-E110` for a failed write of `member`.
    pub(crate) fn write_error(&self, member: &str, error: impl std::fmt::Display) -> CytoplexError {
        CytoplexError::StoreIo {
            operation: format!("write member '/{}' of", self.place(member)),
            path: self.target.clone(),
            detail: error.to_string(),
        }
    }

    /// `CP-E124` for a value or name the format cannot hold.
    pub(crate) fn unsupported(&self, location: &str, problem: &str, advice: &str) -> CytoplexError {
        let location = match &self.modality {
            Some(name) => format!("{location} of modality '{name}'"),
            None => location.to_owned(),
        };
        CytoplexError::UnsupportedExport {
            location,
            path: self.target.clone(),
            problem: problem.to_owned(),
            advice: advice.to_owned(),
        }
    }

    /// Create group `member` (a full path from the root, or that of the part) with an anndata encoding.
    pub(crate) fn group(
        &self,
        member: &str,
        encoding: (&str, &str),
    ) -> Result<Group, CytoplexError> {
        let group = self.plain_group(member)?;
        self.encode(member, &group, encoding)?;
        Ok(group)
    }

    /// Create group `member` without an encoding.
    pub(crate) fn plain_group(&self, member: &str) -> Result<Group, CytoplexError> {
        self.file
            .create_group_builder()
            .obj_track_times(false)
            .create(self.place(member).as_ref())
            .map_err(|error| self.write_error(member, error))
    }

    /// Write the `encoding-type` and `encoding-version` attributes of `member`.
    pub(crate) fn encode(
        &self,
        member: &str,
        location: &Location,
        (kind, version): (&str, &str),
    ) -> Result<(), CytoplexError> {
        self.attr_str(member, location, "encoding-type", kind)?;
        self.attr_str(member, location, "encoding-version", version)
    }

    /// A UTF-8 string, as h5py stores a Python `str`.
    pub(crate) fn text(&self, location: &str, text: &str) -> Result<VarLenUnicode, CytoplexError> {
        VarLenUnicode::from_str(text).map_err(|_| {
            self.unsupported(
                location,
                "HDF5 strings cannot hold the NUL character",
                "remove NUL characters from the value",
            )
        })
    }

    /// A scalar string attribute.
    pub(crate) fn attr_str(
        &self,
        member: &str,
        location: &Location,
        name: &str,
        value: &str,
    ) -> Result<(), CytoplexError> {
        let value = self.text(&format!("attribute '{name}' of '/{member}'"), value)?;
        location
            .new_attr::<VarLenUnicode>()
            .shape(())
            .create(name)
            .and_then(|attribute| attribute.as_writer().write_scalar(&value))
            .map_err(|error| self.write_error(member, error))
    }

    /// A 1-d string array attribute; empty lists are written as an empty `float64`
    /// array, as h5py writes an empty Python list (anndata's empty `column-order`).
    pub(crate) fn attr_strings(
        &self,
        member: &str,
        location: &Location,
        name: &str,
        values: &[&str],
    ) -> Result<(), CytoplexError> {
        let result = if values.is_empty() {
            location.new_attr::<f64>().shape(0).create(name).map(|_| ())
        } else {
            let texts = values
                .iter()
                .map(|value| self.text(&format!("column name '{value}'"), value))
                .collect::<Result<Vec<_>, CytoplexError>>()?;
            location
                .new_attr_builder()
                .with_data(texts.as_slice())
                .create(name)
                .map(|_| ())
        };
        result.map_err(|error| self.write_error(member, error))
    }

    /// A scalar attribute of an `H5Type` (`bool` as h5py's enum).
    pub(crate) fn attr_scalar<T: H5Type>(
        &self,
        member: &str,
        location: &Location,
        name: &str,
        value: &T,
    ) -> Result<(), CytoplexError> {
        location
            .new_attr::<T>()
            .shape(())
            .create(name)
            .and_then(|attribute| attribute.as_writer().write_scalar(value))
            .map_err(|error| self.write_error(member, error))
    }

    /// A 1-d attribute of an `H5Type`.
    pub(crate) fn attr_array<T: H5Type>(
        &self,
        member: &str,
        location: &Location,
        name: &str,
        values: &[T],
    ) -> Result<(), CytoplexError> {
        location
            .new_attr_builder()
            .with_data(values)
            .create(name)
            .map(|_| ())
            .map_err(|error| self.write_error(member, error))
    }

    /// A 1-d dataset `member` holding `values`, with an anndata encoding if given.
    pub(crate) fn dataset<T: H5Type>(
        &self,
        member: &str,
        values: &[T],
        encoding: Option<(&str, &str)>,
    ) -> Result<Dataset, CytoplexError> {
        let dataset = self
            .file
            .new_dataset_builder()
            .with_data(values)
            .create(self.place(member).as_ref())
            .map_err(|error| self.write_error(member, error))?;
        if let Some(encoding) = encoding {
            self.encode(member, &dataset, encoding)?;
        }
        Ok(dataset)
    }

    /// A 2-d dataset `member` of `shape` (rows, columns) holding row-major `values`,
    /// encoded as anndata's dense `array` 0.2.0.
    pub(crate) fn matrix<T: H5Type>(
        &self,
        member: &str,
        shape: (usize, usize),
        values: &[T],
    ) -> Result<(), CytoplexError> {
        let dataset = self
            .file
            .new_dataset::<T>()
            .shape(shape)
            .create(self.place(member).as_ref())
            .map_err(|error| self.write_error(member, error))?;
        if !values.is_empty() {
            dataset
                .write_raw(values)
                .map_err(|error| self.write_error(member, error))?;
        }
        self.encode(member, &dataset, ("array", "0.2.0"))
    }

    /// An empty dense dataset `member` of `shape`, encoded as anndata's `array` 0.2.0 and filled
    /// with [`H5Out::write_region`].
    pub(crate) fn array<T: H5Type>(
        &self,
        member: &str,
        shape: &[usize],
    ) -> Result<Dataset, CytoplexError> {
        let dataset = self
            .file
            .new_dataset::<T>()
            .shape(shape)
            .create(self.place(member).as_ref())
            .map_err(|error| self.write_error(member, error))?;
        self.encode(member, &dataset, ("array", "0.2.0"))?;
        Ok(dataset)
    }

    /// Write the row-major `values` into `dataset` (`member`) at `ranges`, one per dimension.
    pub(crate) fn write_region<T: H5Type>(
        &self,
        member: &str,
        dataset: &Dataset,
        ranges: &[Range<u64>],
        values: Vec<T>,
    ) -> Result<(), CytoplexError> {
        let sides: Vec<hdf5_metno::SliceOrIndex> = (ranges.iter())
            .map(|range| (range.start as usize..range.end as usize).into())
            .collect();
        let shape: Vec<usize> = (ranges.iter())
            .map(|range| (range.end - range.start) as usize)
            .collect();
        let values = ndarray::ArrayD::from_shape_vec(shape, values)
            .map_err(|error| self.write_error(member, error))?;
        dataset
            .as_writer()
            .write_slice(&values, hdf5_metno::Hyperslab::from(sides))
            .map_err(|error| self.write_error(member, error))
    }

    /// A single `float64` as a dataset (`numeric-scalar` 0.2.0).
    pub(crate) fn number(&self, member: &str, value: f64) -> Result<(), CytoplexError> {
        let dataset = self
            .file
            .new_dataset::<f64>()
            .shape(())
            .create(self.place(member).as_ref())
            .and_then(|dataset| {
                dataset.as_writer().write_scalar(&value)?;
                Ok(dataset)
            })
            .map_err(|error| self.write_error(member, error))?;
        self.encode(member, &dataset, ("numeric-scalar", "0.2.0"))
    }

    /// An empty 1-d dataset `member` of `length` values, filled later with
    /// [`H5Out::write_at`].
    pub(crate) fn empty_dataset<T: H5Type>(
        &self,
        member: &str,
        length: u64,
    ) -> Result<Dataset, CytoplexError> {
        let length = usize::try_from(length).map_err(|error| self.write_error(member, error))?;
        self.file
            .new_dataset::<T>()
            .shape(length)
            .create(self.place(member).as_ref())
            .map_err(|error| self.write_error(member, error))
    }

    /// Write `values` into `dataset` (`member`) at `offset`.
    pub(crate) fn write_at<T: H5Type>(
        &self,
        member: &str,
        dataset: &Dataset,
        offset: u64,
        values: &[T],
    ) -> Result<(), CytoplexError> {
        if values.is_empty() {
            return Ok(());
        }
        let start = usize::try_from(offset).map_err(|error| self.write_error(member, error))?;
        dataset
            .as_writer()
            .write_slice(values, start..start + values.len())
            .map_err(|error| self.write_error(member, error))
    }

    /// A single UTF-8 string as a dataset (`string` 0.2.0).
    pub(crate) fn string(&self, member: &str, value: &str) -> Result<(), CytoplexError> {
        let text = self.text(member, value)?;
        let dataset = self
            .file
            .new_dataset::<VarLenUnicode>()
            .shape(())
            .create(self.place(member).as_ref())
            .and_then(|dataset| {
                dataset.as_writer().write_scalar(&text)?;
                Ok(dataset)
            })
            .map_err(|error| self.write_error(member, error))?;
        self.encode(member, &dataset, ("string", "0.2.0"))
    }

    /// A string-array dataset (`string-array` 0.2.0) of UTF-8 strings.
    pub(crate) fn strings<'a>(
        &self,
        member: &str,
        values: impl Iterator<Item = &'a str>,
        location: &dyn Fn(usize) -> String,
    ) -> Result<Dataset, CytoplexError> {
        let texts = values
            .enumerate()
            .map(|(position, value)| self.text(&location(position), value))
            .collect::<Result<Vec<_>, CytoplexError>>()?;
        self.dataset(member, &texts, Some(("string-array", "0.2.0")))
    }
}
