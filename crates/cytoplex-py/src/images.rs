//! Tissue images from Python (issue 97): `Atlas.images`, `Atlas.image` and
//! `Atlas.scale_factors`.
//!
//! Does: find the library asked for, or the only one, in the plan's schema; open its images from
//! their metadata and read the pixels of one, whole or cropped, on a worker thread, so Ctrl-C
//! stops it between chunks; check the memory limit before any pixel is read. No step changes
//! images, so nothing of the plan is run.
//! Does not: draw, resize or convert images, or say which cells lie on which.

use std::ops::Range;

use cytoplex_core::{AtlasSchema, ImageLibrarySchema, ImageSchema};
use cytoplex_error::CytoplexError;
use cytoplex_exec::scan_source;
use cytoplex_plan::{Plan, RUN_OVERHEAD_BYTES};
use cytoplex_store::{AtlasSource, ImageLibrary, ImagePixels};
use numpy::ndarray::ArrayD;
use numpy::{Element, PyArrayDyn};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList};
use pyo3_stub_gen::derive::{gen_stub_pyclass, gen_stub_pymethods};

use crate::errors::to_py_err;
use crate::run::run_job;
use crate::terminal::{self, invalid};

/// One tissue image in memory, as ``Atlas.image`` reads it.
///
/// ``pixels`` is a NumPy array of rows x columns, or rows x columns x channels (1, 3 for RGB or
/// 4 for RGBA). ``scale`` and ``spot_diameter`` place cells on it: the coordinates in the
/// embedding ``spatial`` times ``scale`` are columns and rows of the whole image, and so is the
/// diameter times ``scale``.
///
/// Examples
/// --------
/// >>> image = scan(tissue_store).image("hires")
/// >>> image
/// <TissueImage 'hires' of 'section_1': 40 x 60 x 3, uint8>
#[gen_stub_pyclass(module = "cytoplex._cytoplex")]
#[pyclass(frozen, module = "cytoplex", name = "TissueImage")]
pub struct PyTissueImage {
    name: String,
    library: String,
    shape: Vec<u64>,
    dtype: &'static str,
    pixels: Py<PyAny>,
    scale: Option<f64>,
    spot_diameter: Option<f64>,
}

#[gen_stub_pymethods]
#[pymethods]
impl PyTissueImage {
    /// The name of the image, such as ``hires``.
    ///
    /// Returns
    /// -------
    /// str
    ///     The name, as ``Atlas.image`` was given it.
    ///
    /// Examples
    /// --------
    /// >>> scan(tissue_store).image("hires").name
    /// 'hires'
    #[getter]
    fn name(&self) -> &str {
        &self.name
    }

    /// The library, that is the tissue section, the image is of.
    ///
    /// Returns
    /// -------
    /// str
    ///     The library's name.
    ///
    /// Examples
    /// --------
    /// >>> scan(tissue_store).image("hires").library
    /// 'section_1'
    #[getter]
    fn library(&self) -> &str {
        &self.library
    }

    /// The pixels.
    ///
    /// Returns
    /// -------
    /// numpy.ndarray
    ///     Rows x columns, or rows x columns x channels: ``uint8`` (0 to 255) or ``float32``, as
    ///     the image was imported. The same array each time, not a copy; it is yours, and
    ///     changing it changes no store.
    ///
    /// Examples
    /// --------
    /// >>> scan(tissue_store).image("hires").pixels.shape
    /// (40, 60, 3)
    #[getter]
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[typing.Any]", imports = ("numpy.typing", "typing")))]
    fn pixels(&self, py: Python<'_>) -> Py<PyAny> {
        self.pixels.clone_ref(py)
    }

    /// What a coordinate is multiplied with to get its pixel in this image.
    ///
    /// Returns
    /// -------
    /// float or None
    ///     The scale (scanpy's ``tissue_hires_scalef`` for the image ``hires``); ``None`` if
    ///     none was imported.
    ///
    /// Examples
    /// --------
    /// >>> scan(tissue_store).image("hires").scale
    /// 0.5
    #[getter]
    fn scale(&self) -> Option<f64> {
        self.scale
    }

    /// The diameter of a spot, in the units of the coordinates.
    ///
    /// Returns
    /// -------
    /// float or None
    ///     The diameter (scanpy's ``spot_diameter_fullres``), the same for every image of a
    ///     library; ``None`` if none was imported.
    ///
    /// Examples
    /// --------
    /// >>> scan(tissue_store).image("hires").spot_diameter
    /// 8.0
    #[getter]
    fn spot_diameter(&self) -> Option<f64> {
        self.spot_diameter
    }

    fn __repr__(&self) -> String {
        let shape: Vec<String> = self.shape.iter().map(u64::to_string).collect();
        format!(
            "<TissueImage '{}' of '{}': {}, {}>",
            self.name,
            self.library,
            shape.join(" x "),
            self.dtype
        )
    }
}

/// `{library: [image, ...]}` of `schema`, in its order.
pub fn image_names<'py>(py: Python<'py>, schema: &AtlasSchema) -> PyResult<Bound<'py, PyDict>> {
    let dict = PyDict::new(py);
    for library in &schema.images {
        let names = library.images.iter().map(|image| image.name.as_str());
        dict.set_item(&library.name, PyList::new(py, names.collect::<Vec<_>>())?)?;
    }
    Ok(dict)
}

/// The images of `schema` for `Atlas.schema()`: a list of dicts.
pub fn image_dicts<'py>(py: Python<'py>, schema: &AtlasSchema) -> PyResult<Bound<'py, PyList>> {
    let list = PyList::empty(py);
    for library in &schema.images {
        let images = PyList::empty(py);
        for image in &library.images {
            let dict = PyDict::new(py);
            dict.set_item("name", &image.name)?;
            dict.set_item("shape", &image.shape)?;
            dict.set_item("dtype", image.dtype.name())?;
            images.append(dict)?;
        }
        let dict = PyDict::new(py);
        dict.set_item("name", &library.name)?;
        dict.set_item("images", images)?;
        list.append(dict)?;
    }
    Ok(list)
}

/// The library `name` of `plan`, or its only one, for `function`.
///
/// # Errors
/// `CP-E109` if there is none of that name or none at all, `CP-E215` if there are several and
/// `name` is `None`.
fn find_library<'a>(
    plan: &'a Plan,
    function: &str,
    name: Option<&str>,
) -> Result<&'a ImageLibrarySchema, CytoplexError> {
    let libraries = &plan.schema().images;
    let names = || libraries.iter().map(|library| library.name.as_str());
    match (name, &libraries[..]) {
        (None, [only]) => Ok(only),
        (None, [_, ..]) => Err(invalid(
            function,
            "library",
            "None".to_owned(),
            &format!("the atlas has {} image libraries", libraries.len()),
            &format!(
                "one of them: '{}'",
                names().collect::<Vec<_>>().join("', '")
            ),
        )),
        (name, _) => {
            let name = name.unwrap_or("(any)");
            (libraries.iter())
                .find(|library| library.name == name)
                .ok_or_else(|| CytoplexError::MissingMember {
                    kind: "image library".to_owned(),
                    name: name.to_owned(),
                    store: plan.root().source().to_owned(),
                    suggestions: cytoplex_core::suggest(name, names()).into(),
                })
        }
    }
}

/// The library `name` of `source`, opened.
fn open_library(source: &AtlasSource, name: &str) -> Result<ImageLibrary, CytoplexError> {
    (source.image_libraries()?.into_iter())
        .find(|library| library.name == name)
        .ok_or_else(|| CytoplexError::MissingMember {
            kind: "image library".to_owned(),
            name: name.to_owned(),
            store: source.path().display().to_string(),
            suggestions: Vec::new().into(),
        })
}

/// The scale factors of the library `name` of `plan`, or of its only one, under scanpy's names.
pub fn scale_factors<'py>(
    py: Python<'py>,
    plan: &Plan,
    name: Option<&str>,
) -> PyResult<Bound<'py, PyDict>> {
    let raise = |error: CytoplexError| to_py_err(py, &error);
    let library = find_library(plan, "scale_factors", name).map_err(raise)?;
    let scan = plan.images_scan();
    let source = scan_source(scan);
    let library = py
        .detach(|| {
            source.check_schema(scan.schema())?;
            open_library(&source, &library.name)
        })
        .map_err(raise)?;
    let dict = PyDict::new(py);
    for (key, value) in &library.scale_factors {
        dict.set_item(key, value)?;
    }
    Ok(dict)
}

/// The rows and columns of `image` that `crop` (left, right, top, bottom) asks for.
fn region(
    image: &ImageSchema,
    crop: Option<(i64, i64, i64, i64)>,
) -> Result<(Range<u64>, Range<u64>), CytoplexError> {
    let (height, width) = (image.shape[0], image.shape[1]);
    let Some((left, right, top, bottom)) = crop else {
        return Ok((0..height, 0..width));
    };
    let side = |start: i64, end: i64, length: u64| {
        let range = u64::try_from(start).ok()?..u64::try_from(end).ok()?;
        (range.start < range.end && range.end <= length).then_some(range)
    };
    match (side(top, bottom, height), side(left, right, width)) {
        (Some(rows), Some(columns)) => Ok((rows, columns)),
        _ => Err(invalid(
            "image",
            "crop",
            format!("({left}, {right}, {top}, {bottom})"),
            &format!(
                "image '{}' has {width} columns and {height} rows",
                image.name
            ),
            "(left, right, top, bottom) in its pixels, left < right and top < bottom",
        )),
    }
}

/// Read the image `name` of the library `library` of `plan`, or of its only one.
pub fn read_image(
    py: Python<'_>,
    plan: &Plan,
    name: &str,
    library: Option<&str>,
    crop: Option<(i64, i64, i64, i64)>,
    memory_limit: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyTissueImage> {
    let raise = |error: CytoplexError| to_py_err(py, &error);
    let library = find_library(plan, "image", library).map_err(raise)?;
    let names = library.images.iter().map(|image| image.name.as_str());
    let image = (library.images.iter())
        .find(|image| image.name == name)
        .ok_or_else(|| CytoplexError::MissingMember {
            kind: format!("image of library '{}'", library.name),
            name: name.to_owned(),
            store: plan.root().source().to_owned(),
            suggestions: cytoplex_core::suggest(name, names).into(),
        })
        .map_err(raise)?;
    let (rows, columns) = region(image, crop).map_err(raise)?;
    let mut shape = image.shape.clone();
    (shape[0], shape[1]) = (rows.end - rows.start, columns.end - columns.start);
    let read = ImageSchema {
        shape: shape.clone(),
        ..image.clone()
    };
    // The pixels, and once more as bytes for a float32 image stored as those.
    let result = read.bytes().saturating_add(read.bytes() / 4);
    let result = result.saturating_add(RUN_OVERHEAD_BYTES);
    terminal::check_unrun(py, "image", memory_limit, None, None, result)?;

    let scan = plan.images_scan();
    let (source, schema) = (scan_source(scan), scan.schema().clone());
    let (library_name, image_name) = (library.name.clone(), name.to_owned());
    let threads = std::num::NonZeroUsize::MIN;
    let (pixels, scale, spot_diameter) = run_job(py, threads, None, move |options| {
        source.check_schema(&schema)?;
        let library = open_library(&source, &library_name)?;
        let image = library.image(&image_name, &source.path().display().to_string())?;
        let read = image.read(rows, columns, &|| options.control.check());
        source.check_scanned()?;
        Ok((read?, library.scale(&image_name), library.spot_diameter()))
    })?;
    let pixels = match pixels {
        ImagePixels::U8(values) => to_array(py, &shape, values)?,
        ImagePixels::F32(values) => to_array(py, &shape, values)?,
    };
    Ok(PyTissueImage {
        name: name.to_owned(),
        library: library.name.clone(),
        shape,
        dtype: image.dtype.name(),
        pixels: pixels.unbind(),
        scale,
        spot_diameter,
    })
}

/// `values`, in row order, as a new NumPy array of `shape` (moved, no copy).
fn to_array<'py, T: Element>(
    py: Python<'py>,
    shape: &[u64],
    values: Vec<T>,
) -> PyResult<Bound<'py, PyAny>> {
    let shape: Vec<usize> = (shape.iter())
        .map(|&side| usize::try_from(side).unwrap_or(usize::MAX))
        .collect();
    let Ok(array) = ArrayD::from_shape_vec(shape, values) else {
        unreachable!("an image is read as its rows x columns x channels values")
    };
    Ok(PyArrayDyn::from_owned_array(py, array).into_any())
}
