//! `convert`: import an `.h5ad`, AnnData Zarr folder (issue 76), MuData `.h5mu` (issue 58,
//! `import_h5mu`), 10x `.h5` or Matrix Market directory into a new store (task 2.6).
//!
//! Does: detect the input kind, read its tables, apply the duplicate-ID policy before
//! any matrix is read, then stream every matrix through [`StoreWriter`] one cell block
//! at a time (all layers in step) and record the input in `provenance.json` (§9). With
//! [`ConvertOptions::modalities`], a 10x input is split by feature type instead
//! (`import_modalities`).
//! Does not: keep a matrix in memory. Memory: the two tables, one cell block per layer
//! and, for inputs not stored by cell (CSC `.h5ad`, `.mtx`), up to
//! `memory_budget_bytes` of buffered entries per such layer (see `import_transpose`); then the
//! largest embedding or graph, each of which is read, written and dropped before the next.

use std::io::Read;
use std::path::{Path, PathBuf};

use cytoplex_error::CytoplexError;
use polars::prelude::DataFrame;
use sha2::{Digest, Sha256};

use crate::atomic_dir::is_cytoplex_store;
use crate::concat::check_target;
use crate::image_io::ImageLibrary;
use crate::import_10x::read_10x;
use crate::import_file::InputFile;
use crate::import_h5ad::{IdSource, read_h5ad};
use crate::import_h5mu::{convert_h5mu, holds_mudata, zarr_folder};
use crate::import_ids::{OnDuplicateIds, suffix_ids};
use crate::import_members::ImportMember;
use crate::import_modalities::{check_modalities, write_modalities};
use crate::import_mtx::{MtxFiles, read_mtx};
use crate::import_rows::RowSource;
use crate::import_symbols::add_symbols;
use crate::import_zarr::{is_anndata_zarr, is_mudata_zarr};
use crate::store_json::ImportSource;
use crate::store_layout::StoreLayout;
use crate::store_writer::{LayerSpec, StoreWriter};
use crate::table_axis::TableAxis;
use crate::table_check::{PlainStrings, check_table};
use crate::tiling::Tiling;
use crate::write_options::LayerWriteOptions;

/// Default of [`ConvertOptions::memory_budget_bytes`]: 256 MiB.
pub const DEFAULT_IMPORT_BUDGET_BYTES: u64 = 256 << 20;

/// The layer name of an input's main matrix when neither the caller nor the file gives one.
pub const DEFAULT_MAIN_LAYER: &str = "counts";

/// Options of [`convert`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvertOptions {
    /// Layer name of the main matrix: `.h5ad` `X`, the 10x or `.mtx` counts. `.h5ad`
    /// `layers/*` keep their own names. `None`: the name a cytoplex export recorded for `X`,
    /// else [`DEFAULT_MAIN_LAYER`].
    pub layer: Option<String>,
    /// What to do with repeated cell or feature IDs.
    pub on_duplicate_ids: OnDuplicateIds,
    /// Layer name of an `.h5ad` file's `raw/X` (issue 34); `None` leaves `raw` out.
    pub raw_layer: Option<String>,
    /// The feature column to store as `symbol` too (issue 32); `None` for the input's own
    /// `symbol` column, if any.
    pub symbol: Option<String>,
    /// Split a 10x input by feature type into a store with these modalities (issue 55,
    /// format.md §2.2), each a name and its feature type, in this order; `None` for one
    /// matrix of all features. Every feature type of the input must be named once. The
    /// other options then hold for each modality: `layer` is the layer's name in all of
    /// them, `symbol` is looked up in each, and feature IDs are unique within one.
    pub modalities: Option<Vec<(String, String)>>,
    /// Replace an existing cytoplex store at the target (never anything else).
    pub overwrite: bool,
    /// Tile sizes of the store.
    pub tiling: Tiling,
    /// Chunking of every layer's arrays.
    pub layer_options: LayerWriteOptions,
    /// Bytes of buffered entries per layer for inputs not stored by cell, and of a
    /// dense slab. Larger budgets read such inputs fewer times.
    pub memory_budget_bytes: u64,
    /// What `provenance.json` and the errors about the input's content call its path, for an
    /// input the caller deletes afterwards (`from_anndata`); `None` for the path given.
    pub recorded_path: Option<String>,
    /// Write the store as a folder or as one file (format.md §14).
    pub layout: StoreLayout,
}

impl ConvertOptions {
    /// The layer name of the matrix of an input that records none (10x, Matrix Market).
    pub(crate) fn main_layer(&self) -> &str {
        self.layer.as_deref().unwrap_or(DEFAULT_MAIN_LAYER)
    }
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            layer: None,
            on_duplicate_ids: OnDuplicateIds::Error,
            raw_layer: None,
            symbol: None,
            modalities: None,
            overwrite: false,
            tiling: Tiling::default(),
            layer_options: LayerWriteOptions::default(),
            memory_budget_bytes: DEFAULT_IMPORT_BUDGET_BYTES,
            recorded_path: None,
            layout: StoreLayout::default(),
        }
    }
}

/// One matrix of an input and the layer it becomes.
pub(crate) struct ImportLayer<'a> {
    pub name: String,
    pub source: Box<dyn RowSource + 'a>,
}

/// An input, read up to its matrices.
pub(crate) struct Import<'a> {
    /// `ImportSource::kind`: `h5ad`, `anndata_zarr`, `10x_h5` or `mtx` (`h5mu` is recorded for
    /// a MuData file, whose modalities are read as `h5ad`).
    pub kind: &'static str,
    /// Cell table, `cell_id` first, one row per matrix row.
    pub cells: DataFrame,
    /// Feature table, `feature_id` first, one row per matrix column.
    pub features: DataFrame,
    /// Enum columns whose categories are ordered.
    pub ordered: Vec<(TableAxis, String)>,
    pub layers: Vec<ImportLayer<'a>>,
    /// The layer the store records as its default: `X` of a cytoplex export under its own name.
    pub default_layer: Option<String>,
    /// Its embeddings and graphs, read when they are written.
    pub members: Vec<ImportMember<'a>>,
    /// Its tissue images, read when they are written.
    pub images: Vec<ImageLibrary>,
    /// The members of `obsm`, `varm`, `obsp`, `varp` and `uns/spatial` a store cannot hold, and why.
    pub left_out: Vec<String>,
}

/// The input kinds [`convert`] reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum InputKind {
    H5ad,
    AnndataZarr,
    H5mu,
    TenxH5,
    Mtx,
}

pub(crate) fn input_kind(source: &Path) -> Result<InputKind, CytoplexError> {
    let text = source.display().to_string();
    if let Err(error) = std::fs::metadata(source) {
        return Err(CytoplexError::StoreIo {
            operation: "open input".to_owned(),
            path: text,
            detail: error.to_string(),
        });
    }
    if source.is_dir() {
        if is_mudata_zarr(source) {
            return Err(zarr_folder(&text));
        }
        if is_anndata_zarr(source) {
            return Ok(InputKind::AnndataZarr);
        }
        // Without a matrix the folder is not 10x output that lacks a file: it may be any.
        if is_cytoplex_store(source) {
            return Err(CytoplexError::UnsupportedInput {
                path: text,
                problem: "it is a cytoplex store already".to_owned(),
                accepted: "open it with cytoplex.scan; cytoplex.pack and unpack change its layout"
                    .to_owned(),
            });
        }
        if !["matrix.mtx.gz", "matrix.mtx"]
            .iter()
            .any(|name| source.join(name).is_file())
        {
            return Err(CytoplexError::UnsupportedInput {
                path: text,
                problem: "the folder is not a cytoplex store, a Zarr folder anndata >= 0.8 wrote (its root has no encoding-type 'anndata', nor dataframes obs and var) or 10x output (it has no matrix.mtx or matrix.mtx.gz)".to_owned(),
                accepted: "pass a cytoplex store to scan or concat; an AnnData .zarr folder; or a 10x matrix directory with matrix.mtx, barcodes.tsv and features.tsv or genes.tsv".to_owned(),
            });
        }
        return Ok(InputKind::Mtx);
    }
    let name = source
        .file_name()
        .map(|name| name.to_string_lossy().to_lowercase())
        .unwrap_or_default();
    let is_mtx = name.ends_with(".mtx") || name.ends_with(".mtx.gz");
    if name.ends_with(".h5mu") || (!is_mtx && holds_mudata(source)) {
        Ok(InputKind::H5mu)
    } else if name.ends_with(".h5ad") {
        Ok(InputKind::H5ad)
    } else if name.ends_with(".h5") {
        Ok(InputKind::TenxH5)
    } else if is_mtx {
        Ok(InputKind::Mtx)
    } else {
        Err(CytoplexError::UnsupportedInput {
            path: text,
            problem: "the file name does not end in .h5ad, .h5mu, .h5, .mtx or .mtx.gz".to_owned(),
            accepted:
                "pass an .h5ad file, an AnnData .zarr folder, a MuData .h5mu file, a 10x .h5 file, or a 10x matrix directory (or its matrix.mtx)"
                    .to_owned(),
        })
    }
}

/// Import `source` into a new store at `target` (format.md §10.1: nothing exists at
/// `target` unless the whole import succeeds).
///
/// `source` is an `.h5ad` file or AnnData Zarr folder (anndata >= 0.8), a 10x `.h5` file (Cell Ranger v2 or
/// v3), or a 10x matrix directory (`matrix.mtx`, `barcodes.tsv`, `features.tsv` or
/// `genes.tsv`, optionally gzipped) or its `.mtx` file. Integer matrices become
/// `uint32` layers, float matrices `float32` (format.md §4.2). An AnnData's `obsm`, `varm`
/// and `obsp` become embeddings and graphs under their own names (format.md §12). A MuData
/// `.h5mu` file becomes a store with its modalities (format.md §2.2, §12.1).
///
/// Returns the members of `obsm`, `varm`, `obsp` and `varp` that a store cannot hold and
/// that were left out, each as its path and why (`obsm/table (it is a dataframe, ...)`).
///
/// # Errors
/// - `CP-E110` if `source` cannot be read or the store cannot be written.
/// - `CP-E120` for an unknown input kind, encoding or dtype; `CP-E121` for invalid
///   values or structure (negative counts in an integer matrix, indices out of range).
/// - `CP-E101` for repeated IDs with [`OnDuplicateIds::Error`], raised before any
///   matrix is read; `CP-E111`, `CP-E112` for null IDs or bad columns.
/// - `CP-E102`, `CP-E103` for bad layer names; `CP-E104`, `CP-E105` for bad options or
///   inputs above the format limits; `CP-E118` if `target` exists.
/// - With [`ConvertOptions::modalities`]: `CP-E120` for an input that is not 10x output, has
///   no feature types or only one, or holds one that no modality takes; `CP-E104` for a
///   feature type the input lacks, one given twice, or no modalities; `CP-E102` and
///   `CP-E103` for bad modality names.
/// - For a MuData file: `CP-E120` if its `axis` is not 0, a modality is a MuData itself, it has
///   none, or [`ConvertOptions::modalities`] is given; `CP-E121` if `obs` lacks a cell of a
///   modality; `CP-E102` and `CP-E103` for modality names a store cannot have.
pub fn convert(
    source: &Path,
    target: &Path,
    options: &ConvertOptions,
) -> Result<Vec<String>, CytoplexError> {
    let kind = input_kind(source)?;
    let budget = options.memory_budget_bytes;
    let block_rows = options.tiling.cell_block_size;
    let shown_path = || {
        let recorded = options.recorded_path.clone();
        recorded.unwrap_or_else(|| source.display().to_string())
    };
    let holds_anndata = matches!(
        kind,
        InputKind::H5ad | InputKind::AnndataZarr | InputKind::H5mu
    );
    if options.raw_layer.is_some() && !holds_anndata {
        return Err(CytoplexError::UnsupportedInput {
            path: shown_path(),
            problem: "raw_layer names the raw matrix of an .h5ad or .h5mu file or AnnData .zarr folder, and this is none"
                .to_owned(),
            accepted: "leave raw_layer out; layer names the matrix of a 10x input".to_owned(),
        });
    }
    if let Some(modalities) = &options.modalities {
        if matches!(kind, InputKind::H5ad | InputKind::AnndataZarr) {
            return Err(CytoplexError::UnsupportedInput {
                path: shown_path(),
                problem:
                    "modalities splits 10x output by its feature types, and this is an AnnData"
                        .to_owned(),
                accepted: "leave modalities out, or pass the 10x .h5 file or matrix directory"
                    .to_owned(),
            });
        }
        if kind == InputKind::H5mu {
            return Err(CytoplexError::UnsupportedInput {
                path: shown_path(),
                problem: "modalities splits 10x output by its feature types, and a MuData file \
                          names its modalities itself"
                    .to_owned(),
                accepted: "leave modalities out".to_owned(),
            });
        }
        check_modalities(modalities)?;
    }
    match kind {
        InputKind::H5ad | InputKind::AnndataZarr => {
            if kind == InputKind::AnndataZarr {
                check_target(&[source.to_owned()], target)?;
            }
            let file = InputFile::open_as(source, shown_path())?;
            let import = read_h5ad(
                &file,
                options.layer.as_deref(),
                options.raw_layer.as_deref(),
                IdSource::ColumnOrIndex,
                budget,
                block_rows,
            )?;
            write_import(import, source, source, target, options)
        }
        InputKind::H5mu => {
            let file = InputFile::open_as(source, shown_path())?;
            let hash = || sha256_input(source);
            convert_h5mu(&file, &hash, target, options)
        }
        InputKind::TenxH5 => {
            let file = InputFile::open_as(source, shown_path())?;
            let import = read_10x(&file, options.main_layer())?;
            write_import(import, source, source, target, options)
        }
        InputKind::Mtx => {
            let files = MtxFiles::find(source)?;
            let import = read_mtx(&files, options.main_layer(), budget, block_rows)?;
            write_import(import, source, &files.matrix, target, options)
        }
    }
}

/// Write an input to the store: tables checked first, then the matrices streamed, then the
/// embeddings and graphs, one at a time. Returns the members left out.
fn write_import(
    mut import: Import<'_>,
    source: &Path,
    hashed: &Path,
    target: &Path,
    options: &ConvertOptions,
) -> Result<Vec<String>, CytoplexError> {
    let kind = import.kind;
    let path = options.recorded_path.clone();
    let path = path.unwrap_or_else(|| source.display().to_string());
    let provenance = || {
        Ok(ImportSource {
            kind: kind.to_owned(),
            path: path.clone(),
            sha256: sha256_input(hashed)?,
            member: None,
        })
    };
    if let Some(modalities) = &options.modalities {
        // 10x inputs have no embeddings, graphs or default layer to carry over.
        write_modalities(import, modalities, &path, &provenance, target, options)?;
        return Ok(Vec::new());
    }
    if options.on_duplicate_ids == OnDuplicateIds::Suffix {
        suffix_ids(&mut import.cells, TableAxis::Cells)?;
        suffix_ids(&mut import.features, TableAxis::Features)?;
    }
    add_symbols(&mut import.features, options.symbol.as_deref())?;
    // Fail early (before reading any matrix): the feature table is checked by `create`.
    check_table(TableAxis::Cells, &import.cells, PlainStrings::Allowed)?;
    let specs = layer_specs(&import.layers, options);
    let writer = StoreWriter::create_as(
        options.layout,
        target,
        &import.features,
        &specs,
        options.tiling,
        options.overwrite,
    )?;
    fill_store(writer, import, &provenance, options)
}

/// Stream the matrices of `import` to `writer`, made for its layers and features, then its
/// embeddings and graphs, one at a time, and finish it. `source` is asked for the input's
/// record once the matrices are read. Returns the members left out.
pub(crate) fn fill_store(
    mut writer: StoreWriter,
    mut import: Import<'_>,
    source: &dyn Fn() -> Result<ImportSource, CytoplexError>,
    options: &ConvertOptions,
) -> Result<Vec<String>, CytoplexError> {
    if let Some(layer) = &import.default_layer {
        writer.set_default_layer(layer)?;
    }
    for (axis, column) in &import.ordered {
        writer.mark_ordered(*axis, column);
    }
    if !import.layers.is_empty() {
        let n_cells = import.cells.height() as u64;
        let step = options.tiling.cell_block_size.max(1);
        let mut start = 0;
        while start < n_cells {
            let end = (start + step).min(n_cells);
            let blocks = import
                .layers
                .iter_mut()
                .map(|layer| layer.source.read_rows(start, end))
                .collect::<Result<Vec<_>, CytoplexError>>()?;
            writer.push(&blocks)?;
            start = end;
        }
    }
    let source = source()?;
    // The matrices' buffers go before the members come.
    drop(import.layers);
    writer.add_images(std::mem::take(&mut import.images));
    let mut members = import.members.iter().map(ImportMember::read);
    writer.finish_with(&import.cells, Some(&source), &mut members)?;
    Ok(import.left_out)
}

/// The layers to write for the matrices of an input.
pub(crate) fn layer_specs(layers: &[ImportLayer<'_>], options: &ConvertOptions) -> Vec<LayerSpec> {
    layers
        .iter()
        .map(|layer| LayerSpec {
            name: layer.name.clone(),
            dtype: layer.source.dtype(),
            options: options.layer_options,
        })
        .collect()
}

/// Lowercase hex SHA-256 of an input. Of a folder: of its files in the order of their
/// paths, each as its path within the folder (with `/`), a zero byte, its length (8 bytes,
/// little endian) and its bytes (format.md §9).
fn sha256_input(path: &Path) -> Result<String, CytoplexError> {
    let mut hasher = Sha256::new();
    if path.is_dir() {
        let mut files = Vec::new();
        list_files(path, "", &mut Vec::new(), &mut files)?;
        files.sort_unstable();
        for name in files {
            let file = path.join(&name);
            let length = std::fs::metadata(&file)
                .map_err(|error| hash_failed(&file, &error))?
                .len();
            hasher.update(name.as_bytes());
            hasher.update([0]);
            hasher.update(length.to_le_bytes());
            hash_file(&mut hasher, &file)?;
        }
    } else {
        hash_file(&mut hasher, path)?;
    }
    Ok(hasher
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

fn hash_failed(path: &Path, error: &std::io::Error) -> CytoplexError {
    CytoplexError::StoreIo {
        operation: "hash input".to_owned(),
        path: path.display().to_string(),
        detail: error.to_string(),
    }
}

/// Add the files below `folder` to `files`, each as its path below the first folder:
/// `prefix` (empty, or ending in `/`) and its name. Links are followed, but not back to a
/// folder in `above`, those `folder` lies in. What is no file (a pipe, a link to nothing) is
/// left out.
fn list_files(
    folder: &Path,
    prefix: &str,
    above: &mut Vec<PathBuf>,
    files: &mut Vec<String>,
) -> Result<(), CytoplexError> {
    let failed = |error: std::io::Error| hash_failed(folder, &error);
    let place = std::fs::canonicalize(folder).map_err(failed)?;
    if above.contains(&place) {
        return Ok(());
    }
    above.push(place);
    for entry in std::fs::read_dir(folder).map_err(failed)? {
        let path = entry.map_err(failed)?.path();
        let name = path.file_name().unwrap_or_default().to_string_lossy();
        if path.is_dir() {
            list_files(&path, &format!("{prefix}{name}/"), above, files)?;
        } else if path.is_file() {
            files.push(format!("{prefix}{name}"));
        }
    }
    above.pop();
    Ok(())
}

/// Add the bytes of the file at `path` to `hasher`, 1 MiB at a time.
fn hash_file(hasher: &mut Sha256, path: &Path) -> Result<(), CytoplexError> {
    let failed = |error: std::io::Error| hash_failed(path, &error);
    let mut file = std::fs::File::open(path).map_err(failed)?;
    let mut buffer = vec![0_u8; 1 << 20];
    loop {
        let read = file.read(&mut buffer).map_err(failed)?;
        if read == 0 {
            break;
        }
        hasher.update(&buffer[..read]);
    }
    Ok(())
}
