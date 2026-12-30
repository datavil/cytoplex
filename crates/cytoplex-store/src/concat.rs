//! `concat`: combine several stores or importer inputs into one new store (task 2.9),
//! as `anndata.concat(..., label=..., keys=..., join=...)`.
//!
//! Does: open every source (a cytoplex store, or an input [`crate::convert`] reads), join
//! the feature axes ([`Join`]), build the combined cell and feature tables
//! (`concat_tables`) and check them before any matrix is read, then stream each source's
//! cells in order, one cell block at a time, remapping its features onto the combined
//! feature axis, through [`StoreWriter`]. Layers: those of every source (`"inner"`) or of
//! any (`"outer"`, a source without one gives absent values, R9); `uint32` mixed with
//! `float32` gives
//! `float32`.
//! Tissue images are gathered from all sources (`concat_images`).
//! Sources that are all stores with modalities are joined modality by modality
//! (`concat_modalities`), each as here.
//! Does not: keep a matrix in memory or read sources in parallel. Memory: every
//! source's tables, the combined tables, and one cell block per layer of the source
//! being read (plus an input's own buffers, see `import_convert`).

use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use cytoplex_error::CytoplexError;
use polars::prelude::{DataFrame, IntoColumn, NamedFrom, Series};

use crate::aligned_buffer::AlignedBuffer;
use crate::atlas_source::AtlasSource;
use crate::atomic_dir::is_cytoplex_store;
use crate::cell_block::{CellBlock, CellBlockParts, CellData, CellValues};
use crate::concat_images::join_images;
use crate::concat_modalities::{JointSource, concat_modalities};
use crate::concat_tables::{
    Join, SourceTable, concat_cell_tables, join_ids, merge_feature_table, source_rows,
};
use crate::image_io::ImageLibrary;
use crate::import_10x::read_10x;
use crate::import_convert::{ConvertOptions, Import, ImportLayer, InputKind, input_kind};
use crate::import_file::InputFile;
use crate::import_h5ad::{IdSource, read_h5ad};
use crate::import_h5mu::not_one_matrix;
use crate::import_ids::{OnDuplicateIds, suffix_ids};
use crate::import_mtx::{MtxFiles, read_mtx};
use crate::import_rows::RowSource;
use crate::import_symbols::add_symbols;
use crate::layer_open::ValueDtype;
use crate::selection::AxisSelection;
use crate::store_schema::read_schema;
use crate::store_storage::{
    StorePlace, StoreStorage, canonical_store_path, is_store_file, protected_paths,
};
use crate::store_writer::{LayerSpec, StoreWriter};
use crate::table_axis::TableAxis;
use crate::table_check::{PlainStrings, check_table};
use crate::tile_reader::LayerReader;
use crate::tiling::TileGrid;

/// Options of [`concat`]; the importer settings (layer name of an input's main matrix,
/// tiling, chunking, memory budget) are those of [`ConvertOptions`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConcatOptions {
    /// Name of the cell column naming each cell's source.
    pub label: String,
    /// The label of each source, in source order; `None` takes the source names (file
    /// or directory name without a known extension).
    pub keys: Option<Vec<String>>,
    /// How the feature axes are joined.
    pub join: Join,
    /// Repeated cell IDs across sources (and repeated IDs inside an input, as for
    /// [`crate::convert`]).
    pub on_duplicate_ids: OnDuplicateIds,
    /// Replace an existing cytoplex store at the target (never anything else).
    pub overwrite: bool,
    /// How inputs are imported and the store is written.
    pub convert: ConvertOptions,
}

impl Default for ConcatOptions {
    fn default() -> Self {
        Self {
            label: "sample".to_owned(),
            keys: None,
            join: Join::Inner,
            on_duplicate_ids: OnDuplicateIds::Error,
            overwrite: false,
            convert: ConvertOptions::default(),
        }
    }
}

/// A source opened up to its matrices.
enum Opened {
    /// As it is when it is opened: one replaced later is `CP-E127`.
    Store(AtlasSource),
    H5(InputFile, InputKind),
    Mtx(MtxFiles),
}

/// A source read up to its matrices: tables and one row source per layer.
pub(crate) struct Source<'a> {
    pub cells: DataFrame,
    pub features: DataFrame,
    pub ordered: Vec<(TableAxis, String)>,
    /// Feature columns computed from the source's cells (format.md §8); none for an import.
    pub from_cells: Vec<String>,
    /// The default layer a store records (format.md §8), or the name of `X` in an export.
    pub default_layer: Option<String>,
    pub layers: Vec<ImportLayer<'a>>,
    /// Its tissue images.
    pub images: Vec<ImageLibrary>,
    /// The store the images are read from; `None` for an import, which holds its file open.
    pub images_from: Option<AtlasSource>,
    /// Rows read per step: a store's cell block size, else the output's.
    pub step: u64,
}

/// Combine `sources` into a new store at `target` (format.md §10.1: nothing exists at
/// `target` unless the whole write succeeds), as
/// `anndata.concat(sources, label=label, keys=keys, join=join)`.
///
/// Each source is a cytoplex store (a folder with a root `zarr.json`, or one file) or an input
/// [`crate::convert`] reads. Cells come in source order; the cell table holds the
/// sources' columns (see `concat_tables`) and `label`, an `Enum` of `keys`. Features are
/// matched by `feature_id`.
///
/// Stores with modalities (format.md §2.2) are joined modality by modality, and so are their
/// joint cell tables; all sources must then have the same modalities.
///
/// # Errors
/// - `CP-E131` for stores with modalities beside sources with one matrix, `CP-E104` for stores
///   with other modalities.
/// - `CP-E104` for no sources, sources with layers but none in common under
///   `"inner"`, a `keys` of another length, repeated or default keys
///   that repeat (pass `keys`), or a `label` that is the `cell_id` column.
/// - `CP-E101` for a cell ID in more than one source with [`OnDuplicateIds::Error`],
///   before any matrix is read.
/// - `CP-E118` if `target` exists and may not be replaced, or is a source.
/// - `CP-E104` for image libraries of one name that the keys do not tell apart.
/// - `CP-E112` for a cell column whose dtypes have no common type.
/// - Those of [`crate::convert`] for an input, of the tile reader for a store.
pub fn concat(
    sources: &[PathBuf],
    target: &Path,
    options: &ConcatOptions,
) -> Result<(), CytoplexError> {
    let keys = source_keys(sources, options.keys.as_deref())?;
    if options.label == TableAxis::Cells.id_column() {
        return Err(CytoplexError::InvalidParameter {
            parameter: "label".to_owned(),
            value: options.label.clone(),
            accepted: "a column name other than 'cell_id'".to_owned(),
        });
    }
    check_target(sources, target)?;
    let opened = sources
        .iter()
        .map(|source| open(source))
        .collect::<Result<Vec<_>, CytoplexError>>()?;
    if let Some(stores) = stores_with_modalities(&opened)? {
        return concat_modalities(&stores, target, &keys, options);
    }
    let read = opened
        .iter()
        .map(|opened| read_source(opened, options))
        .collect::<Result<Vec<_>, CytoplexError>>()?;
    let joined = Joined::new(read, &keys, None, options)?;
    let writer = StoreWriter::create_as(
        options.convert.layout,
        target,
        &joined.features,
        &joined.specs,
        options.convert.tiling,
        options.overwrite,
    )?;
    joined.write(writer)
}

/// The sources joined up to their matrices: the combined tables, checked, and where each
/// source's features go.
pub(crate) struct Joined<'a> {
    sources: Vec<Source<'a>>,
    maps: Vec<FeatureMap>,
    pub features: DataFrame,
    pub specs: Vec<LayerSpec>,
    cells: DataFrame,
    ordered: Vec<(TableAxis, String)>,
    images: Vec<ImageLibrary>,
}

impl<'a> Joined<'a> {
    /// Join `sources`, labelled by `keys`. `cell_ids` are the IDs of all their cells in order;
    /// `None` takes the sources' own, made unique as [`ConcatOptions::on_duplicate_ids`] says.
    ///
    /// # Errors
    /// Those of [`concat`] for the tables and the layers.
    pub fn new(
        mut sources: Vec<Source<'a>>,
        keys: &[String],
        cell_ids: Option<Vec<String>>,
        options: &ConcatOptions,
    ) -> Result<Self, CytoplexError> {
        // First: it names each cell's library in the cell tables.
        let images = join_images(&mut sources, keys, &options.label)?;
        let feature_ids = sources
            .iter()
            .map(|source| string_ids(&source.features, TableAxis::Features))
            .collect::<Result<Vec<_>, CytoplexError>>()?;
        let merged = join_ids(&feature_ids, options.join);
        let rows: Vec<Vec<Option<u64>>> = feature_ids
            .iter()
            .map(|ids| source_rows(&merged, ids))
            .collect();
        let tables = source_tables(&sources, TableAxis::Features);
        let (features, feature_ordered) = merge_feature_table(&tables, &merged, &rows)?;
        let (cells, cell_ordered) = join_cells(&sources, keys, cell_ids, options)?;
        let specs = layer_specs(&sources, options)?;
        let maps = feature_ids
            .iter()
            .zip(merged_positions(&merged, &feature_ids))
            .map(|(ids, positions)| FeatureMap::new(positions, ids.len(), merged.len()))
            .collect();
        let on = |axis, names: Vec<String>| names.into_iter().map(move |name| (axis, name));
        Ok(Self {
            maps,
            features,
            specs,
            cells,
            ordered: on(TableAxis::Features, feature_ordered)
                .chain(on(TableAxis::Cells, cell_ordered))
                .collect(),
            sources,
            images,
        })
    }

    /// Stream every source's cells into `writer`, made for [`Joined::features`] and
    /// [`Joined::specs`], and finish it.
    ///
    /// # Errors
    /// Those of the sources' readers and of the writer.
    pub fn write(mut self, mut writer: StoreWriter) -> Result<(), CytoplexError> {
        for (axis, column) in &self.ordered {
            writer.mark_ordered(*axis, column);
        }
        // Equal in every source, yet over the cells of one: `aggregate()` leaves them out.
        for column in self.features.columns() {
            let name = column.name().as_str();
            if (self.sources.iter())
                .any(|source| source.from_cells.iter().any(|marked| marked == name))
            {
                writer.mark_from_cells(name);
            }
        }
        if let Some(layer) = shared_default_layer(&self.sources)
            && self.specs.iter().any(|spec| spec.name == layer)
        {
            writer.set_default_layer(layer)?;
        }
        for (source, map) in self.sources.iter_mut().zip(&self.maps) {
            write_source(&mut writer, source, map, &self.specs)?;
            source.layers.clear(); // Closes its files.
        }
        finish_with_images(writer, &self.cells, self.images, &self.sources)
    }
}

/// Finish `writer` with the images of `sources`, if there are any.
///
/// # Errors
/// Those of [`StoreWriter::finish`]; `CP-E127` if a store was replaced while they were read.
pub(crate) fn finish_with_images(
    mut writer: StoreWriter,
    cells: &DataFrame,
    images: Vec<ImageLibrary>,
    sources: &[Source<'_>],
) -> Result<(), CytoplexError> {
    if images.is_empty() {
        return writer.finish(cells, None);
    }
    writer.add_images(images);
    writer.finish_checked(cells, None, &|| {
        (sources
            .iter()
            .filter_map(|source| source.images_from.as_ref()))
        .try_for_each(AtlasSource::check_scanned)
    })
}

/// The `axis` table of every source, with its ordered columns.
fn source_tables<'s>(sources: &'s [Source<'_>], axis: TableAxis) -> Vec<SourceTable<'s>> {
    sources
        .iter()
        .map(|source| SourceTable {
            frame: match axis {
                TableAxis::Cells => &source.cells,
                TableAxis::Features => &source.features,
            },
            ordered: source
                .ordered
                .iter()
                .filter(|(column_axis, _)| *column_axis == axis)
                .map(|(_, name)| name.clone())
                .collect(),
        })
        .collect()
}

/// The combined cell table, checked, and its ordered columns; `cell_ids` as in [`Joined::new`].
///
/// # Errors
/// `CP-E101` for repeated IDs, `CP-E112` for a column without a common dtype.
pub(crate) fn join_cells(
    sources: &[Source<'_>],
    keys: &[String],
    cell_ids: Option<Vec<String>>,
    options: &ConcatOptions,
) -> Result<(DataFrame, Vec<String>), CytoplexError> {
    let tables = source_tables(sources, TableAxis::Cells);
    let (mut cells, ordered) = concat_cell_tables(&tables, options.join, &options.label, keys)?;
    if let Some(ids) = cell_ids {
        let ids = Series::new(TableAxis::Cells.id_column().into(), ids);
        cells
            .replace_column(0, ids.into_column())
            .map_err(|error| CytoplexError::StoreIo {
                operation: "combine tables".to_owned(),
                path: "concat".to_owned(),
                detail: error.to_string(),
            })?;
    } else if options.on_duplicate_ids == OnDuplicateIds::Suffix {
        suffix_ids(&mut cells, TableAxis::Cells)?;
    }
    // Fail early (before reading any matrix): the feature table is checked by the writer.
    check_table(TableAxis::Cells, &cells, PlainStrings::Allowed)?;
    Ok((cells, ordered))
}

/// The sources as stores with modalities, each with the names of those, or `None` if none of
/// them has any.
///
/// # Errors
/// `CP-E131` for one with modalities among sources with one matrix; those of
/// [`AtlasSource::schema`].
fn stores_with_modalities(opened: &[Opened]) -> Result<Option<Vec<JointSource>>, CytoplexError> {
    let mut stores = Vec::new();
    let mut refused = None;
    for source in opened {
        let Opened::Store(source) = source else {
            continue;
        };
        let schema = source.schema()?;
        if schema.modalities.is_empty() {
            continue;
        }
        if refused.is_none() {
            refused = Some(schema.check_one_matrix(&source.path().display().to_string()));
        }
        stores.push(JointSource {
            source: source.clone(),
            modalities: schema.modality_names(),
        });
    }
    match refused {
        Some(refused) if stores.len() < opened.len() => refused.map(|()| None),
        Some(_) => Ok(Some(stores)),
        None => Ok(None),
    }
}

/// The default layer every source records, or `None` if one records none or another.
fn shared_default_layer<'a>(sources: &'a [Source<'_>]) -> Option<&'a str> {
    let (first, rest) = sources.split_first()?;
    let layer = first.default_layer.as_deref()?;
    rest.iter()
        .all(|source| source.default_layer.as_deref() == Some(layer))
        .then_some(layer)
}

/// The label of each source: `keys`, or the source names.
fn source_keys(sources: &[PathBuf], keys: Option<&[String]>) -> Result<Vec<String>, CytoplexError> {
    if sources.is_empty() {
        return Err(CytoplexError::InvalidParameter {
            parameter: "sources".to_owned(),
            value: "[]".to_owned(),
            accepted: "at least one store or input file".to_owned(),
        });
    }
    let keys: Vec<String> = match keys {
        Some(keys) if keys.len() != sources.len() => {
            return Err(CytoplexError::InvalidParameter {
                parameter: "keys".to_owned(),
                value: format!("{} keys", keys.len()),
                accepted: format!("one key per source ({})", sources.len()),
            });
        }
        Some(keys) => keys.to_vec(),
        None => sources.iter().map(|source| source_name(source)).collect(),
    };
    let mut seen = HashSet::new();
    if let Some(repeated) = keys.iter().find(|key| !seen.insert(key.as_str())) {
        return Err(CytoplexError::InvalidParameter {
            parameter: "keys".to_owned(),
            value: format!("'{repeated}' (twice)"),
            accepted:
                "a different key for every source; pass keys=[...] when sources share a file name"
                    .to_owned(),
        });
    }
    Ok(keys)
}

/// A source's file or directory name without a known extension.
fn source_name(source: &Path) -> String {
    let name = source
        .file_name()
        .map(|name| name.to_string_lossy().into_owned())
        .unwrap_or_else(|| source.display().to_string());
    let lower = name.to_lowercase();
    for extension in [".h5ad", ".mtx.gz", ".mtx", ".h5", ".cpx", ".zarr"] {
        if lower.ends_with(extension) && lower.len() > extension.len() {
            return name[..name.len() - extension.len()].to_owned();
        }
    }
    name
}

/// `CP-E118` if `target` is one of the sources, lies inside one or holds one. Of a modality, the
/// store that lists it counts as the source.
pub(crate) fn check_target(sources: &[PathBuf], target: &Path) -> Result<(), CytoplexError> {
    let parent = match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let (Ok(parent), Some(name)) = (parent.canonicalize(), target.file_name()) else {
        return Ok(()); // A missing parent is reported by `StoreWriter::create`.
    };
    let target = parent.join(name);
    // The target itself, if it exists (a symlink resolves to what it replaces).
    let target = canonical_store_path(&target).unwrap_or(target);
    for source in sources {
        let held = protected_paths(source);
        if let Some(source) =
            (held.iter()).find(|held| target.starts_with(held) || held.starts_with(&target))
        {
            return Err(CytoplexError::StoreExists {
                path: target.display().to_string(),
                problem: format!(
                    "it is the source '{}', lies inside it or holds it",
                    source.display()
                ),
            });
        }
    }
    Ok(())
}

/// Open a source: a cytoplex store or an importer input.
fn open(source: &Path) -> Result<Opened, CytoplexError> {
    let is_store = match StorePlace::of(source) {
        // Damaged ones too, so the error is about the store. Another Zarr folder, such as an
        // AnnData's, has a zarr.json as well.
        StorePlace::Folder(folder) => {
            is_cytoplex_store(&folder) || folder.join("schema.json").is_file()
        }
        StorePlace::File(file, _) => is_store_file(&file),
    };
    if is_store {
        return AtlasSource::scan_store(source).map(Opened::Store);
    }
    Ok(match input_kind(source)? {
        InputKind::H5mu => return Err(not_one_matrix(&source.display().to_string())),
        kind @ (InputKind::H5ad | InputKind::AnndataZarr | InputKind::TenxH5) => {
            Opened::H5(InputFile::open(source)?, kind)
        }
        InputKind::Mtx => Opened::Mtx(MtxFiles::find(source)?),
    })
}

/// Read a source's tables and open its layers.
fn read_source<'a>(
    opened: &'a Opened,
    options: &ConcatOptions,
) -> Result<Source<'a>, CytoplexError> {
    let convert = &options.convert;
    let budget = convert.memory_budget_bytes;
    let block_rows = convert.tiling.cell_block_size;
    let import = match opened {
        Opened::Store(store) => return read_store(store),
        Opened::H5(file, InputKind::H5ad | InputKind::AnndataZarr) => read_h5ad(
            file,
            convert.layer.as_deref(),
            convert.raw_layer.as_deref(),
            IdSource::ColumnOrIndex,
            budget,
            block_rows,
        )?,
        Opened::H5(file, _) => read_10x(file, convert.main_layer())?,
        Opened::Mtx(files) => read_mtx(files, convert.main_layer(), budget, block_rows)?,
    };
    let Import {
        mut cells,
        mut features,
        ordered,
        layers,
        default_layer,
        images,
        ..
    } = import;
    if options.on_duplicate_ids == OnDuplicateIds::Suffix {
        suffix_ids(&mut cells, TableAxis::Cells)?;
        suffix_ids(&mut features, TableAxis::Features)?;
    }
    add_symbols(&mut features, convert.symbol.as_deref())?;
    Ok(Source {
        cells,
        features,
        ordered,
        from_cells: Vec::new(),
        default_layer,
        layers,
        images,
        images_from: None,
        step: block_rows.max(1),
    })
}

/// A cytoplex store as a source: its tables, and its layers, which are opened when they are read.
pub(crate) fn read_store<'a>(source: &AtlasSource) -> Result<Source<'a>, CytoplexError> {
    let schema = read_schema(source.path())?;
    let cells = source.table(TableAxis::Cells)?;
    let features = source.table(TableAxis::Features)?;
    let layers = schema
        .layers
        .iter()
        .map(|layer| ImportLayer {
            name: layer.name.clone(),
            source: Box::new(StoreRows {
                source: source.clone(),
                name: layer.name.clone(),
                grid: schema.grid,
                dtype: layer.dtype,
                reader: None,
            }),
        })
        .collect();
    Ok(Source {
        cells,
        features,
        ordered: schema.ordered,
        from_cells: schema.from_cells,
        default_layer: schema.default_layer,
        layers,
        images: source.image_libraries()?,
        images_from: Some(source.clone()),
        step: schema.grid.cell_block_size().max(1),
    })
}

/// The `String` IDs of a table (its first column, checked by its reader).
pub(crate) fn string_ids(frame: &DataFrame, axis: TableAxis) -> Result<Vec<String>, CytoplexError> {
    check_table(axis, frame, PlainStrings::Allowed)?;
    let column = frame
        .columns()
        .first()
        .and_then(|column| column.str().ok())
        .ok_or_else(|| CytoplexError::InvalidTableColumn {
            axis: axis.as_str().to_owned(),
            column: axis.id_column().to_owned(),
            problem: "is missing or not String".to_owned(),
            accepted: "a String ID column first".to_owned(),
        })?;
    Ok(column.iter().flatten().map(str::to_owned).collect())
}

/// For each source, the combined position of each of its features (`None` if dropped).
fn merged_positions(merged: &[String], sources: &[Vec<String>]) -> Vec<Vec<Option<u32>>> {
    let positions: std::collections::HashMap<&str, u32> = merged
        .iter()
        .enumerate()
        .map(|(position, id)| (id.as_str(), position as u32))
        .collect();
    sources
        .iter()
        .map(|ids| {
            ids.iter()
                .map(|id| positions.get(id.as_str()).copied())
                .collect()
        })
        .collect()
}

/// The combined store's layers: in every source (`"inner"`) or any (`"outer"`), in
/// the first source's order then order of appearance; `float32` if any source stores
/// it as `float32`.
fn layer_specs(
    sources: &[Source<'_>],
    options: &ConcatOptions,
) -> Result<Vec<LayerSpec>, CytoplexError> {
    let mut specs: Vec<LayerSpec> = Vec::new();
    for source in sources {
        for layer in &source.layers {
            let dtype = layer.source.dtype();
            match specs.iter_mut().find(|spec| spec.name == layer.name) {
                Some(spec) => {
                    if dtype == ValueDtype::F32 {
                        spec.dtype = ValueDtype::F32;
                    }
                }
                None => specs.push(LayerSpec {
                    name: layer.name.clone(),
                    dtype,
                    options: options.convert.layer_options,
                }),
            }
        }
    }
    let any_layer = !specs.is_empty();
    if options.join == Join::Inner {
        specs.retain(|spec| {
            sources
                .iter()
                .all(|source| source.layers.iter().any(|layer| layer.name == spec.name))
        });
    }
    // Sources with matrices but no layer name in common would give a store without
    // any matrix: refuse instead of dropping every value silently.
    if any_layer && specs.is_empty() {
        return Err(CytoplexError::InvalidParameter {
            parameter: "sources".to_owned(),
            value: "no layer name in every source".to_owned(),
            accepted: format!(
                "sources sharing at least one layer name; pass layer=... so an input's main matrix gets a store's layer name (now '{}'), or join='outer'",
                options.convert.main_layer()
            ),
        });
    }
    Ok(specs)
}

/// Stream one source's cells into the writer, one step of rows at a time.
fn write_source(
    writer: &mut StoreWriter,
    source: &mut Source<'_>,
    map: &FeatureMap,
    specs: &[LayerSpec],
) -> Result<(), CytoplexError> {
    let n_cells = source.cells.height() as u64;
    if specs.is_empty() {
        return Ok(());
    }
    let mut start = 0;
    while start < n_cells {
        let end = (start + source.step).min(n_cells);
        let mut blocks = Vec::with_capacity(specs.len());
        for spec in specs {
            let block = match source
                .layers
                .iter_mut()
                .find(|layer| layer.name == spec.name)
            {
                Some(layer) => map.apply(&layer.source.read_rows(start, end)?, spec.dtype)?,
                None => empty_block(end - start, map.n_out, spec.dtype),
            };
            blocks.push(block);
        }
        writer.push(&blocks)?;
        start = end;
    }
    Ok(())
}

/// A source's features onto the combined feature axis.
struct FeatureMap {
    /// Combined position of each source feature, `None` if the join drops it.
    positions: Vec<Option<u32>>,
    /// Whether kept features keep their order (no per-row sort needed).
    monotone: bool,
    /// Whether the map is the identity (blocks pass through).
    identity: bool,
    n_out: u64,
}

impl FeatureMap {
    fn new(positions: Vec<Option<u32>>, n_source: usize, n_out: usize) -> Self {
        let kept: Vec<u32> = positions.iter().flatten().copied().collect();
        let monotone = kept.windows(2).all(|pair| pair[0] < pair[1]);
        let identity = n_source == n_out
            && positions
                .iter()
                .enumerate()
                .all(|(feature, position)| *position == Some(feature as u32));
        Self {
            positions,
            monotone,
            identity,
            n_out: n_out as u64,
        }
    }

    /// `block` over the source's features as a block over the combined features, values in
    /// `dtype` (`uint32` to `float32` is the only conversion).
    fn apply(&self, block: &CellBlock, dtype: ValueDtype) -> Result<CellBlock, CytoplexError> {
        if self.identity && block.dtype() == dtype {
            return Ok(block.clone());
        }
        match (block.data(), dtype) {
            (CellValues::U32(values), ValueDtype::U32) => {
                let (indptr, indices, data) = self.remap(block, |entry| values[entry]);
                checked_block(indptr, indices, CellData::U32(data), self.n_out)
            }
            (CellValues::U32(values), ValueDtype::F32) => {
                let (indptr, indices, data) = self.remap(block, |entry| values[entry] as f32);
                checked_block(indptr, indices, CellData::F32(data), self.n_out)
            }
            (CellValues::F32(values), _) => {
                let (indptr, indices, data) = self.remap(block, |entry| values[entry]);
                checked_block(indptr, indices, CellData::F32(data), self.n_out)
            }
        }
    }

    /// The entries of every row on combined positions, increasing within each row.
    fn remap<T: bytemuck::Pod>(
        &self,
        block: &CellBlock,
        value: impl Fn(usize) -> T,
    ) -> (AlignedBuffer<u64>, AlignedBuffer<u32>, AlignedBuffer<T>) {
        let source_indptr = block.indptr();
        let source_indices = block.indices();
        let mut indptr = AlignedBuffer::with_capacity(source_indptr.len());
        let mut indices = AlignedBuffer::with_capacity(source_indices.len());
        let mut data = AlignedBuffer::with_capacity(source_indices.len());
        let mut row_entries: Vec<(u32, T)> = Vec::new();
        indptr.push(0);
        for row in source_indptr.windows(2) {
            let (start, end) = (row[0] as usize, row[1] as usize);
            row_entries.clear();
            for (entry, feature) in source_indices.iter().enumerate().take(end).skip(start) {
                if let Some(Some(position)) = self.positions.get(*feature as usize) {
                    row_entries.push((*position, value(entry)));
                }
            }
            if !self.monotone {
                row_entries.sort_unstable_by_key(|entry| entry.0);
            }
            for (position, value) in &row_entries {
                indices.push(*position);
                data.push(*value);
            }
            indptr.push(indices.len() as u64);
        }
        (indptr, indices, data)
    }
}

/// A block from buffers, checked (`CP-E117` would be a bug here).
fn checked_block(
    indptr: AlignedBuffer<u64>,
    indices: AlignedBuffer<u32>,
    data: CellData,
    n_features: u64,
) -> Result<CellBlock, CytoplexError> {
    CellBlock::from_parts(
        CellBlockParts {
            indptr,
            indices,
            data,
        },
        n_features,
    )
}

/// A block of `n_rows` rows without entries.
fn empty_block(n_rows: u64, n_features: u64, dtype: ValueDtype) -> CellBlock {
    let indptr = AlignedBuffer::from(&vec![0_u64; n_rows as usize + 1][..]);
    CellBlock::new(
        indptr,
        AlignedBuffer::new(),
        CellData::new(dtype),
        n_features,
    )
}

/// One layer of a cytoplex store, read by rows. It is opened at the first read, so that many
/// sources do not hold more files open than the system allows.
struct StoreRows {
    source: AtlasSource,
    name: String,
    grid: TileGrid,
    dtype: ValueDtype,
    reader: Option<LayerReader<StoreStorage>>,
}

impl RowSource for StoreRows {
    fn dtype(&self) -> ValueDtype {
        self.dtype
    }

    fn read_rows(&mut self, start: u64, end: u64) -> Result<CellBlock, CytoplexError> {
        let cells = AxisSelection::Range(start..end);
        let reader = match &mut self.reader {
            Some(reader) => reader,
            closed => closed.insert(self.source.layer_reader(&self.name, self.grid)?),
        };
        let mut blocks = reader
            .cell_blocks(&cells, &AxisSelection::All, NonZeroUsize::MIN)?
            .map(|selected| selected.map(|selected| selected.block))
            .collect::<Result<Vec<_>, CytoplexError>>()?;
        // `concat` reads one store cell block per call.
        if blocks.len() == 1
            && let Some(block) = blocks.pop()
        {
            return Ok(block);
        }
        let n_features = self.grid.n_features();
        let mut indptr = AlignedBuffer::from(&[0_u64][..]);
        let mut indices = AlignedBuffer::new();
        let mut data = CellData::new(self.dtype);
        for block in &blocks {
            let offset = indices.len() as u64;
            for pointer in &block.indptr()[1..] {
                indptr.push(offset + pointer);
            }
            indices.extend_from_slice(block.indices());
            match (&mut data, block.data()) {
                (CellData::F32(out), CellValues::F32(values)) => out.extend_from_slice(values),
                (CellData::U32(out), CellValues::U32(values)) => out.extend_from_slice(values),
                _ => {}
            }
        }
        checked_block(indptr, indices, data, n_features)
    }
}
