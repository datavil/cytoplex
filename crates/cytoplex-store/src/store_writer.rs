//! Write a whole store from a stream of `CellBlock`s, atomically (format.md §10).
//!
//! Does: [`StoreWriter::create`] checks the feature table, tiling and layers and opens a
//! temporary directory next to the target; [`StoreWriter::push`] takes one CellBlock per
//! layer, the same rows in each, and writes the cell blocks they complete;
//! [`StoreWriter::finish`] writes the rest in the order of format.md §10.2 (array
//! metadata and `tile_offsets`, group `zarr.json`s, the tables, `provenance.json`,
//! `schema.json`, the root `zarr.json` last), fsyncs, and renames the directory to the
//! target. A failed or dropped writer deletes its temporary directory, so the target is
//! never a half store (format.md §10.1).
//! Embeddings and graphs given with [`StoreWriter::add_embedding`] and
//! [`StoreWriter::add_graph`] are held whole and written by `finish` (format.md §6, §7;
//! task 5.11), tissue images given with [`StoreWriter::add_images`] are copied by it (§6.1), and [`StoreWriter::set_plan`] records the plan JSON that wrote the store
//! in `provenance.json` (§9).
//! [`StoreWriter::modality`] starts a modality of the store (format.md §2.2), written by a
//! writer of its own into the same temporary directory; the store's `finish` checks every
//! modality against the root and renames the whole tree once.
//! [`StoreWriter::copy_modality`] copies one from another store instead, byte for byte.
//! [`StoreWriter::set_seeds`] and [`StoreWriter::set_run`] add the seeds, start time and
//! node timings (task 8.5).
//! [`StoreWriter::create_as`] writes one file instead of a folder (§14).
//! Does not: stream the
//! cell table, embeddings or graphs (given whole, the buffered path of §10.2).
//!
//! Memory: per layer, fewer than `C` buffered rows, fewer than `S` unwritten entries and
//! 8 bytes per tile between calls; during a push, a copy of the pushed rows and one
//! `indptr` shard (see `layer_stream`). The feature table is held until `finish`.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use cytoplex_core::{Axis, LayerSchema, Lineage, ModalityEntry};
use cytoplex_error::CytoplexError;
use polars::prelude::{DataFrame, PolarsError};
use rayon::prelude::*;
use zarrs::storage::{StoreKey, WritableStorageTraits};

use crate::atomic_dir::AtomicDir;
use crate::cell_block::{CellBlock, CellValues};
use crate::commit_check::{CommitCheck, proceed};
use crate::copy_files::copy_files;
use crate::embedding_io::{Embedding, write_embedding};
use crate::graph_io::{Graph, write_graph};
use crate::image_io::{ImageLibrary, write_images};
use crate::import_members::StoredMember;
use crate::layer_open::{LAYER_KIND, ValueDtype};
use crate::layer_stream::LayerStream;
use crate::modalities::{MODALITIES, MODALITY_KIND, join_ids, match_rows, modality_path};
use crate::names::validate_member_name;
use crate::store_json::{ImportSource, StoreMembers, atlas_schema, provenance_json};
use crate::store_layout::StoreLayout;
use crate::store_schema::read_atlas_schema_of;
use crate::store_storage::StoreStorage;
use crate::store_version::{FORMAT_VERSION, FORMAT_VERSION_0_4, check_format_version};
use crate::table_axis::TableAxis;
use crate::table_check::{PlainStrings, check_table};
use crate::table_columns::{ColumnDtype, ColumnSchema};
use crate::table_io::{read_ids_of, write_table_columns};
use crate::tiling::{TileGrid, Tiling};
use crate::write_options::LayerWriteOptions;
use crate::zarr_arrays::{store_group, store_io};

/// Bytes of files that [`StoreWriter::copy_modality`] holds at a time: little beside what any
/// run takes, so a memory limit does not count them.
const COPY_BATCH_BYTES: u64 = 4 << 20;

/// A layer to write: its name, value dtype and chunking (format.md §4.2, §4.4).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LayerSpec {
    /// Layer name (format.md §2.1).
    pub name: String,
    /// Value dtype of the layer; every block pushed for it must have it.
    pub dtype: ValueDtype,
    /// `K`, `S` and the zstd level of its arrays.
    pub options: LayerWriteOptions,
}

/// One layer's stream, by value dtype.
enum LayerState {
    F32(LayerStream<f32>),
    U32(LayerStream<u32>),
}

/// A store being written from a stream of CellBlocks (format.md §10).
///
/// Nothing exists at the target until [`StoreWriter::finish`] succeeds. Dropping the
/// writer, or any error, deletes its temporary directory. A process killed midway leaves
/// the target absent and a `.<name>.cpx-tmp-<random>` directory, deleted by the next
/// write to the same target.
pub struct StoreWriter {
    /// The temporary directory of the whole tree, shared with the modalities' writers.
    dir: Arc<AtomicDir>,
    /// Where this writer writes, for errors: `dir`, or a modality's place in it.
    path: PathBuf,
    /// Whether this writes a modality, which the store's own writer renames.
    is_modality: bool,
    /// The modalities started, in order (format.md §2.2).
    modalities: Vec<String>,
    storage: Arc<StoreStorage>,
    tiling: Tiling,
    features: DataFrame,
    names: Vec<String>,
    dtypes: Vec<ValueDtype>,
    layers: Vec<LayerState>,
    n_cells: u64,
    started_at: SystemTime,
    /// Enum columns to record as ordered in `schema.json` (format.md §8).
    ordered: Vec<(TableAxis, String)>,
    /// Lineage to record for derived columns in `schema.json` (format.md §8).
    lineage: Vec<(TableAxis, String, Lineage)>,
    /// Feature columns to record as computed from the cells in `schema.json` (format.md
    /// §8).
    from_cells: Vec<String>,
    /// The default layer to record in `schema.json` (format.md §8).
    default_layer: Option<String>,
    /// Embeddings and graphs to write at the end (format.md §6, §7).
    embeddings: Vec<Embedding>,
    graphs: Vec<Graph>,
    /// Tissue images to copy at the end (format.md §6.1).
    images: Vec<ImageLibrary>,
    /// The plan JSON that wrote the store, for `provenance.json` (§9).
    plan: Option<serde_json::Value>,
    /// Plan node ID to seed, for `provenance.json` (§9).
    seeds: BTreeMap<u64, u64>,
    /// Plan node ID to seconds, for `provenance.json`'s `run` (§9).
    timings: BTreeMap<u64, f64>,
    /// The device the run computed on, for `provenance.json` (§9, task 9.1).
    device: String,
    /// The device asked for, the devices found and each plan node's placement, for
    /// `provenance.json`'s `devices` (§9, task 9.9); `None` for an import.
    devices: Option<serde_json::Value>,
    /// Set when a write failed: the arrays are then incomplete, so later calls fail.
    failed: bool,
}

impl StoreWriter {
    /// Check the inputs and start writing a store to `target` (format.md §10.1 step 1).
    ///
    /// `features` is the feature table (format.md §5); its rows fix the feature axis of
    /// every layer before the first block (§10.2). `layers` lists the layers in the order
    /// [`StoreWriter::push`] takes their blocks; it may be empty. `tiling` is the store's
    /// tile sizes (§4.1). With `overwrite`, an existing cytoplex store at `target` is
    /// replaced once the new one is complete; anything else at `target` is never
    /// replaced. The feature table is cloned (Polars shares its buffers; no data copy).
    ///
    /// # Errors
    /// - `CP-E111`, `CP-E112` or `CP-E101` if `features` breaks format.md §5.
    /// - `CP-E104` or `CP-E105` if `tiling` or a layer's options are out of range, or
    ///   `features` has more than `2^32 - 1` rows.
    /// - `CP-E102` for a bad layer name, `CP-E103` for two layers whose names differ
    ///   only in case.
    /// - `CP-E118` if `target` exists and may not be replaced.
    /// - `CP-E110` if the file system fails.
    pub fn create(
        target: &Path,
        features: &DataFrame,
        layers: &[LayerSpec],
        tiling: Tiling,
        overwrite: bool,
    ) -> Result<Self, CytoplexError> {
        let layout = StoreLayout::Folder;
        Self::create_as(layout, target, features, layers, tiling, overwrite)
    }

    /// [`StoreWriter::create`] for a store in the form `layout`: a folder, or one file, which
    /// is written directly and holds the same files with the same bytes (format.md §14).
    ///
    /// # Errors
    /// Those of [`StoreWriter::create`].
    pub fn create_as(
        layout: StoreLayout,
        target: &Path,
        features: &DataFrame,
        layers: &[LayerSpec],
        tiling: Tiling,
        overwrite: bool,
    ) -> Result<Self, CytoplexError> {
        check_inputs(features, layers, tiling)?;
        let (dir, storage) = AtomicDir::create(target, overwrite, layout)?;
        let path = dir.path().to_path_buf();
        Self::start(
            Arc::new(dir),
            path,
            storage,
            false,
            features,
            layers,
            tiling,
        )
    }

    /// Start writing to `storage`, at `path` in the temporary store `dir`; the inputs are
    /// checked.
    fn start(
        dir: Arc<AtomicDir>,
        path: PathBuf,
        storage: StoreStorage,
        is_modality: bool,
        features: &DataFrame,
        layers: &[LayerSpec],
        tiling: Tiling,
    ) -> Result<Self, CytoplexError> {
        let started_at = SystemTime::now();
        let n_features = features.height() as u64;
        let streams = layers
            .iter()
            .zip(storage.for_layers(layers.len())?)
            .map(|(layer, storage)| {
                Ok(match layer.dtype {
                    ValueDtype::F32 => LayerState::F32(LayerStream::new(
                        storage,
                        &layer.name,
                        n_features,
                        tiling,
                        layer.options,
                    )?),
                    ValueDtype::U32 => LayerState::U32(LayerStream::new(
                        storage,
                        &layer.name,
                        n_features,
                        tiling,
                        layer.options,
                    )?),
                })
            })
            .collect::<Result<Vec<_>, CytoplexError>>()?;
        Ok(Self {
            dir,
            path,
            is_modality,
            modalities: Vec::new(),
            storage: Arc::new(storage),
            tiling,
            features: features.clone(),
            names: layers.iter().map(|layer| layer.name.clone()).collect(),
            dtypes: layers.iter().map(|layer| layer.dtype).collect(),
            layers: streams,
            n_cells: 0,
            started_at,
            ordered: Vec::new(),
            lineage: Vec::new(),
            from_cells: Vec::new(),
            default_layer: None,
            embeddings: Vec::new(),
            graphs: Vec::new(),
            images: Vec::new(),
            plan: None,
            seeds: BTreeMap::new(),
            timings: BTreeMap::new(),
            device: "cpu".to_owned(),
            devices: None,
            failed: false,
        })
    }

    /// Start the modality `name` of this store (format.md §2.2): the writer returned takes
    /// its rows and members and is finished like any other, before this one. It writes to
    /// `modalities/<name>/` of this writer's temporary directory, so nothing exists at the
    /// target until this writer's `finish` renames the whole tree.
    ///
    /// This writer is then the store's joint level: it has no features and no layers, and
    /// the cell table given to its `finish` holds every cell of every modality (see
    /// [`StoreWriter::joint_cell_ids`]). The modality uses this store's cell block size and
    /// its own `feature_block_size`. `schema.json` lists the modalities in the order started.
    ///
    /// # Errors
    /// - `CP-E104` if this writer has features or layers, or writes a modality itself;
    ///   `CP-E102` or `CP-E103` for a bad or repeated modality name.
    /// - Those of [`StoreWriter::create`] for `features`, `layers` and the tile size.
    pub fn modality(
        &mut self,
        name: &str,
        features: &DataFrame,
        layers: &[LayerSpec],
        feature_block_size: u64,
    ) -> Result<Self, CytoplexError> {
        self.check_new_modality(name)?;
        let tiling = Tiling {
            cell_block_size: self.tiling.cell_block_size,
            feature_block_size,
        };
        check_inputs(features, layers, tiling)?;
        let path = modality_path(&self.path, name);
        let storage = self.storage.modality(name)?;
        // Listed from here on, so a modality that is never finished fails `finish`.
        self.modalities.push(name.to_owned());
        let dir = Arc::clone(&self.dir);
        Self::start(dir, path, storage, true, features, layers, tiling)
    }

    /// Add the modality `name` as a copy of the store at `source`, a modality of another store,
    /// every file with the same bytes (issue 56). Holds at most about 4 MiB of files at a
    /// time. `check` runs now and then and stops the copy with its error.
    ///
    /// The caller checks that `source` is still the store it means once this returns.
    ///
    /// # Errors
    /// - Those of [`StoreWriter::modality`] for the name and this writer.
    /// - `CP-E115`, `CP-E116` or `CP-E122` if `source` is no store of a supported version,
    ///   `CP-E131` if it has modalities itself.
    /// - `CP-E104` if it has another `format_version` or cell block size than this store.
    /// - `CP-E110` if a file cannot be read or written; that of `check`. The writer is then
    ///   unusable.
    pub fn copy_modality(
        &mut self,
        name: &str,
        source: &Path,
        check: CommitCheck<'_>,
    ) -> Result<(), CytoplexError> {
        self.check_new_modality(name)?;
        let from = StoreStorage::open(source)?;
        let version = check_format_version(&from, &source.display().to_string())?;
        let schema = read_atlas_schema_of(&from, source)?;
        schema.check_one_matrix(&source.display().to_string())?;
        let cell_block_size = schema.tiling.cell_block_size;
        let current = [FORMAT_VERSION, FORMAT_VERSION_0_4].contains(&version.as_str());
        if !current || cell_block_size != self.tiling.cell_block_size {
            return Err(CytoplexError::InvalidParameter {
                parameter: format!("modality '{name}'"),
                value: format!(
                    "a store of format_version {version} with {cell_block_size} cells per block"
                ),
                accepted: format!(
                    "a copy only of what this store has too: format_version {FORMAT_VERSION} \
                     or {FORMAT_VERSION_0_4} and \
                     {} cells per block",
                    self.tiling.cell_block_size
                ),
            });
        }
        let files = from.files()?;
        let path = modality_path(&self.path, name);
        let to = self.storage.modality(name)?;
        self.modalities.push(name.to_owned());
        let copied = copy_files(
            (&from, source),
            &files,
            (&to, &path),
            COPY_BATCH_BYTES,
            check,
        );
        // Its root `zarr.json` is there already: only this says that files are missing.
        self.failed |= copied.is_err();
        copied
    }

    /// Check that this writer can start a modality `name`.
    fn check_new_modality(&self, name: &str) -> Result<(), CytoplexError> {
        self.check_usable()?;
        if self.is_modality || self.features.height() != 0 || !self.names.is_empty() {
            return Err(CytoplexError::InvalidParameter {
                parameter: format!("modality '{name}'"),
                value: if self.is_modality {
                    "a modality of a modality".to_owned()
                } else {
                    format!(
                        "a modality of a store with {} features and {} layers",
                        self.features.height(),
                        self.names.len()
                    )
                },
                accepted: "a modality of a store with no features and no layers of its own \
                           (format.md section 2.2)"
                    .to_owned(),
            });
        }
        validate_member_name(MODALITY_KIND, name)?;
        if let Some(existing) = self
            .modalities
            .iter()
            .find(|earlier| earlier.eq_ignore_ascii_case(name))
        {
            return Err(CytoplexError::MemberExists {
                kind: MODALITY_KIND.to_owned(),
                name: name.to_owned(),
                existing: existing.clone(),
            });
        }
        Ok(())
    }

    /// The cell IDs of this store's modalities in the order of its cell table (format.md
    /// §2.2): the first modality's cells, then the cells each later one adds. Call it once
    /// they are all finished; the cell table may also have another order or more cells.
    ///
    /// # Errors
    /// `CP-E110` if a modality is not finished or cannot be read.
    pub fn joint_cell_ids(&self) -> Result<Vec<String>, CytoplexError> {
        let ids = self
            .modalities
            .iter()
            .map(|name| self.modality_cell_ids(name));
        Ok(join_ids(ids.collect::<Result<_, _>>()?))
    }

    /// The cell IDs of the finished modality `name`.
    fn modality_cell_ids(&self, name: &str) -> Result<Vec<String>, CytoplexError> {
        let path = modality_path(&self.path, name);
        // Its `finish` writes the root `zarr.json` last (format.md §3).
        let storage = self.storage.modality(name)?;
        if !storage.has("zarr.json") {
            return Err(store_io(
                "finish",
                &self.path.display().to_string(),
                format!("its modality '{name}' was not finished"),
            ));
        }
        let n_cells = read_atlas_schema_of(&storage, &path)?.n_cells;
        read_ids_of(&storage, &path, TableAxis::Cells, n_cells)
    }

    /// The `modalities` of `schema.json` for a store with the cell table `cells`, one
    /// modality's IDs in memory at a time.
    fn modality_entries(&self, cells: &DataFrame) -> Result<Vec<ModalityEntry>, CytoplexError> {
        if self.modalities.is_empty() {
            return Ok(Vec::new());
        }
        let root = string_ids(cells)?;
        self.modalities
            .iter()
            .map(|name| {
                let ids = self.modality_cell_ids(name)?;
                match_rows(&root, &ids, |cell| CytoplexError::InvalidTableColumn {
                    axis: TableAxis::Cells.as_str().to_owned(),
                    column: TableAxis::Cells.id_column().to_owned(),
                    problem: format!("lacks the cell '{cell}' of modality '{name}'"),
                    accepted: "give the store every cell of every modality (format.md \
                               section 2.2)"
                        .to_owned(),
                })?;
                Ok(ModalityEntry {
                    name: name.clone(),
                    same_cells: ids == root,
                })
            })
            .collect()
    }

    /// Whether one of the finished modalities holds tissue images.
    fn modality_has_images(&self) -> Result<bool, CytoplexError> {
        for name in &self.modalities {
            let path = modality_path(&self.path, name);
            let schema = read_atlas_schema_of(&self.storage.modality(name)?, &path)?;
            if !schema.images.is_empty() {
                return Ok(true);
            }
        }
        Ok(false)
    }

    /// Record the `Enum` column `column` of the `axis` table as ordered in
    /// `schema.json` (format.md §5.4, §8), as anndata's `ordered=True` categoricals.
    /// Polars `Enum` has no such flag, so the writer keeps it; without this call every
    /// Enum is unordered. Checked by [`StoreWriter::finish`].
    pub fn mark_ordered(&mut self, axis: TableAxis, column: &str) {
        self.ordered.push((axis, column.to_owned()));
    }

    /// Record `lineage` for the column `column` of the `axis` table in `schema.json`
    /// (format.md §8): a stored derived column, as the executor's sink carries it over
    /// from the store it read (task 5.9). Without this call no column has lineage.
    /// Checked by [`StoreWriter::finish`].
    pub fn set_lineage(&mut self, axis: TableAxis, column: &str, lineage: Lineage) {
        self.lineage.push((axis, column.to_owned(), lineage));
    }

    /// Record the feature column `column` as computed from the store's cells in
    /// `schema.json` (`from_cells`, format.md §8, issue #16), so `aggregate()` leaves it
    /// out. A column with lineage needs no mark. Checked by [`StoreWriter::finish`].
    pub fn mark_from_cells(&mut self, column: &str) {
        self.from_cells.push(column.to_owned());
    }

    /// Record `layer` in `schema.json` as the store's default layer (`default_layer`,
    /// format.md §8, issue 80): what names without a layer are read from once the store is
    /// opened. Without this call the store records none.
    ///
    /// # Errors
    /// `CP-E109` if the store has no such layer.
    pub fn set_default_layer(&mut self, layer: &str) -> Result<(), CytoplexError> {
        if !self.names.iter().any(|name| name == layer) {
            return Err(CytoplexError::MissingMember {
                kind: "layer".to_owned(),
                name: layer.to_owned(),
                store: self.path.display().to_string(),
                suggestions: self.names.clone().into(),
            });
        }
        self.default_layer = Some(layer.to_owned());
        Ok(())
    }

    /// Write `embedding` with the store (format.md §6): one row per cell of the store
    /// (as many as the cell table given to `finish`) or per feature. Held until `finish`,
    /// which checks it.
    pub fn add_embedding(&mut self, embedding: Embedding) {
        self.embeddings.push(embedding);
    }

    /// Write `graph` with the store (format.md §7), over the store's cells. Held until
    /// `finish`, which checks it.
    pub fn add_graph(&mut self, graph: Graph) {
        self.graphs.push(graph);
    }

    /// Write the images of `libraries` with the store (format.md §6.1), which is then of format
    /// 0.4. Their pixels are read and written by `finish`, one chunk at a time; it checks the
    /// names, shapes and scale factors.
    pub fn add_images(&mut self, libraries: Vec<ImageLibrary>) {
        self.images.extend(libraries);
    }

    /// Record `plan` (the plan JSON of task 4.3, as a JSON value) as the `plan` of
    /// `provenance.json` (format.md §9): the executor's sink records the plan that
    /// wrote the store, so a recomputed column finds its recipe (task 5.11).
    pub fn set_plan(&mut self, plan: serde_json::Value) {
        self.plan = Some(plan);
    }

    /// Record `seeds` (plan node ID to seed, every seeded node of the plan) as the
    /// `seeds` of `provenance.json` (format.md §9, task 8.5).
    pub fn set_seeds(&mut self, seeds: BTreeMap<u64, u64>) {
        self.seeds = seeds;
    }

    /// Record how the run went in `provenance.json`'s `run` (format.md §9, task 8.5):
    /// it started at `started_at` (the writer's creation otherwise) and spent
    /// `timings` (plan node ID to seconds) on its nodes. `run` is the one part of the
    /// store that varies between identical runs (§10.3).
    pub fn set_run(&mut self, started_at: SystemTime, timings: BTreeMap<u64, f64>) {
        self.started_at = started_at;
        self.timings = timings;
    }

    /// Record `device` (as `explain` names it: `cpu`, `cuda`, `metal`, ...) as the
    /// `device` of `provenance.json` (format.md §9, task 9.1): the device the run's
    /// steps computed on. `cpu` unless set (an import computes on the CPU).
    pub fn set_device(&mut self, device: &str) {
        device.clone_into(&mut self.device);
    }

    /// Record `devices` as the `devices` of `provenance.json` (format.md §9, task
    /// 9.9): the device the plan asked for, the devices found and each plan node's
    /// placement, as `explain(format="json")` gives them. `null` unless set (an
    /// import has no plan).
    pub fn set_devices(&mut self, devices: serde_json::Value) {
        self.devices = Some(devices);
    }

    /// Matrix rows pushed so far.
    pub fn n_cells(&self) -> u64 {
        self.n_cells
    }

    /// Write the next rows: `blocks[l]` holds them for layer `l` of
    /// [`StoreWriter::create`], over all features of the store, so its `indices` are
    /// feature table positions. Blocks may have any number of rows, the same in every
    /// layer; they are re-blocked into cell blocks of `C` rows (format.md §10.2). Zeros are
    /// dropped (§4.6). Layers, and each shard's inner chunks, are written in parallel on
    /// the current rayon pool; the bytes do not depend on the thread count or on how rows
    /// are split into blocks (§10.3, R11). The blocks are read, not kept.
    ///
    /// # Errors
    /// - `CP-E117`, before writing anything, if the number of blocks is not the number of
    ///   layers, or a block has another feature count, row count or dtype than it must.
    /// - `CP-E105` if the total row count would pass `2^32 - 1` (format.md §4.5).
    /// - `CP-E110` if a write fails, or an earlier one did; the writer is then unusable.
    pub fn push(&mut self, blocks: &[CellBlock]) -> Result<(), CytoplexError> {
        self.check_usable()?;
        let n_rows = check_blocks(
            "StoreWriter::push",
            blocks,
            &self.names,
            &self.dtypes,
            self.features.height() as u64,
        )?;
        let total = self.n_cells + n_rows;
        if total > u64::from(u32::MAX) {
            return Err(CytoplexError::LimitExceeded {
                quantity: "n_cells".to_owned(),
                value: total,
                limit: u64::from(u32::MAX),
                advice: "split the cells into several stores".to_owned(),
            });
        }
        self.storage.start_turns(self.layers.len())?;
        let results: Vec<Result<(), CytoplexError>> = self
            .layers
            .par_iter_mut()
            .zip(blocks)
            .map(|(layer, block)| match (layer, block.data()) {
                (LayerState::F32(stream), CellValues::F32(data)) => {
                    stream.push(block.indptr(), block.indices(), data, block.room())
                }
                (LayerState::U32(stream), CellValues::U32(data)) => {
                    stream.push(block.indptr(), block.indices(), data, block.room())
                }
                // check_blocks matched every dtype.
                _ => Ok(()),
            })
            .collect();
        // The first error in layer order, whatever the thread count (R11).
        if let Some(error) = results.into_iter().find_map(Result::err) {
            self.failed = true;
            return Err(error);
        }
        self.n_cells = total;
        Ok(())
    }

    /// Finish the store and move it to the target (format.md §10.1, §10.2).
    ///
    /// `cells` is the cell table, one row per pushed row (format.md §5.1); with no
    /// layers, its height is `n_cells`. `source` is recorded in `provenance.json` for an
    /// import (§9). On success the target holds a complete store; on error the target is
    /// as it was and the temporary directory is deleted. A modality's writer
    /// ([`StoreWriter::modality`]) completes its folder and leaves the rename to the
    /// store's own writer.
    ///
    /// # Errors
    /// - `CP-E111`, `CP-E112` or `CP-E101` if `cells` breaks format.md §5.
    /// - `CP-E119` if `cells` does not have one row per pushed row.
    /// - `CP-E102` or `CP-E103` for a bad or repeated embedding or graph name, `CP-E104`
    ///   for an embedding without one row per cell (feature) or width 0, or a graph that
    ///   breaks format.md §7 over the store's cells.
    /// - `CP-E102`, `CP-E103` or `CP-E104` for images that break format.md §6.1, `CP-E126` if
    ///   the store they come from is damaged.
    /// - `CP-E105` if `n_cells` is above `2^32 - 1`.
    /// - `CP-E112` if `cells` lacks a cell of a modality, `CP-E110` if a modality was not
    ///   finished.
    /// - `CP-E118` if the target appeared meanwhile and may not be replaced.
    /// - `CP-E110` if the file system fails, or an earlier write did.
    pub fn finish(
        self,
        cells: &DataFrame,
        source: Option<&ImportSource>,
    ) -> Result<(), CytoplexError> {
        self.finish_checked(cells, source, &proceed)
    }

    /// [`StoreWriter::finish`] with `members` too, each written and dropped before the next
    /// is taken (issue 57), so an import holds one at a time.
    ///
    /// # Errors
    /// Those of [`StoreWriter::finish`], and the first of `members`.
    pub(crate) fn finish_with(
        self,
        cells: &DataFrame,
        source: Option<&ImportSource>,
        members: &mut dyn Iterator<Item = Result<StoredMember, CytoplexError>>,
    ) -> Result<(), CytoplexError> {
        self.finish_all(cells, source, members, &proceed)
    }

    /// [`StoreWriter::finish`] with a last check: `before_commit` runs once the whole
    /// store is written and synced, right before it is renamed to the target. If it
    /// fails, the target is as it was and the temporary directory is deleted (the
    /// executor passes its cancel check, so a cancelled sink leaves no target). It also runs
    /// before each chunk of an image.
    ///
    /// # Errors
    /// Those of [`StoreWriter::finish`], and the error of `before_commit`.
    pub fn finish_checked(
        self,
        cells: &DataFrame,
        source: Option<&ImportSource>,
        before_commit: CommitCheck<'_>,
    ) -> Result<(), CytoplexError> {
        self.finish_all(cells, source, &mut std::iter::empty(), before_commit)
    }

    /// `members` have names that differ from each other's and from those added.
    fn finish_all(
        mut self,
        cells: &DataFrame,
        source: Option<&ImportSource>,
        members: &mut dyn Iterator<Item = Result<StoredMember, CytoplexError>>,
        before_commit: CommitCheck<'_>,
    ) -> Result<(), CytoplexError> {
        self.check_usable()?;
        check_table(TableAxis::Cells, cells, PlainStrings::Allowed)?;
        let n_cells = if self.layers.is_empty() {
            cells.height() as u64
        } else {
            self.n_cells
        };
        if cells.height() as u64 != n_cells {
            return Err(CytoplexError::TableLength {
                axis: TableAxis::Cells.as_str().to_owned(),
                n_rows: cells.height() as u64,
                n_axis: n_cells,
            });
        }
        let n_features = self.features.height() as u64;
        TileGrid::new(n_cells, n_features, self.tiling)?;
        check_members(&self.embeddings, &self.graphs, n_cells, n_features)?;
        let modalities = self.modality_entries(cells)?;

        // Format.md §10.2, at the end: arrays' zarr.json and tile_offsets, ...
        self.storage.start_turns(0)?;
        let mut summaries = Vec::with_capacity(self.layers.len());
        for ((layer, name), dtype) in std::mem::take(&mut self.layers)
            .into_iter()
            .zip(&self.names)
            .zip(&self.dtypes)
        {
            let nnz = match layer {
                LayerState::F32(stream) => stream.finish(n_cells)?,
                LayerState::U32(stream) => stream.finish(n_cells)?,
            };
            summaries.push(LayerSchema {
                name: name.clone(),
                dtype: (*dtype).into(),
                nnz,
            });
        }
        // ... the zarr.json of every layer group and of layers/, embeddings/, graphs/, ...
        let storage = &self.storage;
        for name in &self.names {
            let kind = serde_json::json!({ "kind": LAYER_KIND });
            store_group(storage, &format!("/layers/{name}"), Some(kind))?;
        }
        let options = LayerWriteOptions::default();
        let tiling = self.tiling;
        let write_one = |embedding: &Embedding| {
            let block_rows = match embedding.axis {
                Axis::Cells => tiling.cell_block_size,
                Axis::Features => tiling.feature_block_size,
            };
            write_embedding(storage, embedding, block_rows, options.zstd_level)
        };
        for embedding in &self.embeddings {
            write_one(embedding)?;
        }
        for graph in &self.graphs {
            write_graph(storage, graph, &options)?;
        }
        let mut embeddings: Vec<_> = self.embeddings.iter().map(Embedding::schema).collect();
        let mut graphs: Vec<_> = self.graphs.iter().map(Graph::schema).collect();
        for member in members {
            match member? {
                StoredMember::Embedding(embedding) => {
                    check_members(std::slice::from_ref(&embedding), &[], n_cells, n_features)?;
                    write_one(&embedding)?;
                    embeddings.push(embedding.schema());
                }
                StoredMember::Graph(graph) => {
                    check_members(&[], std::slice::from_ref(&graph), n_cells, n_features)?;
                    write_graph(storage, &graph, &options)?;
                    graphs.push(graph.schema());
                }
            }
        }
        let images = write_images(storage, &std::mem::take(&mut self.images), before_commit)?;
        for group in ["/layers", "/embeddings", "/graphs"] {
            store_group(storage, group, None)?;
        }
        if !modalities.is_empty() {
            store_group(storage, &format!("/{MODALITIES}"), None)?;
        }
        // ... the tables, provenance.json, schema.json, ...
        let store = self.path.clone();
        let mut feature_columns = write_table_columns(
            storage,
            &store,
            TableAxis::Features,
            &self.features,
            self.tiling,
        )?;
        let mut cell_columns =
            write_table_columns(storage, &store, TableAxis::Cells, cells, self.tiling)?;
        for (axis, name) in &self.ordered {
            let columns = match axis {
                TableAxis::Cells => &mut cell_columns,
                TableAxis::Features => &mut feature_columns,
            };
            set_ordered(*axis, columns, name)?;
        }
        for (axis, name, lineage) in &self.lineage {
            let columns = match axis {
                TableAxis::Cells => &mut cell_columns,
                TableAxis::Features => &mut feature_columns,
            };
            set_lineage(*axis, columns, name, lineage)?;
        }
        for name in &self.from_cells {
            table_column(
                TableAxis::Features,
                &mut feature_columns,
                name,
                "be marked as computed from the cells",
            )?
            .from_cells = true;
        }
        let has_images = !images.is_empty() || self.modality_has_images()?;
        let provenance = provenance_json(
            source,
            self.plan.take(),
            &self.seeds,
            &self.timings,
            &self.device,
            self.devices.take(),
            (self.started_at, SystemTime::now()),
        );
        write_json(storage, &store, "provenance.json", &provenance)?;
        let schema = atlas_schema(
            n_cells,
            n_features,
            self.tiling,
            cell_columns,
            feature_columns,
            StoreMembers {
                layers: summaries,
                default_layer: self.default_layer.take(),
                embeddings,
                graphs,
                images,
                modalities,
            },
        );
        write_json(storage, &store, "schema.json", &schema)?;
        if self.is_modality {
            before_commit()?;
        }
        // ... and the root zarr.json last (format.md §3).
        let version = if has_images {
            FORMAT_VERSION_0_4
        } else {
            FORMAT_VERSION
        };
        let cytoplex = serde_json::json!({ "format_version": version });
        store_group(storage, "/", Some(cytoplex))?;
        if self.is_modality {
            return Ok(()); // The store's own writer renames the tree.
        }
        storage
            .finish()
            .map_err(|error| store_io("finish", &store.display().to_string(), error))?;
        let Self {
            dir, path, storage, ..
        } = self;
        // Closed before the rename, which Windows refuses for an open file.
        drop(storage);
        Arc::try_unwrap(dir)
            .map_err(|_| {
                store_io(
                    "finish",
                    &path.display().to_string(),
                    "a modality of the store is still being written",
                )
            })?
            .commit(before_commit)
    }

    /// `CP-E110` if an earlier write failed.
    fn check_usable(&self) -> Result<(), CytoplexError> {
        if self.failed {
            return Err(store_io(
                "continue writing",
                &self.path.display().to_string(),
                "an earlier write to this store failed; start a new writer",
            ));
        }
        Ok(())
    }
}

/// Check what [`StoreWriter::create`] and [`StoreWriter::modality`] are given.
pub(crate) fn check_inputs(
    features: &DataFrame,
    layers: &[LayerSpec],
    tiling: Tiling,
) -> Result<(), CytoplexError> {
    check_table(TableAxis::Features, features, PlainStrings::Allowed)?;
    TileGrid::new(0, features.height() as u64, tiling)?;
    for (position, layer) in layers.iter().enumerate() {
        validate_member_name("layer", &layer.name)?;
        layer.options.validate()?;
        if let Some(earlier) = layers[..position]
            .iter()
            .find(|earlier| earlier.name.eq_ignore_ascii_case(&layer.name))
        {
            return Err(CytoplexError::MemberExists {
                kind: "layer".to_owned(),
                name: layer.name.clone(),
                existing: earlier.name.clone(),
            });
        }
    }
    Ok(())
}

/// The IDs of a checked cell table.
fn string_ids(cells: &DataFrame) -> Result<Vec<String>, CytoplexError> {
    let failed = |error: PolarsError| store_io("read the cell IDs of", "the cell table", error);
    let ids = cells
        .column(TableAxis::Cells.id_column())
        .and_then(|column| column.str())
        .map_err(failed)?;
    Ok(ids.iter().flatten().map(str::to_owned).collect())
}

/// Check `embeddings` and `graphs` against the output's `n_cells` and `n_features`
/// (shared with the `.h5ad` writer, task 12.8).
pub(crate) fn check_members(
    embeddings: &[Embedding],
    graphs: &[Graph],
    n_cells: u64,
    n_features: u64,
) -> Result<(), CytoplexError> {
    let invalid = |parameter: String, value: String, accepted: String| {
        Err(CytoplexError::InvalidParameter {
            parameter,
            value,
            accepted,
        })
    };
    let names = embeddings
        .iter()
        .map(|embedding| ("embedding", embedding.name.as_str()))
        .chain(graphs.iter().map(|graph| ("graph", graph.name.as_str())));
    let mut seen: Vec<(&str, &str)> = Vec::new();
    for (kind, name) in names {
        validate_member_name(kind, name)?;
        if let Some((_, earlier)) = seen
            .iter()
            .find(|(seen_kind, earlier)| *seen_kind == kind && earlier.eq_ignore_ascii_case(name))
        {
            return Err(CytoplexError::MemberExists {
                kind: kind.to_owned(),
                name: name.to_owned(),
                existing: (*earlier).to_owned(),
            });
        }
        seen.push((kind, name));
    }
    for embedding in embeddings {
        let (rows, axis) = match embedding.axis {
            Axis::Cells => (n_cells, "cell"),
            Axis::Features => (n_features, "feature"),
        };
        let values = embedding.values.len() as u64;
        if embedding.width == 0 || values != rows * embedding.width {
            return invalid(
                format!("embedding '{}'", embedding.name),
                format!("{values} values of width {}", embedding.width),
                format!("width at least 1 and one row per {axis} ({rows} rows)"),
            );
        }
    }
    for graph in graphs {
        if let Some(problem) = graph.check(n_cells) {
            return invalid(
                format!("graph '{}'", graph.name),
                problem,
                format!("CSR over the store's {n_cells} cells (format.md section 7)"),
            );
        }
    }
    Ok(())
}

/// Check one push of `context` (`StoreWriter::push`, ...) against the layers `names`
/// of `dtypes` over `n_features` features; its row count (0 without layers).
pub(crate) fn check_blocks(
    context: &str,
    blocks: &[CellBlock],
    names: &[String],
    dtypes: &[ValueDtype],
    n_features: u64,
) -> Result<u64, CytoplexError> {
    let invalid = |context: String, problem: String| {
        Err(CytoplexError::InvalidCellBlock { context, problem })
    };
    if blocks.len() != names.len() {
        return invalid(
            context.to_owned(),
            format!(
                "got {} blocks for {} layers; push one block per layer, in layer order",
                blocks.len(),
                names.len()
            ),
        );
    }
    let n_rows = blocks.first().map_or(0, CellBlock::n_rows);
    for ((block, name), dtype) in blocks.iter().zip(names).zip(dtypes) {
        if block.n_features() != n_features {
            return invalid(
                format!("{context}, layer '{name}'"),
                format!(
                    "the block has {} features but the store has {n_features}",
                    block.n_features()
                ),
            );
        }
        if block.n_rows() != n_rows {
            return invalid(
                format!("{context}, layer '{name}'"),
                format!(
                    "the block has {} rows but the block of layer '{}' has {n_rows}",
                    block.n_rows(),
                    names[0]
                ),
            );
        }
        let block_dtype = match block.data() {
            CellValues::F32(_) => ValueDtype::F32,
            CellValues::U32(_) => ValueDtype::U32,
        };
        if block_dtype != *dtype {
            return invalid(
                format!("{context}, layer '{name}'"),
                format!(
                    "the layer stores {} but the block holds {}",
                    dtype.zarr_name(),
                    block_dtype.zarr_name()
                ),
            );
        }
    }
    Ok(n_rows as u64)
}

/// Mark the Enum column `name` ordered.
///
/// # Errors
/// `CP-E112` if the table has no such column or it is not an `Enum`.
fn set_ordered(
    axis: TableAxis,
    columns: &mut [ColumnSchema],
    name: &str,
) -> Result<(), CytoplexError> {
    let problem = match columns.iter_mut().find(|column| column.name == name) {
        Some(ColumnSchema {
            dtype: ColumnDtype::Enum { ordered, .. },
            ..
        }) => {
            *ordered = true;
            return Ok(());
        }
        Some(column) => format!("has dtype {}, so it cannot be ordered", column.dtype.name()),
        None => "does not exist, so it cannot be ordered".to_owned(),
    };
    Err(CytoplexError::InvalidTableColumn {
        axis: axis.as_str().to_owned(),
        column: name.to_owned(),
        problem,
        accepted: "mark only Enum columns of the table as ordered".to_owned(),
    })
}

/// Record `lineage` for the column `name`.
///
/// # Errors
/// `CP-E112` if the table has no such column.
fn set_lineage(
    axis: TableAxis,
    columns: &mut [ColumnSchema],
    name: &str,
    lineage: &Lineage,
) -> Result<(), CytoplexError> {
    table_column(axis, columns, name, "record lineage")?.lineage = Some(lineage.clone());
    Ok(())
}

/// The column `name` of `columns`, which is to `change` (for the message).
///
/// # Errors
/// `CP-E112` if the table has no such column.
fn table_column<'a>(
    axis: TableAxis,
    columns: &'a mut [ColumnSchema],
    name: &str,
    change: &str,
) -> Result<&'a mut ColumnSchema, CytoplexError> {
    columns
        .iter_mut()
        .find(|column| column.name == name)
        .ok_or_else(|| CytoplexError::InvalidTableColumn {
            axis: axis.as_str().to_owned(),
            column: name.to_owned(),
            problem: format!("does not exist, so it cannot {change}"),
            accepted: "name only columns of the table".to_owned(),
        })
}

/// Write the JSON file `name` with keys in insertion order (format.md §10.3) and a final newline.
fn write_json(
    storage: &StoreStorage,
    store: &Path,
    name: &str,
    value: &impl serde::Serialize,
) -> Result<(), CytoplexError> {
    let failed = |error: &dyn std::fmt::Display| {
        store_io("write", &store.join(name).display().to_string(), error)
    };
    let mut bytes = serde_json::to_vec_pretty(value).map_err(|error| failed(&error))?;
    bytes.push(b'\n');
    let key = StoreKey::new(name).map_err(|error| failed(&error))?;
    storage
        .set(&key, bytes.into())
        .map_err(|error| failed(&error))
}
