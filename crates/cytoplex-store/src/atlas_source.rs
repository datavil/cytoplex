//! What a plan scans: a local store, or an `.h5ad` file read in its place (task 2.10); an
//! AnnData Zarr folder (issue 76) is read as an `.h5ad` file is, wherever one is named here.
//!
//! Does: give everything a run reads from the scanned atlas (its schema, tables,
//! columns, IDs and layers), from the store's files or from the `.h5ad` file, so the
//! callers need not know which it is. The file gives what the store `convert` would
//! write for it gives. Reads of a file that is not the version scanned any more are
//! refused with `CP-E127` (task 2.11), and so are reads of a store that is not the one
//! scanned any more (issue 77): its [`AtlasSource::stamp`] is compared after every read,
//! a layer's after every window of blocks. A store that replaces another has another stamp
//! for good, so what was read before a stamp that is still the same came from one store.
//! Does not: notice a file inside a store's folder that is changed by hand while its `schema.json` stays, or decide what may be
//! scanned (`cytoplex.scan` does).

use std::path::{Path, PathBuf};
use std::sync::Arc;

use cytoplex_core::{AtlasSchema, FileStamp, H5adScan, SYMBOL_COLUMN};
use cytoplex_error::CytoplexError;
use polars::prelude::{Column, DataFrame, DataType};

use crate::csr::CsrMatrix;
use crate::embedding_io::{Embedding, read_embedding};
use crate::graph_io::{Graph, read_graph};
use crate::h5_chunks::{path_stamp, same_stamp};
use crate::h5ad_layer::H5adLayer;
use crate::h5ad_source::{
    h5ad_embedding, h5ad_graph, h5ad_images, h5ad_left_out, h5ad_schema, h5ad_table, h5ad_x_layer,
    is_anndata,
};
use crate::image_io::{ImageLibrary, read_image_libraries};
use crate::import_file::input_stamp;
use crate::import_h5mu::refuse_mudata;
use crate::layer_io::read_layer;
use crate::layer_open::ValueDtype;
use crate::modalities::modality_path;
use crate::store_schema::open_atlas_schema;
use crate::store_storage::{StorePlace, StoreStorage, read_store_file};
use crate::table_axis::TableAxis;
use crate::table_io::{
    read_ids, read_symbols, read_table, read_table_column, read_table_columns, read_table_layout,
};
use crate::tile_reader::LayerReader;
use crate::tiling::{TileGrid, Tiling};
use crate::value::LayerValue;
use crate::zarr_arrays::store_io;

/// `matrix` with its values as `T`, the same type (the vector is not copied).
fn cast_values<N: LayerValue, T: LayerValue>(matrix: CsrMatrix<N>) -> CsrMatrix<T> {
    CsrMatrix {
        n_cells: matrix.n_cells,
        n_features: matrix.n_features,
        indptr: matrix.indptr,
        indices: matrix.indices,
        data: bytemuck::cast_vec(matrix.data),
    }
}

/// A local store, or an `.h5ad` file (or AnnData Zarr folder) with the options it is read
/// with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AtlasSource {
    path: PathBuf,
    h5ad: Option<H5adScan>,
    /// Which store was scanned; `None` reads whichever is there. An `.h5ad` file's is in
    /// its options.
    scanned: Option<FileStamp>,
}

impl AtlasSource {
    /// The atlas at `path`. With `h5ad` it is an `.h5ad` file read so; without, it is a
    /// store, unless an AnnData is there ([`is_anndata`]): that is read with the defaults.
    pub fn new(path: impl Into<PathBuf>, h5ad: Option<H5adScan>) -> Self {
        let path = path.into();
        let h5ad = h5ad.or_else(|| is_anndata(&path).then(H5adScan::default));
        Self {
            path,
            h5ad,
            scanned: None,
        }
    }

    /// The store at `path` as it is now: every later read is refused once another store is
    /// there (issue 77).
    ///
    /// # Errors
    /// Those of [`open_atlas_schema`] if there is no store; `CP-E120` for a MuData file.
    pub fn scan_store(path: impl Into<PathBuf>) -> Result<Self, CytoplexError> {
        let source = Self::new(path, None);
        refuse_mudata(&source.path)?;
        match source.stamp() {
            Ok(stamp) => Ok(source.with_scanned(Some(stamp))),
            Err(error) => Err(source.schema().err().unwrap_or(error)),
        }
    }

    /// This source, whose reads are refused unless the store is the version `scanned`.
    /// Without effect on an `.h5ad` file, whose options say which one was scanned.
    #[must_use]
    pub fn with_scanned(mut self, scanned: Option<FileStamp>) -> Self {
        self.scanned = scanned;
        self
    }

    /// The `.h5ad` file at `path` as it is now, read as `options` say: every later read
    /// is refused once the file is another version (task 2.11).
    ///
    /// # Errors
    /// `CP-E110` if there is no file, `CP-E120` if it is a MuData file.
    pub fn scan_h5ad(path: impl Into<PathBuf>, options: H5adScan) -> Result<Self, CytoplexError> {
        let path = path.into();
        let file = Some(input_stamp(&path)?);
        refuse_mudata(&path)?;
        Ok(Self {
            path,
            h5ad: Some(H5adScan { file, ..options }),
            scanned: None,
        })
    }

    /// The source with `X` of its `.h5ad` file named as the file records, for a caller who
    /// gives no name (issue 80); a store is returned as it is.
    ///
    /// # Errors
    /// `CP-E110` or `CP-E120` if the file cannot be read.
    pub fn with_recorded_x_layer(mut self) -> Result<Self, CytoplexError> {
        if let Some(options) = &mut self.h5ad {
            options.layer = h5ad_x_layer(&self.path)?;
        }
        Ok(self)
    }

    /// Modality `name` of this store with several (format.md §2.2), a store of its own at
    /// `<store>/modalities/<name>`, as it is in the version scanned. The caller checked that
    /// the store has it.
    ///
    /// # Errors
    /// Those of [`AtlasSource::scan_store`], and `CP-E127` if the store was replaced.
    pub fn modality(&self, name: &str) -> Result<Self, CytoplexError> {
        // The store is checked after the modality's own stamp was taken, so that stamp is of
        // the version scanned.
        self.of_one_store(|| Self::scan_store(modality_path(&self.path, name)))
    }

    /// Which version of the store its reads must come from; `None` for an `.h5ad` file.
    pub fn scanned(&self) -> Option<FileStamp> {
        self.scanned
    }

    /// The path scanned.
    pub fn path(&self) -> &Path {
        &self.path
    }

    /// How the `.h5ad` file is read, or `None` for a store.
    pub fn h5ad(&self) -> Option<&H5adScan> {
        self.h5ad.as_ref()
    }

    /// The atlas's schema, as [`open_atlas_schema`] gives a store's. For an `.h5ad`
    /// file, `nnz` is an upper bound if it holds zeros or repeated entries, or a dense
    /// matrix.
    ///
    /// # Errors
    /// Those of [`open_atlas_schema`]; for a file, what `convert` raises before it reads
    /// a matrix, `CP-E120` for a `csc_matrix`, and `CP-E127` if it changed.
    pub fn schema(&self) -> Result<AtlasSchema, CytoplexError> {
        match &self.h5ad {
            None => self.of_one_store(|| open_atlas_schema(&self.path)),
            Some(options) => self.unchanged(options, || h5ad_schema(&self.path, options)),
        }
    }

    /// Check that the atlas's schema is still `expected`, the one a plan was built on.
    ///
    /// # Errors
    /// `CP-E127` if it is not; those of [`AtlasSource::schema`].
    pub fn check_schema(&self, expected: &AtlasSchema) -> Result<(), CytoplexError> {
        let mut schema = self.schema()?;
        if expected.images.is_empty() && self.h5ad.is_some() {
            // A plan of a file saved before images were read (issue 97) does without them.
            schema.images.clear();
        }
        if &schema == expected {
            return Ok(());
        }
        Err(self.changed(match &self.h5ad {
            None => "its schema.json is not the one the plan read".to_owned(),
            Some(_) => "its cells, features or matrices are not the ones the plan read".to_owned(),
        }))
    }

    /// Which version of the atlas is at the path now, read from no data: the stamp of the
    /// store's `schema.json` or one file, which every write of a store replaces, or of the
    /// `.h5ad` file.
    ///
    /// # Errors
    /// `CP-E110` if there is none.
    pub fn stamp(&self) -> Result<FileStamp, CytoplexError> {
        match &self.h5ad {
            None => path_stamp(&StorePlace::of(&self.path).stamped()),
            Some(_) => input_stamp(&self.path),
        }
    }

    /// Check that the store or file is still the one scanned, after a piece of it was read.
    /// Nothing to check for a source made without a stamp.
    ///
    /// # Errors
    /// `CP-E127` if it was replaced, written to or deleted.
    pub fn check_scanned(&self) -> Result<(), CytoplexError> {
        let scanned = match &self.h5ad {
            None => self.scanned,
            Some(options) => options.file,
        };
        let Some(scanned) = scanned else {
            return Ok(());
        };
        let now = self
            .stamp()
            .map_err(|_| self.changed("it was deleted or moved while it was read".to_owned()))?;
        same_stamp(&self.text(), scanned, now)
    }

    /// What `read` gives of the store, if it is still the one scanned once it was read.
    /// Another store explains any other error, so it is reported first; of a store that is
    /// gone, `read`'s own error is.
    fn of_one_store<T>(
        &self,
        read: impl FnOnce() -> Result<T, CytoplexError>,
    ) -> Result<T, CytoplexError> {
        let value = read();
        match self.check_scanned() {
            Ok(()) => value,
            Err(_) if value.is_err() && self.stamp().is_err() => value,
            Err(changed) => Err(changed),
        }
    }

    /// The names and dtypes of the store's `axis` table, as [`read_table_layout`].
    ///
    /// # Errors
    /// Those of [`read_table_layout`], and `CP-E127` if the store was replaced.
    pub fn table_layout(&self, axis: TableAxis) -> Result<DataFrame, CytoplexError> {
        self.of_one_store(|| read_table_layout(&self.path, axis))
    }

    /// The store's embedding `name`, as [`read_embedding`].
    ///
    /// # Errors
    /// Those of [`read_embedding`]; for a file `CP-E109` without it, `CP-E120` or `CP-E121`
    /// if it cannot be read; `CP-E127` if the store or file was replaced.
    pub fn embedding(&self, name: &str) -> Result<Embedding, CytoplexError> {
        match &self.h5ad {
            None => self.of_one_store(|| read_embedding(&self.path, name)),
            Some(options) => self.unchanged(options, || h5ad_embedding(&self.path, name)),
        }
    }

    /// The tissue images, by library, none of them read. After reading pixels, ask
    /// [`AtlasSource::check_scanned`] whether they are those of the atlas scanned.
    ///
    /// # Errors
    /// Those of [`read_image_libraries`]; `CP-E110` if a file cannot be read; `CP-E127` if the
    /// store or file was replaced.
    pub fn image_libraries(&self) -> Result<Vec<ImageLibrary>, CytoplexError> {
        match &self.h5ad {
            None => self.of_one_store(|| read_image_libraries(&self.path)),
            Some(options) => self.unchanged(options, || h5ad_images(&self.path)),
        }
    }

    /// The members of an `.h5ad` file's `obsm`, `varm`, `obsp`, `varp` and `uns/spatial` that are not part
    /// of the atlas, each as its path and why; none for a store.
    ///
    /// # Errors
    /// `CP-E110`, `CP-E120` or `CP-E121` if the file cannot be read, `CP-E127` if it changed.
    pub fn left_out(&self) -> Result<Vec<String>, CytoplexError> {
        match &self.h5ad {
            None => Ok(Vec::new()),
            Some(options) => self.unchanged(options, || h5ad_left_out(&self.path)),
        }
    }

    /// The store's graph `name`, as [`read_graph`].
    ///
    /// # Errors
    /// As [`AtlasSource::embedding`].
    pub fn graph(&self, name: &str) -> Result<Graph, CytoplexError> {
        match &self.h5ad {
            None => self.of_one_store(|| read_graph(&self.path, name)),
            Some(options) => self.unchanged(options, || h5ad_graph(&self.path, name)),
        }
    }

    /// The store's `provenance.json`, as it is written.
    ///
    /// # Errors
    /// `CP-E110` if it cannot be read, and `CP-E127` if the store was replaced.
    pub fn provenance(&self) -> Result<Vec<u8>, CytoplexError> {
        self.of_one_store(|| {
            read_store_file(&self.path, "provenance.json").map_err(|error| {
                let path = self.path.join("provenance.json");
                store_io("read provenance.json", &path.display().to_string(), error)
            })
        })
    }

    /// The whole `axis` table, as [`read_table`].
    ///
    /// # Errors
    /// Those of [`read_table`]; for a file, `convert`'s for a table, and `CP-E127` if it
    /// changed.
    pub fn table(&self, axis: TableAxis) -> Result<DataFrame, CytoplexError> {
        match &self.h5ad {
            None => self.of_one_store(|| read_table(&self.path, axis)),
            Some(options) => {
                self.unchanged(options, || h5ad_table(&self.path, axis, None, options))
            }
        }
    }

    /// The IDs of the `axis`'s `n_rows` rows, as [`read_ids`].
    ///
    /// # Errors
    /// Those of [`read_ids`]; for a file those of [`AtlasSource::table`].
    pub fn ids(&self, axis: TableAxis, n_rows: u64) -> Result<Vec<String>, CytoplexError> {
        match &self.h5ad {
            None => self.of_one_store(|| read_ids(&self.path, axis, n_rows)),
            Some(options) => {
                let frame = self.file_columns(axis, &[], n_rows, options)?;
                let ids = self.file_column(&frame, axis.id_column())?;
                // Checked by the reader: strings, none null.
                Ok(self.strings(ids)?.into_iter().flatten().collect())
            }
        }
    }

    /// The symbols of the `n_rows` features, as [`read_symbols`].
    ///
    /// # Errors
    /// Those of [`read_symbols`]; for a file as [`AtlasSource::ids`].
    pub fn symbols(&self, n_rows: u64) -> Result<Vec<Option<String>>, CytoplexError> {
        match &self.h5ad {
            None => self.of_one_store(|| read_symbols(&self.path, n_rows)),
            Some(options) => {
                let frame =
                    self.file_columns(TableAxis::Features, &[SYMBOL_COLUMN], n_rows, options)?;
                self.strings(self.file_column(&frame, SYMBOL_COLUMN)?)
            }
        }
    }

    /// Column `name` of the `axis` table of `n_rows` rows, as [`read_table_column`].
    ///
    /// # Errors
    /// Those of [`read_table_column`]; for a file as [`AtlasSource::ids`], and `CP-E127`
    /// if it has no such column.
    pub fn table_column(
        &self,
        axis: TableAxis,
        name: &str,
        n_rows: u64,
    ) -> Result<Column, CytoplexError> {
        match &self.h5ad {
            None => self.of_one_store(|| read_table_column(&self.path, axis, name, n_rows)),
            Some(options) => {
                let frame = self.file_columns(axis, &[name], n_rows, options)?;
                self.file_column(&frame, name).cloned()
            }
        }
    }

    /// The columns `names` of the `axis` table of `n_rows` rows, as
    /// [`read_table_columns`]: in table order, names it does not have left out.
    ///
    /// # Errors
    /// Those of [`read_table_columns`]; for a file as [`AtlasSource::ids`].
    pub fn table_columns(
        &self,
        axis: TableAxis,
        names: &[&str],
        n_rows: u64,
    ) -> Result<DataFrame, CytoplexError> {
        let Some(options) = &self.h5ad else {
            return self.of_one_store(|| read_table_columns(&self.path, axis, names, n_rows));
        };
        let frame = self.file_columns(axis, names, n_rows, options)?;
        // The ID column always comes along: kept only if it was asked for.
        let wanted: Vec<Column> = frame
            .columns()
            .iter()
            .filter(|column| names.contains(&column.name().as_str()))
            .cloned()
            .collect();
        if wanted.is_empty() {
            return Ok(DataFrame::empty_with_height(frame.height()));
        }
        DataFrame::new(frame.height(), wanted)
            .map_err(|error| store_io("read table", &self.text(), error))
    }

    /// A reader of layer `layer`'s blocks, over `grid` (the schema's).
    ///
    /// # Errors
    /// Those of [`LayerReader::open`]; for a file `CP-E109` without such a layer,
    /// `CP-E120` or `CP-E121` for a matrix that cannot be read, `CP-E110` if the file
    /// cannot be, `CP-E127` if it changed.
    pub fn layer_reader(
        &self,
        layer: &str,
        grid: TileGrid,
    ) -> Result<LayerReader<StoreStorage>, CytoplexError> {
        match &self.h5ad {
            None => {
                let reader = self.of_one_store(|| {
                    let storage = StoreStorage::open(&self.path)?;
                    LayerReader::open(Arc::new(storage), &self.text(), layer, grid)
                })?;
                Ok(reader.of_source(self.clone()))
            }
            Some(options) => self.unchanged(options, || {
                LayerReader::open_h5ad(&self.path, layer, grid, options)
            }),
        }
    }

    /// Entries of layer `layer`'s densest cell block, in percent of what a block of mean
    /// density holds (rounded up, at least 100): how much more than the schema's `nnz`
    /// suggests a run may hold at once (issue #2). Reads the layer's `tile_offsets` (an
    /// `.h5ad` file's `indptr`), none of its entries.
    ///
    /// # Errors
    /// Those of [`AtlasSource::layer_reader`].
    pub fn densest_block_percent(&self, layer: &str, grid: TileGrid) -> Result<u64, CytoplexError> {
        let reader = self.layer_reader(layer, grid)?;
        let grid = reader.grid();
        let entries = reader.cell_block_entries().unwrap_or_default();
        let nnz: u128 = entries.iter().map(|&entries| u128::from(entries)).sum();
        let percent = entries
            .iter()
            .enumerate()
            .filter_map(|(block, &entries)| {
                // entries / (nnz x rows / n_cells), in percent.
                let mean = nnz * u128::from(grid.rows(block as u64));
                let scaled = u128::from(entries) * u128::from(grid.n_cells()) * 100;
                (mean > 0).then(|| scaled.div_ceil(mean))
            })
            .max()
            .unwrap_or(100);
        Ok(u64::try_from(percent).unwrap_or(u64::MAX).max(100))
    }

    /// Layer `name` whole, as [`read_layer`]; a file's as [`H5adLayer::read_whole`].
    ///
    /// # Errors
    /// Those of [`read_layer`]; for a file those of [`AtlasSource::layer_reader`], and
    /// `CP-E108` if its values are not `T`.
    pub fn layer<T: LayerValue>(
        &self,
        name: &str,
        n_cells: u64,
        n_features: u64,
        tiling: Tiling,
    ) -> Result<CsrMatrix<T>, CytoplexError> {
        let Some(options) = &self.h5ad else {
            return self.of_one_store(|| read_layer(&self.path, name, n_cells, n_features, tiling));
        };
        let grid = TileGrid::new(n_cells, n_features, tiling)?;
        let layer = self.unchanged(options, || {
            H5adLayer::open(&self.path, name, &grid, options)
        })?;
        if layer.dtype.zarr_name() != T::ZARR_DTYPE {
            return Err(CytoplexError::LayerDtype {
                layer: name.to_owned(),
                stored: layer.dtype.zarr_name().to_owned(),
                requested: T::ZARR_DTYPE.to_owned(),
            });
        }
        // `T` is the stored type, checked above: the casts keep every value.
        Ok(match layer.dtype {
            ValueDtype::F32 => cast_values(layer.read_whole::<f32>(&grid)?),
            ValueDtype::U32 => cast_values(layer.read_whole::<u32>(&grid)?),
        })
    }

    /// What `read` gives, if the file is the version the plan scanned before and after
    /// it: a change explains any other error, so it is reported first. Without a stamp
    /// (a plan saved without one) the file is read as it is.
    fn unchanged<T>(
        &self,
        options: &H5adScan,
        read: impl FnOnce() -> Result<T, CytoplexError>,
    ) -> Result<T, CytoplexError> {
        let Some(scanned) = options.file else {
            return read();
        };
        let check = || same_stamp(&self.text(), scanned, input_stamp(&self.path)?);
        check()?;
        let value = read();
        check()?;
        value
    }

    /// The ID column and the columns `names` of the file's `axis` table, which must
    /// have `n_rows` rows.
    fn file_columns(
        &self,
        axis: TableAxis,
        names: &[&str],
        n_rows: u64,
        options: &H5adScan,
    ) -> Result<DataFrame, CytoplexError> {
        let frame = self.unchanged(options, || {
            h5ad_table(&self.path, axis, Some(names), options)
        })?;
        if frame.height() as u64 == n_rows {
            return Ok(frame);
        }
        Err(self.changed(format!(
            "its {} table has {} rows, and had {n_rows}",
            axis.as_str(),
            frame.height()
        )))
    }

    fn file_column<'a>(
        &self,
        frame: &'a DataFrame,
        name: &str,
    ) -> Result<&'a Column, CytoplexError> {
        frame
            .column(name)
            .map_err(|_| self.changed(format!("it has no column '{name}' any more")))
    }

    fn strings(&self, column: &Column) -> Result<Vec<Option<String>>, CytoplexError> {
        let text = column
            .cast(&DataType::String)
            .map_err(|error| store_io("read table", &self.text(), error))?;
        let strings = text
            .str()
            .map_err(|error| store_io("read table", &self.text(), error))?;
        Ok(strings
            .iter()
            .map(|string| string.map(str::to_owned))
            .collect())
    }

    fn changed(&self, problem: String) -> CytoplexError {
        CytoplexError::StoreChanged {
            store: self.text(),
            problem,
        }
    }

    fn text(&self) -> String {
        self.path.display().to_string()
    }
}
