//! What a plan scans: a local store, or an `.h5ad` file read in its place (task 2.10).
//!
//! Does: give everything a run reads from the scanned atlas (its schema, tables,
//! columns, IDs and layers), from the store's files or from the `.h5ad` file, so the
//! callers need not know which it is. The file gives what the store `convert` would
//! write for it gives. Reads of a file that is not the version scanned any more are
//! refused with `CP-E127` (task 2.11); a store's are not checked.
//! Does not: read embeddings or graphs (an `.h5ad` file's are not read, and a store's
//! have their own readers), or decide what may be scanned (`cytoplex.scan` does).

use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use cytoplex_core::{AtlasSchema, FileStamp, H5adScan, SYMBOL_COLUMN};
use cytoplex_error::CytoplexError;
use polars::prelude::{Column, DataFrame, DataType};

use crate::cell_block::CellValues;
use crate::csr::CsrMatrix;
use crate::h5_chunks::{path_stamp, same_stamp};
use crate::h5ad_source::{h5ad_schema, h5ad_table, h5ad_x_layer, is_h5ad};
use crate::layer_io::read_layer;
use crate::selection::AxisSelection;
use crate::store_schema::open_atlas_schema;
use crate::store_storage::{StorePlace, StoreStorage};
use crate::table_axis::TableAxis;
use crate::table_io::{read_ids, read_symbols, read_table, read_table_column, read_table_columns};
use crate::tile_reader::LayerReader;
use crate::tiling::{TileGrid, Tiling};
use crate::value::LayerValue;
use crate::zarr_arrays::store_io;

/// A local store, or an `.h5ad` file with the options it is read with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AtlasSource {
    path: PathBuf,
    h5ad: Option<H5adScan>,
}

impl AtlasSource {
    /// The atlas at `path`. With `h5ad` it is an `.h5ad` file read so; without, it is a
    /// store, unless the path names an `.h5ad` file: that is read with the defaults.
    pub fn new(path: impl Into<PathBuf>, h5ad: Option<H5adScan>) -> Self {
        let path = path.into();
        let h5ad = h5ad.or_else(|| is_h5ad(&path).then(H5adScan::default));
        Self { path, h5ad }
    }

    /// The `.h5ad` file at `path` as it is now, read as `options` say: every later read
    /// is refused once the file is another version (task 2.11).
    ///
    /// # Errors
    /// `CP-E110` if there is no file.
    pub fn scan_h5ad(path: impl Into<PathBuf>, options: H5adScan) -> Result<Self, CytoplexError> {
        let path = path.into();
        let file = Some(path_stamp(&path)?);
        Ok(Self {
            path,
            h5ad: Some(H5adScan { file, ..options }),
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
            None => open_atlas_schema(&self.path),
            Some(options) => self.unchanged(options, || h5ad_schema(&self.path, options)),
        }
    }

    /// Check that the atlas's schema is still `expected`, the one a plan was built on.
    ///
    /// # Errors
    /// `CP-E127` if it is not; those of [`AtlasSource::schema`].
    pub fn check_schema(&self, expected: &AtlasSchema) -> Result<(), CytoplexError> {
        if &self.schema()? == expected {
            return Ok(());
        }
        Err(self.changed(match &self.h5ad {
            None => "its schema.json is not the one the plan read".to_owned(),
            Some(_) => "its cells, features or layers are not the ones the plan read".to_owned(),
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
            Some(_) => path_stamp(&self.path),
        }
    }

    /// Check that the atlas is still the version `expected` ([`AtlasSource::stamp`]), for a
    /// caller that reads it piece by piece.
    ///
    /// # Errors
    /// `CP-E127` if it was replaced, written to or deleted.
    pub fn check_stamp(&self, expected: FileStamp) -> Result<(), CytoplexError> {
        let now = self
            .stamp()
            .map_err(|_| self.changed("it was deleted or moved while it was read".to_owned()))?;
        same_stamp(&self.text(), expected, now)
    }

    /// The whole `axis` table, as [`read_table`].
    ///
    /// # Errors
    /// Those of [`read_table`]; for a file, `convert`'s for a table, and `CP-E127` if it
    /// changed.
    pub fn table(&self, axis: TableAxis) -> Result<DataFrame, CytoplexError> {
        match &self.h5ad {
            None => read_table(&self.path, axis),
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
            None => read_ids(&self.path, axis, n_rows),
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
            None => read_symbols(&self.path, n_rows),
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
            None => read_table_column(&self.path, axis, name, n_rows),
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
            return read_table_columns(&self.path, axis, names, n_rows);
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
                let storage = StoreStorage::open(&self.path)?;
                LayerReader::open(Arc::new(storage), &self.text(), layer, grid)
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

    /// Layer `name` whole, as [`read_layer`]; a file's one cell block after the other.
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
        if self.h5ad.is_none() {
            return read_layer(&self.path, name, n_cells, n_features, tiling);
        }
        let reader = self.layer_reader(name, TileGrid::new(n_cells, n_features, tiling)?)?;
        let mut out = CsrMatrix {
            n_cells,
            n_features,
            indptr: Vec::with_capacity(n_cells as usize + 1),
            indices: Vec::new(),
            data: Vec::new(),
        };
        out.indptr.push(0);
        let all = AxisSelection::All;
        for block in reader.cell_blocks(&all, &all, NonZeroUsize::MIN)? {
            let block = block?.block;
            let (stored, values): (_, &[T]) = match block.data() {
                CellValues::F32(values) => (f32::ZARR_DTYPE, bytemuck::cast_slice(values)),
                CellValues::U32(values) => (u32::ZARR_DTYPE, bytemuck::cast_slice(values)),
            };
            if stored != T::ZARR_DTYPE {
                return Err(CytoplexError::LayerDtype {
                    layer: name.to_owned(),
                    stored: stored.to_owned(),
                    requested: T::ZARR_DTYPE.to_owned(),
                });
            }
            let start = out.indices.len() as u64;
            out.indptr
                .extend(block.indptr()[1..].iter().map(|&end| start + end));
            out.indices.extend_from_slice(block.indices());
            out.data.extend_from_slice(values);
        }
        Ok(out)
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
        let check = || same_stamp(&self.text(), scanned, path_stamp(&self.path)?);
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
