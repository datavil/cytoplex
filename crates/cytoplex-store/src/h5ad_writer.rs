//! Write an `.h5ad` file straight from a stream of `CellBlock`s (task 12.8).
//!
//! Does: [`H5adWriter`] is the `.h5ad` counterpart of [`crate::StoreWriter`], with the
//! same calls (`create`, `push` per block, `add_embedding`, `add_graph`,
//! `mark_ordered`, `finish_checked`) and the same checks, and it writes what 2.7's
//! [`crate::sink_h5ad`] writes for the store that `StoreWriter` would have written: the
//! anndata 0.13 layout, the chosen layer as `X` and the others under `layers/` (all
//! `csr_matrix` 0.1.0, zeros dropped as a store drops them, format.md §4.6, int32
//! positions), `obs`/`var` from the tables, `obsm`/`varm`/`obsp` from the embeddings
//! and graphs, an empty `varp`, and `uns` with the name of the layer written as `X`. Before 12.8 the executor wrote a whole cytoplex
//! store to a temporary directory (compressing every layer) and exported it (decoding
//! every layer again); this writer does neither.
//! Each CSR array is an uncompressed, chunked HDF5 dataset grown as rows arrive (the
//! nnz is known only at the end; anndata itself writes chunked datasets), written in
//! whole chunks from a buffer of less than one chunk, so the file's bytes do not depend
//! on how the rows were split into blocks or on the thread count (R11).
//! The AnnData of one modality in a MuData file is written the same way, into the group
//! `mod/<name>` of a file that [`crate::H5muWriter`] holds ([`H5adWriter::in_file`], issue 59).
//! The file is written next to the target and renamed into place only when complete
//! (`atomic_file`), after the caller's last check.
//! Does not: widen positions to int64. [`H5adWriter::fits`] says whether every
//! position of an output of at most that many cells and features fits int32; the executor
//! writes larger outputs through a store and 2.7's export, as before.
//!
//! Memory: per array a buffer of less than one chunk ([`H5AD_CHUNK_ENTRIES`] values at
//! most), the feature table, and the embeddings and graphs (held whole until `finish`,
//! as the store writer holds them).

use std::path::Path;

use cytoplex_error::CytoplexError;
use hdf5_metno::{Dataset, H5Type};
use polars::prelude::DataFrame;

use crate::atomic_file::AtomicFile;
use crate::cell_block::{CellBlock, CellValues};
use crate::commit_check::CommitCheck;
use crate::embedding_io::Embedding;
use crate::export_h5::H5Out;
use crate::export_h5ad::{write_embeddings_and_graphs, write_varp_and_uns};
use crate::export_h5ad_table::write_table;
use crate::export_images::write_spatial;
use crate::graph_io::Graph;
use crate::image_io::ImageLibrary;
use crate::layer_open::ValueDtype;
use crate::names::validate_member_name;
use crate::store_writer::{LayerSpec, check_blocks, check_members};
use crate::table_axis::TableAxis;
use crate::table_check::{PlainStrings, check_table};
use crate::value::LayerValue;

/// Values per HDF5 chunk of a CSR array, at most (1 MiB of `float32`); smaller when
/// the whole array cannot reach it.
pub const H5AD_CHUNK_ENTRIES: u64 = 1 << 18;

/// The largest position an int32 CSR array holds.
const INT32_MAX: u64 = i32::MAX as u64;

/// One growing 1-d dataset, written in whole chunks.
struct Growing<T> {
    member: String,
    dataset: Dataset,
    chunk: usize,
    pending: Vec<T>,
    written: usize,
}

impl<T: H5Type + Copy> Growing<T> {
    /// An empty chunked dataset `member` that can grow without limit.
    fn create(out: &H5Out, member: String, chunk: usize) -> Result<Self, CytoplexError> {
        let dataset = out
            .file
            .new_dataset::<T>()
            .chunk(chunk)
            // Whole chunks only: HDF5's chunk cache would only copy them once more.
            .chunk_cache(1, 0, 1.0)
            .shape(0..)
            .create(out.place(&member).as_ref())
            .map_err(|error| out.write_error(&member, error))?;
        Ok(Self {
            member,
            dataset,
            chunk,
            pending: Vec::with_capacity(chunk),
            written: 0,
        })
    }

    /// Append `values`, writing every chunk they complete.
    fn extend(
        &mut self,
        out: &H5Out,
        values: impl Iterator<Item = T>,
    ) -> Result<(), CytoplexError> {
        for value in values {
            self.pending.push(value);
            if self.pending.len() == self.chunk {
                self.write_pending(out)?;
            }
        }
        Ok(())
    }

    /// Append the values of `values`, writing every chunk they complete.
    fn extend_from_slice(&mut self, out: &H5Out, mut values: &[T]) -> Result<(), CytoplexError> {
        while !values.is_empty() {
            let take = (self.chunk - self.pending.len()).min(values.len());
            self.pending.extend_from_slice(&values[..take]);
            values = &values[take..];
            if self.pending.len() == self.chunk {
                self.write_pending(out)?;
            }
        }
        Ok(())
    }

    /// Write the buffered values at the end of the dataset.
    fn write_pending(&mut self, out: &H5Out) -> Result<(), CytoplexError> {
        if self.pending.is_empty() {
            return Ok(());
        }
        let end = self.written + self.pending.len();
        self.dataset
            .resize(end)
            .and_then(|()| {
                self.dataset
                    .as_writer()
                    .write_slice(self.pending.as_slice(), self.written..end)
            })
            .map_err(|error| out.write_error(&self.member, error))?;
        self.written = end;
        self.pending.clear();
        Ok(())
    }

    /// Values appended so far.
    fn len(&self) -> usize {
        self.written + self.pending.len()
    }
}

/// One layer's `csr_matrix` group being written.
struct CsrLayer {
    /// The group, `X` or `layers/<name>`.
    member: String,
    data_f32: Option<Growing<f32>>,
    data_u32: Option<Growing<u32>>,
    indices: Growing<i32>,
    indptr: Growing<i32>,
}

impl CsrLayer {
    fn create(
        out: &H5Out,
        member: String,
        dtype: ValueDtype,
        (entry_chunk, row_chunk): (usize, usize),
    ) -> Result<Self, CytoplexError> {
        let (data_f32, data_u32) = match dtype {
            ValueDtype::F32 => (
                Some(Growing::create(out, format!("{member}/data"), entry_chunk)?),
                None,
            ),
            ValueDtype::U32 => (
                None,
                Some(Growing::create(out, format!("{member}/data"), entry_chunk)?),
            ),
        };
        let indices = Growing::create(out, format!("{member}/indices"), entry_chunk)?;
        let mut indptr = Growing::create(out, format!("{member}/indptr"), row_chunk)?;
        indptr.extend(out, std::iter::once(0_i32))?;
        Ok(Self {
            member,
            data_f32,
            data_u32,
            indices,
            indptr,
        })
    }

    /// Append row `row` of `block`, without its zeros (format.md §4.6).
    fn push_row(
        &mut self,
        out: &H5Out,
        block: &CellBlock,
        row: usize,
    ) -> Result<(), CytoplexError> {
        match (block.data(), &mut self.data_f32, &mut self.data_u32) {
            (CellValues::F32(values), Some(data), _) => append_row(
                out,
                block,
                row,
                values,
                data,
                &mut self.indices,
                &mut self.indptr,
            ),
            (CellValues::U32(values), _, Some(data)) => append_row(
                out,
                block,
                row,
                values,
                data,
                &mut self.indices,
                &mut self.indptr,
            ),
            // check_blocks matched every dtype.
            _ => Ok(()),
        }
    }

    /// Write the buffers and the group's attributes; `n_cells` rows were pushed.
    fn finish(mut self, out: &H5Out, n_cells: u64, n_features: u64) -> Result<(), CytoplexError> {
        if let Some(data) = &mut self.data_f32 {
            data.write_pending(out)?;
        }
        if let Some(data) = &mut self.data_u32 {
            data.write_pending(out)?;
        }
        self.indices.write_pending(out)?;
        self.indptr.write_pending(out)?;
        let group = out
            .file
            .group(&out.place(&self.member))
            .map_err(|error| out.write_error(&self.member, error))?;
        out.attr_array(
            &self.member,
            &group,
            "shape",
            &[n_cells as i64, n_features as i64],
        )?;
        Ok(())
    }
}

/// Append the nonzero entries of row `row` of `block` to `data` and `indices`, and the
/// row's end to `indptr`.
fn append_row<T: LayerValue + H5Type + Copy>(
    out: &H5Out,
    block: &CellBlock,
    row: usize,
    values: &[T],
    data: &mut Growing<T>,
    indices: &mut Growing<i32>,
    indptr: &mut Growing<i32>,
) -> Result<(), CytoplexError> {
    let (start, end) = (
        block.indptr()[row] as usize,
        block.indptr()[row + 1] as usize,
    );
    let (values, positions) = (&values[start..end], &block.indices()[start..end]);
    if values.iter().any(|value| value.is_zero()) {
        // Zeros are dropped as a store drops them (format.md §4.6).
        let kept = values
            .iter()
            .zip(positions)
            .filter(|(value, _)| !value.is_zero());
        for (&value, &feature) in kept {
            data.extend(out, std::iter::once(value))?;
            indices.extend(out, std::iter::once(feature as i32))?;
        }
    } else {
        data.extend_from_slice(out, values)?;
        indices.extend(out, positions.iter().map(|&feature| feature as i32))?;
    }
    // `fits` bounds every position and entry count by i32::MAX.
    indptr.extend(out, std::iter::once(indices.len() as i32))
}

/// An `.h5ad` file being written from a stream of CellBlocks.
///
/// Nothing exists at the target until [`H5adWriter::finish_checked`] succeeds;
/// dropping the writer, or any error, deletes its temporary file.
pub struct H5adWriter {
    out: H5Out,
    features: DataFrame,
    names: Vec<String>,
    dtypes: Vec<ValueDtype>,
    layers: Vec<CsrLayer>,
    /// The layer written as `X`.
    x_layer: Option<String>,
    max_cells: u64,
    n_cells: u64,
    ordered: Vec<(TableAxis, String)>,
    embeddings: Vec<Embedding>,
    graphs: Vec<Graph>,
    images: Vec<ImageLibrary>,
    failed: bool,
    // Last, so dropped last: `out` and the datasets in `layers` keep the temporary file
    // open, and Windows removes no open file. `None` for a part of a file (`in_file`).
    file: Option<AtomicFile>,
}

impl H5adWriter {
    /// True when every CSR position of an output of at most `max_cells` cells and
    /// `n_features` features fits int32 (as 2.7's export decides from the final nnz): the
    /// nnz cannot pass `max_cells * n_features`. Only then can this writer be used.
    pub fn fits(max_cells: u64, n_features: u64) -> bool {
        n_features <= INT32_MAX
            && max_cells
                .checked_mul(n_features)
                .is_some_and(|entries| entries <= INT32_MAX)
    }

    /// Check the inputs and start writing an `.h5ad` file to `target`.
    ///
    /// `features` is the feature table (format.md §5; `var`), `layers` the layers in the
    /// order [`H5adWriter::push`] takes their blocks (their write options are not
    /// used), `x_layer` the one written as `X` (`None`: no `X`, every layer under
    /// `layers/`), `max_cells` an upper bound on the rows pushed (sizes the chunks of
    /// small files and is checked against [`H5adWriter::fits`]). With `overwrite`, an
    /// existing file at `target` is replaced once the new one is complete.
    ///
    /// # Errors
    /// - `CP-E111`, `CP-E112` or `CP-E101` if `features` breaks format.md §5.
    /// - `CP-E102` for a bad layer name, `CP-E103` for two layers whose names differ
    ///   only in case, `CP-E109` if `x_layer` is not one of `layers`.
    /// - `CP-E105` if the output may not fit int32 positions ([`H5adWriter::fits`]).
    /// - `CP-E123` if `target` exists (and `overwrite` is off, or it is a directory).
    /// - `CP-E110` if the file system fails.
    pub fn create(
        target: &Path,
        features: &DataFrame,
        layers: &[LayerSpec],
        x_layer: Option<&str>,
        max_cells: u64,
        overwrite: bool,
    ) -> Result<Self, CytoplexError> {
        Self::create_chunked(
            target,
            features,
            layers,
            x_layer,
            max_cells,
            overwrite,
            H5AD_CHUNK_ENTRIES,
        )
    }

    /// [`H5adWriter::create`] with at most `chunk_entries` values per HDF5 chunk
    /// (at least 1; [`H5AD_CHUNK_ENTRIES`] there). The content does not depend on it;
    /// tests use small chunks to cross chunk boundaries.
    ///
    /// # Errors
    /// Those of [`H5adWriter::create`].
    pub fn create_chunked(
        target: &Path,
        features: &DataFrame,
        layers: &[LayerSpec],
        x_layer: Option<&str>,
        max_cells: u64,
        overwrite: bool,
        chunk_entries: u64,
    ) -> Result<Self, CytoplexError> {
        Self::check_new(target, features, layers, x_layer, max_cells)?;
        let file = AtomicFile::create(target, overwrite)?;
        let out = H5Out::create(file.path(), target)?;
        Self::start(
            out,
            Some(file),
            features,
            layers,
            x_layer,
            max_cells,
            chunk_entries,
        )
    }

    /// [`H5adWriter::create`] for `out`, a part of a file: [`H5adWriter::finish_checked`] then
    /// completes that part, and the file's owner the file.
    ///
    /// # Errors
    /// Those of [`H5adWriter::create`] but for the target's.
    pub(crate) fn in_file(
        out: H5Out,
        features: &DataFrame,
        layers: &[LayerSpec],
        x_layer: Option<&str>,
        max_cells: u64,
    ) -> Result<Self, CytoplexError> {
        Self::check_new(Path::new(&out.target), features, layers, x_layer, max_cells)?;
        Self::start(
            out,
            None,
            features,
            layers,
            x_layer,
            max_cells,
            H5AD_CHUNK_ENTRIES,
        )
    }

    /// Check the inputs of [`H5adWriter::create`].
    fn check_new(
        target: &Path,
        features: &DataFrame,
        layers: &[LayerSpec],
        x_layer: Option<&str>,
        max_cells: u64,
    ) -> Result<(), CytoplexError> {
        check_table(TableAxis::Features, features, PlainStrings::Allowed)?;
        let n_features = features.height() as u64;
        for (position, layer) in layers.iter().enumerate() {
            validate_member_name("layer", &layer.name)?;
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
        if let Some(name) = x_layer
            && !layers.iter().any(|layer| layer.name == name)
        {
            return Err(CytoplexError::MissingMember {
                kind: "layer".to_owned(),
                name: name.to_owned(),
                store: target.display().to_string(),
                suggestions: cytoplex_core::suggest(
                    name,
                    layers.iter().map(|layer| layer.name.as_str()),
                )
                .into(),
            });
        }
        if !Self::fits(max_cells, n_features) {
            return Err(CytoplexError::LimitExceeded {
                quantity: "cells x features of an .h5ad written from a stream".to_owned(),
                value: max_cells.saturating_mul(n_features),
                limit: INT32_MAX,
                advice: "write it through a store and cytoplex_store::sink_h5ad".to_owned(),
            });
        }
        Ok(())
    }

    /// Start writing into `out` what [`H5adWriter::check_new`] checked.
    fn start(
        out: H5Out,
        file: Option<AtomicFile>,
        features: &DataFrame,
        layers: &[LayerSpec],
        x_layer: Option<&str>,
        max_cells: u64,
        chunk_entries: u64,
    ) -> Result<Self, CytoplexError> {
        let chunk_entries = chunk_entries.max(1);
        let n_features = features.height() as u64;
        out.root(("anndata", "0.1.0"))?;
        // Chunks no larger than the whole array can be, so small files stay small.
        let entry_chunk = (max_cells * n_features).clamp(1, chunk_entries) as usize;
        let row_chunk = (max_cells + 1).clamp(1, chunk_entries) as usize;
        let mut csr_layers = Vec::with_capacity(layers.len());
        for layer in layers
            .iter()
            .filter(|layer| Some(layer.name.as_str()) == x_layer)
        {
            out.group("X", ("csr_matrix", "0.1.0"))?;
            csr_layers.push((
                layer.name.clone(),
                CsrLayer::create(&out, "X".to_owned(), layer.dtype, (entry_chunk, row_chunk))?,
            ));
        }
        out.group("layers", ("dict", "0.1.0"))?;
        for layer in layers
            .iter()
            .filter(|layer| Some(layer.name.as_str()) != x_layer)
        {
            let member = format!("layers/{}", layer.name);
            out.group(&member, ("csr_matrix", "0.1.0"))?;
            csr_layers.push((
                layer.name.clone(),
                CsrLayer::create(&out, member, layer.dtype, (entry_chunk, row_chunk))?,
            ));
        }
        // In push order (the order of `layers`).
        let layers_in_order = layers
            .iter()
            .map(|layer| {
                let position = csr_layers
                    .iter()
                    .position(|(name, _)| *name == layer.name)
                    .unwrap_or_default();
                csr_layers.remove(position).1
            })
            .collect();
        Ok(Self {
            out,
            file,
            features: features.clone(),
            names: layers.iter().map(|layer| layer.name.clone()).collect(),
            dtypes: layers.iter().map(|layer| layer.dtype).collect(),
            layers: layers_in_order,
            x_layer: x_layer.map(str::to_owned),
            max_cells,
            n_cells: 0,
            ordered: Vec::new(),
            embeddings: Vec::new(),
            graphs: Vec::new(),
            images: Vec::new(),
            failed: false,
        })
    }

    /// Record the `Enum` column `column` of the `axis` table as ordered (anndata's
    /// `ordered=True` categorical), as [`crate::StoreWriter::mark_ordered`]. Checked by
    /// [`H5adWriter::finish_checked`].
    pub fn mark_ordered(&mut self, axis: TableAxis, column: &str) {
        self.ordered.push((axis, column.to_owned()));
    }

    /// Write `embedding` under `obsm` or `varm`; held until `finish`, which checks it.
    pub fn add_embedding(&mut self, embedding: Embedding) {
        self.embeddings.push(embedding);
    }

    /// Write `graph` under `obsp`; held until `finish`, which checks it.
    pub fn add_graph(&mut self, graph: Graph) {
        self.graphs.push(graph);
    }

    /// Write the tissue images of `libraries` under `uns["spatial"]`, as scanpy and squidpy
    /// keep them. Their pixels are read by [`H5adWriter::finish_checked`], one chunk at a time.
    pub fn add_images(&mut self, libraries: Vec<ImageLibrary>) {
        self.images.extend(libraries);
    }

    /// Write the next rows, as [`crate::StoreWriter::push`]: `blocks[l]` for layer `l`
    /// of [`H5adWriter::create`], over all features, the same rows in every layer. Zeros
    /// are dropped. Rows are written one after another on the calling thread (HDF5
    /// writes are serial), each row in every layer in turn.
    ///
    /// # Errors
    /// - `CP-E117`, before writing anything, if the blocks do not match the layers.
    /// - `CP-E105` if more rows arrive than the `max_cells` given to `create`.
    /// - `CP-E110` if a write fails, or an earlier one did; the writer is then unusable.
    pub fn push(&mut self, blocks: &[CellBlock]) -> Result<(), CytoplexError> {
        self.check_usable()?;
        let n_rows = check_blocks(
            "H5adWriter::push",
            blocks,
            &self.names,
            &self.dtypes,
            self.features.height() as u64,
        )?;
        let total = self.n_cells + n_rows;
        if total > self.max_cells {
            return Err(CytoplexError::LimitExceeded {
                quantity: "rows pushed to the .h5ad writer".to_owned(),
                value: total,
                limit: self.max_cells,
                advice: "give H5adWriter::create an upper bound on the cells".to_owned(),
            });
        }
        // Row by row, every layer's row in turn: the chunks fill, and so are placed in
        // the file, in the same order however the rows were split into blocks (R11).
        for row in 0..n_rows as usize {
            for (layer, block) in self.layers.iter_mut().zip(blocks) {
                if let Err(error) = layer.push_row(&self.out, block, row) {
                    self.failed = true;
                    return Err(error);
                }
            }
        }
        self.n_cells = total;
        Ok(())
    }

    /// Finish the file and move it to the target, as
    /// [`crate::StoreWriter::finish_checked`]: `cells` is the cell table, one row per
    /// pushed row (with no layers, its height is the cell count); `before_commit` runs
    /// once the file is written, closed and synced, right before the rename.
    ///
    /// # Errors
    /// - `CP-E111`, `CP-E112` or `CP-E101` if `cells` breaks format.md §5; `CP-E112` for
    ///   an ordered column that is not an `Enum`.
    /// - `CP-E119` if `cells` does not have one row per pushed row.
    /// - `CP-E102`, `CP-E103` or `CP-E104` for a bad embedding or graph (as the store
    ///   writer).
    /// - `CP-E124` for a column name or string h5ad cannot hold.
    /// - `CP-E123` if the target appeared meanwhile and may not be replaced.
    /// - The error of `before_commit`, `CP-E110` if the file system fails.
    pub fn finish_checked(
        mut self,
        cells: &DataFrame,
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
        check_members(&self.embeddings, &self.graphs, n_cells, n_features)?;
        for (axis, name) in &self.ordered {
            let frame = match axis {
                TableAxis::Cells => cells,
                TableAxis::Features => &self.features,
            };
            check_ordered(*axis, frame, name)?;
        }
        let ordered = |axis: TableAxis| -> Vec<&str> {
            self.ordered
                .iter()
                .filter(|(column_axis, _)| *column_axis == axis)
                .map(|(_, name)| name.as_str())
                .collect()
        };
        let out = &self.out;
        write_table(
            out,
            "obs",
            TableAxis::Cells,
            cells,
            &ordered(TableAxis::Cells),
        )?;
        write_table(
            out,
            "var",
            TableAxis::Features,
            &self.features,
            &ordered(TableAxis::Features),
        )?;
        for layer in std::mem::take(&mut self.layers) {
            layer.finish(out, n_cells, n_features)?;
        }
        write_embeddings_and_graphs(out, &self.embeddings, &self.graphs)?;
        write_varp_and_uns(out, self.x_layer.as_deref())?;
        write_spatial(out, &std::mem::take(&mut self.images), before_commit)?;
        let Self { out, file, .. } = self;
        out.close()?;
        match file {
            Some(file) => file.commit(before_commit),
            None => before_commit(),
        }
    }

    /// `CP-E110` if an earlier write failed.
    fn check_usable(&self) -> Result<(), CytoplexError> {
        if self.failed {
            return Err(CytoplexError::StoreIo {
                operation: "continue writing".to_owned(),
                path: self.out.target.clone(),
                detail: "an earlier write to this file failed; start a new writer".to_owned(),
            });
        }
        Ok(())
    }
}

/// `CP-E112` unless `name` is an `Enum` column of `frame`, as the store writer's
/// `schema.json` requires of an ordered column.
fn check_ordered(axis: TableAxis, frame: &DataFrame, name: &str) -> Result<(), CytoplexError> {
    let problem = match frame.column(name) {
        Ok(column) if matches!(column.dtype(), polars::prelude::DataType::Enum(..)) => {
            return Ok(());
        }
        Ok(column) => format!("has dtype {}, so it cannot be ordered", column.dtype()),
        Err(_) => "does not exist, so it cannot be ordered".to_owned(),
    };
    Err(CytoplexError::InvalidTableColumn {
        axis: axis.as_str().to_owned(),
        column: name.to_owned(),
        problem,
        accepted: "mark only Enum columns of the table as ordered".to_owned(),
    })
}
