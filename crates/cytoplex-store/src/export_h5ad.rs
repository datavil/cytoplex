//! `sink_h5ad`: export a store as an `.h5ad` file for scanpy and anndata (task 2.7).
//!
//! Does: check the target and the options before reading the matrix, then write the
//! anndata 0.13 layout (encodings as anndata's h5py writer, the ones the 2.6 importer
//! reads): `obs` and `var` dataframes from the tables (`export_h5ad_table`), the chosen
//! layer as `X` and every other layer under `layers/`, all as `csr_matrix` 0.1.0, the
//! cell embeddings under `obsm` and the feature embeddings under `varm` (dense `array`
//! 0.2.0, rows x components, task 5.11), the graphs under `obsp` (`csr_matrix` 0.1.0),
//! an empty `varp`, and `uns` with the name of the layer written as `X`. Each layer is streamed one cell
//! block at a time through the tile reader (R8): memory is the two tables and
//! `blocks_in_flight` cell blocks. The file is written next to the target and renamed
//! into place only when complete (`atomic_file`), after a last check the caller may
//! pass ([`sink_h5ad_checked`]).
//! Embeddings and graphs are read whole (they are small next to the matrix, §6, §7).
//! Does not: compress, or write dense matrices (R8; anndata reads CSR as scipy CSR).

use std::num::NonZeroUsize;
use std::path::Path;
use std::sync::Arc;

use cytoplex_core::Axis;
use cytoplex_error::CytoplexError;
use hdf5_metno::{Dataset, H5Type};

use crate::atomic_file::AtomicFile;
use crate::cell_block::CellValues;
use crate::commit_check::{CommitCheck, proceed};
use crate::embedding_io::{Embedding, FloatValues, read_embedding};
use crate::export_h5::H5Out;
use crate::export_h5ad_table::write_table;
use crate::export_images::write_spatial;
use crate::graph_io::{Graph, read_graph};
use crate::image_io::read_image_libraries;
use crate::layer_open::ValueDtype;
use crate::selection::AxisSelection;
use crate::store_schema::{SchemaLayer, StoreSchema, read_atlas_schema, read_schema};
use crate::store_storage::{StoreStorage, protected_paths};
use crate::store_version::check_format_version;
use crate::table_axis::TableAxis;
use crate::table_io::read_table;
use crate::tile_reader::LayerReader;

/// Default of [`SinkH5adOptions::blocks_in_flight`].
pub const DEFAULT_EXPORT_BLOCKS_IN_FLIGHT: usize = 2;

/// The `uns` entry that holds the name of the layer an export wrote as `X` (format.md §12),
/// read back by the importer (issue 80).
pub const X_LAYER_KEY: &str = "cytoplex_x_layer";

/// Options of [`sink_h5ad`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SinkH5adOptions {
    /// The layer written as `X`; every other layer goes to `layers/`. `None` writes no
    /// `X` (anndata then has `X = None`) and every layer under `layers/`.
    pub x_layer: Option<String>,
    /// Replace an existing file at the target (never a directory).
    pub overwrite: bool,
    /// Cell blocks read at once per layer; memory grows with it.
    pub blocks_in_flight: NonZeroUsize,
}

impl Default for SinkH5adOptions {
    fn default() -> Self {
        Self {
            x_layer: None,
            overwrite: false,
            blocks_in_flight: NonZeroUsize::MIN.saturating_add(DEFAULT_EXPORT_BLOCKS_IN_FLIGHT - 1),
        }
    }
}

/// Export the store at `store` as an `.h5ad` file at `target`.
///
/// `anndata.read_h5ad(target)` gives one `obs` row per cell (index `cell_id`), one
/// `var` row per feature (index `feature_id`), the layer `options.x_layer` as `X` and the
/// other layers in `layers`, all as scipy CSR with the layer's dtype (`float32` or
/// `uint32`). `Enum` columns become categoricals (category order and `ordered` kept),
/// integer and boolean columns with nulls nullable arrays. Nothing exists at `target`
/// unless the whole export succeeds.
///
/// # Errors
/// - `CP-E116`, `CP-E115` if `store` is not a cytoplex store of a supported version;
///   `CP-E122` if its `schema.json` is invalid; `CP-E113`, `CP-E107` for a corrupt table
///   or layer.
/// - `CP-E109` if `options.x_layer` is not a layer of the store.
/// - `CP-E123` if `target` exists (and `overwrite` is off, or it is a directory).
/// - `CP-E124` for a column name or string h5ad cannot hold.
/// - `CP-E110` if the store cannot be read or the file cannot be written.
pub fn sink_h5ad(
    store: &Path,
    target: &Path,
    options: &SinkH5adOptions,
) -> Result<(), CytoplexError> {
    sink_h5ad_checked(store, target, options, &proceed)
}

/// [`sink_h5ad`] with a last check: `before_commit` runs once the whole file is
/// written and synced, right before it is renamed to `target`. If it fails, `target`
/// is as it was and the temporary file is deleted (the executor passes its cancel
/// check, so a cancelled sink leaves no file). It also runs before each chunk of a tissue image.
///
/// # Errors
/// Those of [`sink_h5ad`], and the error of `before_commit`.
pub fn sink_h5ad_checked(
    store: &Path,
    target: &Path,
    options: &SinkH5adOptions,
    before_commit: CommitCheck<'_>,
) -> Result<(), CytoplexError> {
    let (storage, schema) = open_input(store, options)?;
    // Fail early: the target before anything is read or written.
    check_outside_store(store, target)?;
    let file = AtomicFile::create(target, options.overwrite)?;
    let out = H5Out::create(file.path(), target)?;
    write_file(&out, &storage, store, &schema, options, before_commit)?;
    out.close()?;
    file.commit(before_commit)
}

/// Write the store at `store` into `out`, a part of a file, as [`sink_h5ad`] writes it into one
/// of its own (issue 59).
///
/// # Errors
/// Those of [`sink_h5ad`] but for the target's.
pub(crate) fn export_part(
    out: &H5Out,
    store: &Path,
    options: &SinkH5adOptions,
) -> Result<(), CytoplexError> {
    let (storage, schema) = open_input(store, options)?;
    write_file(out, &storage, store, &schema, options, &proceed)
}

/// Open the store to export and check that it has the layer for `X`.
fn open_input(
    store: &Path,
    options: &SinkH5adOptions,
) -> Result<(Arc<StoreStorage>, StoreSchema), CytoplexError> {
    let store_text = store.display().to_string();
    let storage = Arc::new(StoreStorage::open(store)?);
    check_format_version(&*storage, &store_text)?;
    let schema = read_schema(store)?;
    if let Some(name) = &options.x_layer
        && !schema.layers.iter().any(|layer| &layer.name == name)
    {
        return Err(CytoplexError::MissingMember {
            kind: "layer".to_owned(),
            name: name.clone(),
            store: store_text,
            suggestions: cytoplex_core::suggest(
                name,
                schema.layers.iter().map(|layer| layer.name.as_str()),
            )
            .into(),
        });
    }
    Ok((storage, schema))
}

/// `CP-E123` if `target` lies inside the store, or the one that lists it as a modality: a
/// writer adds no members (format.md §2).
fn check_outside_store(store: &Path, target: &Path) -> Result<(), CytoplexError> {
    let parent = match target.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => parent,
        _ => Path::new("."),
    };
    let Ok(parent) = parent.canonicalize() else {
        return Ok(()); // A missing parent is reported by `AtomicFile::create`.
    };
    if (protected_paths(store).iter()).any(|held| parent.starts_with(held)) {
        return Err(CytoplexError::OutputExists {
            path: target.display().to_string(),
            problem: "it is inside the store being exported".to_owned(),
        });
    }
    Ok(())
}

/// Write every member of the file.
fn write_file(
    out: &H5Out,
    storage: &Arc<StoreStorage>,
    path: &Path,
    schema: &StoreSchema,
    options: &SinkH5adOptions,
    check: CommitCheck<'_>,
) -> Result<(), CytoplexError> {
    let store = &path.display().to_string();
    let cells = &read_table(path, TableAxis::Cells)?;
    let features = &read_table(path, TableAxis::Features)?;
    out.root(("anndata", "0.1.0"))?;
    let ordered = |axis: TableAxis| -> Vec<&str> {
        schema
            .ordered
            .iter()
            .filter(|(column_axis, _)| *column_axis == axis)
            .map(|(_, name)| name.as_str())
            .collect()
    };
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
        features,
        &ordered(TableAxis::Features),
    )?;
    let x_layer = options.x_layer.as_deref();
    for layer in schema
        .layers
        .iter()
        .filter(|layer| Some(layer.name.as_str()) == x_layer)
    {
        write_layer(out, "X", storage, store, schema, layer, options)?;
    }
    out.group("layers", ("dict", "0.1.0"))?;
    for layer in schema
        .layers
        .iter()
        .filter(|layer| Some(layer.name.as_str()) != x_layer)
    {
        let member = format!("layers/{}", layer.name);
        write_layer(out, &member, storage, store, schema, layer, options)?;
    }
    write_members(out, path)?;
    write_varp_and_uns(out, x_layer)?;
    write_spatial(out, &read_image_libraries(path)?, check)
}

/// The empty `varp`, and `uns` with only the name of the layer written as `X`, if any
/// ([`X_LAYER_KEY`]): `X` itself has no name in an `.h5ad`.
pub(crate) fn write_varp_and_uns(out: &H5Out, x_layer: Option<&str>) -> Result<(), CytoplexError> {
    out.group("varp", ("dict", "0.1.0"))?;
    out.group("uns", ("dict", "0.1.0"))?;
    match x_layer {
        Some(name) => out.string(&format!("uns/{X_LAYER_KEY}"), name),
        None => Ok(()),
    }
}

/// The embeddings as `obsm`/`varm` arrays and the graphs as `obsp` CSR matrices.
fn write_members(out: &H5Out, store: &Path) -> Result<(), CytoplexError> {
    let schema = read_atlas_schema(store)?;
    let embeddings = schema
        .embeddings
        .iter()
        .map(|entry| read_embedding(store, &entry.name))
        .collect::<Result<Vec<_>, CytoplexError>>()?;
    let graphs = schema
        .graphs
        .iter()
        .map(|entry| read_graph(store, &entry.name))
        .collect::<Result<Vec<_>, CytoplexError>>()?;
    write_embeddings_and_graphs(out, &embeddings, &graphs)
}

/// Write `embeddings` under `obsm`/`varm` (dense `array` 0.2.0, rows x components) and
/// `graphs` under `obsp` (`csr_matrix` 0.1.0, int32 positions when they fit), creating
/// the three groups; shared by the export and the streaming writer (task 12.8).
pub(crate) fn write_embeddings_and_graphs(
    out: &H5Out,
    embeddings: &[Embedding],
    graphs: &[Graph],
) -> Result<(), CytoplexError> {
    out.group("obsm", ("dict", "0.1.0"))?;
    out.group("varm", ("dict", "0.1.0"))?;
    for embedding in embeddings {
        let group = match embedding.axis {
            Axis::Cells => "obsm",
            Axis::Features => "varm",
        };
        let member = format!("{group}/{}", embedding.name);
        let shape = (embedding.n_rows() as usize, embedding.width as usize);
        match &embedding.values {
            FloatValues::F32(values) => out.matrix(&member, shape, values)?,
            FloatValues::F64(values) => out.matrix(&member, shape, values)?,
        }
    }
    out.group("obsp", ("dict", "0.1.0"))?;
    for graph in graphs {
        let member = format!("obsp/{}", graph.name);
        let group = out.group(&member, ("csr_matrix", "0.1.0"))?;
        let n_cells = graph.n_cells();
        out.attr_array(&member, &group, "shape", &[n_cells as i64, n_cells as i64])?;
        match &graph.weights {
            FloatValues::F32(values) => out.dataset(&format!("{member}/data"), values, None)?,
            FloatValues::F64(values) => out.dataset(&format!("{member}/data"), values, None)?,
        };
        // int32 when every index fits, as scipy keeps them (as the layers).
        let fits = |value: u64| value <= i32::MAX as u64;
        if fits(n_cells) && fits(graph.nnz()) {
            let indices: Vec<i32> = graph.indices.iter().map(|&index| index as i32).collect();
            let indptr: Vec<i32> = graph.indptr.iter().map(|&offset| offset as i32).collect();
            out.dataset(&format!("{member}/indices"), &indices, None)?;
            out.dataset(&format!("{member}/indptr"), &indptr, None)?;
        } else {
            let indices: Vec<i64> = graph
                .indices
                .iter()
                .map(|&index| i64::from(index))
                .collect();
            let indptr: Vec<i64> = graph.indptr.iter().map(|&offset| offset as i64).collect();
            out.dataset(&format!("{member}/indices"), &indices, None)?;
            out.dataset(&format!("{member}/indptr"), &indptr, None)?;
        }
    }
    Ok(())
}

/// The CSR datasets of one matrix, written block by block.
struct CsrOut<'a> {
    out: &'a H5Out,
    member: String,
    data: Dataset,
    indices: Dataset,
    indptr: Dataset,
    /// int32 indices (`n_features` and `nnz` fit), as scipy uses when it can.
    narrow_indices: bool,
    /// int32 indptr (same rule).
    narrow_indptr: bool,
}

impl CsrOut<'_> {
    fn write_index<T: H5Type>(
        &self,
        name: &str,
        dataset: &Dataset,
        offset: u64,
        values: &[T],
    ) -> Result<(), CytoplexError> {
        self.out
            .write_at(&format!("{}/{name}", self.member), dataset, offset, values)
    }

    /// Indices or indptr values at `offset`, in the dataset's width.
    fn write_positions(
        &self,
        name: &str,
        dataset: &Dataset,
        narrow: bool,
        offset: u64,
        values: impl Iterator<Item = u64>,
    ) -> Result<(), CytoplexError> {
        if narrow {
            let values: Vec<i32> = values.map(|value| value as i32).collect();
            self.write_index(name, dataset, offset, &values)
        } else {
            let values: Vec<i64> = values.map(|value| value as i64).collect();
            self.write_index(name, dataset, offset, &values)
        }
    }
}

/// Stream layer `layer` into the `csr_matrix` group `member`.
fn write_layer(
    out: &H5Out,
    member: &str,
    storage: &Arc<StoreStorage>,
    store: &str,
    schema: &StoreSchema,
    layer: &SchemaLayer,
    options: &SinkH5adOptions,
) -> Result<(), CytoplexError> {
    let grid = schema.grid;
    let (n_cells, n_features) = (grid.n_cells(), grid.n_features());
    let reader = LayerReader::open(Arc::clone(storage), store, &layer.name, grid)?;
    let group = out.group(member, ("csr_matrix", "0.1.0"))?;
    out.attr_array(
        member,
        &group,
        "shape",
        &[n_cells as i64, n_features as i64],
    )?;
    let fits = |value: u64| value <= i32::MAX as u64;
    let data_member = format!("{member}/data");
    let data = match layer.dtype {
        ValueDtype::F32 => out.empty_dataset::<f32>(&data_member, layer.nnz)?,
        ValueDtype::U32 => out.empty_dataset::<u32>(&data_member, layer.nnz)?,
    };
    // One width for both, as scipy keeps them: int32 when every index fits.
    let narrow_indices = fits(n_features) && fits(layer.nnz);
    let narrow_indptr = narrow_indices;
    let indices_member = format!("{member}/indices");
    let indptr_member = format!("{member}/indptr");
    let indices = if narrow_indices {
        out.empty_dataset::<i32>(&indices_member, layer.nnz)?
    } else {
        out.empty_dataset::<i64>(&indices_member, layer.nnz)?
    };
    let indptr = if narrow_indptr {
        out.empty_dataset::<i32>(&indptr_member, n_cells + 1)?
    } else {
        out.empty_dataset::<i64>(&indptr_member, n_cells + 1)?
    };
    let csr = CsrOut {
        out,
        member: member.to_owned(),
        data,
        indices,
        indptr,
        narrow_indices,
        narrow_indptr,
    };
    csr.write_positions("indptr", &csr.indptr, narrow_indptr, 0, std::iter::once(0))?;

    let corrupt = |problem: String| CytoplexError::CorruptLayer {
        layer: layer.name.clone(),
        problem,
    };
    let mut entries = 0_u64;
    let mut rows = 0_u64;
    for selected in reader.cell_blocks(
        &AxisSelection::All,
        &AxisSelection::All,
        options.blocks_in_flight,
    )? {
        let block = selected?.block;
        let block_nnz = block.nnz();
        if entries + block_nnz > layer.nnz {
            return Err(corrupt(format!(
                "it holds more entries than the {} schema.json gives",
                layer.nnz
            )));
        }
        match block.data() {
            CellValues::F32(values) => csr.write_index("data", &csr.data, entries, values)?,
            CellValues::U32(values) => csr.write_index("data", &csr.data, entries, values)?,
        }
        csr.write_positions(
            "indices",
            &csr.indices,
            csr.narrow_indices,
            entries,
            block.indices().iter().map(|&index| u64::from(index)),
        )?;
        csr.write_positions(
            "indptr",
            &csr.indptr,
            csr.narrow_indptr,
            rows + 1,
            block.indptr()[1..].iter().map(|&offset| entries + offset),
        )?;
        entries += block_nnz;
        rows += block.n_rows() as u64;
    }
    if entries != layer.nnz || rows != n_cells {
        return Err(corrupt(format!(
            "it holds {entries} entries in {rows} rows, but schema.json gives {} entries in {n_cells} cells",
            layer.nnz
        )));
    }
    Ok(())
}
