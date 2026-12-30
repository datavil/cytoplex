//! Write a store as a modality of another, its cells in another order (issue 56).
//!
//! Does: copy everything a finished store holds into a modality of the store being written
//! ([`write_reordered`]), row `i` the cell of a given list's `i`-th ID: layers, cell table,
//! cell embeddings and graphs reordered alike; features and lineage as they are. Its
//! `provenance.json` records no plan: that of the source gives the cells in another order.
//! Reads the layers in batches of cells of about a given number of entries, each batch
//! once over the cell blocks that hold its cells, so memory does not grow with the cells and a
//! smaller batch reads more often. The modalities of one store share one order this way,
//! which a plan cannot give: every step keeps the order of the store it reads.
//! Does not: leave out or add cells, or decide on the order.

use std::collections::HashMap;
use std::num::NonZeroUsize;

use cytoplex_core::{Axis, ColumnDtype};
use cytoplex_error::CytoplexError;
use polars::prelude::{IdxCa, IdxSize, NamedFrom};

use crate::atlas_source::AtlasSource;
use crate::cell_block::{CellBlock, CellBlockParts, CellData, CellValues};
use crate::commit_check::CommitCheck;
use crate::graph_io::Graph;
use crate::selection::AxisSelection;
use crate::store_writer::{LayerSpec, StoreWriter};
use crate::table_axis::TableAxis;
use crate::tile_reader::SelectedBlock;
use crate::tiling::TileGrid;
use crate::write_options::LayerWriteOptions;
use crate::zarr_arrays::store_io;

/// Entries of all layers in one batch of [`write_reordered`] without a memory limit: read
/// and reordered they take 16 bytes each, about 270 MB.
pub const REORDER_BATCH_ENTRIES: u64 = 16 << 20;

/// Write the store `source` as the modality `name` of `root`, its cells in the order of
/// `order`: every cell ID of `source` once. Works on about `batch_entries` entries at a time,
/// at least one cell block's; `check` runs before every batch and before the modality counts
/// as finished, and stops with its error. Runs on the current rayon pool.
///
/// # Errors
/// - `CP-E104` if `order` is not every cell of `source` once.
/// - Those of [`StoreWriter::modality`], [`StoreWriter::push`] and [`StoreWriter::finish`].
/// - The reader's: `CP-E109`, `CP-E110`, `CP-E127` if `source` was replaced; that of `check`.
pub fn write_reordered(
    source: &AtlasSource,
    order: &[String],
    root: &mut StoreWriter,
    name: &str,
    batch_entries: u64,
    check: CommitCheck<'_>,
) -> Result<(), CytoplexError> {
    let schema = source.schema()?;
    let path = source.path().display().to_string();
    let positions = positions(&source.ids(TableAxis::Cells, schema.n_cells)?, order, &path)?;
    let specs: Vec<LayerSpec> = (schema.layers.iter())
        .map(|layer| LayerSpec {
            name: layer.name.clone(),
            dtype: layer.dtype.into(),
            options: LayerWriteOptions::default(),
        })
        .collect();
    let features = source.table(TableAxis::Features)?;
    let mut writer = root.modality(name, &features, &specs, schema.tiling.feature_block_size)?;
    for (axis, table) in [
        (TableAxis::Cells, &schema.cells),
        (TableAxis::Features, &schema.features),
    ] {
        for column in &table.columns {
            if matches!(column.dtype, ColumnDtype::Enum { ordered: true, .. }) {
                writer.mark_ordered(axis, &column.name);
            }
            if let Some(lineage) = &column.lineage {
                writer.set_lineage(axis, &column.name, lineage.clone());
            }
            if column.from_cells {
                writer.mark_from_cells(&column.name);
            }
        }
    }
    if let Some(layer) = &schema.default_layer {
        writer.set_default_layer(layer)?;
    }

    let grid = TileGrid::new(schema.n_cells, schema.n_features, schema.tiling)?;
    let readers = (schema.layers.iter())
        .map(|layer| source.layer_reader(&layer.name, grid))
        .collect::<Result<Vec<_>, _>>()?;
    if !readers.is_empty() {
        let entries = schema.layers.iter().map(|layer| layer.nnz).sum();
        let rows = batch_rows(
            schema.n_cells,
            entries,
            batch_entries,
            grid.cell_block_size(),
        );
        for batch in positions.chunks(rows) {
            check()?;
            let mut sorted = batch.to_vec();
            sorted.sort_unstable();
            let cells = AxisSelection::Indices(sorted);
            let blocks = (readers.iter().zip(&specs))
                .map(|(reader, spec)| {
                    let read: Vec<SelectedBlock> = reader
                        .cell_blocks(&cells, &AxisSelection::All, NonZeroUsize::MIN)?
                        .collect::<Result<_, _>>()?;
                    in_order(&read, batch, CellData::new(spec.dtype), schema.n_features)
                })
                .collect::<Result<Vec<_>, _>>()?;
            writer.push(&blocks)?;
        }
    }

    for entry in &schema.embeddings {
        let mut embedding = source.embedding(&entry.name)?;
        if embedding.axis == Axis::Cells {
            let width = usize::try_from(embedding.width).unwrap_or(usize::MAX);
            let values = (positions.iter()).flat_map(|&row| {
                let start = row as usize * width;
                start..start + width
            });
            embedding.values = embedding.values.take(values);
        }
        writer.add_embedding(embedding);
    }
    for entry in &schema.graphs {
        writer.add_graph(reordered_graph(source.graph(&entry.name)?, &positions));
    }
    if !schema.images.is_empty() {
        writer.add_images(source.image_libraries()?);
    }
    // At most 2^32 - 1 cells (format.md §4.5).
    let taken: Vec<IdxSize> = positions.iter().map(|&row| row as IdxSize).collect();
    let cells = source
        .table(TableAxis::Cells)?
        .take(&IdxCa::new("cells".into(), taken))
        .map_err(|error| store_io("read table", &path, error))?;
    source.check_scanned()?;
    writer.finish_checked(&cells, None, check)?;
    // The images were read by the last step.
    source.check_scanned()
}

/// The row of `ids` that holds each cell of `order`.
fn positions(ids: &[String], order: &[String], store: &str) -> Result<Vec<u64>, CytoplexError> {
    let rows: HashMap<&str, u64> = (ids.iter().map(String::as_str)).zip(0_u64..).collect();
    let mut seen = vec![false; ids.len()];
    let found: Vec<u64> = (order.iter())
        .filter_map(|id| rows.get(id.as_str()).copied())
        .filter(|&row| !std::mem::replace(&mut seen[row as usize], true))
        .collect();
    if found.len() == ids.len() && order.len() == ids.len() {
        return Ok(found);
    }
    Err(CytoplexError::InvalidParameter {
        parameter: "order".to_owned(),
        value: format!(
            "{} cell IDs, {} of them in '{store}'",
            order.len(),
            found.len()
        ),
        accepted: format!("each of its {} cells once", ids.len()),
    })
}

/// Rows of one batch: whole cell blocks of `block` rows of about `batch_entries` of the
/// `entries` in `n_cells` rows, at least one block.
fn batch_rows(n_cells: u64, entries: u64, batch_entries: u64, block: u64) -> usize {
    let rows = u128::from(batch_entries) * u128::from(n_cells) / u128::from(entries.max(1));
    let blocks = (rows / u128::from(block)).max(1);
    usize::try_from(blocks * u128::from(block)).unwrap_or(usize::MAX)
}

/// The rows `order` (store positions) as one block, from the blocks `read` that hold them.
fn in_order(
    read: &[SelectedBlock],
    order: &[u64],
    empty: CellData,
    n_features: u64,
) -> Result<CellBlock, CytoplexError> {
    // Where each store position was read, by position: `read` is in store order.
    let mut places: Vec<(u64, usize, usize)> = Vec::with_capacity(order.len());
    for (at, block) in read.iter().enumerate() {
        places.extend((block.cells.iter().enumerate()).map(|(row, &cell)| (cell, at, row)));
    }
    let entries: usize = read.iter().map(|block| block.block.indices().len()).sum();
    let mut parts = CellBlockParts {
        data: empty,
        ..CellBlockParts::new(crate::layer_open::ValueDtype::F32)
    };
    parts.indptr.reserve_exact(order.len() + 1);
    parts.indices.reserve_exact(entries);
    match &mut parts.data {
        CellData::F32(data) => data.reserve_exact(entries),
        CellData::U32(data) => data.reserve_exact(entries),
    }
    parts.indptr.push(0);
    for &cell in order {
        // The reader gives every cell selected, so each is there.
        if let Ok(found) = places.binary_search_by_key(&cell, |place| place.0) {
            let (_, at, row) = places[found];
            let block = &read[at].block;
            let range = block.indptr()[row] as usize..block.indptr()[row + 1] as usize;
            parts
                .indices
                .extend_from_slice(&block.indices()[range.clone()]);
            match (&mut parts.data, block.data()) {
                (CellData::F32(data), CellValues::F32(from)) => {
                    data.extend_from_slice(&from[range])
                }
                (CellData::U32(data), CellValues::U32(from)) => {
                    data.extend_from_slice(&from[range])
                }
                // The reader checked the layer's dtype: `from_parts` refuses the rest.
                _ => {}
            }
        }
        parts.indptr.push(parts.indices.len() as u64);
    }
    CellBlock::from_parts(parts, n_features)
}

/// `graph` with row and column `i` the cell that was `positions[i]`.
fn reordered_graph(graph: Graph, positions: &[u64]) -> Graph {
    let mut moved = vec![0_u32; positions.len()];
    for (&old, new) in positions.iter().zip(0_u32..) {
        moved[old as usize] = new;
    }
    let mut indptr = Vec::with_capacity(positions.len() + 1);
    indptr.push(0);
    let mut indices = Vec::with_capacity(graph.indices.len());
    let mut from = Vec::with_capacity(graph.indices.len());
    let mut row: Vec<(u32, usize)> = Vec::new();
    for &old in positions {
        let old = old as usize;
        row.clear();
        let edges = graph.indptr[old] as usize..graph.indptr[old + 1] as usize;
        row.extend(edges.map(|edge| (moved[graph.indices[edge] as usize], edge)));
        row.sort_unstable();
        indices.extend(row.iter().map(|(cell, _)| *cell));
        from.extend(row.iter().map(|(_, edge)| *edge));
        indptr.push(indices.len() as u64);
    }
    Graph {
        name: graph.name,
        indptr,
        indices,
        weights: graph.weights.take(from.into_iter()),
    }
}
