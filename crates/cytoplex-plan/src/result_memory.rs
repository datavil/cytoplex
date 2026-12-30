//! What a terminal that returns data takes to return it (issue #2).
//!
//! Does: bound, from a plan's output schema alone, the memory a terminal needs after its
//! run to read what it returns and hand it to Python ([`Returned::memory`]). A memory
//! limit has to hold it beside the run, so a result that cannot fit is refused
//! (`CP-E401`) before anything is read.
//!
//! A member's bytes are those of its arrays in memory (a layer's `indices`, values and
//! row pointers, a column's values, an embedding's, a graph's, an image's pixels), at the schema's bounds:
//! after a filter on data the cells, features and entries left are known only by running,
//! so the bound is the whole axis's, and a limit may refuse a result that would have
//! fitted. Measured on macOS, in fresh processes, over stores of 24 to 45 million entries:
//! reading a graph or an embedding takes 2.5 to 2.6 times its bytes (the decoded arrays, the
//! joined ones and the copy Python owns), a layer 1.0 to 1.6 times (issue #72; 2.2 if one
//! cell block holds all of it), anndata reading an `.h5ad` little more than its bytes; the factors here leave
//! a margin.
//! Does not: count the run (`estimate.rs`), the modules a terminal imports, or what the
//! caller does with the result.

use cytoplex_core::Axis;

use crate::estimate::{RUN_OVERHEAD_BYTES, embedding_bytes, graph_bytes, layer_value_bytes};
use crate::estimate_tables::{ASSUMED_STRING_BYTES, table_bytes};
use crate::members::{Member, all_members};
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;

/// How much reading members into Python takes, in percent of their bytes.
const READ_PERCENT: u128 = 300;
/// The same for `to_anndata`, which reads each array of the file once.
const ANNDATA_PERCENT: u128 = 125;
/// Batches in stored order, in percent of a batch: the one being built and the one before it,
/// which a loop's variable still holds.
const STORED_BATCH_PERCENT: u128 = 200;
/// Beside it, in percent of one block: the block read, and what macOS's allocator keeps of
/// the parts of blocks freed (measured: 210 to 330 MB with blocks of 56 MB; with
/// `MallocSpaceEfficient=1` a third less).
const STORED_BLOCK_PERCENT: u128 = 600;
/// What is held of the blocks shuffled batches are drawn from, in percent of the rows still
/// to come: a third more at most.
const MIXED_PERCENT: u128 = 150;
/// Beside them, in percent of one block: the block read, and what macOS's allocator keeps of
/// the parts of blocks freed (measured: 380 to 450 MB with blocks of 56 MB, for 1 to 16
/// blocks held; with `MallocSpaceEfficient=1` nothing).
const SHUFFLED_BLOCK_PERCENT: u128 = 800;
/// Bytes per cell of their order: a `u32` each, and one more for the cells drawn from.
const ORDER_BYTES: u128 = 8;
/// Bytes pandas holds per row of a table's index (a Python string and its pointer).
const PANDAS_INDEX_BYTES: u128 = 120;

/// What a terminal returns of a plan's output.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Returned {
    /// The cell or feature table, as a Polars frame.
    Table(Axis),
    /// A layer, an embedding or a graph, as a SciPy matrix, NumPy array or edge list.
    Member(Member),
    /// A layer, as SciPy matrices of `n_cells` cells, one at a time (issue #22).
    Batches {
        /// The layer.
        layer: String,
        /// Cells per batch.
        n_cells: u64,
        /// Entries of the layer's densest cell block, in percent of the mean
        /// ([`crate::PhysicalOptions::densest_block_percent`]).
        densest_block_percent: u64,
        /// The blocks' worth of cells held to draw shuffled batches from (issue #36); 0 for
        /// batches in the stored order.
        mix_blocks: u64,
    },
    /// This layer as a dense array of 4-byte values.
    Dense(String),
    /// The IDs of an axis and this many columns computed for it (`select`, `pull`).
    Columns(Axis, usize),
    /// The whole output as an `anndata.AnnData`.
    AnnData,
}

impl Returned {
    /// The bytes returning this of `plan`'s output adds to the process, at most.
    pub fn memory(&self, plan: &Plan) -> u64 {
        let schema = plan.output_schema();
        let table = |axis: Axis| {
            let table = match axis {
                Axis::Cells => &schema.atlas().cells,
                Axis::Features => &schema.atlas().features,
            };
            table_bytes(table, schema.axis_len_bound(axis)).0
        };
        let bytes = match self {
            Self::Table(axis) => percent(table(*axis), READ_PERCENT),
            Self::Member(member) => percent(member_bytes(schema, member), READ_PERCENT),
            // A batch is copied out of a decoded cell block while the caller may still hold
            // the batch before it: that one, and the arrays of the new one as they grow.
            Self::Batches {
                layer,
                n_cells,
                densest_block_percent,
                mix_blocks,
            } => {
                let held = |cells: u64, share: u128| {
                    percent(
                        cells_bytes(schema, layer, cells, *densest_block_percent),
                        share,
                    )
                };
                let block = schema.atlas().tiling.cell_block_size;
                match mix_blocks {
                    0 => held(*n_cells, STORED_BATCH_PERCENT)
                        .saturating_add(held(block, STORED_BLOCK_PERCENT)),
                    _ => held(*n_cells, READ_PERCENT)
                        .saturating_add(held(block, SHUFFLED_BLOCK_PERCENT))
                        .saturating_add(held(block.saturating_mul(*mix_blocks), MIXED_PERCENT))
                        .saturating_add(rows(schema, Axis::Cells) * ORDER_BYTES),
                }
            }
            Self::Dense(layer) => {
                let sparse = member_bytes(schema, &Member::Layer(layer.clone()));
                let dense = rows(schema, Axis::Cells)
                    .saturating_mul(rows(schema, Axis::Features))
                    .saturating_mul(4);
                percent(sparse, READ_PERCENT).saturating_add(dense)
            }
            Self::Columns(axis, n_columns) => {
                let row = u128::from(ASSUMED_STRING_BYTES).saturating_mul(*n_columns as u128 + 1);
                percent(rows(schema, *axis).saturating_mul(row), READ_PERCENT)
            }
            Self::AnnData => {
                let members: u128 = all_members(schema.atlas())
                    .iter()
                    .map(|member| member_bytes(schema, member))
                    .fold(0, u128::saturating_add);
                let held = members
                    .saturating_add(table(Axis::Cells))
                    .saturating_add(table(Axis::Features))
                    .saturating_add(schema.atlas().image_bytes().into());
                let index = rows(schema, Axis::Cells) + rows(schema, Axis::Features);
                percent(held, ANNDATA_PERCENT).saturating_add(index * PANDAS_INDEX_BYTES)
            }
        };
        u64::try_from(bytes.saturating_add(u128::from(RUN_OVERHEAD_BYTES))).unwrap_or(u64::MAX)
    }
}

fn percent(bytes: u128, percent: u128) -> u128 {
    bytes.saturating_mul(percent).div_ceil(100)
}

fn rows(schema: &PlanSchema, axis: Axis) -> u128 {
    u128::from(schema.axis_len_bound(axis))
}

/// Bytes of the arrays of `member`, a layer, an embedding or a graph, at `schema`'s bounds
/// (0 for a column, which its table counts, and for a member the schema does not have).
fn member_bytes(schema: &PlanSchema, member: &Member) -> u128 {
    match member {
        Member::CellColumn(_) | Member::FeatureColumn(_) => 0,
        Member::Layer(name) => schema.layer(name).map_or(0, |layer| {
            u128::from(layer.nnz) * (4 + layer_value_bytes(layer.dtype))
                + (rows(schema, Axis::Cells) + 1) * 8
        }),
        Member::Embedding(name) => schema
            .embedding(name)
            .map_or(0, |embedding| embedding_bytes(schema.atlas(), embedding)),
        Member::Graph(name) => schema
            .graph(name)
            .map_or(0, |graph| graph_bytes(schema.atlas(), graph)),
    }
}

/// Bytes of the arrays of `cells` cells of `layer` next to each other, at `density` percent
/// of the mean entries per cell.
fn cells_bytes(schema: &PlanSchema, layer: &str, cells: u64, density: u64) -> u128 {
    let n_cells = rows(schema, Axis::Cells);
    let cells = u128::from(cells).min(n_cells);
    schema.layer(layer).map_or(0, |layer| {
        let nnz = u128::from(layer.nnz);
        let entries = (nnz * cells)
            .div_ceil(n_cells.max(1))
            .saturating_mul(u128::from(density.max(100)))
            .div_ceil(100)
            .min(nnz);
        entries * (4 + layer_value_bytes(layer.dtype)) + (cells + 1) * 8
    })
}

#[cfg(test)]
mod tests {
    use super::percent;

    #[test]
    fn a_percentage_rounds_up_and_saturates() {
        assert_eq!(percent(10, 300), 30);
        assert_eq!(percent(1, 125), 2);
        assert!(percent(u128::MAX, 300) > u128::MAX / 200);
    }
}
