//! What aggregating holds (issue #2): the stage between an aggregate's input and the steps
//! above it, which no physical plan describes.
//!
//! Does: price cytoplex-exec's `aggregate_store` from sizes alone ([`Aggregate::estimate`])
//! and choose how many cell blocks it may read at once within a memory limit
//! ([`Aggregate::blocks_within`], `CP-E401` when one does not fit).
//!
//! It reads whole cell blocks (the sums are over the store's cell blocks, so a limit cannot
//! split them without changing the last bits, R11), keeps one sparse row of `(u32, f64)`
//! sums per group, then writes the groups as a store. The sums are built again for every
//! block, as the blocks are, so both are counted as blocks.
//! Does not: count the input's run or the steps above ([`Plan::staged_estimate`] joins the
//! three), or know the groups: the caller gives their number, 0 for what any number needs.

use cytoplex_core::{AtlasSchema, LayerSchema, TableSchema};
use cytoplex_error::CytoplexError;

use crate::aggregate::{Aggregate, GROUP_SIZE_COLUMN};
use crate::estimate::{BlockSizes, CostEstimate, ScanLayer, embedding_bytes, zarr_writer_bytes};
use crate::estimate_tables::table_bytes;
use crate::memory_limit::MemoryLimit;

/// Cell blocks `aggregate_store` reads at once when no limit says otherwise.
pub const AGGREGATE_BLOCKS_IN_FLIGHT: u64 = 2;

/// Bytes of one entry of a group's sums, `(u32, f64)` as the compiler lays it out.
const SUM_BYTES: u128 = 16;

/// Bytes per input cell while the groups are found: its value as text, its level in each
/// column, its key and its group.
const GROUPING_CELL_BYTES: u128 = 100;

impl Aggregate {
    /// What aggregating a store of `input`'s sizes into `n_groups` groups holds, reading
    /// `blocks_in_flight` cell blocks at once, the densest of them `densest_block_percent`
    /// of the mean. No passes or bytes read: they are of a temporary store.
    pub fn estimate(
        &self,
        input: &AtlasSchema,
        n_groups: u64,
        densest_block_percent: u64,
        blocks_in_flight: u64,
    ) -> CostEstimate {
        let sizes =
            BlockSizes::of(input, input.tiling.cell_block_size).with_density(densest_block_percent);
        let blocks = u128::from(blocks_in_flight).min(sizes.n_cell_blocks().max(1));
        let layer = input.layers.iter().find(|layer| layer.name == self.layer());
        let nnz = layer.map_or(0, |layer| layer.nnz);
        let (reading, offsets) = layer.map_or((0, 0), |layer| {
            let scan = ScanLayer::new(&sizes, layer);
            (scan.block_bytes(), scan.tile_offsets_bytes())
        });
        let group_nnz = nnz.min(n_groups.saturating_mul(input.n_features));
        // One dense row of sums, and which features it holds.
        let scratch = u128::from(input.n_features) * 13;

        let output = AtlasSchema {
            n_cells: n_groups,
            ..input.clone()
        };
        let written = LayerSchema {
            name: self.layer().to_owned(),
            dtype: self.how().output_dtype(
                layer.map_or(cytoplex_core::LayerDtype::Float32, |layer| layer.dtype),
            ),
            nnz: group_nnz,
        };
        let output_sizes = BlockSizes::of(&output, output.tiling.cell_block_size);
        // The rows of a cell block of groups, converted into buffers that grow.
        let converted = output_sizes.entries(group_nnz) * 12;
        let writer = if n_groups == 0 {
            0
        } else {
            zarr_writer_bytes(&written, &output_sizes) + converted
        };

        let read = TableSchema {
            columns: input
                .cells
                .columns
                .iter()
                .filter(|column| {
                    column.name != GROUP_SIZE_COLUMN
                        && (column.name == "cell_id" || self.by().contains(&column.name))
                })
                .cloned()
                .collect(),
        };
        let (cells, cells_reading) = table_bytes(&read, input.n_cells);
        let (features, features_reading) = table_bytes(&input.features, input.n_features);
        let centroids = input
            .embeddings
            .iter()
            .filter(|embedding| Some(embedding.name.as_str()) == self.centroids())
            .map(|embedding| embedding_bytes(input, embedding) * 2)
            .sum::<u128>();
        let grouping = u128::from(input.n_cells) * GROUPING_CELL_BYTES;
        let summing = blocks * reading + u128::from(group_nnz) * SUM_BYTES;
        CostEstimate::of_memory(
            summing.max(cells_reading).max(features_reading),
            writer,
            cells + features + grouping + offsets + scratch + centroids,
        )
    }

    /// The cell blocks to read at once so that aggregating as [`Aggregate::estimate`]
    /// prices it fits `limit`: the result is the same for any number.
    ///
    /// # Errors
    /// `CP-E401` if not even one fits, with the smallest limit that would.
    pub fn blocks_within(
        &self,
        input: &AtlasSchema,
        n_groups: u64,
        densest_block_percent: u64,
        limit: MemoryLimit,
    ) -> Result<u64, CytoplexError> {
        let needed = |blocks: u64| {
            self.estimate(input, n_groups, densest_block_percent, blocks)
                .process_memory()
        };
        if needed(AGGREGATE_BLOCKS_IN_FLIGHT) <= limit.bytes() {
            return Ok(AGGREGATE_BLOCKS_IN_FLIGHT);
        }
        limit.check(needed(1)).map(|()| 1)
    }
}
