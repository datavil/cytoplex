//! The held store (task 12.10): a run with several passes over the store reads the
//! scanned layers once, holds them in memory as CSR blocks, and streams every pass
//! from them.
//!
//! Does: read every block of the scanned layers once ([`HeldStore::read`]: the store's
//! tiles decoded and joined, exactly as a pass reads them, nothing computed), keep each
//! block in a compact copy (exactly the entries, no growth slack: the size the
//! estimate counts, `cytoplex_plan`'s held memory of a scan), and hand a later pass a copy
//! of each block in its pool's buffers ([`HeldStore::copy`], from `block_stream.rs`'s
//! [`crate::block_stream::Windows`]), so its operators run on the blocks a read would
//! have given, in the same order: the same bits (R11), on any thread count. The copies
//! are made in the window's parallel map, as reads decode in parallel.
//! Does not: choose whether the store is held (the physical plan does, by its passes
//! and the memory limit: a scan's `cytoplex_plan::Execution::holds_input`), hold the cells
//! a filter dropped any less (the blocks are the scan's, before every operator), or
//! hold anything computed.

use std::collections::BTreeSet;

use cytoplex_error::CytoplexError;
use zarrs::storage::ReadableStorageTraits;

use crate::block_stream::{StreamSource, Windows};
use crate::cell_block_pool::CellBlockPool;
use crate::pipeline_block::PipelineBlock;

/// The scanned layers' blocks of a run, in cell order, as the store's readers give them.
#[derive(Debug)]
pub(crate) struct HeldStore {
    blocks: Vec<PipelineBlock>,
}

impl HeldStore {
    /// Read `source`'s blocks once on `thread_pool` (no operators run) and keep a
    /// compact copy of each; the reads' buffers go back to the read's own pool.
    ///
    /// # Errors
    /// The read's errors (opening, reading, a cancel).
    pub(crate) fn read<S>(
        source: &StreamSource<S>,
        thread_pool: &rayon::ThreadPool,
    ) -> Result<Self, CytoplexError>
    where
        S: ?Sized + ReadableStorageTraits + Send + Sync + 'static,
    {
        thread_pool.install(|| {
            let pool = CellBlockPool::new(
                (source.window.get().saturating_add(1)).saturating_mul(source.layers.len()),
            );
            let mut windows = Windows::open(source, &pool)?;
            let mut blocks = Vec::new();
            while let Some(items) = windows.next_window() {
                for item in items {
                    let block = item?;
                    let held = PipelineBlock {
                        cell_block: block.cell_block,
                        cells: block.cells.clone(),
                        // A clone has exactly the lines its values need.
                        layers: block.layers.clone(),
                        columns: block.columns.clone(),
                    };
                    for (_, buffers) in block.layers {
                        pool.recycle(buffers);
                    }
                    blocks.push(held);
                }
            }
            Ok(Self { blocks })
        })
    }

    /// The held block at `position` in cell order, `None` past the last.
    pub(crate) fn get(&self, position: usize) -> Option<&PipelineBlock> {
        self.blocks.get(position)
    }

    /// A copy of `held` with only its layers in `layers`, in buffers from `pool`.
    pub(crate) fn copy(
        held: &PipelineBlock,
        layers: &BTreeSet<String>,
        pool: &CellBlockPool,
    ) -> PipelineBlock {
        PipelineBlock {
            cell_block: held.cell_block,
            cells: held.cells.clone(),
            layers: held
                .layers
                .iter()
                .filter(|(name, _)| layers.contains(*name))
                .map(|(name, block)| (name.clone(), block.copy_into(pool.take(block.dtype()))))
                .collect(),
            columns: held.columns.clone(),
        }
    }
}
