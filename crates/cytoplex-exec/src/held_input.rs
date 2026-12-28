//! Held inputs (task 5.12): a node with several statistics passes reads its input from
//! the store once, holds it in memory as CSR blocks, and makes every pass over them.
//!
//! Does: stream a cross-cell node's input once through the stages below it
//! ([`HeldInput::read`]: the store's tiles decoded, features selected, maps applied once),
//! keep each block's rows of the node's input layer in a compact copy (exactly the
//! entries, no growth slack: the size 4.6's estimate counts), and run a statistics pass
//! over the held blocks ([`HeldInput::reduce_pass`]) with the leaves and the tree a
//! streamed pass uses (`reduction.rs`, task 5.6): one leaf per store cell block, its
//! blocks folded in cell order (the parts of a split cell block continue it), the
//! leaves in a [`BlockOrderTree`] in block order, folded in parallel over cell blocks.
//! A leaf's blocks go to the accumulator as one group (`Accumulator::fold_group`), so
//! `pca` splits a whole cell block's rows and features over the threads (task 5.15), not
//! the small parts 5.14 cuts on many threads one after another.
//! The blocks are the ones a streamed pass would fold, in the same order, so every pass
//! gives the same bits as streaming it (R11), on any thread count.
//! `pca`'s input is held as the entries that differ from each feature's baseline when it
//! has one (issue #29, `pca/baseline.rs`): a block of a scaled layer shrinks as soon as its
//! window is read. A streamed pass finds the same baseline ([`stream_baseline`]).
//! Does not: choose which nodes hold their input (the physical plan does, by the memory
//! limit: `cytoplex_plan::Execution::holds_input`), hold anything but the node's input
//! layer, or feed the output's stream (an apply pass still streams from the store).

use std::num::{NonZeroU64, NonZeroUsize};

use cytoplex_error::CytoplexError;
use cytoplex_store::CellBlock;
use rayon::prelude::*;
use zarrs::storage::ReadableStorageTraits;

use crate::block_stream::{StreamSource, Windows};
use crate::cell_block_pool::CellBlockPool;
use crate::cross_cell::{Accumulator, Partial};
use crate::pca::{Baseline, SAMPLE_CELLS};
use crate::pipeline_block::PipelineBlock;
use crate::reduction::BlockOrderTree;
use crate::run_control::RunControl;

/// A node's input held in memory: the stream's blocks in cell order, each with only the
/// input layer.
pub(crate) struct HeldInput {
    blocks: Vec<HeldBlock>,
    layer: String,
    baseline: Option<Baseline>,
}

/// One block, with only the input layer.
struct HeldBlock {
    block: PipelineBlock,
    /// Whether the layer holds only the entries that differ from the baseline.
    differing: bool,
}

impl HeldBlock {
    /// Keep `block`'s `layer` in a compact copy ([`Self::compact`]); its buffers go back
    /// to `pool`.
    fn new(
        mut block: PipelineBlock,
        layer: &str,
        baseline: Option<&Baseline>,
        pool: &CellBlockPool,
    ) -> Result<Self, CytoplexError> {
        let mut differing = false;
        for (name, read) in std::mem::take(&mut block.layers) {
            if name == layer {
                let held;
                (held, differing) = Self::compact(&read, baseline)?;
                block.layers.insert(name, held);
            }
            pool.recycle(read);
        }
        Ok(Self { block, differing })
    }

    /// A copy of `layer` with only the entries that differ from `baseline`, and `true`; a
    /// plain copy without one, or if they are more than the layer's entries (so a held
    /// input never takes more than the estimate counts).
    fn compact(
        layer: &CellBlock,
        baseline: Option<&Baseline>,
    ) -> Result<(CellBlock, bool), CytoplexError> {
        if let Some(baseline) = baseline {
            let differing = baseline.differing(layer, 0..layer.n_rows())?;
            if differing.nnz() <= layer.nnz() {
                // A clone has exactly the lines its values need.
                return Ok((differing.clone(), true));
            }
        }
        Ok((layer.clone(), false))
    }
}

/// The input layers of `blocks`.
fn layers_of<'a>(
    blocks: impl IntoIterator<Item = &'a PipelineBlock>,
    layer: &str,
) -> impl Iterator<Item = &'a CellBlock> {
    blocks
        .into_iter()
        .filter_map(move |block| block.layers.get(layer))
}

/// Whether `blocks` hold the cells a baseline is looked for in.
fn enough<'a>(blocks: impl IntoIterator<Item = &'a PipelineBlock>) -> bool {
    blocks
        .into_iter()
        .map(|block| block.cells.len())
        .sum::<usize>()
        >= SAMPLE_CELLS
}

/// The baseline of `layer` in `source`'s stream, from the first blocks of it: what
/// [`HeldInput::read`] finds, for passes that stream the input. Reads few cells at a
/// time and counts no progress. What it holds (64 cells) is freed before the PCA's
/// state exists, and is less than the estimate counts for that.
///
/// # Errors
/// The stream's errors (opening, reading, the operators).
pub(crate) fn stream_baseline<S>(
    mut source: StreamSource<S>,
    thread_pool: &rayon::ThreadPool,
    layer: &str,
    accumulator: &Accumulator,
) -> Result<Option<Baseline>, CytoplexError>
where
    S: ?Sized + ReadableStorageTraits + Send + Sync + 'static,
{
    source.control.check()?;
    source.control = RunControl::new();
    source.window = NonZeroUsize::MIN;
    let cells = NonZeroU64::new(SAMPLE_CELLS as u64).unwrap_or(NonZeroU64::MIN);
    source.block_cells = source.block_cells.min(cells);
    source.read_cells = source.block_cells;
    thread_pool.install(|| {
        let pool = CellBlockPool::new(0);
        let mut windows = Windows::open(&source, &pool)?;
        let mut blocks = Vec::new();
        while !enough(&blocks)
            && let Some(items) = windows.next_window()
        {
            for item in items {
                blocks.push(item?);
            }
        }
        Ok(accumulator.find_baseline(layers_of(&blocks, layer)))
    })
}

impl HeldInput {
    /// Stream `source` once on `thread_pool` and keep each block's `layer` (a compact
    /// copy; the stream's buffers go back to its pool), as differences from the layer's
    /// baseline if it has one and `accumulator` takes it.
    ///
    /// # Errors
    /// The stream's errors (opening, reading, the operators); `CP-E109` if a block lacks
    /// `layer` (a cytoplex bug, reported).
    pub(crate) fn read<S>(
        source: &StreamSource<S>,
        thread_pool: &rayon::ThreadPool,
        layer: &str,
        accumulator: &Accumulator,
    ) -> Result<Self, CytoplexError>
    where
        S: ?Sized + ReadableStorageTraits + Send + Sync + 'static,
    {
        thread_pool.install(|| {
            // As reduce_blocks: the window's blocks and one.
            let layers_per_block = source.layers.len() + source.operators.len();
            let pool = CellBlockPool::new(
                (source.window.get().saturating_add(1)).saturating_mul(layers_per_block),
            );
            let mut windows = Windows::open(source, &pool)?;
            // In parallel: a scaled block is compared value by value.
            let hold = |blocks: Vec<PipelineBlock>, baseline: &Option<Baseline>| {
                blocks
                    .into_par_iter()
                    .map(|block| HeldBlock::new(block, layer, baseline.as_ref(), &pool))
                    .collect::<Result<Vec<_>, CytoplexError>>()
            };
            let mut blocks: Vec<HeldBlock> = Vec::new();
            let mut baseline = None;
            // Until enough cells are read, the blocks held wait for their baseline.
            let mut looking = accumulator.takes_baseline();
            while let Some(items) = windows.next_window() {
                let window = items.into_iter().collect::<Result<Vec<_>, _>>()?;
                if window.iter().any(|block| !block.layers.contains_key(layer)) {
                    return Err(CytoplexError::MissingMember {
                        kind: "layer".to_owned(),
                        name: layer.to_owned(),
                        store: source.store.clone(),
                        suggestions: Box::default(),
                    });
                }
                if looking {
                    let read = || blocks.iter().map(|held| &held.block).chain(&window);
                    if enough(read()) {
                        looking = false;
                        baseline = accumulator.find_baseline(layers_of(read(), layer));
                        blocks = hold(
                            blocks.into_iter().map(|held| held.block).collect(),
                            &baseline,
                        )?;
                    }
                }
                blocks.extend(hold(window, &baseline)?);
            }
            if looking {
                let read = blocks.iter().map(|held| &held.block);
                baseline = accumulator.find_baseline(layers_of(read, layer));
                blocks = hold(
                    blocks.into_iter().map(|held| held.block).collect(),
                    &baseline,
                )?;
            }
            Ok(Self {
                blocks,
                layer: layer.to_owned(),
                baseline,
            })
        })
    }

    /// The baseline the blocks were held with, for the accumulator.
    pub(crate) fn baseline(&self) -> Option<&Baseline> {
        self.baseline.as_ref()
    }

    /// Run statistics pass `pass` of `accumulator` over the held blocks on
    /// `thread_pool`: the same leaves, fold order and tree as `reduction::reduce_pass`
    /// streaming them, so the same bits. `None` without blocks. Stops at a cancel in
    /// `control` (the caller counts the pass's progress). Cell blocks are folded in
    /// parallel, `window` (the run's blocks in flight) at once and no more than the pool has
    /// threads, so at most that many leaves and the tree's subtrees are held at once, as a
    /// streamed pass holds a window's and the memory estimate counts (issue #69).
    ///
    /// # Errors
    /// `CP-E503` if the run was cancelled; the fold's `CP-E117`.
    pub(crate) fn reduce_pass(
        &self,
        thread_pool: &rayon::ThreadPool,
        accumulator: &Accumulator,
        pass: u32,
        window: NonZeroUsize,
        control: &RunControl,
    ) -> Result<Option<Partial>, CytoplexError> {
        let sequential = accumulator.sequential(pass);
        // Consecutive blocks of one store cell block are one leaf (all of them, for a
        // sequential pass), as reduce_blocks groups them.
        let mut groups: Vec<&[HeldBlock]> = Vec::new();
        let mut start = 0;
        for end in 1..=self.blocks.len() {
            let ends = end == self.blocks.len()
                || !sequential
                    && self.blocks[end].block.cell_block != self.blocks[start].block.cell_block;
            if ends {
                groups.push(&self.blocks[start..end]);
                start = end;
            }
        }
        let mut tree = BlockOrderTree::new(Partial::combine);
        let at_once = thread_pool.current_num_threads().clamp(1, window.get());
        for chunk in groups.chunks(at_once) {
            let leaves = thread_pool.install(|| {
                chunk
                    .par_iter()
                    .map(|group| {
                        control.check()?;
                        let mut leaf = accumulator.leaf(pass);
                        // Present: `read` kept it in every block.
                        let blocks: Vec<_> = group
                            .iter()
                            .map(|held| {
                                (&held.block.layers[&self.layer], &held.block, held.differing)
                            })
                            .collect();
                        for (layer, _, _) in &blocks {
                            accumulator.check_finite(pass, &self.layer, layer)?;
                        }
                        accumulator.fold_group(pass, &mut leaf, &blocks)?;
                        Ok(leaf)
                    })
                    .collect::<Result<Vec<_>, CytoplexError>>()
            })?;
            for leaf in leaves {
                tree.push(leaf);
            }
        }
        Ok(tree.finish())
    }
}
