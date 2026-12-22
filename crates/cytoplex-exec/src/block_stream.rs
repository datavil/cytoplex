//! The running stream of a [`crate::Pipeline`]: a producer thread that reads and
//! computes blocks, a bounded channel, and the caller pulling blocks from it.
//!
//! Does: on a thread of its own, each window inside a rayon pool of exactly the
//! threads asked for (R7, shared with the caller's own parallel work: the sink's
//! writes, task 5.20), read `blocks_in_flight` cell blocks of every scanned layer at once (their
//! tiles in parallel, task 2.4), run the operators over those blocks in parallel (rayon
//! over blocks), and hand them over in cell order through a rendezvous channel
//! (`sync_channel(0)`): the producer waits until the caller takes each block, so a slow
//! consumer stops the reading (backpressure) and at most `blocks_in_flight + 1` blocks
//! are held, the window being computed and the one the caller holds. The order and the
//! values do not depend on the thread count (R11): each block is computed alone, and an
//! indexed parallel collect keeps cell order. After an error the stream ends; blocks
//! before it in cell order come first. Blocks the caller is done with go back to the
//! stream's [`CellBlockPool`] through [`BlockStream::recycle`]. Every pass of one run
//! (the statistics passes of task 5.4, then the output's stream) is a stream of its
//! own over the same opened readers and thread pool ([`StreamSource`]); the output's
//! stream carries the run's [`Statistics`]. The statistics passes read and compute
//! through the same [`Windows`] without the producer thread (`reduction.rs`).
//! Blocks hold at most `block_cells` rows of one store cell block: the store's cell
//! blocks, or parts of them when the physical plan splits them for a memory limit
//! (task 5.5, read in parts) or over many threads (task 5.14: `read_cells` rows are
//! read and decoded at once, then joined into parts in parallel by the reader,
//! [`LayerReader::cell_blocks_in_parts`], so reading costs what whole blocks cost).
//! A cancelled run (task 5.7, the source's [`RunControl`]) stops at its next block:
//! no block is read or computed after the cancel is seen, the window ends with
//! `CP-E503` and the stream after it. Each computed block adds its cells to the run's
//! progress.
//! Operators are the per-cell maps, the cell steps (filters, `take_cells`,
//! `with_cells`) and the feature selections of task 5.8; blocks a filter emptied are not
//! handed over, and a `take_cells` whose cells did not all reach it ends the stream
//! with an error after its last block. The output's stream carries the features present at
//! its end ([`BlockStream::features`]).
//! Does not: cancel a window being computed when only dropped (it finishes, then
//! stops), interrupt a tile read or kernel already started, or choose block sizes (the
//! physical plan does, 5.5).

use std::collections::{BTreeMap, BTreeSet};
use std::num::{NonZeroU64, NonZeroUsize};
use std::sync::Arc;
use std::sync::mpsc::{Receiver, SyncSender, sync_channel};
use std::thread::JoinHandle;

use cytoplex_error::CytoplexError;
use cytoplex_store::{AxisSelection, CellBlocks, LayerReader, TileGrid};
use rayon::prelude::*;
use zarrs::storage::ReadableStorageTraits;

use polars::prelude::DataFrame;

use crate::cell_block_pool::CellBlockPool;
use crate::feature_steps::Features;
use crate::held_store::HeldStore;
use crate::operator::{Operator, read_features};
use crate::pipeline_block::PipelineBlock;
use crate::run_control::RunControl;
use crate::statistics::Statistics;

type Item = Result<PipelineBlock, CytoplexError>;

/// The blocks of a running pipeline, in cell order: an iterator the caller pulls.
///
/// Each item is a `Result`; after the first error the stream ends. Dropping the
/// stream stops the producer once its current window is computed.
#[derive(Debug)]
pub struct BlockStream {
    receiver: Option<Receiver<Item>>,
    producer: Option<JoinHandle<()>>,
    pool: Arc<CellBlockPool>,
    thread_pool: Arc<rayon::ThreadPool>,
    statistics: Statistics,
    features: Option<Features>,
    /// Seconds each plan node took before the stream started, by plan node ID (task
    /// 8.5); kept apart from `statistics`, which are the same on every run (R11).
    timings: BTreeMap<u64, f64>,
}

/// What one stream reads and runs: the scanned layers (shared by every pass of a
/// run), the per-cell operators over them and the layers its blocks keep.
pub(crate) struct StreamSource<S: ?Sized> {
    /// One opened reader per scanned layer; none streams the cells' rows only.
    pub(crate) readers: Arc<Vec<LayerReader<S>>>,
    /// The name of each reader's layer.
    pub(crate) layers: Vec<String>,
    pub(crate) grid: TileGrid,
    pub(crate) operators: Vec<Operator>,
    /// The layers each block keeps at the stream's end.
    pub(crate) output_layers: BTreeSet<String>,
    /// The layers a block keeps before the first operator and after each one
    /// ([`crate::operator::kept_layers`] of `operators` and `output_layers`, task 5.16).
    pub(crate) kept: Vec<BTreeSet<String>>,
    pub(crate) window: NonZeroUsize,
    /// Cells per block: the store's `C`, or fewer to split its cell blocks (5.5).
    pub(crate) block_cells: NonZeroU64,
    /// Cells per read, at least `block_cells`: more when blocks are cut from what was
    /// read in memory (task 5.14).
    pub(crate) read_cells: NonZeroU64,
    pub(crate) store: String,
    /// The run's cancel flag and progress counters.
    pub(crate) control: RunControl,
    /// The scanned layers' blocks held in memory (task 12.10): when present, the
    /// stream copies its blocks from them instead of reading the store.
    pub(crate) held: Option<Arc<HeldStore>>,
}

impl<S: ?Sized> StreamSource<S> {
    /// Cell blocks read at once: the window's blocks, or when they are cut from blocks
    /// read whole (task 5.14) as many whole reads as hold the window's cells (at least
    /// one), so the cells read at once stay those of the window.
    pub(crate) fn read_window(&self) -> NonZeroUsize {
        let cells = (self.window.get() as u64).saturating_mul(self.block_cells.get());
        usize::try_from(cells / self.read_cells.get())
            .ok()
            .and_then(NonZeroUsize::new)
            .unwrap_or(NonZeroUsize::MIN)
    }
}

/// What the producer thread owns.
struct Producer<S: ?Sized> {
    source: StreamSource<S>,
    pool: Arc<CellBlockPool>,
    thread_pool: Arc<rayon::ThreadPool>,
    sender: SyncSender<Item>,
}

impl BlockStream {
    /// Start the producer thread of `source` on `thread_pool`.
    ///
    /// # Errors
    /// `CP-E502` if the producer thread cannot be started.
    pub(crate) fn start<S>(
        source: StreamSource<S>,
        thread_pool: Arc<rayon::ThreadPool>,
        statistics: Statistics,
        features: Option<Features>,
    ) -> Result<Self, CytoplexError>
    where
        S: ?Sized + ReadableStorageTraits + Send + Sync + 'static,
    {
        // Each block in flight holds at most the scanned layers and one output per
        // operator; keep that many blocks' buffers for the window and the caller's block.
        let window = source.window;
        let layers_per_block = source.layers.len() + source.operators.len();
        let pool = Arc::new(CellBlockPool::new(
            (window.get().saturating_add(1)).saturating_mul(layers_per_block),
        ));
        let (sender, receiver) = sync_channel(0);
        let producer = Producer {
            source,
            pool: Arc::clone(&pool),
            thread_pool: Arc::clone(&thread_pool),
            sender,
        };
        let threads = thread_pool.current_num_threads();
        let handle = std::thread::Builder::new()
            .name("cytoplex-exec-producer".to_owned())
            .spawn(move || producer.run())
            .map_err(|error| CytoplexError::ThreadStart {
                threads: threads as u64,
                problem: error.to_string(),
            })?;
        Ok(Self {
            receiver: Some(receiver),
            producer: Some(handle),
            pool,
            thread_pool,
            statistics,
            features,
            timings: BTreeMap::new(),
        })
    }

    /// The features the stream's blocks are over and their table, when the plan changes
    /// them or computes feature columns (task 5.8); `None` when the blocks are over every
    /// feature of the store, as stored.
    pub fn features(&self) -> Option<&Features> {
        self.features.as_ref()
    }

    /// The statistics the cross-cell nodes below the output computed in their
    /// statistics passes, before this stream started (task 5.4).
    pub fn statistics(&self) -> &Statistics {
        &self.statistics
    }

    /// Seconds each plan node with its own passes or in-memory step took before the
    /// stream started, by plan node ID (task 8.5, `provenance.json`'s `run`).
    pub(crate) fn timings(&self) -> &BTreeMap<u64, f64> {
        &self.timings
    }

    pub(crate) fn set_timings(&mut self, timings: BTreeMap<u64, f64>) {
        self.timings = timings;
    }

    /// Give a block the caller is done with back, so its buffers serve later blocks.
    pub fn recycle(&self, block: PipelineBlock) {
        for (_, layer) in block.layers {
            self.pool.recycle(layer);
        }
    }

    /// The pool that later blocks take their buffers from.
    pub fn pool(&self) -> &CellBlockPool {
        &self.pool
    }

    /// The run's rayon pool, of exactly the threads asked for (R7). The caller runs its
    /// own parallel work on it (the sink's writes, task 5.20) with
    /// [`rayon::ThreadPool::install`], never while waiting for a block: the producer
    /// holds the pool only while it computes a window, not while it waits to hand a
    /// block over, so an `install` from the caller interleaves with the windows.
    pub fn thread_pool(&self) -> &Arc<rayon::ThreadPool> {
        &self.thread_pool
    }

    /// Wait for the producer; re-raise its panic (a bug), if any.
    fn join_producer(&mut self) {
        if let Some(handle) = self.producer.take()
            && let Err(payload) = handle.join()
        {
            std::panic::resume_unwind(payload);
        }
    }
}

impl Iterator for BlockStream {
    type Item = Item;

    fn next(&mut self) -> Option<Item> {
        let receiver = self.receiver.as_ref()?;
        if let Ok(item) = receiver.recv() {
            return Some(item);
        }
        // The producer hung up: it is done, or it panicked.
        self.receiver = None;
        self.join_producer();
        None
    }
}

impl Drop for BlockStream {
    fn drop(&mut self) {
        // Hang up first, so a producer waiting to send stops.
        self.receiver = None;
        if let Some(handle) = self.producer.take() {
            // Never panic in drop; a producer panic was a bug already reported by
            // the panic hook.
            let _ = handle.join();
        }
    }
}

impl<S: ?Sized + ReadableStorageTraits + 'static> Producer<S> {
    /// Read, compute and send windows of blocks until the end, an error, or a caller
    /// that hung up.
    ///
    /// Each window is computed inside the run's pool, but the blocks are handed over
    /// from the producer's own thread, outside it: a producer waiting for the caller
    /// holds no pool thread, so the caller's work on the pool (the sink's writes, task
    /// 5.20) runs then, even on one thread.
    fn run(self) {
        let thread_pool = Arc::clone(&self.thread_pool);
        let opened = thread_pool.install(|| Windows::open(&self.source, &self.pool));
        let mut windows = match opened {
            Ok(windows) => windows,
            Err(error) => {
                let _ = self.sender.send(Err(error));
                return;
            }
        };
        while let Some(outputs) = thread_pool.install(|| windows.next_window()) {
            for item in outputs {
                // A block a filter emptied is not handed over.
                if let Ok(block) = &item
                    && block.cells.is_empty()
                {
                    if let Ok(block) = item {
                        for (_, layer) in block.layers {
                            self.pool.recycle(layer);
                        }
                    }
                    continue;
                }
                let failed = item.is_err();
                if self.sender.send(item).is_err() || failed {
                    return;
                }
            }
        }
    }
}

/// The windows of a stream: `window` blocks read, then computed in parallel (rayon
/// over blocks), in cell order. Shared by the producer thread and the statistics
/// passes (task 5.6, `reduction.rs`); runs on the rayon pool it is called from.
pub(crate) struct Windows<'a, S: ?Sized> {
    source: &'a StreamSource<S>,
    pool: &'a CellBlockPool,
    streams: Vec<CellBlocks<'a, S>>,
    /// The next block of rows without layers: (cell block, its first row).
    next_cell_block: (u64, u64),
    /// The next block of the held store, when the stream copies from it (task 12.10).
    next_held: usize,
    done: bool,
}

/// A block a window computes: read from the store, or still to be copied from the held
/// store (in the window's parallel map, as reads decode in parallel).
enum Input<'a> {
    Read(PipelineBlock),
    Held(&'a PipelineBlock),
}

impl<'a, S: ?Sized + ReadableStorageTraits + 'static> Windows<'a, S> {
    /// Open every scanned layer's stream of cell blocks.
    ///
    /// # Errors
    /// As [`LayerReader::cell_blocks_of_rows`].
    pub(crate) fn open(
        source: &'a StreamSource<S>,
        pool: &'a CellBlockPool,
    ) -> Result<Self, CytoplexError> {
        // A held store is read already: no reader opens a stream.
        let readers: &[LayerReader<S>] = if source.held.is_some() {
            &[]
        } else {
            &source.readers
        };
        // Only the features some step reads (issue 35).
        let features = read_features(&source.operators, &source.output_layers);
        let streams = readers
            .iter()
            .map(|reader| {
                reader
                    .cell_blocks_in_parts(
                        &AxisSelection::All,
                        &AxisSelection::All,
                        source.read_cells,
                        source.block_cells,
                        source.read_window(),
                    )
                    // Reads take the pool's buffers, which get every block back: no
                    // new block buffers once they have grown (task 5.18).
                    .map(|stream| stream.with_buffers(pool))
                    .map(|stream| match &features {
                        Some(features) => stream.only_feature_blocks_of(features),
                        None => stream,
                    })
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            source,
            pool,
            streams,
            next_cell_block: (0, 0),
            next_held: 0,
            done: false,
        })
    }

    /// The next window's blocks in cell order, each through every operator; an error
    /// ends the window and the stream (blocks before it in cell order come first).
    /// `None` at the end.
    pub(crate) fn next_window(&mut self) -> Option<Vec<Item>> {
        if self.done {
            return None;
        }
        let source = self.source;
        let mut inputs = Vec::with_capacity(source.window.get());
        let mut failure = None;
        let mut ended = false;
        while inputs.len() < source.window.get() {
            if let Err(cancelled) = source.control.check() {
                failure = Some(cancelled);
                break;
            }
            match self.read_next() {
                None => {
                    ended = true;
                    break;
                }
                Some(Ok(block)) => inputs.push(block),
                Some(Err(error)) => {
                    failure = Some(error);
                    break;
                }
            }
        }
        if inputs.is_empty() && failure.is_none() {
            self.done = true;
            // A take_cells missing some of its cells ends the stream with an error.
            return self.end_check().map(|error| vec![Err(error)]);
        }
        self.done = failure.is_some() || ended;
        let pool = self.pool;
        // Rayon over blocks; an indexed collect keeps cell order (R11).
        let mut outputs: Vec<Item> =
            inputs
                .into_par_iter()
                .map(|input| {
                    source.control.check()?;
                    // Each layer goes back to the pool as soon as no later operator reads it
                    // and the output does not (task 5.16), not at the stream's end.
                    let (first, after) = source
                        .kept
                        .split_first()
                        .unwrap_or((&source.output_layers, &[]));
                    let block = match input {
                        Input::Read(block) => block,
                        // Only the layers the first operator keeps are copied.
                        Input::Held(held) => HeldStore::copy(held, first, pool),
                    };
                    // Progress counts the rows read, whatever filters keep.
                    let rows = block.cells.len() as u64;
                    let mut block = drop_unkept(block, first, pool);
                    let mut position = 0;
                    while let (Some(operator), Some(kept)) =
                        (source.operators.get(position), after.get(position))
                    {
                        // Per-cell maps right before a feature selection map only the features
                        // it keeps, with the same bits (task 12.10).
                        if let (
                            Operator::Maps(maps),
                            Some(Operator::Features(selection)),
                            Some(kept),
                        ) = (
                            operator,
                            source.operators.get(position + 1),
                            after.get(position + 1),
                        ) && let Some(divisors) = maps.divisors_before_selection(&block)
                        {
                            let selected = maps.apply_then_select(
                                block,
                                selection,
                                &divisors,
                                pool,
                                &source.store,
                                kept,
                            )?;
                            block = drop_unkept(selected, kept, pool);
                            position += 2;
                            continue;
                        }
                        block = drop_unkept(
                            operator.apply(block, pool, &source.store, kept)?,
                            kept,
                            pool,
                        );
                        position += 1;
                    }
                    source.control.add_done(rows);
                    Ok(block)
                })
                .collect();
        let failed = failure.is_some() || outputs.iter().any(Result::is_err);
        outputs.extend(failure.map(Err));
        if ended && !failed {
            outputs.extend(self.end_check().map(Err));
        }
        Some(outputs)
    }

    /// At the stream's end: the first operator's error for something it expected
    /// and did not see (a `take_cells` cell an earlier step removed).
    fn end_check(&self) -> Option<CytoplexError> {
        self.source
            .operators
            .iter()
            .find_map(|operator| operator.check_end().err())
    }

    /// The next cell block of every scanned layer, joined, or the held store's next
    /// block (task 12.10); without layers, the next cell block's rows alone.
    fn read_next(&mut self) -> Option<Result<Input<'a>, CytoplexError>> {
        let source: &'a StreamSource<S> = self.source;
        if let Some(held) = &source.held {
            let block = held.get(self.next_held)?;
            self.next_held += 1;
            return Some(Ok(Input::Held(block)));
        }
        self.read_store().map(|item| item.map(Input::Read))
    }

    /// The next cell block of every scanned layer, joined; without layers, the next
    /// cell block's rows alone.
    fn read_store(&mut self) -> Option<Item> {
        let streams = &mut self.streams;
        let next_cell_block = &mut self.next_cell_block;
        if streams.is_empty() {
            // The same blocks the readers would give: each cell block's rows, at most
            // block_cells at a time.
            let (block, row) = *next_cell_block;
            let grid = self.source.grid;
            if block >= grid.n_cell_blocks() {
                return None;
            }
            let rows = grid.rows(block);
            let end = rows.min(row.saturating_add(self.source.block_cells.get()));
            *next_cell_block = if end >= rows {
                (block + 1, 0)
            } else {
                (block, end)
            };
            let first = block * grid.cell_block_size();
            let rows = (end - row) as usize;
            return Some(Ok(PipelineBlock {
                cell_block: block,
                cells: (first + row..first + end).collect(),
                layers: BTreeMap::new(),
                columns: DataFrame::empty_with_height(rows),
            }));
        }
        let mut layers = BTreeMap::new();
        let mut rows = None;
        // Every layer's stream has the same cell blocks (same selection, same grid).
        for (stream, layer) in streams.iter_mut().zip(&self.source.layers) {
            let selected = match stream.next()? {
                Ok(selected) => selected,
                Err(error) => return Some(Err(error)),
            };
            rows.get_or_insert((selected.cell_block, selected.cells));
            layers.insert(layer.clone(), selected.block);
        }
        let (cell_block, cells) = rows?;
        let rows = cells.len();
        Some(Ok(PipelineBlock {
            cell_block,
            cells,
            layers,
            columns: DataFrame::empty_with_height(rows),
        }))
    }
}

/// `block` with every layer outside `kept` given back to `pool` (task 5.16).
fn drop_unkept(
    mut block: PipelineBlock,
    kept: &BTreeSet<String>,
    pool: &CellBlockPool,
) -> PipelineBlock {
    for (_, dropped) in block
        .layers
        .extract_if(.., |layer, _| !kept.contains(layer))
    {
        pool.recycle(dropped);
    }
    block
}
