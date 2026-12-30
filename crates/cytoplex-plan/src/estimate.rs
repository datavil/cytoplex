//! The cost estimate (task 4.6): what a [`PhysicalPlan`] would read and hold, from the
//! schema alone.
//!
//! Does: give a plan's total passes over the store, the bytes of matrix tiles those
//! passes read, its peak memory and its device ([`CostEstimate`]), from the store's
//! schema (sizes, dtypes, tiling), each node's output schema (upper bounds, task 4.1)
//! and the physical plan's passes and blocks (task 4.5). Reads nothing.
//!
//! **Passes over the store.** Each statistics pass of a streamed node streams its input
//! again from the scan (nothing between is kept); a node shared by two outputs makes
//! its passes once (the optimized plan is a DAG). Statistics passes of sibling nodes
//! (`highly_variable_genes` and `pca` on one layer) are not merged into one stream:
//! an upper bound, as are `pca`'s passes ([`crate::Execution::stops_early`], issue #1), as is counting every streamed node's blocks at once below. A node
//! holding its input (task 5.12, [`crate::Execution::holds_input`]) streams it once,
//! whatever its statistics passes: it saves the others
//! ([`CostEstimate::passes_saved`]). One more, final pass delivers what
//! the outputs read from the stream: a layer, or a member written in a streamed node's
//! apply pass (a `with_cells` column computed from the matrix; one taken from an
//! embedding streams the cells without their layers and costs no pass). A scan holding the
//! store's layers (task 12.10) reads the store once for all of those passes, and saves
//! the others.
//!
//! **Bytes read** are the decoded bytes of the tiles each pass reads (format.md §4.7):
//! per layer the scan reads, `nnz x (4 + value bytes)` of `indices` and `data`,
//! `(C + 1) x 4` of `indptr` per tile and its `tile_offsets` (8 bytes per tile, plus 8),
//! times the passes. Empty tiles count as read (an upper bound: their number is only
//! known from `tile_offsets`). The compressed bytes on disk are fewer (zstd), and the
//! Parquet tables are not counted in bytes read (their memory is, below).
//!
//! **Peak memory** is the stream's working set plus what stays in memory, as the
//! executor (task 5.2) holds them (measured in `crates/cytoplex-exec/tests/estimate_fixtures.rs`,
//! task 5.5). Blocks hold `rows = min(B, n_cells)` cells, `B` the execution's cells per
//! block (the store's `C`, or fewer when the plan splits blocks under a memory limit,
//! 5.5); the stream has `cell blocks x ceil(min(C, n_cells) / B)` blocks and reads
//! `window = min(blocks_in_flight, blocks)` at once. With `e` the mean entries of a
//! block (`nnz x rows / n_cells`; the densest block's under a memory limit,
//! [`crate::PhysicalOptions::densest_block_percent`]), a block in flight holds the larger of reading the
//! scan's tiles (the scan's row below) and, once they are joined, its largest step:
//! the layers it carries into a streamed node plus those the node writes (the rows
//! below the scan's), not both: the executor reads a window, then maps it. A block
//! carries a layer until no later node or output reads it (task 5.16; the executor
//! gives it back to the pool then). A step rewriting a block's rows (a cell
//! filter, `take_cells`) or features (a feature filter, `select_features`) copies the
//! layers the block still carries (`e x (4 + value bytes) + (rows + 1) x 8` each) into
//! pooled buffers and gives the old ones back, which a later such step takes: one copy per
//! block, the largest. A stream longer than its window adds, while a later window (`later =
//! min(window, blocks - window)` blocks) is computed, the block its consumer holds
//! (each output's layers) and the free buffers of the block pool (task 5.10): the
//! stream allocates every buffer a window's blocks hold at once plus those the consumer
//! holds, and later blocks take theirs from the pool (written layers, copies, and the
//! reads since task 5.18); free are those the consumer does not hold and the later
//! window has not taken (while it reads, only its reads' buffers), at most the pool's
//! `(window + 1) x entries` (one entry per scanned layer and per operator: a node
//! writing layers, a cell step, a feature selection), each at most the largest layer
//! block; a held or pooled layer block is `e x (4 + value bytes) +
//! (rows + 1) x 8`. The reading phase is counted window by window (task 5.21): the
//! second window finds what the first allocated, the windows after it also the
//! buffers the second allocated for the consumer's block, and the window holding the
//! stream's last block reads it at its own rows (the last store cell block's last
//! part) into a full block's pooled buffers, so a short stream is not priced at full
//! blocks. Blocks smaller than the scan's reads, on many threads (task 5.14,
//! [`crate::PhysicalOptions::store_blocks_in_flight`]), are cut in memory from reads of
//! `R` cells (the store's `C`, or `max_block_cells`): a window reads `max(1, window x
//! B / R)` of them at once, each holding the scan's reading (its row below, sized for
//! `R` rows) with every part joined, before the window computes its parts; the blocks
//! term is the larger of those reads and the window's parts (with the joined layers,
//! the scan's reading term is 0). Bytes read are those of the reads. Measured on the
//! fixtures it is high (up to 70% on pbmc3k: the reading term assumes every tile
//! decodes at once), never low. Per node:
//!
//! | Node | Bytes per block in flight |
//! | --- | --- |
//! | scan, per layer read (reading) | the larger of reading its tiles (`tiles` + `feature blocks x 2 x K x 4`: zarrs decodes whole inner chunks of `K` entries, [`ASSUMED_NNZ_CHUNK_SIZE`], of `indices` and `data`, every tile of a block at once at most) and joining them (`tiles` + `rows x 12 + 8` + the joined `indices` and `data`, allocated once at their size: `e x (4 + value bytes)`, issue #69), with `tiles = feature blocks x (C + 1) x 4 + e x (4 + value bytes)` |
//! | a node writing layers in its pass (`normalize_total`, `log1p`, a fused pass, `scale`) | per layer written: `e x 8 + (rows + 1) x 8` (`float32` values; `scale` with centring, `normalize_pearson_residuals` and `regress_out` are dense: `e = rows x n_features`) |
//! | sink `zarr` | per layer, once (issue #2): the rows of a store cell block it gathers (a tile holds all `C` rows, however small the stream's blocks), `nnz x min(C, n_cells) / n_cells x (4 + value bytes) + (C + 1) x 8`; the shard it fills, `S x (4 + value bytes)` ([`ASSUMED_NNZ_SHARD_SIZE`]); writing that shard, `min(S, nnz) x (6 + value bytes)` (its `uint16` indices, and its compressed chunks one by one and joined, at half their size); one `indptr` shard and its compressed copy, `2 x feature blocks x (C + 1) x 4`; and 8 bytes per tile |
//! | sink `h5ad` | per layer: `e x 8`, and once the chunk each of its three arrays fills ([`H5AD_CHUNK_BYTES`] each); once per file [`HDF5_LIBRARY_BYTES`] and its copy of both tables' values; a `zarr` sink's too when the layer's positions may not fit `int32` (it then goes through a temporary store) |
//!
//! A stream longer than its window reuses its blocks' buffers. The first allocation of one
//! is exact; a larger block replaces it by one with a quarter more than it needs
//! ([`REUSED_BUFFER_SPARE_DIVISOR`], issue #69), so every buffer the stream allocates is
//! priced with that quarter once later windows run.
//!
//! Both sinks, after the stream, hold the embeddings and graphs they write: each twice
//! (as read, and the rows the output keeps) and the largest once more while it is decoded.
//! A sink is priced at the members its output reads, which are those it writes (task 5.19).
//!
//! Opening a layer, before the stream starts, decodes one 65 536-value chunk of its
//! `tile_offsets` and copies it (1 MiB for a moment); reading the cell and feature tables,
//! also before, takes half again a table's largest column for a moment
//! (`estimate_tables.rs`); the blocks term is at least each. The tables a run reads
//! are held until it ends (resident).
//! What stays in memory: each scanned layer's `tile_offsets`; every column (8 bytes a
//! value; `Boolean` and 8-bit 1, 16-bit 2, 32-bit and `Enum` codes 4, `String` 16 as
//! Polars string views, computed labels 16), embedding (`rows x width x dtype`) and graph (`nnz x (4 +
//! dtype) + (n_cells + 1) x 8`) a node writes; and the state of cross-cell nodes:
//! median `normalize_total` `n_cells x 8`, `scale` and `highly_variable_genes`
//! `n_features x 16`, and while their statistics pass runs `n_features x 16` more per block
//! in flight and per subtree of its reduction tree (`log2(blocks) + 1`, task 5.6), a
//! `filter_features` reading the matrix `n_features x 8`, and
//! `scrublet` (task 6.12) the layer's gathered rows and its dense working matrices
//! (`scrublet_bytes`, with [`SCRUBLET_ASSUMED_FEATURES`]). A node holding its input
//! (task 5.12) keeps its input layer's rows ([`CostEstimate::held_memory`]): the layer's
//! entries at the node's input, `nnz x (4 + value bytes)`, and per cell its `indptr`
//! entry and table position (16 bytes), and per block [`HELD_BLOCK_BYTES`] (one more
//! `indptr` entry, the 64-byte lines its three buffers round up to and the block's
//! bookkeeping). A scan holding the store (task 12.10) keeps every layer it reads, as
//! read: per layer `nnz x (4 + value bytes)`, 8 bytes per cell (`indptr`) and
//! [`HELD_BLOCK_BYTES`] per block, and 8 bytes per cell (its table position); both
//! counted resident.
//!
//! **Phases** (issue #69). The nodes' statistics passes run one node after another, then
//! the output's stream with its sink's writer. What a node's passes work in is freed
//! before the next: the input it holds (not the held store) and `pca`'s state. So the peak
//! is the larger of the blocks with the largest node's working memory and the blocks with
//! the writer, by what a limit bounds ([`CostEstimate::process_memory`]).
//!
//! `diffmap` and `dpt` (issue #41) hold their graph's transition matrix and the vectors they
//! work on (`in_memory_working`), freed before the next node.
//!
//! `tsne` (issue #43) holds its neighbours, the joint probabilities and its layout
//! (`in_memory_working`), freed before the next node.
//!
//! `pca` (task 6.5) holds its Krylov basis, `n_features x K x 8` with `K` the most columns
//! the run lets it reach ([`pca_basis_columns`]: a check compresses it, issue #29), and its
//! means, `n_features x 8`. Each pass allocates and frees, priced as the blocks are: the
//! blocks of a dense step or a compressed basis beside the old one (`4 x n_features x l x 8`
//! or `n_features x (kept + l) x 8`, `l = min(n_components + ` [`PCA_OVERSAMPLES`]`,
//! n_features)`), the `K x K` covariance with its eigendecomposition (`6 x K x K x 8`), per
//! leaf of its reductions `n_features x (l x 8 + 16)` (the sketch or a product; as many leaves
//! as blocks in flight, held input or not, and the tree's subtrees) and per block in flight
//! the projected rows of a store cell block, `C x (l x 8 + 16)`. Its last pass has freed the
//! basis and builds the embedding's `float32` rows, twice while two subtrees are joined:
//! `2 x n_cells x (n_components x 4 + 8)`. The larger of the two counts.
//!
//! The scan's terms are the reader's (`cytoplex_store::LayerReader`) as it allocates today;
//! with the per-cell maps, the held block and the pool they are checked within 25% (35% above) of
//! the executor on the fixtures (`crates/cytoplex-exec/tests/estimate_fixtures.rs`). A
//! block split from a store cell block reads every tile's whole `indptr` (counted per
//! stream block in the bytes read) and decodes whole inner chunks: with many feature
//! blocks that decode term (every tile at once) is far above what few threads hold. The
//! other rows are promises to the executor (5.x) and the algorithms (6.x), which must
//! check their own row when they land.
//! Does not: read `tile_offsets` or the tables (string lengths are assumed, and a block is
//! priced at the mean number of entries unless
//! [`crate::PhysicalOptions::densest_block_percent`] says how far the densest one is from
//! it), know how entries are spread inside a store cell block, count the output a terminal returns (`result_memory.rs`), or choose blocks for a memory limit
//! (`memory_limit.rs` uses this estimate to do that).
//!
//! **Memory of the process** ([`CostEstimate::process_memory`], issue #2). All of the
//! above is heap the run asks for. The process's resident memory grows by more: the
//! allocator keeps freed buffers, and threads, their stacks and their decoders take some.
//! Buffers that come and go with the blocks or `pca`'s passes cost [`BLOCK_OVERHEAD_PERCENT`] more, what a
//! sink's writer gathers [`WRITER_OVERHEAD_PERCENT`] more, what is held to the end
//! [`RESIDENT_OVERHEAD_PERCENT`] more, and every run [`RUN_OVERHEAD_BYTES`]. That sum is what a memory limit bounds.

use std::collections::BTreeSet;
use std::fmt;

use cytoplex_core::{
    AtlasSchema, Axis, ColumnDtype, EmbeddingSchema, ExprNode, FloatDtype, GraphSchema, LayerDtype,
    LayerSchema, Source,
};

use crate::ambient_rna::AmbientRna;
use crate::clr::ClrPer;
use crate::cross_cell::{CrossCellOp, HvgFlavor, pca_components};
use crate::device_placement::DeviceRequest;
use crate::diffmap::diffmap_basis_columns;
use crate::dsb::Dsb;
use crate::estimate_tables::{
    ASSUMED_CATEGORY_BYTES, ASSUMED_STRING_BYTES, TableReads, table_bytes,
};
use crate::filter::Predicate;
use crate::join_table::{JoinTable, JoinedValues};
use crate::map_elementwise::ElementwiseOp;
use crate::members::{Member, Members, for_each_leaf};
use crate::node::{CellScope, LogicalNode};
use crate::optimized_plan::{Operation, OptimizedNode, OptimizedOutput};
use crate::physical_plan::{Blocks, PhysicalPlan};
use crate::plan::Plan;
use crate::plan_schema::{PlanSchema, SparseMember};
use crate::sink::Sink;
use crate::transfer_labels::TransferLabels;
use crate::velocity::Velocity;
use crate::velocity_moments::VelocityMoments;
use crate::with_columns::Columns;

/// Inner chunk size `K` of `indices` and `data` the estimate assumes: the store
/// writer's default (`cytoplex_store::DEFAULT_NNZ_CHUNK_SIZE`, task 10.4).
/// `schema.json` does not record a store's own `K`.
pub const ASSUMED_NNZ_CHUNK_SIZE: u64 = 1 << 16;

/// Shard size `S` of `indices` and `data` the estimate assumes for a `zarr` sink: the
/// store writer's default (`cytoplex_store::DEFAULT_NNZ_SHARD_SIZE`).
pub const ASSUMED_NNZ_SHARD_SIZE: u64 = 1 << 20;

/// Bytes of the HDF5 chunk an `.h5ad` sink fills for each array of a layer
/// (`cytoplex_store::H5AD_CHUNK_ENTRIES` values of 4 bytes).
pub const H5AD_CHUNK_BYTES: u64 = 4 << 18;

/// What the HDF5 library holds while an `.h5ad` sink writes: its caches, and the copies of
/// chunks and strings it allocates itself, outside the heap the fixtures measure. Found
/// by the 5.5 check: 7 MB on a file of 1 chunk, 15 to 25 MB on files of 30 to 350.
pub const HDF5_LIBRARY_BYTES: u64 = 16_000_000;

/// One part in this many is the spare room of a block's buffer that grew when it was
/// reused (`cytoplex_store::REUSED_BUFFER_SPARE_DIVISOR`, issue #69).
pub const REUSED_BUFFER_SPARE_DIVISOR: u64 = 4;

/// Resident memory the allocator keeps beyond the buffers of the blocks in flight, in
/// percent of them: freed buffers it caches and fragmentation. Measured in
/// fresh processes (`crates/cytoplex-exec/tests/memory_limit.rs`,
/// memory/memory_limit_counts_the_plan.md).
pub const BLOCK_OVERHEAD_PERCENT: u64 = 100;

/// The same for what a sink's writer gathers. At 50%, a bare `sink_zarr` of a
/// store whose first cell block was three times as full as the mean went 3 to 14% over.
pub const WRITER_OVERHEAD_PERCENT: u64 = 100;

/// The same for what a run holds until it ends (statistics, held layers, tables): large
/// buffers allocated once, which leave little behind.
pub const RESIDENT_OVERHEAD_PERCENT: u64 = 15;

/// Resident memory any run takes whatever its size: code paged in, thread stacks,
/// decoder and encoder state.
pub const RUN_OVERHEAD_BYTES: u64 = 10_000_000;

/// Bytes a layer's reader holds for a moment while it opens: one decoded chunk of
/// `tile_offsets` (format.md §4.4: 65 536 `uint64` values) and a copy of it. Opening
/// comes before streaming, so a plan needs the larger of this and its blocks.
const OPEN_LAYER_BYTES: u128 = 2 * 65_536 * 8;

/// Bytes per held block (task 5.12) beyond its entries and cells: one more `indptr`
/// entry, three buffers rounded up to 64-byte lines, the block's layer map and fields.
pub const HELD_BLOCK_BYTES: u64 = 512;

/// Extra columns of the streamed randomized PCA's blocks beyond its components
/// (Halko et al., scikit-learn's default; task 6.5).
pub const PCA_OVERSAMPLES: u64 = 10;

/// The first product after which a PCA checks its residual, then every
/// [`PCA_PRODUCTS_PER_CHECK`]: a check is an eigendecomposition of the basis's size, dearer
/// than a product on a small input.
pub const PCA_FIRST_CHECK: u32 = 6;

/// Products from one check of a PCA's residual to the next.
pub const PCA_PRODUCTS_PER_CHECK: u32 = 2;

/// The directions a check that has not settled keeps of a PCA's basis (issue #29): the
/// leading Ritz vectors, this many widths of the sketch and at least
/// [`PCA_KEPT_DIRECTIONS`]. So the basis stays within [`pca_basis_columns`], and a
/// check's eigendecomposition, the dearest step on a small input, stays small. Measured
/// with 50 components on pbmc3k and 17k bone marrow cells, log and scaled: 4 widths
/// needed at most 2 products more than keeping everything, 2 widths up to 6 more.
pub const PCA_KEPT_WIDTHS: u64 = 4;

/// The least a check keeps: with few components 4 widths are few directions, and noise
/// (20,000 cells, 10 components) then no longer settled within the passes.
pub const PCA_KEPT_DIRECTIONS: u64 = 240;

/// The features `scrublet` is assumed to keep (its highly variable genes, known only when
/// it runs; scanpy's `seurat` cutoffs keep 1,000 to 3,000 on typical data, task 6.12).
pub const SCRUBLET_ASSUMED_FEATURES: u64 = 4000;

/// What `scrublet` holds once its pass gathered `layer` (task 6.12): the gathered rows
/// (value and index, 8 bytes a stored value) and four working copies of them (counts,
/// normalised, `log1p`, their highly variable genes), each cell's position and batch
/// label (40 bytes), and per cell and simulated doublet (`1 + sim_doublet_ratio` per
/// cell) a dense `f64` row of the assumed features ([`SCRUBLET_ASSUMED_FEATURES`] at most),
/// a `float32` embedding row and 16 bytes per neighbour; plus the features' `f64` Gram
/// matrix and its eigenvectors.
fn scrublet_bytes(layer: &str, params: &crate::scrublet::Scrublet, input: &PlanSchema) -> u128 {
    let n_cells = u128::from(input.atlas().n_cells);
    let features = u128::from(input.atlas().n_features.min(SCRUBLET_ASSUMED_FEATURES));
    let nnz = u128::from(input.layer(layer).map_or(0, |layer| layer.nnz));
    // The rows and doublets: n_cells x (1 + ratio), rounded up. Saturating: an absurd
    // ratio (refused when the plan runs) must not wrap into a small estimate.
    let ratio = params.sim_doublet_ratio.max(0.0);
    let rows = n_cells.saturating_add((n_cells as f64 * ratio).ceil() as u128);
    let neighbors = match params.n_neighbors {
        Some(n_neighbors) => u128::from(n_neighbors),
        None => (0.5 * (n_cells as f64).sqrt()).round() as u128,
    }
    .saturating_mul((ratio.ceil() as u128).saturating_add(1));
    let components = u128::from(params.n_prin_comps);
    let per_row = (features * 8 + components * 4).saturating_add(neighbors.saturating_mul(16));
    (nnz * 8 * 5 + n_cells * 40)
        .saturating_add(rows.saturating_mul(per_row))
        .saturating_add(features * features * 8 * 3)
        // At most `u64::MAX`, where estimates saturate: the callers add it up in `u128`.
        .min(u128::from(u64::MAX))
}

/// The components a PCA sizes its blocks for: without a number asked for, the most that
/// `n_features` features allow, as the run does before it has counted the cells.
fn run_components(n_components: Option<u64>, n_features: u128) -> u64 {
    pca_components(n_components, u64::try_from(n_features).unwrap_or(u64::MAX))
}

/// Columns of each block of a PCA of `n_components` over `n_features` features.
fn pca_block_columns(n_components: u64, n_features: u128) -> u128 {
    (u128::from(n_components) + u128::from(PCA_OVERSAMPLES)).min(n_features)
}

/// The directions a check keeps of the basis of a PCA whose blocks have `width` columns.
pub fn pca_kept_directions(width: u64) -> u64 {
    width
        .saturating_mul(PCA_KEPT_WIDTHS)
        .max(PCA_KEPT_DIRECTIONS)
}

/// The most columns the basis of a PCA over `n_features` features reaches, with blocks
/// of `width` columns (issue #69): every block up to the first check, or what a check
/// keeps and the blocks up to the next one.
pub fn pca_basis_columns(width: u64, n_features: u64) -> u64 {
    let first = width.saturating_mul(u64::from(PCA_FIRST_CHECK));
    let later = pca_kept_directions(width)
        .saturating_add(width.saturating_mul(u64::from(PCA_PRODUCTS_PER_CHECK)));
    first.max(later).min(n_features)
}

/// What one node's statistics passes take and free before the next node's passes and the
/// output's stream start (issue #69).
#[derive(Debug, Clone, Copy, Default)]
struct WorkingMemory {
    /// Held through its passes: its input, a `pca`'s basis.
    held: u128,
    /// Allocated and freed again by each pass, as the blocks are.
    passing: u128,
}

impl WorkingMemory {
    /// What it adds to the process, in percent of a byte (the module doc's "Memory of the
    /// process").
    fn weight(self) -> u128 {
        self.held * u128::from(100 + RESIDENT_OVERHEAD_PERCENT)
            + self.passing * u128::from(100 + BLOCK_OVERHEAD_PERCENT)
    }

    fn larger(self, other: Self) -> Self {
        if other.weight() > self.weight() {
            other
        } else {
            self
        }
    }
}

/// What `weighted_neighbors` holds per cell beside its neighbours: the weights, distances and
/// bandwidths of the modalities (`f64`), row offsets, and a counter for each of 16 threads.
const WEIGHTED_NEIGHBORS_CELL_BYTES: u128 = 256;
/// What its window of cells holds while their candidates are searched and ranked.
const WEIGHTED_NEIGHBORS_WINDOW_BYTES: u128 = 64 << 20;

/// What a `diffmap` or `dpt` step works in (issue #41), over `input`: its graph twice (as
/// read, and between the cells reaching it), the transition matrix (a position and a
/// `float64` an entry) with the mirrored edges its symmetry check sorts, and either the
/// eigensolver's basis with the vectors taken from it, or the diffusion map twice with two
/// `float64` vectors per component. What a `tsne` step works in (issue #43): its embedding
/// twice, for each neighbour of a cell the search's result (8 bytes), a probability (4),
/// its transpose (8), up to two joint probabilities (16) and what the search and the copies
/// before freed but the allocator keeps (54 bytes in all were measured on 100,000 cells),
/// and for each cell its position, the optimiser's state and its share of the tree (400).
/// What a `weighted_neighbors` step works in (issue #62) is listed at its arm. 0 for the
/// other in-memory steps (their working memory is not priced).
fn in_memory_working(node: &OptimizedNode, input: &PlanSchema) -> WorkingMemory {
    let atlas = input.atlas();
    let n_cells = u128::from(atlas.n_cells);
    let graph = |name: &str| {
        input.graph(name).map_or(0, |graph| {
            2 * graph_bytes(atlas, graph) + u128::from(graph.nnz) * (12 + 8) + (n_cells + 1) * 16
        })
    };
    let Operation::Node(plan) = node.operation() else {
        return WorkingMemory::default();
    };
    let held = match plan.as_ref() {
        Plan::Diffmap(diffmap) => {
            let n_components = diffmap.params().n_components;
            // The basis, one vector to grow it, two more of its product, and the pairs.
            let vectors = diffmap_basis_columns(n_components) + 3 + n_components;
            graph(&diffmap.params().graph) + n_cells * u128::from(vectors) * 8
        }
        Plan::Dpt(dpt) => {
            let params = dpt.params();
            let map = input.embedding(&params.embedding);
            graph(&params.graph)
                + map.map_or(0, |map| 2 * embedding_bytes(atlas, map))
                + n_cells * u128::from(params.n_components) * 16
        }
        Plan::Tsne(tsne) => {
            let params = tsne.params();
            let neighbors = u128::from(params.n_neighbors(atlas.n_cells));
            let embedding = input.embedding(&params.embedding);
            embedding.map_or(0, |embedding| 2 * embedding_bytes(atlas, embedding))
                + n_cells * (neighbors * 56 + 400)
        }
        Plan::WeightedNeighbors(weighted) => {
            let params = weighted.params();
            // Each embedding as read, scaled to length 1 and centred for the search.
            let embeddings: u128 = (params.modalities.iter())
                .filter_map(|modality| input.embedding(&modality.embedding))
                .map(|embedding| 3 * embedding_bytes(atlas, embedding))
                .sum();
            // A cell's neighbours in each modality, and whose neighbour it is; the weighted
            // neighbours, ranked and as the graph; a counter of every cell for each thread.
            let per_cell = u128::from(params.n_neighbors) * 48 + WEIGHTED_NEIGHBORS_CELL_BYTES;
            // Each of 16 threads ranks the candidates of one cell from both modalities.
            let candidates = u128::from(params.n_candidates).min(n_cells);
            embeddings + n_cells * per_cell + candidates * 16 * 64 + WEIGHTED_NEIGHBORS_WINDOW_BYTES
        }
        _ => 0,
    };
    WorkingMemory { held, passing: 0 }
}

/// What a PCA works in while its passes run, over `input` in blocks of `sizes`, `window`
/// of them in flight (issue #69; the module doc).
fn pca_working_memory(
    n_components: Option<u64>,
    input: &PlanSchema,
    sizes: &BlockSizes,
    window: u128,
) -> WorkingMemory {
    let n_cells = u128::from(input.atlas().n_cells);
    let n_features = u128::from(input.atlas().n_features);
    let n_components = run_components(n_components, n_features);
    let columns = pca_block_columns(n_components, n_features);
    let width = saturate(columns);
    let basis = u128::from(pca_basis_columns(width, input.atlas().n_features));
    let kept = u128::from(pca_kept_directions(width));
    let components = u128::from(n_components);
    // Beside the basis: the blocks of a dense step, or (only a basis wider than what a
    // check keeps is compressed) the compressed basis and the next block.
    let compressing = if basis > kept { kept + columns } else { 0 };
    let dense = (4 * columns).max(compressing);
    let leaves = window + reduction_subtrees(sizes.n_blocks);
    // Each leaf being folded projects a store cell block's rows, at most.
    let leaf_cells = sizes.cell_block_size.min(n_cells) * window;
    let products = WorkingMemory {
        held: n_features * (basis + 1) * 8,
        passing: (n_features * dense + 6 * basis * basis) * 8
            + leaves * n_features * (columns * 8 + 16)
            + leaf_cells * (columns * 8 + 16),
    };
    // The last pass, the basis freed: the embedding's rows with their cells, twice while
    // two subtrees' rows are joined.
    let embedding = WorkingMemory {
        held: n_features * (components + 1) * 8,
        passing: 2 * n_cells * (components * 4 + 8)
            + leaves * n_features * 16
            + leaf_cells * (components * 8 + 16),
    };
    products.larger(embedding)
}

/// The most complete subtrees the reduction tree of `n_blocks` leaves holds.
fn reduction_subtrees(n_blocks: u128) -> u128 {
    u128::from(u128::BITS - n_blocks.leading_zeros())
}

/// What a plan would read and hold, from its schema alone.
///
/// Sizes are bytes that saturate at `u64::MAX`, never wrap.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CostEstimate {
    passes: u32,
    passes_saved: u32,
    bytes_read: u64,
    block_memory: u64,
    writer_memory: u64,
    resident_memory: u64,
    held_memory: u64,
    /// What earlier stages of the call may leave with the allocator ([`CostEstimate::then`]).
    earlier_memory: u64,
    device: DeviceRequest,
}

impl CostEstimate {
    /// Passes over the store's matrix (0 when the plan reads none).
    pub fn passes(&self) -> u32 {
        self.passes
    }

    /// Passes over the store that nodes holding their input save (task 5.12): their
    /// statistics passes but the one that reads the input.
    pub fn passes_saved(&self) -> u32 {
        self.passes_saved
    }

    /// Bytes of the inputs nodes hold in memory (task 5.12), part of
    /// [`CostEstimate::resident_memory`].
    pub fn held_memory(&self) -> u64 {
        self.held_memory
    }

    /// Decoded bytes of the matrix tiles read, over all passes.
    pub fn bytes_read(&self) -> u64 {
        self.bytes_read
    }

    /// What the run adds to the process's resident memory at its peak, at most: the heap
    /// of [`CostEstimate::peak_memory`] with what the allocator and the threads take
    /// beyond it (the module doc). A memory limit bounds this, so a run is accepted at
    /// any limit of at least this much.
    pub fn process_memory(&self) -> u64 {
        let with = |bytes: u64, percent: u64| {
            (u128::from(bytes) * u128::from(100 + percent)).div_ceil(100)
        };
        saturate(
            with(self.block_memory, BLOCK_OVERHEAD_PERCENT)
                + with(self.writer_memory, WRITER_OVERHEAD_PERCENT)
                + with(self.resident_memory, RESIDENT_OVERHEAD_PERCENT)
                + u128::from(self.earlier_memory)
                + u128::from(RUN_OVERHEAD_BYTES),
        )
    }

    /// Peak heap memory: [`CostEstimate::block_memory`], [`CostEstimate::writer_memory`]
    /// and [`CostEstimate::resident_memory`].
    pub fn peak_memory(&self) -> u64 {
        self.block_memory
            .saturating_add(self.writer_memory)
            .saturating_add(self.resident_memory)
    }

    /// Bytes a sink's writer gathers before it writes them (issue #2), whatever the
    /// stream's blocks: for a store, at least a cell block and a shard of each layer. 0 if
    /// the peak comes before it starts, in a node's passes (issue #69).
    pub fn writer_memory(&self) -> u64 {
        self.writer_memory
    }

    /// Bytes of the blocks in flight, in every streamed node at once (or, if more,
    /// what opening a layer takes for a moment), with what `pca`'s passes allocate and
    /// free when the peak is there.
    pub fn block_memory(&self) -> u64 {
        self.block_memory
    }

    /// Bytes held whatever the block size: statistics, in-memory members, columns.
    pub fn resident_memory(&self) -> u64 {
        self.resident_memory
    }

    /// The device the plan asks for (`on`, task 9.1; `explain` shows each node's).
    /// The estimate models the CPU executor's memory on every device.
    pub fn device(&self) -> DeviceRequest {
        self.device
    }
}

impl CostEstimate {
    /// An estimate of memory alone: no passes, nothing read, on the CPU.
    pub(crate) fn of_memory(blocks: u128, writer: u128, resident: u128) -> Self {
        Self {
            passes: 0,
            passes_saved: 0,
            bytes_read: 0,
            block_memory: saturate(blocks),
            writer_memory: saturate(writer),
            resident_memory: saturate(resident),
            held_memory: 0,
            earlier_memory: 0,
            device: DeviceRequest::Cpu,
        }
    }

    /// The estimate of a run made of this one and then `later` (task 6.19: an
    /// aggregate's input, the aggregation, the plan above it): passes and bytes read add
    /// up, and so does what they add to the process, since macOS keeps what a stage frees
    /// (issue #69). The heap's parts and the device are `later`'s.
    #[must_use]
    pub fn then(self, later: Self) -> Self {
        Self {
            passes: self.passes.saturating_add(later.passes),
            passes_saved: self.passes_saved.saturating_add(later.passes_saved),
            bytes_read: self.bytes_read.saturating_add(later.bytes_read),
            earlier_memory: Self::stage_memory(self.process_memory())
                .saturating_add(later.earlier_memory),
            held_memory: self.held_memory.max(later.held_memory),
            ..later
        }
    }

    /// What a stage that needs a limit of `process_memory` alone takes beside the call's
    /// other stages: all but what a run takes once.
    pub fn stage_memory(process_memory: u64) -> u64 {
        process_memory.saturating_sub(RUN_OVERHEAD_BYTES)
    }
}

/// `passes=1 bytes_read=18820524 peak_memory=60801241 device=cpu` (bytes).
impl fmt::Display for CostEstimate {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "passes={} bytes_read={} peak_memory={} device={}",
            self.passes,
            self.bytes_read,
            self.process_memory(),
            self.device
        )
    }
}

impl PhysicalPlan {
    /// What this plan would read and hold, without reading anything (the model in
    /// the `estimate` module doc).
    pub fn estimate(&self) -> CostEstimate {
        let nodes = self.optimized().nodes();
        let executions = self.executions();
        let schemas = node_schemas(nodes);
        let in_flight = u128::from(self.options().blocks_in_flight.get());

        let mut held = 0_u128;
        let mut working = WorkingMemory::default();
        let mut pass_bytes = 0_u128;
        let mut opening = 0_u128;
        let mut resident = 0_u128;
        // Per block in flight: the scan's reading of its tiles, then the joined
        // layers with every layer the streamed nodes write (task 5.5: not at once).
        let mut scan_reading = 0_u128;
        // The same for the stream's last block (task 5.21: a short stream's last block
        // may hold far fewer cells), joined into a full block's pooled buffers when the
        // pool has them, else into buffers it allocates and grows.
        let mut last_pooled = 0_u128;
        let mut last_fresh = 0_u128;
        // Blocks cut in memory from cell blocks read whole (task 5.14): what reading one
        // whole block takes, and how many are read at once.
        let mut whole_reading = 0_u128;
        let mut read_window = 0_u128;
        let mut writers = 0_u128;
        // The stream (task 5.2): its window, its blocks, and its block pool's entries
        // (one per scanned layer and per operator: a streamed node writing layers, a
        // cell step or a feature selection, each at most the largest layer block).
        let mut window = 0_u128;
        let mut n_blocks = 0_u128;
        let mut pool_entries = 0_u128;
        let mut largest_layer_block = 0_u128;
        // The largest block a read joins (task 5.18: a read takes pooled buffers,
        // which may have the capacity of a larger layer's block).
        let mut largest_read_block = 0_u128;
        // The layers a block carries so far (name, nnz, dtype, bytes in a block), and
        // the most a step that rewrites its rows or features copies (task 5.10). A layer
        // leaves once no later node or output reads it (task 5.16), and a block holds at
        // most the largest of its steps: the layers it carries into a step plus those the
        // step writes.
        let mut carried: Vec<(String, u64, LayerDtype, u128)> = Vec::new();
        let read_later = layers_read_later(self.optimized());
        let mut step_peak = 0_u128;
        // The most layer buffers a block holds at once (task 5.16: a written layer may
        // take the buffers of one the block just dropped).
        let mut step_buffers = 0_u128;
        let mut rewrite = 0_u128;
        // Buffers a block allocates (reader) or takes from the pool (writers, copies).
        let mut scanned_buffers = 0_u128;
        let mut taken_buffers = 0_u128;
        let mut rewrite_buffers = 0_u128;
        for (index, ((node, execution), schema)) in
            nodes.iter().zip(executions).zip(&schemas).enumerate()
        {
            let input = node.input().map(|input| &schemas[input]);
            let Blocks::Cells(cell_block_size) = execution.blocks() else {
                resident += node_resident(node, schema, input);
                working = working.larger(in_memory_working(node, input.unwrap_or(schema)));
                continue;
            };
            let density = self.options().densest_block_percent;
            let sizes = BlockSizes::new(schema, input, cell_block_size).with_density(density);
            let node_window = in_flight.min(sizes.n_blocks.max(1));
            let mut node_working = WorkingMemory::default();
            if execution.holds_input() {
                let input_bytes = held_input_bytes(node, input.unwrap_or(schema), &sizes);
                held += input_bytes;
                if matches!(node.operation(), Operation::Scan { .. }) {
                    // The held store (task 12.10) stays until the run ends.
                    resident += input_bytes;
                } else {
                    node_working.held += input_bytes;
                }
            }
            if let Operation::Node(plan) = node.operation()
                && let Plan::CrossCell(cross_cell) = plan.as_ref()
                && let CrossCellOp::Pca { n_components, .. } | CrossCellOp::Lsi { n_components, .. } =
                    cross_cell.params().op()
            {
                let input = input.unwrap_or(schema);
                let pca = pca_working_memory(*n_components, input, &sizes, node_window);
                node_working.held += pca.held;
                node_working.passing += pca.passing;
            }
            working = working.larger(node_working);
            window = window.max(node_window);
            n_blocks = n_blocks.max(sizes.n_blocks);
            match node.operation() {
                Operation::Scan { plan, reads } => {
                    let store = plan.root().schema();
                    // Blocks smaller than a read are cut from it in memory (task 5.14):
                    // the read's tiles are read once and its parts joined from them.
                    let read_cells = self
                        .options()
                        .scan_read_cells(store.tiling.cell_block_size)
                        .max(cell_block_size);
                    let cut = read_cells > cell_block_size;
                    let read_sizes =
                        BlockSizes::new(schema, input, read_cells).with_density(density);
                    if cut {
                        let window_cells =
                            in_flight.min(sizes.n_blocks.max(1)) * u128::from(cell_block_size);
                        read_window = read_window.max(
                            (window_cells / u128::from(read_cells))
                                .clamp(1, read_sizes.n_blocks.max(1)),
                        );
                    }
                    for layer in scanned_layers(&store.layers, reads) {
                        let read = ScanLayer::new(&read_sizes, layer);
                        let joined = held_block_bytes(&sizes, layer.nnz, layer.dtype);
                        if cut {
                            whole_reading += read.block_bytes();
                        } else {
                            scan_reading += read.block_bytes();
                            let last = ScanLayer::new(&sizes.last_block(), layer);
                            last_pooled += last.pooled_block_bytes(sizes.entries(layer.nnz));
                            last_fresh += last.block_bytes();
                        }
                        scanned_buffers += 1;
                        pool_entries += 1;
                        largest_layer_block = largest_layer_block.max(joined);
                        largest_read_block = largest_read_block.max(joined);
                        pass_bytes += read.pass_bytes();
                        resident += read.tile_offsets_bytes();
                        opening = OPEN_LAYER_BYTES;
                        carried.push((layer.name.clone(), layer.nnz, layer.dtype, joined));
                    }
                    step_peak = step_peak.max(carried_bytes(&carried));
                    step_buffers = step_buffers.max(carried.len() as u128);
                }
                _ => {
                    if rewrites_blocks(node) {
                        let copy = carried
                            .iter()
                            .map(|(_, nnz, dtype, _)| {
                                sizes.entries(*nnz) * (4 + layer_value_bytes(*dtype))
                                    + (sizes.rows + 1) * 8
                            })
                            .sum::<u128>();
                        rewrite = rewrite.max(copy);
                        rewrite_buffers = rewrite_buffers.max(carried.len() as u128);
                        step_buffers = step_buffers.max(2 * carried.len() as u128);
                    }
                    let written = written_layers(node, schema);
                    if !written.is_empty() || is_cell_or_feature_step(node) {
                        pool_entries += 1;
                    }
                    let reads = self.optimized().outputs().iter();
                    let reads = reads.filter(|output| output.node() == index);
                    let reads: Vec<&Members> = reads.map(OptimizedOutput::reads).collect();
                    let (per_block, writer) =
                        written_block_bytes(node, schema, input, &sizes, &reads);
                    writers += writer;
                    let output_block = |nnz: u64| sizes.entries(nnz) * 8 + (sizes.rows + 1) * 8;
                    if let Operation::Fused { maps, .. } = node.operation() {
                        // Map by map: a layer no later map reads and nothing after the
                        // pass reads leaves before the next map writes (task 5.16).
                        for (position, map) in maps.iter().enumerate() {
                            let output = map.output_layer();
                            let nnz = schema.layer(output).map_or(0, |layer| layer.nnz);
                            step_peak = step_peak.max(carried_bytes(&carried) + output_block(nnz));
                            step_buffers = step_buffers.max(carried.len() as u128 + 1);
                            carried.retain(|(name, ..)| name != output);
                            carried.push((
                                output.to_owned(),
                                nnz,
                                LayerDtype::Float32,
                                output_block(nnz),
                            ));
                            let later = &maps[position + 1..];
                            carried.retain(|(name, ..)| {
                                read_later[index].contains(name)
                                    || later.iter().any(|map| map.layer() == name)
                            });
                        }
                    } else {
                        step_peak = step_peak.max(carried_bytes(&carried) + per_block);
                        step_buffers = step_buffers.max((carried.len() + written.len()) as u128);
                        for layer in &written {
                            // A layer of the same name is replaced (buffers recycled).
                            carried.retain(|(name, ..)| *name != layer.name);
                            carried.push((
                                layer.name.clone(),
                                layer.nnz,
                                layer.dtype,
                                output_block(layer.nnz),
                            ));
                        }
                    }
                    for layer in written {
                        taken_buffers += 1;
                        largest_layer_block = largest_layer_block.max(held_block_bytes(
                            &sizes,
                            layer.nnz,
                            layer.dtype,
                        ));
                    }
                }
            }
            // Dropped once nothing after this node reads it (task 5.16).
            carried.retain(|(name, ..)| read_later[index].contains(name));
            resident += node_resident(node, schema, input);
            resident += reduction_bytes(node, input.unwrap_or(schema), node_window, sizes.n_blocks);
        }
        // A step rewriting a block's rows or features copies its layers into buffers from
        // the pool and gives the old ones back, which a later such step takes: one
        // copy per block, however many steps (task 5.10).
        let joined_and_written = step_peak + rewrite;
        let per_block = scan_reading.max(joined_and_written);
        // Blocks cut from whole reads (task 5.14): the reads of a window (their tiles
        // and every part joined) come before the window computes its parts.
        let whole = read_window * whole_reading;
        let mut block = (window * per_block).max(whole);
        // A stream longer than its window: while a later window (`later` blocks) is
        // computed, the consumer holds a block and the pool keeps the buffers of the
        // blocks before (the layers the stream drops and the blocks the consumer gave
        // back): at most `(window + 1) x entries` buffers (task 5.2's pool), and no more
        // than the blocks before allocated (task 5.10).
        if n_blocks > window {
            let later = window.min(n_blocks - window);
            let (held, held_layers) = self.held_blocks(&schemas);
            // The buffers the stream allocates: a window's blocks every buffer they hold
            // at once. Later blocks take theirs from the pool, their reads too (task
            // 5.18), but not those the consumer holds: the second window allocates
            // that many more, free in the pool for the windows after it. A block holds
            // at most `step_buffers` at once (task 5.16), and never more than every
            // buffer it reads, writes or copies.
            let taken =
                (taken_buffers + rewrite_buffers).min(step_buffers.saturating_sub(scanned_buffers));
            let buffers = scanned_buffers + taken;
            let allocated = window * buffers
                + if n_blocks > 2 * window {
                    held_layers
                } else {
                    0
                };
            // Free are those the consumer does not hold and the later window has not
            // taken (task 5.10), at most the pool's cap: while it reads, only its
            // reads' buffers have left the pool; while it computes, all of them.
            let free_after = |allocated: u128, taking: u128, blocks: u128| {
                allocated
                    .saturating_sub(held_layers + blocks * taking)
                    .min((window + 1) * pool_entries)
                    * largest_layer_block
            };
            let free = |taking: u128| free_after(allocated, taking, later);
            // The pool hands out the buffers given back last: a read may take a larger
            // layer's (a dense `scale` block's), holding its capacity while the step
            // that writes that layer grows another.
            let inflated = |blocks: u128| {
                blocks * scanned_buffers * largest_layer_block.saturating_sub(largest_read_block)
            };
            // Reading, window by window after the first (task 5.21): the second window
            // (`later` blocks) finds only what the first allocated; the windows after
            // it also the buffers the second allocated for the consumer's block. A
            // window holding the stream's last block reads it at its own rows (a short
            // stream's last block may be small), into a pooled buffer only if the pool
            // has one for every read of the window (else it allocates and grows its
            // own); a full window reads full blocks. Each read may hold a larger pooled
            // buffer (`inflated`), so a window of fewer reads is never priced above a
            // full one. Reads cut from whole store blocks (task 5.14) are not per
            // block: their pool is priced as a full window's.
            let reads = |blocks: u128, last: bool, allocated: u128| {
                let taking = if whole > 0 { later } else { blocks };
                let pooled = allocated
                    .saturating_sub(held_layers)
                    .min((window + 1) * pool_entries)
                    >= blocks * scanned_buffers;
                let last_reading = if pooled { last_pooled } else { last_fresh };
                let tiles = if last {
                    (blocks - 1) * scan_reading + last_reading
                } else {
                    blocks * scan_reading
                };
                tiles.max(whole) + free_after(allocated, scanned_buffers, taking) + inflated(taking)
            };
            // Blocks are priced at one size and vary: a buffer taken from the pool for a
            // block above every one it held grows, with spare room (issue #69).
            let spare = allocated * largest_layer_block / u128::from(REUSED_BUFFER_SPARE_DIVISOR);
            let mut reading = reads(later, n_blocks <= 2 * window, window * buffers);
            if n_blocks > 2 * window {
                // A full window without the last block: a fourth window exists.
                if n_blocks > 3 * window {
                    reading = reading.max(reads(window, false, allocated));
                }
                let last_window = n_blocks - (n_blocks.div_ceil(window) - 1) * window;
                reading = reading.max(reads(last_window, true, allocated));
            }
            let computing = later * joined_and_written + free(buffers);
            block = block.max(reading.max(computing + inflated(later)) + held + spare);
        }

        let (passes, passes_saved) = self.store_passes();
        let tables = TableReads::new(nodes);
        let phase = |writers: u128, working: WorkingMemory| CostEstimate {
            passes,
            passes_saved,
            bytes_read: saturate(pass_bytes * u128::from(passes)),
            block_memory: saturate(block.max(opening).max(tables.reading) + working.passing),
            writer_memory: saturate(writers),
            resident_memory: saturate(resident + working.held + tables.held),
            held_memory: saturate(held),
            earlier_memory: 0,
            device: self.device_request(),
        };
        // A sink's writer starts once every node's passes are done (issue #69): the peak
        // is the larger of the two phases, by what a limit bounds.
        let (statistics, output) = (phase(0, working), phase(writers, WorkingMemory::default()));
        if statistics.process_memory() > output.process_memory() {
            statistics
        } else {
            output
        }
    }
}

impl PhysicalPlan {
    /// Passes over the store with every scan reading the store on each (held inputs
    /// read once), and the passes those held inputs save (the module doc).
    fn streamed_store_passes(&self) -> (u32, u32) {
        let nodes = self.optimized().nodes();
        let executions = self.executions();
        let mut statistics_passes = 0_u32;
        let mut passes_saved = 0_u32;
        // Whether a cell step of the stream reads layers: the output's stream runs every
        // cell step the optimizer kept, whatever the output reads. The executor streams the
        // cells' rows without layers otherwise, as for a column taken from an embedding.
        let mut steps_read_layers = false;
        for (index, (node, execution)) in nodes.iter().zip(executions).enumerate() {
            statistics_passes = statistics_passes.saturating_add(execution.statistics_passes());
            passes_saved = passes_saved.saturating_add(execution.passes_saved());
            if matches!(execution.blocks(), Blocks::Cells(_)) && execution.apply_pass() && index > 0
            {
                steps_read_layers |= is_cell_step(node)
                    && (node.reads().iter()).any(|member| matches!(member, Member::Layer(_)));
            }
        }
        let reads_stream = steps_read_layers
            || self.optimized().outputs().iter().any(|output| {
                (output.reads().iter()).any(|member| matches!(member, Member::Layer(_)))
            });
        let streams = executions
            .iter()
            .any(|execution| matches!(execution.blocks(), Blocks::Cells(_)));
        let passes = statistics_passes
            .saturating_sub(passes_saved)
            .saturating_add(u32::from(reads_stream && streams));
        (passes, passes_saved)
    }

    /// Passes over the store with every scan reading it on each pass: what holding the
    /// store would save (task 12.10, `physical_plan.rs`).
    pub(crate) fn streamed_passes(&self) -> u32 {
        self.streamed_store_passes().0
    }

    /// Passes over the store and the passes held inputs and a held store save: a scan
    /// holding the store's layers (task 12.10) reads the store once for all of them.
    fn store_passes(&self) -> (u32, u32) {
        let (passes, saved) = self.streamed_store_passes();
        let holds_store =
            self.optimized()
                .nodes()
                .iter()
                .zip(self.executions())
                .any(|(node, execution)| {
                    execution.holds_input() && matches!(node.operation(), Operation::Scan { .. })
                });
        if holds_store && passes > 1 {
            (1, saved.saturating_add(passes - 1))
        } else {
            (passes, saved)
        }
    }

    /// Bytes the scan at `index` holds when it holds the store's layers (task 12.10):
    /// [`held_input_bytes`] of its layers at its blocks.
    pub(crate) fn held_store_bytes(&self, index: usize) -> u128 {
        let nodes = self.optimized().nodes();
        let Blocks::Cells(cells) = self.executions()[index].blocks() else {
            return 0;
        };
        let Operation::Scan { plan, .. } = nodes[index].operation() else {
            return 0;
        };
        let schema = plan.output_schema();
        let sizes = BlockSizes::new(schema, None, cells);
        held_input_bytes(&nodes[index], schema, &sizes)
    }

    /// Bytes of one block of each output's streamed layers, the block a consumer of
    /// the stream holds while the next window is computed, and its layers.
    fn held_blocks(&self, schemas: &[PlanSchema]) -> (u128, u128) {
        let nodes = self.optimized().nodes();
        let mut bytes = 0;
        let mut layers = 0;
        for output in self.optimized().outputs() {
            let index = output.node();
            let Blocks::Cells(block_cells) = self.executions()[index].blocks() else {
                continue;
            };
            let schema = &schemas[index];
            let input = nodes[index].input().map(|input| &schemas[input]);
            let sizes = BlockSizes::new(schema, input, block_cells)
                .with_density(self.options().densest_block_percent);
            for member in output.reads() {
                if let Member::Layer(name) = member
                    && let Some(layer) = schema.layer(name)
                {
                    bytes += held_block_bytes(&sizes, layer.nnz, layer.dtype);
                    layers += 1;
                }
            }
        }
        (bytes, layers)
    }
}

/// Whether `node` is a cell filter, cell columns, or a cross-cell step that writes cell
/// columns from a layer: a step the output's stream runs on every block, with the layers it
/// reads.
fn is_cell_step(node: &OptimizedNode) -> bool {
    match node.operation() {
        Operation::Node(plan) => match plan.as_ref() {
            Plan::Filter(filter) => matches!(filter.params().predicate(), Predicate::Cells(_)),
            Plan::WithColumns(columns) => matches!(columns.params().columns(), Columns::Cells(_)),
            Plan::CrossCell(cross_cell) => matches!(
                cross_cell.params().op(),
                CrossCellOp::ScoreGenes { .. }
                    | CrossCellOp::ScoreGeneSets { .. }
                    | CrossCellOp::AnnotateCellTypes { .. }
                    | CrossCellOp::TransferLabels { .. }
                    | CrossCellOp::RemoveAmbient { .. }
            ),
            _ => false,
        },
        _ => false,
    }
}

/// Bytes of the layers a block carries.
fn carried_bytes(carried: &[(String, u64, LayerDtype, u128)]) -> u128 {
    carried.iter().map(|(.., bytes)| bytes).sum()
}

/// For each node of `plan`, the layers a later node or an output reads: the layers a
/// block keeps after that node's step (cytoplex-exec's `kept_layers`, task 5.16).
fn layers_read_later(plan: &crate::optimized_plan::OptimizedPlan) -> Vec<BTreeSet<String>> {
    let layers = |members: &crate::members::Members| -> Vec<String> {
        members
            .iter()
            .filter_map(|member| match member {
                Member::Layer(name) => Some(name.clone()),
                _ => None,
            })
            .collect()
    };
    let mut later: BTreeSet<String> = plan
        .outputs()
        .iter()
        .flat_map(|output| layers(output.reads()))
        .collect();
    let mut read_later = vec![BTreeSet::new(); plan.nodes().len()];
    for (index, node) in plan.nodes().iter().enumerate().rev() {
        read_later[index] = later.clone();
        later.extend(layers(&node.reads()));
    }
    read_later
}

/// Whether a streamed node rewrites each block's rows (a cell filter, `take_cells`) or
/// features (a feature filter, `select_features`) into new buffers (cytoplex-exec's
/// `keep_rows`,
/// `FeatureSelection`).
fn rewrites_blocks(node: &OptimizedNode) -> bool {
    match node.operation() {
        Operation::Node(plan) => matches!(
            plan.as_ref(),
            Plan::Filter(_) | Plan::TakeCells(_) | Plan::SampleCells(_) | Plan::SelectFeatures(_)
        ),
        _ => false,
    }
}

/// Whether a streamed node is one of the executor's cell steps (a cell filter,
/// `take_cells`, `with_cells`) or feature selections (a feature filter, `select_features`):
/// an operator of the stream, for which the block pool keeps one more block's buffers
/// (cytoplex-exec's `BlockStream::start`), like a node writing layers.
fn is_cell_or_feature_step(node: &OptimizedNode) -> bool {
    match node.operation() {
        Operation::Node(plan) => match plan.as_ref() {
            Plan::Filter(_)
            | Plan::TakeCells(_)
            | Plan::SampleCells(_)
            | Plan::SelectFeatures(_) => true,
            Plan::WithColumns(node) => matches!(node.params().columns(), Columns::Cells(_)),
            Plan::JoinTable(node) => node.params().axis() == Axis::Cells,
            _ => false,
        },
        _ => false,
    }
}

/// Bytes of one joined or mapped block of a layer with `nnz` entries: `indices`, values
/// and the `u64` row pointer.
fn held_block_bytes(sizes: &BlockSizes, nnz: u64, dtype: LayerDtype) -> u128 {
    sizes.entries(nnz) * (4 + layer_value_bytes(dtype)) + (sizes.rows + 1) * 8
}

/// What a node holding its input keeps (task 5.12): its input layer's entries at its
/// input (`input`), each cell's `indptr` entry and table position, and
/// [`HELD_BLOCK_BYTES`] per block (module doc).
fn held_input_bytes(node: &OptimizedNode, input: &PlanSchema, sizes: &BlockSizes) -> u128 {
    let plan = match node.operation() {
        // The held store (task 12.10): every scanned layer's entries and row pointers,
        // its blocks' bookkeeping, and each cell's table position once.
        Operation::Scan { plan, reads } => {
            let store = plan.root().schema();
            return scanned_layers(&store.layers, reads)
                .map(|layer| {
                    u128::from(layer.nnz) * (4 + layer_value_bytes(layer.dtype))
                        + sizes.n_cells * 8
                        + sizes.n_blocks * u128::from(HELD_BLOCK_BYTES)
                })
                .sum::<u128>()
                + sizes.n_cells * 8;
        }
        Operation::Node(plan) => plan,
        Operation::Fused { .. } => return 0,
    };
    let Plan::CrossCell(cross_cell) = plan.as_ref() else {
        return 0;
    };
    let layer = match cross_cell.params().op() {
        CrossCellOp::Scale { layer, .. }
        | CrossCellOp::NormalizePearsonResiduals { layer, .. }
        | CrossCellOp::RegressOut { layer, .. }
        | CrossCellOp::HighlyVariableGenes { layer, .. }
        | CrossCellOp::Pca { layer, .. }
        | CrossCellOp::Lsi { layer, .. }
        | CrossCellOp::Tfidf { layer, .. }
        | CrossCellOp::NormalizeClr { layer, .. }
        | CrossCellOp::NormalizeDsb { layer, .. }
        | CrossCellOp::DownsampleCounts { layer, .. }
        | CrossCellOp::Scrublet { layer, .. }
        | CrossCellOp::ScoreGenes { layer, .. }
        | CrossCellOp::RemoveAmbient { layer, .. }
        | CrossCellOp::ScoreGeneSets { layer, .. }
        | CrossCellOp::AnnotateCellTypes { layer, .. }
        | CrossCellOp::TransferLabels { layer, .. } => layer,
        // Never held: the moments are dense, and one pass gathers what they are taken from.
        CrossCellOp::VelocityMoments { .. } | CrossCellOp::Velocity { .. } => return 0,
    };
    let Some(layer) = input.layer(layer) else {
        return 0;
    };
    u128::from(layer.nnz) * (4 + layer_value_bytes(layer.dtype))
        + sizes.n_cells * 16
        + sizes.n_blocks * u128::from(HELD_BLOCK_BYTES)
}

/// The layers `node` writes in its pass, with their output schemas.
fn written_layers(node: &OptimizedNode, schema: &PlanSchema) -> Vec<LayerSchema> {
    node.writes()
        .into_iter()
        .filter_map(|member| match member {
            Member::Layer(name) => schema.layer(&name).cloned(),
            _ => None,
        })
        .collect()
}

impl Plan {
    /// This plan's [`CostEstimate`] on the CPU, for a terminal that reads all of its
    /// output ([`Plan::physical`] with the default options). Reads nothing.
    pub fn estimate(self: &std::sync::Arc<Self>) -> CostEstimate {
        self.physical(crate::physical_plan::PhysicalOptions::default())
            .estimate()
    }
}

/// The output schema of each optimized node: the logical node's, or for a fused pass
/// its input's with the maps' layers (`float32`, the input layer's `nnz`).
fn node_schemas(nodes: &[OptimizedNode]) -> Vec<PlanSchema> {
    let mut schemas: Vec<PlanSchema> = Vec::with_capacity(nodes.len());
    for node in nodes {
        let schema = match (node.operation(), node.input()) {
            (Operation::Scan { plan, .. } | Operation::Node(plan), _) => {
                plan.output_schema().clone()
            }
            (Operation::Fused { maps, .. }, Some(input)) => {
                let mut schema = schemas[input].clone();
                for map in maps {
                    let member = SparseMember::Layer(map.layer().to_owned());
                    let nnz = schema.layer(map.layer()).map_or(0, |layer| layer.nnz);
                    let exact = schema.nnz_is_exact(&member);
                    let layer = LayerSchema {
                        name: map.output_layer().to_owned(),
                        dtype: LayerDtype::Float32,
                        nnz,
                    };
                    schema = schema.with_layer(layer, exact);
                }
                schema
            }
            // Only a scan has no input (the arena's invariant, as `Plan::root`).
            (Operation::Fused { .. }, None) => unreachable!("fused node without input"),
        };
        schemas.push(schema);
    }
    schemas
}

/// The store layers a scan reads, in schema order.
fn scanned_layers<'a>(
    layers: &'a [LayerSchema],
    reads: &'a crate::members::Members,
) -> impl Iterator<Item = &'a LayerSchema> {
    layers
        .iter()
        .filter(|layer| reads.contains(&Member::Layer(layer.name.clone())))
}

/// The block geometry of a streamed node, from its input's bounds (its own for a
/// scan), the store's tiling and the cells per streamed block.
pub(crate) struct BlockSizes {
    /// Cells, an upper bound.
    n_cells: u128,
    /// The store's cell block size `C`.
    cell_block_size: u128,
    /// The store's feature blocks.
    n_feature_blocks: u128,
    /// The store's cell blocks.
    n_cell_blocks: u128,
    /// Blocks of the stream: each cell block split into blocks of `block_cells` (an
    /// upper bound, task 5.5).
    n_blocks: u128,
    /// Rows of a full block: `min(block_cells, n_cells)`.
    rows: u128,
    /// Entries of the densest block, in percent of the mean
    /// ([`crate::PhysicalOptions::densest_block_percent`]).
    density: u128,
}

impl BlockSizes {
    /// `block_cells` is the execution's block size: the store's `C`, or fewer cells
    /// when the plan splits its blocks (task 5.5).
    fn new(schema: &PlanSchema, input: Option<&PlanSchema>, block_cells: u64) -> Self {
        Self::of(input.unwrap_or(schema).atlas(), block_cells)
    }

    /// The blocks of a store of `sizes`, `block_cells` cells each.
    pub(crate) fn of(sizes: &AtlasSchema, block_cells: u64) -> Self {
        let n_cells = u128::from(sizes.n_cells);
        let cell_block_size = u128::from(sizes.tiling.cell_block_size.max(1));
        let block_cells = u128::from(block_cells.max(1)).min(cell_block_size);
        let feature_block_size = u128::from(sizes.tiling.feature_block_size.max(1));
        let n_features = u128::from(sizes.n_features);
        let n_cell_blocks = n_cells.div_ceil(cell_block_size);
        Self {
            n_cells,
            cell_block_size,
            n_feature_blocks: n_features.div_ceil(feature_block_size),
            n_cell_blocks,
            n_blocks: n_cell_blocks * cell_block_size.min(n_cells).div_ceil(block_cells),
            rows: block_cells.min(n_cells),
            density: 100,
        }
    }

    /// The store's cell blocks.
    pub(crate) fn n_cell_blocks(&self) -> u128 {
        self.n_cell_blocks
    }

    /// These blocks at `percent` of the mean density (at least the mean).
    pub(crate) fn with_density(self, percent: u64) -> Self {
        Self {
            density: u128::from(percent.max(100)),
            ..self
        }
    }

    /// Entries of a full block of a matrix with `nnz` entries: the densest one's.
    pub(crate) fn entries(&self, nnz: u64) -> u128 {
        self.entries_of(nnz, self.rows)
    }

    /// Entries of the densest `rows` cells next to each other.
    fn entries_of(&self, nnz: u64, rows: u128) -> u128 {
        let nnz = u128::from(nnz);
        if self.n_cells == 0 {
            return 0;
        }
        (nnz * rows)
            .div_ceil(self.n_cells)
            .saturating_mul(self.density)
            .div_ceil(100)
            .min(nnz)
    }

    /// The stream's last block (task 5.21): the rows the last store cell block leaves
    /// for its last part, at most a full block's.
    fn last_block(&self) -> Self {
        let last_cells = self.n_cells - (self.n_cell_blocks.max(1) - 1) * self.cell_block_size;
        let rows = match self.rows {
            0 => 0,
            rows => (last_cells.max(1) - 1) % rows + 1,
        };
        Self { rows, ..*self }
    }

    /// Bytes of one tile's `indptr`.
    fn tile_indptr_bytes(&self) -> u128 {
        (self.cell_block_size + 1) * 4
    }
}

/// One layer as the scan reads it (the reader's allocations, see the module doc).
pub(crate) struct ScanLayer {
    entries: u128,
    nnz: u128,
    value_bytes: u128,
    rows: u128,
    n_feature_blocks: u128,
    n_tiles: u128,
    /// Blocks of the stream: each reads every tile's `indptr` of its cell block.
    n_blocks: u128,
    tile_indptr_bytes: u128,
}

impl ScanLayer {
    pub(crate) fn new(sizes: &BlockSizes, layer: &LayerSchema) -> Self {
        Self {
            entries: sizes.entries(layer.nnz),
            nnz: u128::from(layer.nnz),
            value_bytes: layer_value_bytes(layer.dtype),
            rows: sizes.rows,
            n_feature_blocks: sizes.n_feature_blocks,
            n_tiles: sizes.n_cell_blocks * sizes.n_feature_blocks,
            n_blocks: sizes.n_blocks,
            tile_indptr_bytes: sizes.tile_indptr_bytes(),
        }
    }

    /// Bytes per block in flight: the larger of reading and joining its tiles.
    pub(crate) fn block_bytes(&self) -> u128 {
        if self.nnz == 0 {
            return 0;
        }
        let tiles =
            self.n_feature_blocks * self.tile_indptr_bytes + self.entries * (4 + self.value_bytes);
        // Every tile of the block may be decoding at once (one per thread), each holding
        // one decoded inner chunk of `indices` and one of `data`.
        let reading = tiles + self.n_feature_blocks * 2 * u128::from(ASSUMED_NNZ_CHUNK_SIZE) * 4;
        // Row positions (`u32`), the joined `indptr` (`u64`), then `indices` and `data`,
        // allocated once at their size (issue #69).
        let joining =
            tiles + self.rows * 4 + (self.rows + 1) * 8 + self.entries * (4 + self.value_bytes);
        reading.max(joining)
    }

    /// Bytes per block in flight of a later block, whose reads join into pooled
    /// buffers (task 5.18) of a full block's `capacity` entries (task 5.21): the larger
    /// of reading its tiles and joining them, with no buffer growing.
    fn pooled_block_bytes(&self, capacity: u128) -> u128 {
        if self.nnz == 0 {
            return 0;
        }
        let tiles =
            self.n_feature_blocks * self.tile_indptr_bytes + self.entries * (4 + self.value_bytes);
        let reading = tiles + self.n_feature_blocks * 2 * u128::from(ASSUMED_NNZ_CHUNK_SIZE) * 4;
        let joining = tiles
            + self.rows * 4
            + (self.rows + 1) * 8
            + capacity.max(self.entries) * (4 + self.value_bytes);
        reading.max(joining)
    }

    /// Decoded bytes one pass reads.
    fn pass_bytes(&self) -> u128 {
        let entries = self.nnz * (4 + self.value_bytes);
        let indptr = if self.nnz == 0 {
            0
        } else {
            self.n_blocks * self.n_feature_blocks * self.tile_indptr_bytes
        };
        entries + indptr + self.tile_offsets_bytes()
    }

    /// Bytes of its `tile_offsets`, held while it is read.
    pub(crate) fn tile_offsets_bytes(&self) -> u128 {
        (self.n_tiles + 1) * 8
    }
}

/// A non-scan streamed node's bytes per block in flight (layers it writes in its
/// pass) and what its writer holds whatever the blocks (a sink's buffers). A sink writes
/// the members in `reads`, those the plan's outputs read of it (task 5.19).
fn written_block_bytes(
    node: &OptimizedNode,
    schema: &PlanSchema,
    input: Option<&PlanSchema>,
    sizes: &BlockSizes,
    reads: &[&Members],
) -> (u128, u128) {
    let output_block = |nnz: u64| sizes.entries(nnz) * 8 + (sizes.rows + 1) * 8;
    let mut per_block = 0;
    for member in node.writes() {
        if let Member::Layer(name) = member
            && let Some(layer) = schema.layer(&name)
        {
            per_block += output_block(layer.nnz);
        }
    }
    let mut writer = 0;
    if let Operation::Node(plan) = node.operation()
        && let Plan::Sink(sink) = plan.as_ref()
    {
        let atlas = input.unwrap_or(schema).atlas();
        let written = |member: Member| reads.iter().any(|reads| reads.contains(&member));
        writer += written_members_bytes(atlas, &written);
        let layers = atlas.layers.iter();
        let layers = layers.filter(|layer| written(Member::Layer(layer.name.clone())));
        if matches!(sink.params(), Sink::H5ad { .. }) {
            writer += u128::from(HDF5_LIBRARY_BYTES)
                + table_bytes(&schema.atlas().cells, schema.atlas().n_cells).0
                + table_bytes(&schema.atlas().features, schema.atlas().n_features).0;
        }
        for layer in layers {
            match sink.params() {
                Sink::Zarr { .. } => writer += zarr_writer_bytes(layer, sizes),
                Sink::H5ad { .. } => {
                    per_block += sizes.entries(layer.nnz) * 8;
                    writer += 3 * u128::from(H5AD_CHUNK_BYTES);
                    if layer.nnz > u64::from(i32::MAX.unsigned_abs()) {
                        writer += zarr_writer_bytes(layer, sizes);
                    }
                }
            }
        }
    }
    (per_block, writer)
}

/// What a sink holds for the embeddings and graphs it writes, after its stream: each one
/// as read and the rows of it the output keeps, until the file is complete, and the
/// largest once more while it is decoded or converted.
fn written_members_bytes(atlas: &AtlasSchema, written: &dyn Fn(Member) -> bool) -> u128 {
    let embeddings = atlas
        .embeddings
        .iter()
        .filter(|embedding| written(Member::Embedding(embedding.name.clone())))
        .map(|embedding| embedding_bytes(atlas, embedding));
    let graphs = atlas
        .graphs
        .iter()
        .filter(|graph| written(Member::Graph(graph.name.clone())))
        .map(|graph| graph_bytes(atlas, graph));
    let (sum, largest) = embeddings
        .chain(graphs)
        .fold((0_u128, 0_u128), |(sum, largest), bytes| {
            (sum.saturating_add(bytes), largest.max(bytes))
        });
    sum.saturating_mul(2)
        .saturating_add(largest)
        .saturating_add(image_copy_bytes(atlas))
}

/// What a sink holds of the tissue images it copies: of the largest, a chunk as read, as cut
/// and as written, and of a file as many rows as a chunk has. Pixels are never held whole.
fn image_copy_bytes(atlas: &AtlasSchema) -> u128 {
    const SIDE: u64 = 512;
    let images = atlas.images.iter().flat_map(|library| &library.images);
    images
        .map(|image| {
            let rows = image.bytes() / image.shape[0].max(1) * SIDE.min(image.shape[0]);
            let chunk = rows / image.shape[1].max(1) * SIDE.min(image.shape[1]);
            u128::from(rows) + 3 * u128::from(chunk)
        })
        .max()
        .unwrap_or(0)
}

/// Bytes of `embedding`'s values, at `atlas`'s bounds.
pub(crate) fn embedding_bytes(atlas: &AtlasSchema, embedding: &EmbeddingSchema) -> u128 {
    (axis_rows(atlas, embedding.axis) * u128::from(embedding.width))
        .saturating_mul(float_bytes(embedding.dtype))
}

/// Bytes of `graph`'s `indices`, weights and `indptr`, at `atlas`'s bounds.
pub(crate) fn graph_bytes(atlas: &AtlasSchema, graph: &GraphSchema) -> u128 {
    u128::from(graph.nnz) * (4 + float_bytes(graph.dtype)) + (axis_rows(atlas, graph.axis) + 1) * 8
}

fn axis_rows(atlas: &AtlasSchema, axis: Axis) -> u128 {
    u128::from(match axis {
        Axis::Cells => atlas.n_cells,
        Axis::Features => atlas.n_features,
    })
}

/// What the store writer holds for `layer` (cytoplex-store's `layer_stream.rs`, the module
/// doc's `zarr` row).
pub(crate) fn zarr_writer_bytes(layer: &LayerSchema, sizes: &BlockSizes) -> u128 {
    let value_bytes = layer_value_bytes(layer.dtype);
    let nnz = u128::from(layer.nnz);
    let gathered = sizes.entries_of(layer.nnz, sizes.cell_block_size.min(sizes.n_cells));
    let shard = u128::from(ASSUMED_NNZ_SHARD_SIZE);
    gathered * (4 + value_bytes)
        + (sizes.cell_block_size + 1) * 8
        + shard * (4 + value_bytes)
        + shard.min(nnz) * (6 + value_bytes)
        + 2 * sizes.n_feature_blocks.max(1) * sizes.tile_indptr_bytes()
        + (sizes.n_cell_blocks * sizes.n_feature_blocks + 1) * 8
}

/// Bytes a node holds whatever the block size: the non-layer members it writes and
/// its statistics.
fn node_resident(node: &OptimizedNode, schema: &PlanSchema, input: Option<&PlanSchema>) -> u128 {
    if matches!(node.operation(), Operation::Scan { .. }) {
        // A scan's tables are counted where a step reads them (`estimate_tables.rs`);
        // its layers stream.
        return 0;
    }
    let atlas = schema.atlas();
    let n_cells = u128::from(atlas.n_cells);
    let n_features = u128::from(atlas.n_features);
    let mut bytes = 0;
    for member in node.writes() {
        bytes += match member {
            Member::Layer(_) => 0,
            Member::CellColumn(name) => schema
                .column(Axis::Cells, &name)
                .map_or(0, |column| n_cells * column_value_bytes(&column.dtype)),
            Member::FeatureColumn(name) => schema
                .column(Axis::Features, &name)
                .map_or(0, |column| n_features * column_value_bytes(&column.dtype)),
            Member::Embedding(name) => schema
                .embedding(&name)
                .map_or(0, |embedding| embedding_bytes(atlas, embedding)),
            Member::Graph(name) => schema
                .graph(&name)
                .map_or(0, |graph| graph_bytes(atlas, graph)),
        };
    }
    bytes.saturating_add(statistics_bytes(node, input.unwrap_or(schema)))
}

/// The number of layers the per-feature QC metrics of the feature step `plan` read (task
/// 6.13); 0 for any other node.
fn feature_qc_layers(plan: &Plan) -> u128 {
    let roots: Vec<&ExprNode> = match plan {
        Plan::Filter(filter) => match filter.params().predicate() {
            Predicate::Features(predicate) => vec![predicate.node()],
            Predicate::Cells(_) => Vec::new(),
        },
        Plan::WithColumns(with_columns) => match with_columns.params().columns() {
            Columns::Features(columns) => columns.iter().map(|(_, expr)| &**expr.node()).collect(),
            Columns::Cells(_) => Vec::new(),
        },
        _ => Vec::new(),
    };
    let mut layers: Vec<Option<String>> = Vec::new();
    for root in roots {
        for_each_leaf(root, &mut |source| {
            if let Source::FeatureQc { layer, .. } = source
                && !layers.contains(layer)
            {
                layers.push(layer.clone());
            }
        });
    }
    layers.len() as u128
}

/// What an outlier flag's pass keeps per cell (task 6.22): the value (`f64`), its
/// group's index (`u32`) and the value again while its group's median is taken.
const OUTLIER_CELL_BYTES: u128 = 20;

/// What `sample` holds per cell that reaches it (issue #86): its position (`u64`) and its
/// group's number (`u32`) in vectors that grow by doubling, both beside its random key (24
/// bytes), and the positions kept, copied once.
const SAMPLE_CELL_BYTES: u128 = 72;
/// Beside it with groups: the group's name in a hash map, if every cell is a group (a table
/// that grows by doubling, at most 7/8 full, and the text).
const SAMPLE_LABEL_BYTES: u128 = 128;
/// What `downsample_counts` to a total holds per cell: its position and its counts (`u64`
/// each, in vectors that grow by doubling and are joined pairwise), then what it keeps.
const DOWNSAMPLE_CELL_BYTES: u128 = 72;

/// The outlier flags of a cell step (task 6.22): one gathered value per cell each.
fn outlier_leaves(plan: &Plan) -> u128 {
    let roots: Vec<&ExprNode> = match plan {
        Plan::Filter(filter) => match filter.params().predicate() {
            Predicate::Cells(predicate) => vec![predicate.node()],
            Predicate::Features(_) => Vec::new(),
        },
        Plan::WithColumns(with_columns) => match with_columns.params().columns() {
            Columns::Cells(columns) => columns.iter().map(|(_, expr)| &**expr.node()).collect(),
            Columns::Features(_) => Vec::new(),
        },
        _ => Vec::new(),
    };
    let mut count = 0_u128;
    for root in roots {
        for_each_leaf(root, &mut |source| {
            count += u128::from(matches!(source, Source::Outlier(_)));
        });
    }
    count
}

/// The leaves a statistics pass of a per-feature node holds at once (task 5.6,
/// cytoplex-exec's `reduction.rs`): one per block in flight and the reduction tree's
/// subtrees (at most `log2(n_blocks) + 1`), each a sum and a sum of squares per feature
/// (a feature step's QC metrics: detected cells and a sum per feature and layer).
fn reduction_bytes(node: &OptimizedNode, input: &PlanSchema, window: u128, n_blocks: u128) -> u128 {
    let n_features = u128::from(input.atlas().n_features);
    let per_leaf = match node.operation() {
        Operation::Node(plan) => match plan.as_ref() {
            Plan::CrossCell(cross_cell) => match cross_cell.params().op() {
                // The sums, and the row of residuals they are taken from (issue #40).
                CrossCellOp::HighlyVariableGenes {
                    flavor: HvgFlavor::PearsonResiduals,
                    ..
                } => n_features * 24,
                CrossCellOp::Scale { .. }
                | CrossCellOp::NormalizePearsonResiduals { .. }
                | CrossCellOp::Tfidf { .. }
                | CrossCellOp::HighlyVariableGenes { .. } => n_features * 16,
                CrossCellOp::NormalizeClr { per, .. } => match per {
                    ClrPer::Cell => 0,
                    ClrPer::Feature => n_features * 16,
                },
                CrossCellOp::NormalizeDsb { params, .. } => dsb_sums_bytes(params, input),
                // A feature's sums, in the pass and in its result (issue #87).
                CrossCellOp::RegressOut { regressors, .. } => {
                    n_features * 8 * u128::from(regressors.sums_per_feature(input))
                }
                // Counted in `pca_working_memory`.
                CrossCellOp::Pca { .. } | CrossCellOp::Lsi { .. } => 0,
                // Its leaves hold the gathered rows, counted in `statistics_bytes`.
                CrossCellOp::Scrublet { .. } => 0,
                // Its leaves hold the projected rows, counted in `statistics_bytes`.
                CrossCellOp::TransferLabels { .. } => 0,
                // A few votes per cluster, whose number only the run knows (issue #38).
                CrossCellOp::AnnotateCellTypes { .. } => 0,
                // Two sums and a number of cells per feature and cluster (issue #39).
                CrossCellOp::RemoveAmbient { params, .. } => {
                    n_features * 20 * ambient_clusters(params, input)
                }
                // A sum and a flag per feature (issue #37).
                CrossCellOp::ScoreGenes { .. } | CrossCellOp::ScoreGeneSets { .. } => {
                    n_features * 16
                }
                // Its leaves hold the gathered rows, counted in `statistics_bytes`.
                CrossCellOp::VelocityMoments { .. } => 0,
                // Its sums and maxima per feature, or the values above the percentile of a
                // store cell block's cells (those joined are in `statistics_bytes`).
                CrossCellOp::Velocity { params } => {
                    let block = u128::from(input.atlas().tiling.cell_block_size);
                    n_features * (48 + 4 * (2 * above_percentile(params, input)).min(block))
                }
                // Its leaves hold a total per cell, counted in `statistics_bytes`.
                CrossCellOp::DownsampleCounts { .. } => 0,
            },
            // A feature step's per-feature QC metrics (task 6.13): detected cells and a sum
            // per feature, for each layer read.
            _ => n_features * 16 * feature_qc_layers(plan),
        },
        _ => 0,
    };
    per_leaf * (window + reduction_subtrees(n_blocks))
}

/// What the copies a sink makes to record a plan take per number the plan holds.
const RECORDED_VALUE: u128 = 270;

/// What a join (issue #21) adds to the process on top of the frame its plan holds: the
/// row of each cell or feature (`u32`) and a lookup from ID to row, the columns as Polars
/// series, and the copies a sink makes to record the plan (as steps, as JSON text and as
/// parsed JSON, whose vectors grow by doubling; measured on a million IDs).
fn join_bytes(join: &JoinTable, n_cells: u128, n_features: u128) -> u128 {
    const LOOKUP: u128 = 64;
    const RECORDED_ID: u128 = 260;
    let text = |values: &[String]| values.iter().map(|value| value.len() as u128).sum::<u128>();
    let rows = join.ids().len() as u128;
    let axis = match join.axis() {
        Axis::Cells => n_cells,
        Axis::Features => n_features,
    };
    let columns: u128 = join
        .columns()
        .iter()
        .map(|column| {
            let categories = match &column.values {
                JoinedValues::Enum { categories, .. } => {
                    categories.len() as u128 * (u128::from(ASSUMED_CATEGORY_BYTES) + RECORDED_ID)
                        + 4 * text(categories)
                }
                _ => 0,
            };
            rows * (column_value_bytes(&column.dtype) + RECORDED_VALUE) + categories
        })
        .sum();
    axis * 4 + rows * (LOOKUP + RECORDED_ID) + 4 * text(join.ids()) + columns
}

/// What `normalize_dsb` holds per cell: its position and its background (8 bytes each, in
/// vectors that grow by doubling and are joined pairwise).
const DSB_CELL_BYTES: u128 = 72;

/// The sums of a `normalize_dsb` pass (issue #61): per feature its sum and its product with
/// each isotype control and the cells' background; none without `denoise`.
fn dsb_sums_bytes(params: &Dsb, input: &PlanSchema) -> u128 {
    if !params.denoise {
        return 0;
    }
    let products = params.isotype_controls.len() as u128 + 2;
    u128::from(input.atlas().n_features) * 8 * products
}

/// What `normalize_dsb` keeps (issue #61): the background and its IDs, with the copies a
/// sink makes to record the plan (as `join_bytes`), the sums, and each cell's background.
fn dsb_bytes(params: &Dsb, input: &PlanSchema) -> u128 {
    let background = params.feature_ids.len() as u128
        * (2 * (16 + RECORDED_VALUE) + 2 * u128::from(ASSUMED_STRING_BYTES));
    let cells = if params.denoise {
        u128::from(input.atlas().n_cells) * DSB_CELL_BYTES
    } else {
        0
    };
    background + dsb_sums_bytes(params, input) + cells
}

/// Clusters assumed for a column whose number of values the plan does not know (issue #39).
const ASSUMED_CLUSTERS: u128 = 30;

/// The clusters `remove_ambient` sums over: the categories of its column, if it has them.
fn ambient_clusters(params: &AmbientRna, input: &PlanSchema) -> u128 {
    match input.column(Axis::Cells, &params.clusters) {
        Some(column) => match column.dtype {
            ColumnDtype::Enum {
                n_categories: Some(n_categories),
                ..
            } => u128::from(n_categories).max(1),
            _ => ASSUMED_CLUSTERS,
        },
        None => ASSUMED_CLUSTERS,
    }
}

/// What `remove_ambient` keeps (issue #39): the profile and its IDs; per feature and
/// cluster the sums, the soup and the share (6 values of 8 bytes); and, to estimate the
/// contamination, a rank per cell for each of up to 100 markers, twice while it grows.
fn ambient_bytes(params: &AmbientRna, input: &PlanSchema) -> u128 {
    let n_features = u128::from(input.atlas().n_features);
    let ranks = if params.contamination.is_none() {
        u128::from(input.atlas().n_cells) * 800
    } else {
        0
    };
    n_features * (48 * ambient_clusters(params, input) + 64 + u128::from(ASSUMED_STRING_BYTES))
        + ranks
}

/// What `velocity_moments` holds (issue #90): the stored values of its two layers (a
/// position and a value each), each cell's position and row pointers, and the neighbours of
/// each cell, beside the graph as read and between the cells that reach the step.
fn moments_bytes(params: &VelocityMoments, input: &PlanSchema) -> u128 {
    let atlas = input.atlas();
    let layers: u128 = [&params.spliced, &params.unspliced]
        .into_iter()
        .filter_map(|name| input.layer(name))
        .map(|layer| u128::from(layer.nnz) * (4 + layer_value_bytes(layer.dtype)))
        .sum();
    let graph = (input.graph(&params.graph)).map_or(0, |graph| {
        2 * graph_bytes(atlas, graph) + u128::from(graph.nnz) * 4
    });
    layers + graph + u128::from(atlas.n_cells) * 64
}

/// The most cells from the percentile of a `velocity` up, by its feature's moments.
fn above_percentile(params: &Velocity, input: &PlanSchema) -> u128 {
    let n_cells = u128::from(input.atlas().n_cells);
    let above = n_cells as f64 * (1.0 - params.percentile / 100.0);
    (above.ceil() as u128 + 2).min(n_cells)
}

/// What `velocity` keeps (issue #90): its features' sums, and while its second pass runs the
/// values from the percentile up (`float32`). The subtrees of the reduction hold at most as
/// many each, and together at most the cells; a vector may have twice the room it needs.
/// With 1 cell in 20 above, 5 subtrees are full and the smaller ones add up to less than
/// one more.
fn velocity_bytes(params: &Velocity, input: &PlanSchema) -> u128 {
    let n_cells = u128::from(input.atlas().n_cells);
    let held = (6 * above_percentile(params, input)).min(n_cells);
    u128::from(input.atlas().n_features) * (128 + 2 * 4 * held)
}

/// What `transfer_labels` keeps (issue #88): of the reference, its embedding (as stored and
/// two `float32` copies), its labels, its loadings (as stored and as `float64`), its IDs and
/// up to 4 cell blocks of its layer; per cell, its projected row (three times while the
/// rows are gathered and copied), its `n_neighbors` neighbours and its votes; what the search
/// keeps of the cells it compares at once; and the copies a sink makes to record the plan (as
/// `join_bytes`).
fn transfer_bytes(params: &TransferLabels, input: &PlanSchema) -> u128 {
    const RECORDED_ID: u128 = 260;
    const BLOCKS: u128 = 4;
    // 128 cells a task, on 32 threads.
    const SEARCHED_AT_ONCE: u128 = 128 * 32;
    let reference = &params.reference;
    let (n_cells, n_features) = (
        u128::from(input.atlas().n_cells),
        u128::from(input.atlas().n_features),
    );
    let width = u128::from(reference.width);
    let string = u128::from(ASSUMED_STRING_BYTES);
    let of_reference = u128::from(reference.n_cells) * (16 * width + 32)
        + u128::from(reference.n_features) * (24 * width + 96 + 2 * string)
        + BLOCKS * u128::from(reference.largest_block) * 8;
    let recorded = reference.features.len() as u128 * (RECORDED_ID + 4 * string);
    let k = u128::from(params.n_neighbors);
    // Its smallest keys, and up to twice 4,096 candidates before it gives up the filter.
    let searched = n_cells.min(SEARCHED_AT_ONCE) * (4 * k + 32 * k.min(4096));
    of_reference
        + recorded
        + n_features * (8 * width + 16 + string)
        + n_cells * (12 * width + 96 + 4 * k)
        + searched
}

/// The state a cross-cell node keeps from its statistics passes, over its input.
fn statistics_bytes(node: &OptimizedNode, input: &PlanSchema) -> u128 {
    let n_cells = u128::from(input.atlas().n_cells);
    let n_features = u128::from(input.atlas().n_features);
    match node.operation() {
        Operation::Scan { .. } => 0,
        Operation::Fused { maps, .. } => match maps.first() {
            Some(map) if map.cell_scope() == CellScope::CrossCell => n_cells * 8,
            _ => 0,
        },
        Operation::Node(plan) => match plan.as_ref() {
            Plan::MapElementwise(map) => match map.params().op() {
                ElementwiseOp::NormalizeTotal { .. }
                    if plan.cell_scope() == CellScope::CrossCell =>
                {
                    n_cells * 8
                }
                _ => 0,
            },
            Plan::Filter(filter) => match filter.params().predicate() {
                Predicate::Features(_) if plan.cell_scope() == CellScope::CrossCell => {
                    n_features * (8 + 16 * feature_qc_layers(plan))
                }
                Predicate::Cells(_) => n_cells * OUTLIER_CELL_BYTES * outlier_leaves(plan),
                Predicate::Features(_) => 0,
            },
            Plan::SampleCells(sample) => {
                let label = match sample.params().by() {
                    Some(_) => SAMPLE_LABEL_BYTES,
                    None => 0,
                };
                n_cells * (SAMPLE_CELL_BYTES + label)
            }
            Plan::JoinTable(join) => join_bytes(join.params(), n_cells, n_features),
            Plan::WithColumns(_) => {
                n_features * 16 * feature_qc_layers(plan)
                    + n_cells * OUTLIER_CELL_BYTES * outlier_leaves(plan)
            }
            Plan::CrossCell(cross_cell) => match cross_cell.params().op() {
                CrossCellOp::Scale { .. }
                | CrossCellOp::NormalizePearsonResiduals { .. }
                | CrossCellOp::Tfidf { .. }
                | CrossCellOp::HighlyVariableGenes { .. } => n_features * 16,
                CrossCellOp::NormalizeClr { per, .. } => match per {
                    ClrPer::Cell => 0,
                    ClrPer::Feature => n_features * 16,
                },
                // A feature's sums, in the pass and in its result (issue #87).
                CrossCellOp::RegressOut { regressors, .. } => {
                    n_features * 8 * u128::from(regressors.sums_per_feature(input))
                }
                // Counted in `pca_working_memory`.
                CrossCellOp::Pca { .. } | CrossCellOp::Lsi { .. } => 0,
                CrossCellOp::Scrublet { layer, params } => scrublet_bytes(layer, params, input),
                // The model by feature and the feature IDs, and the copies a sink makes to
                // record the plan (as `join_bytes`).
                CrossCellOp::AnnotateCellTypes { params, .. } => {
                    let numbers = params.model.coefficients.len() + 2 * params.model.means.len();
                    n_features * (32 + u128::from(ASSUMED_STRING_BYTES))
                        + numbers as u128 * (16 + RECORDED_VALUE)
                }
                CrossCellOp::RemoveAmbient { params, .. } => ambient_bytes(params, input),
                CrossCellOp::VelocityMoments { params } => moments_bytes(params, input),
                CrossCellOp::Velocity { params } => velocity_bytes(params, input),
                CrossCellOp::NormalizeDsb { params, .. } => dsb_bytes(params, input),
                CrossCellOp::TransferLabels { params, .. } => transfer_bytes(params, input),
                // The feature sums and IDs, then what a cell's features count for: the
                // targets as a sparse matrix, and AUCell's order of the features.
                CrossCellOp::ScoreGenes { params, .. } => {
                    let n_lists = params.gene_lists().len() as u128;
                    n_features * (32 + u128::from(ASSUMED_STRING_BYTES)) * n_lists
                }
                CrossCellOp::ScoreGeneSets { params, .. } => {
                    n_features * (64 + u128::from(ASSUMED_STRING_BYTES))
                        + params.n_edges() as u128 * 32
                }
                CrossCellOp::DownsampleCounts { .. } => match plan.cell_scope() {
                    CellScope::PerCell => 0,
                    CellScope::CrossCell => n_cells * DOWNSAMPLE_CELL_BYTES,
                },
            },
            _ => 0,
        },
    }
}

/// Bytes of one stored value of a layer.
pub(crate) fn layer_value_bytes(dtype: LayerDtype) -> u128 {
    match dtype {
        LayerDtype::Float32 | LayerDtype::Uint32 => 4,
    }
}

/// Bytes of one value of a float dtype.
pub(crate) fn float_bytes(dtype: FloatDtype) -> u128 {
    match dtype {
        FloatDtype::Float32 => 4,
        FloatDtype::Float64 => 8,
    }
}

/// Bytes of one value of a column in memory (Polars): `String` as a 16-byte view, and
/// the labels a step computes (an `Enum` without a category count) as the position and
/// label it holds per cell.
pub(crate) fn column_value_bytes(dtype: &ColumnDtype) -> u128 {
    match dtype {
        ColumnDtype::Boolean | ColumnDtype::Int8 | ColumnDtype::UInt8 => 1,
        ColumnDtype::Int16 | ColumnDtype::UInt16 => 2,
        ColumnDtype::Int32
        | ColumnDtype::UInt32
        | ColumnDtype::Float32
        | ColumnDtype::Enum {
            n_categories: Some(_),
            ..
        } => 4,
        ColumnDtype::Int64 | ColumnDtype::UInt64 | ColumnDtype::Float64 => 8,
        ColumnDtype::String
        | ColumnDtype::Enum {
            n_categories: None, ..
        } => 16,
    }
}

/// `value` as a `u64`, saturating.
fn saturate(value: u128) -> u64 {
    u64::try_from(value).unwrap_or(u64::MAX)
}
