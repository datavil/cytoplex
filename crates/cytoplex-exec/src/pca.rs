//! `pca` in the executor (task 6.5): a streamed randomized block Krylov method (Halko
//! et al. 2011, §4.3 and §4.6; Musco and Musco 2015) on the features' side, with the
//! input centred implicitly, so a sparse layer is never densified.
//!
//! Does: with `X` the stream's cells x features at the node (values as `f64`), `mu` the
//! feature means, `n` the cells and `C = (X - 1 mu^T)^T (X - 1 mu^T)` (never formed):
//! - pass 0: the feature sums and the sketch `X^T Omega`, where `Omega` has
//!   `l = min(n_components + `[`PCA_OVERSAMPLES`]`, n_features)` columns of uniform values
//!   in `[-1, 1)` drawn per cell from the seed and the cell's table position (so
//!   independent of threads and blocks, R11, and of libm, no Gaussian draw); then the
//!   centred sketch `X^T Omega - mu (1^T Omega)` is orthonormalised into the first
//!   block `Q_0`.
//! - passes `1..=q` (`q` at most [`PCA_MAX_POWER_ITERATIONS`]):
//!   `C Q_j = X^T W - mu (1^T W)` with each cell's centred projection
//!   `w = x Q_j - mu^T Q_j`, one sparse row at a time (centring each row first keeps
//!   large means accurate); each product grows the basis by its new directions
//!   (`pca_dense.rs`). Once the components have settled (issue #1: after products 6, 8,
//!   10, ... the Rayleigh-Ritz step on the whole basis gives the leading eigenvalues
//!   `lambda` of `C` and the loadings `V`, and every residual `|C v - lambda v|` is at
//!   most [`RESIDUAL_TOLERANCE`]` x lambda`), or a block adds no direction (the basis
//!   spans the data), the passes left are skipped. The loadings take scikit-learn's
//!   signs. A PCA that has not settled at the last product still gives its result, and
//!   the run warns ([`PcaStatistics::warning`]). The rule reads only the reduced
//!   products, so it stops at the same product on any thread count (R11). A check that has
//!   not settled compresses the basis to its leading directions
//!   ([`pca_kept_directions`], issue #29).
//! - the last pass: each cell's row `(x - mu) V` (scanpy's `X_pca`, in cell order) and
//!   each feature's centred sum of squares (for the total variance).
//!
//! Each fold splits a block's work over the pool's threads (task 5.15): the row-wise
//! steps (`Omega`'s rows, `w`, the embedding rows) over tiles of rows, each tile walking
//! the features a range at a time so its rows of the dense matrix stay in cache; the
//! per-feature sums over disjoint ranges of features. Every sum still adds its terms in
//! cell order and each row's in feature order, so the bits are those of folding row by row,
//! on any thread count.
//!
//! A layer almost without zeros that repeats one value per feature (as a centred `scale`
//! writes) is read as sparse differences from those values (issue #29,
//! `pca/baseline.rs`): `X` above is then the layer less its baseline, whose centred
//! matrix, and so its PCA, is the same.
//!
//! Variance `lambda / (n - 1)` and its ratio to the total variance (the features'
//! variances with `ddof=1`, as scikit-learn's `explained_variance_ratio_`). Every
//! reduction folds through `reduction.rs`'s fixed tree (R11).
//! Over a feature set (`pca(features=...)`, scanpy's `mask_var`, task 6.14) `X` is the
//! stream's cells x the features of the set: every other feature's values are skipped as
//! each row is read, so the sums run in the order a `filter_features` before the node
//! gives them (the same bits), and those features' loadings are 0 (scanpy's
//! `varm['PCs']`).
//! `lsi` (issue #46) is the same decomposition of `X` itself: every mean is taken as 0, so
//! `C = X^T X`, and there is no baseline. Its rows are then scaled by `lsi.rs`.
//! Does not: write the embeddings into the stream's blocks or a store (they are
//! statistics, [`PcaStatistics`]; terminals, 7.3), or scanpy's other solvers.

mod baseline;
mod gpu;

use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_gpu::{DeviceKernels, PairSums};
use cytoplex_plan::{
    Lsi, PCA_FIRST_CHECK, PCA_MAX_POWER_ITERATIONS, PCA_OVERSAMPLES, PCA_PRODUCTS_PER_CHECK,
    pca_basis_columns, pca_components, pca_kept_directions,
};
use cytoplex_store::{CellBlock, CellValues};
use rayon::prelude::*;

use crate::kernels::KernelValue;
use crate::lsi::{scale_components, without_first};
pub(crate) use crate::pca::baseline::{Baseline, SAMPLE_CELLS};
use crate::pca_dense::{Dense, Krylov, Ritz, norm, orthonormal};
use crate::pipeline_block::PipelineBlock;

/// What the passes of a `pca` or an `lsi` found (scanpy's `obsm['X_pca']`, `varm['PCs']` and
/// `uns['pca']`).
#[derive(Debug, Clone, PartialEq)]
pub struct PcaStatistics {
    n_components: usize,
    pub(crate) cells: Arc<Vec<u64>>,
    /// The store table position of each loadings row (set by the pipeline).
    pub(crate) features: Arc<Vec<u64>>,
    embedding: Arc<Vec<f32>>,
    loadings: Arc<Vec<f32>>,
    variance: Vec<f64>,
    variance_ratio: Vec<f64>,
    means: Arc<Vec<f64>>,
    products: u32,
    residual: f64,
    lsi: Option<Lsi>,
}

impl PcaStatistics {
    /// The number of components.
    pub fn n_components(&self) -> usize {
        self.n_components
    }

    /// The store table position of each embedding row: the cells reaching the node,
    /// in stream order.
    pub fn cells(&self) -> &[u64] {
        &self.cells
    }

    /// The store table position of each loadings row: the features of the stream at the
    /// node, in its order (task 5.11).
    pub fn features(&self) -> &[u64] {
        &self.features
    }

    /// The cell embedding (scanpy's `X_pca`), row-major: `cells().len()` rows of
    /// `n_components()` values.
    pub fn embedding(&self) -> &[f32] {
        &self.embedding
    }

    /// The loadings (scanpy's `varm['PCs']`), row-major: one row of `n_components()`
    /// values per feature of the stream at the node, in its order (zeros for a feature
    /// outside the node's feature set). Each component's largest absolute loading is
    /// positive (scikit-learn's `svd_flip`).
    pub fn loadings(&self) -> &[f32] {
        &self.loadings
    }

    /// Each component's variance, largest first (scanpy's `uns['pca']['variance']`).
    pub fn variance(&self) -> &[f64] {
        &self.variance
    }

    /// Each component's share of the total variance (scanpy's
    /// `uns['pca']['variance_ratio']`).
    pub fn variance_ratio(&self) -> &[f64] {
        &self.variance_ratio
    }

    /// Each feature's mean over the cells reaching the node (the implicit centring): one
    /// per feature the components are computed over (the node's feature set, every feature
    /// of the stream without one), in the stream's order. 0 for an `lsi`, which does not
    /// centre.
    pub fn means(&self) -> &[f64] {
        &self.means
    }

    /// The products with the centred covariance it ran, one pass each: at most
    /// [`PCA_MAX_POWER_ITERATIONS`].
    pub fn products(&self) -> u32 {
        self.products
    }

    /// The largest residual `|C v - lambda v| / lambda` over the components (`C` the
    /// centred covariance, `v` a component's loadings): how far they are from exact.
    pub fn residual(&self) -> f64 {
        self.residual
    }

    /// Whether the components settled (issue #1): a residual within the tolerance the
    /// passes stop at. `false` only after [`PCA_MAX_POWER_ITERATIONS`] products.
    pub fn converged(&self) -> bool {
        self.residual <= RESIDUAL_TOLERANCE
    }

    /// What the run warns about, `None` for a PCA of `layer` that converged.
    pub(crate) fn warning(&self, layer: &str) -> Option<String> {
        (!self.converged()).then(|| {
            format!(
                "{}(layer='{layer}', n_components={}) did not converge in {} passes over \
                 the data: its largest relative residual is {:.1e}, above {RESIDUAL_TOLERANCE:e}, \
                 so its last components may be inexact. The first components settle first: \
                 pass a smaller n_components, or compare the result with another seed",
                method(self.lsi),
                self.n_components + self.lsi.map_or(0, |lsi| lsi.dropped() as usize),
                self.products + 2,
                self.residual,
            )
        })
    }
}

/// The plan method of a decomposition, as messages name it.
fn method(lsi: Option<Lsi>) -> &'static str {
    if lsi.is_some() { "lsi" } else { "pca" }
}

/// The most passes `pca` runs: one sketch, the products, one projection.
pub(crate) const PCA_PASSES: u32 = 2 + PCA_MAX_POWER_ITERATIONS;

/// The products stop once every component's residual `|C v - lambda v|` is at most this
/// times its `lambda` (issue #1). Measured against the exact SVD on pbmc3k (its highly
/// variable genes and all features) and 17k bone marrow cells, log and scaled, 10 to 50
/// components: the largest angle between the spans came out at most 2.3e-4, where 1e-3
/// gave 4.9e-3 (the parity tolerance is 1e-2) and 1e-6 needed up to 5 products more.
const RESIDUAL_TOLERANCE: f64 = 1e-4;

/// Features per range whose sums one thread adds in a leaf's fold (task 5.15): the
/// range's sums stay in the core's cache while every row's values for it go by. Any
/// split gives the same bits.
const FEATURES_PER_PART: usize = 256;

/// Features a tile of rows projects at a time (their rows of the matrix stay in cache).
const FEATURES_PER_TILE: usize = 128;

/// Entries of the rows a streamed pass writes as differences from the baseline at a time
/// (at most 2 MB of them per leaf).
const DIFFERING_ENTRIES: usize = 1 << 18;

/// Rows per tile of a row-wise step (one parallel task).
const ROWS_PER_TILE: usize = 64;

/// Features `start..end` (positions among the features computed over) and the stream's
/// features they are found among (`stream_start..stream_end`, features outside a feature
/// set included).
#[derive(Debug, Clone, Copy)]
struct FeaturePart {
    start: usize,
    end: usize,
    stream_start: u32,
    stream_end: u32,
}

/// One block's rows of a pass's input layer, as `fold_rows` reads them.
struct BlockRows<'a, T> {
    indptr: &'a [u64],
    indices: &'a [u32],
    values: &'a [T],
    /// The rows' cells (table positions).
    cells: &'a [u64],
}

impl<'a, T> BlockRows<'a, T> {
    fn new(layer: &'a CellBlock, values: &'a [T], cells: &'a [u64]) -> Self {
        Self {
            indptr: layer.indptr(),
            indices: layer.indices(),
            values,
            cells,
        }
    }

    fn n_rows(&self) -> usize {
        self.indptr.len().saturating_sub(1)
    }
}

/// `values` (`per_feature` values per feature, features in order) cut at `parts`' bounds.
fn split_features<'a, V>(
    mut values: &'a mut [V],
    parts: &[FeaturePart],
    per_feature: usize,
) -> Vec<&'a mut [V]> {
    let mut split = Vec::with_capacity(parts.len());
    for part in parts {
        let (head, tail) = values.split_at_mut((part.end - part.start) * per_feature);
        split.push(head);
        values = tail;
    }
    split
}

/// What one leaf of a `pca` pass sums (task 5.6).
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PcaPartial {
    /// Pass 0: cells, feature sums, `Omega`'s column sums and the sketch (features x `l`).
    Sketch {
        n_cells: u64,
        sums: Vec<f64>,
        omega_sums: Vec<f64>,
        sketch: Vec<f64>,
    },
    /// Passes `1..=q`: `X^T w` with each cell's centred row `w = (x - mu) Q`
    /// (features x the block's width), and the sum of the `w`.
    Product { product: Vec<f64>, sums: Vec<f64> },
    /// The last pass: the cells and their rows of `(x - mu) V`, in cell order (summed in
    /// `f64`, kept as the embedding's `f32`: issue #69), each feature's sum of `(x - mu)^2` over its stored values and their count.
    Rows {
        cells: Vec<u64>,
        rows: Vec<f32>,
        squares: Vec<f64>,
        stored: Vec<u64>,
    },
    /// Pass 0 on a GPU (task 9.8, `pca/gpu.rs`): the sketch and the feature sums as
    /// compensated `f32` pairs a leaf's folds continue (features x `l + 1`, the sums in
    /// the last column), with the cells and `Omega`'s column sums.
    GpuSketch {
        n_cells: u64,
        omega_sums: Vec<f64>,
        sketch: PairSums,
    },
    /// Passes `1..=q` on a GPU: `X^T w` as pairs, and the sum of the `w`.
    GpuProduct { product: PairSums, sums: Vec<f64> },
}

impl PcaPartial {
    /// `self` (the cells before) and `right` (the cells after) as one partial (a GPU
    /// leaf as the `f64` leaf it stands for).
    pub(crate) fn combine(self, right: Self) -> Self {
        match (gpu::settle(self), gpu::settle(right)) {
            (
                Self::Sketch {
                    n_cells,
                    mut sums,
                    mut omega_sums,
                    mut sketch,
                },
                Self::Sketch {
                    n_cells: right_cells,
                    sums: right_sums,
                    omega_sums: right_omega,
                    sketch: right_sketch,
                },
            ) => {
                add(&mut sums, &right_sums);
                add(&mut omega_sums, &right_omega);
                add(&mut sketch, &right_sketch);
                Self::Sketch {
                    n_cells: n_cells + right_cells,
                    sums,
                    omega_sums,
                    sketch,
                }
            }
            (
                Self::Product {
                    mut product,
                    mut sums,
                },
                Self::Product {
                    product: right_product,
                    sums: right_sums,
                },
            ) => {
                add(&mut product, &right_product);
                add(&mut sums, &right_sums);
                Self::Product { product, sums }
            }
            (
                Self::Rows {
                    mut cells,
                    mut rows,
                    mut squares,
                    mut stored,
                },
                Self::Rows {
                    cells: right_cells,
                    rows: right_rows,
                    squares: right_squares,
                    stored: right_stored,
                },
            ) => {
                cells.extend(right_cells);
                rows.extend(right_rows);
                add(&mut squares, &right_squares);
                for (left, right) in stored.iter_mut().zip(right_stored) {
                    *left += right;
                }
                Self::Rows {
                    cells,
                    rows,
                    squares,
                    stored,
                }
            }
            _ => unreachable!("one pass's partials come from PcaAccumulator::leaf"),
        }
    }
}

fn add(left: &mut [f64], right: &[f64]) {
    for (left, right) in left.iter_mut().zip(right) {
        *left += right;
    }
}

/// The result of the passes so far.
#[derive(Debug, Clone)]
pub(crate) struct PcaAccumulator {
    layer: String,
    /// What an `lsi` writes, `None` for a `pca`.
    lsi: Option<Lsi>,
    /// The GPU the products run on (task 9.8, `pca/gpu.rs`), `None` on the CPU.
    gpu: Option<DeviceKernels>,
    /// The components computed. Without a number asked for, the most the features allow
    /// until the first pass has counted the cells ([`Self::settle_components`]).
    n_components: usize,
    /// Whether the plan asks for a number of components, and not for the default.
    asked: bool,
    seed: u64,
    /// The features the components are computed over (those of the feature set).
    n_features: usize,
    /// The features of the stream's blocks.
    stream_features: usize,
    /// With a feature set: the position among its features of each feature of the stream,
    /// `u32::MAX` for a feature outside it.
    subset: Option<Vec<u32>>,
    /// With a feature set: the stream feature of each of its features, in order.
    set_features: Option<Vec<u32>>,
    /// Columns of `Omega` (`l`).
    width: usize,
    /// Each stream feature's baseline (issue #29, `pca/baseline.rs`), if the layer has
    /// one: every pass then reads the layer less its baseline, which the centring
    /// cancels.
    baseline: Option<Baseline>,
    n_cells: u64,
    /// The feature means, of the layer less its baseline.
    means: Vec<f64>,
    /// The basis of the blocks multiplied so far, and `C` on it.
    krylov: Krylov,
    /// The products run so far.
    products: u32,
    /// The block the next product pass multiplies.
    block: Dense,
    /// `mu^T` times the block (subtracted from each cell's `x Q`).
    block_means: Vec<f64>,
    /// Set by [`Self::finish_basis`]: the components' largest residual, the eigenvalues
    /// of `C` and the loadings.
    residual: f64,
    eigenvalues: Vec<f64>,
    loadings: Option<Dense>,
    /// `mu^T V`, subtracted from each cell's `x V`.
    mean_projection: Vec<f64>,
    cells: Vec<u64>,
    rows: Vec<f32>,
    total_variance: f64,
}

impl PcaAccumulator {
    /// An accumulator for `n_components` components of `layer` (`None` for
    /// [`pca_components`]' default), whose blocks hold `stream_features` features: over all
    /// of them, or over those flagged in `feature_set` (one flag per feature of the
    /// stream). With `lsi` the layer is not centred.
    pub(crate) fn new(
        layer: &str,
        n_components: Option<u64>,
        seed: u64,
        stream_features: usize,
        feature_set: Option<&[bool]>,
        gpu: Option<DeviceKernels>,
        lsi: Option<Lsi>,
    ) -> Self {
        let subset = feature_set.map(|flags| {
            let mut next = 0_u32;
            flags
                .iter()
                .map(|&flag| {
                    if flag {
                        next += 1;
                        next - 1
                    } else {
                        u32::MAX
                    }
                })
                .collect::<Vec<u32>>()
        });
        let set_features = feature_set.map(|flags| {
            (0_u32..)
                .zip(flags)
                .filter(|&(_, &flag)| flag)
                .map(|(feature, _)| feature)
                .collect::<Vec<u32>>()
        });
        let n_features = match feature_set {
            Some(flags) => flags.iter().filter(|&&flag| flag).count(),
            None => stream_features,
        };
        let asked = n_components.is_some();
        let n_components =
            usize::try_from(pca_components(n_components, n_features as u64)).unwrap_or(usize::MAX);
        let width = n_components
            .saturating_add(PCA_OVERSAMPLES as usize)
            .min(n_features);
        Self {
            layer: layer.to_owned(),
            lsi,
            gpu,
            n_components,
            asked,
            seed,
            n_features,
            stream_features,
            subset,
            set_features,
            width,
            baseline: None,
            n_cells: 0,
            means: Vec::new(),
            krylov: Krylov::new(),
            products: 0,
            block: Dense::zeros(n_features, 0),
            block_means: Vec::new(),
            residual: f64::NAN,
            eigenvalues: Vec::new(),
            loadings: None,
            mean_projection: Vec::new(),
            cells: Vec::new(),
            rows: Vec::new(),
            total_variance: f64::NAN,
        }
    }

    /// Whether the passes can read the layer as differences from a baseline
    /// ([`Self::set_baseline`]): not on a GPU, whose kernels take the layer's rows,
    /// nor for an `lsi`, where a shift changes the result.
    pub(crate) fn takes_baseline(&self) -> bool {
        self.gpu.is_none() && self.lsi.is_none()
    }

    /// The baseline of the layer whose first blocks are `blocks` ([`Baseline::find`]).
    pub(crate) fn find_baseline<'a>(
        &self,
        blocks: impl IntoIterator<Item = &'a CellBlock>,
    ) -> Option<Baseline> {
        Baseline::find(blocks, |feature| match &self.subset {
            Some(subset) => subset[feature] != u32::MAX,
            None => true,
        })
    }

    /// Read the layer less `baseline` in every pass (call it before the first).
    pub(crate) fn set_baseline(&mut self, baseline: Baseline) {
        self.baseline = Some(baseline);
    }

    /// An empty leaf of pass `pass`.
    pub(crate) fn leaf(&self, pass: u32) -> PcaPartial {
        if self.gpu.is_some() && pass < PCA_PASSES - 1 {
            return if pass == 0 {
                gpu::sketch_leaf(self.n_features, self.width)
            } else {
                gpu::product_leaf(&self.block)
            };
        }
        if pass == 0 {
            PcaPartial::Sketch {
                n_cells: 0,
                sums: vec![0.0; self.n_features],
                omega_sums: vec![0.0; self.width],
                sketch: vec![0.0; self.n_features * self.width],
            }
        } else if pass < PCA_PASSES - 1 {
            PcaPartial::Product {
                product: vec![0.0; self.n_features * self.block.columns],
                sums: vec![0.0; self.block.columns],
            }
        } else {
            PcaPartial::Rows {
                cells: Vec::new(),
                rows: Vec::new(),
                squares: vec![0.0; self.n_features],
                stored: vec![0; self.n_features],
            }
        }
    }

    /// Whether pass `pass` has nothing to do: a product pass after the components
    /// settled or the basis stopped growing.
    pub(crate) fn skips(&self, pass: u32) -> bool {
        pass > 0 && pass < PCA_PASSES - 1 && self.loadings.is_some()
    }

    /// Add the rows of `group` (each block's input layer and the block, in cell order)
    /// to `leaf`, a leaf of one of the passes: as folding the blocks one by one, row by
    /// row, but with a whole run of a leaf's blocks split over the pool's threads
    /// (task 5.15).
    ///
    /// # Errors
    /// `CP-E117` if a block's features are not the accumulator's (a cytoplex bug,
    /// reported).
    pub(crate) fn fold(
        &self,
        leaf: &mut PcaPartial,
        group: &[(&CellBlock, &PipelineBlock)],
    ) -> Result<(), CytoplexError> {
        let flags = self.subset.as_ref().map_or(self.stream_features, Vec::len);
        for (layer, _) in group {
            if layer.n_features() as usize != self.stream_features || flags != self.stream_features
            {
                return Err(CytoplexError::InvalidCellBlock {
                    context: "pca statistics pass".to_owned(),
                    problem: format!(
                        "a statistics pass over {} features (a feature set over {flags}) got a block of {} features",
                        self.stream_features,
                        layer.n_features()
                    ),
                });
            }
        }
        if let Some(kernels) = &self.gpu {
            return gpu::fold(self, kernels, leaf, group);
        }
        let Some(baseline) = &self.baseline else {
            self.fold_blocks(leaf, group);
            return Ok(());
        };
        // A few rows at a time, so that a block's differences are never held at once.
        let rows = (DIFFERING_ENTRIES / self.stream_features.max(1)).max(1);
        for (layer, block) in group {
            for start in (0..layer.n_rows()).step_by(rows) {
                let end = (start + rows).min(layer.n_rows());
                let differing = baseline.differing(layer, start..end)?;
                if let CellValues::F32(values) = differing.data() {
                    let cells = &block.cells[start..end];
                    self.fold_rows(leaf, &[BlockRows::new(&differing, values, cells)]);
                }
            }
        }
        Ok(())
    }

    /// [`Self::fold`] for held blocks: those whose flag is set hold only the entries
    /// that differ from the baseline ([`Baseline::differing`]).
    ///
    /// # Errors
    /// Those of [`Self::fold`].
    pub(crate) fn fold_held(
        &self,
        leaf: &mut PcaPartial,
        group: &[(&CellBlock, &PipelineBlock, bool)],
    ) -> Result<(), CytoplexError> {
        for run in group.chunk_by(|left, right| left.2 == right.2) {
            let blocks: Vec<_> = run
                .iter()
                .map(|&(layer, block, _)| (layer, block))
                .collect();
            if run[0].2 {
                self.fold_blocks(leaf, &blocks);
            } else {
                self.fold(leaf, &blocks)?;
            }
        }
        Ok(())
    }

    /// Add the rows of `group` as they are to `leaf`, on the CPU.
    fn fold_blocks(&self, leaf: &mut PcaPartial, group: &[(&CellBlock, &PipelineBlock)]) {
        let f32_rows: Option<Vec<BlockRows<'_, f32>>> = group
            .iter()
            .map(|(layer, block)| match layer.data() {
                CellValues::F32(values) => Some(BlockRows::new(layer, values, &block.cells)),
                CellValues::U32(_) => None,
            })
            .collect();
        if let Some(rows) = f32_rows {
            self.fold_rows(leaf, &rows);
            return;
        }
        let u32_rows: Option<Vec<BlockRows<'_, u32>>> = group
            .iter()
            .map(|(layer, block)| match layer.data() {
                CellValues::U32(values) => Some(BlockRows::new(layer, values, &block.cells)),
                CellValues::F32(_) => None,
            })
            .collect();
        if let Some(rows) = u32_rows {
            self.fold_rows(leaf, &rows);
            return;
        }
        // Blocks of both value types (not from one stream): one at a time, in order.
        for &(layer, block) in group {
            self.fold_blocks(leaf, &[(layer, block)]);
        }
    }

    fn fold_rows<T: KernelValue>(&self, leaf: &mut PcaPartial, blocks: &[BlockRows<'_, T>]) {
        // Each row of the group: its block and its row there, in cell order.
        let rows_at: Vec<(usize, usize)> = blocks
            .iter()
            .enumerate()
            .flat_map(|(block, rows)| (0..rows.n_rows()).map(move |row| (block, row)))
            .collect();
        let n_rows = rows_at.len();
        let cell = |index: usize| {
            let (block, row) = rows_at[index];
            blocks[block].cells[row]
        };
        // Row `index`'s stored features and values.
        let entries = |index: usize| {
            let (block, row) = rows_at[index];
            let rows = &blocks[block];
            let start = rows.indptr[row] as usize;
            let end = rows.indptr[row + 1] as usize;
            (&rows.indices[start..end], &rows.values[start..end])
        };
        let subset = self.subset.as_deref();
        let position = move |feature: u32| match subset {
            Some(subset) => match subset[feature as usize] {
                u32::MAX => None,
                position => Some(position as usize),
            },
            None => Some(feature as usize),
        };
        // A value of stream feature `feature`, less its baseline.
        let baseline = self.baseline.as_ref().map(Baseline::values);
        let shifted = move |feature: u32, value: T| match baseline {
            Some(baseline) => value.to_f64() - f64::from(baseline[feature as usize]),
            None => value.to_f64(),
        };
        // Row `index`'s stored values of the features of `part`, by position from the
        // part's start (features outside a feature set skipped) (a
        // row's features are strictly increasing, so they are one run of the row).
        let part_row = |part: FeaturePart, index: usize| {
            let (features, values) = entries(index);
            let low = features.partition_point(|&feature| feature < part.stream_start);
            let high = low + features[low..].partition_point(|&feature| feature < part.stream_end);
            features[low..high]
                .iter()
                .zip(&values[low..high])
                .filter_map(move |(&feature, &value)| {
                    Some((position(feature)? - part.start, shifted(feature, value)))
                })
        };
        // Each feature sums its rows in cell order whatever the split (task 5.15): the
        // row-wise steps run in parallel over tiles of rows, each feature's sums over
        // disjoint ranges of features, so the bits are those of folding the rows one by
        // one.
        let parts = self.feature_parts(FEATURES_PER_PART);
        let tile_parts = self.feature_parts(FEATURES_PER_TILE);
        // Each row's `offsets`-subtracted projection on `matrix` (features x
        // `offsets.len()`) into `out`: `-offsets + sum value * matrix[feature]`, its values
        // added in the row's feature order. A tile of rows walks the features a few at a
        // time, each row resuming where it stopped, so a tile's rows and features stay in
        // the core's cache.
        let project = |matrix: &Dense, offsets: &[f64], out: &mut [f64]| {
            let width = offsets.len();
            if width == 0 {
                return;
            }
            out.par_chunks_mut(ROWS_PER_TILE * width)
                .enumerate()
                .for_each(|(tile, out)| {
                    let first = tile * ROWS_PER_TILE;
                    for row in out.chunks_mut(width) {
                        for (target, offset) in row.iter_mut().zip(offsets) {
                            *target = -offset;
                        }
                    }
                    // Each row's values not yet projected.
                    let mut rest: Vec<_> =
                        (first..first + out.len() / width).map(&entries).collect();
                    for part in &tile_parts {
                        for (row, (features, values)) in out.chunks_mut(width).zip(&mut rest) {
                            let mut cursor = 0;
                            while let Some(&feature) = features.get(cursor) {
                                if feature >= part.stream_end {
                                    break;
                                }
                                if let Some(position) = position(feature) {
                                    let value = shifted(feature, values[cursor]);
                                    for (target, factor) in row.iter_mut().zip(matrix.row(position))
                                    {
                                        *target += value * factor;
                                    }
                                }
                                cursor += 1;
                            }
                            *features = &features[cursor..];
                            *values = &values[cursor..];
                        }
                    }
                });
        };
        match leaf {
            PcaPartial::Sketch {
                n_cells,
                sums,
                omega_sums,
                sketch,
            } => {
                let width = self.width;
                let mut omega = vec![0.0; n_rows * width];
                omega
                    .par_chunks_mut(width.max(1))
                    .with_min_len(ROWS_PER_TILE)
                    .enumerate()
                    .for_each(|(index, omega)| omega_row(self.seed, cell(index), omega));
                // Counted by rows, not by `Omega`'s rows (none at width 0, bug-hunter).
                *n_cells += n_rows as u64;
                for omega in omega.chunks(width.max(1)).take(n_rows) {
                    add(omega_sums, omega);
                }
                parts
                    .par_iter()
                    .zip(split_features(sums, &parts, 1))
                    .zip(split_features(sketch, &parts, width))
                    .for_each(|((part, sums), sketch)| {
                        for index in 0..n_rows {
                            let omega = &omega[index * width..(index + 1) * width];
                            for (feature, value) in part_row(*part, index) {
                                sums[feature] += value;
                                let target = &mut sketch[feature * width..(feature + 1) * width];
                                for (target, omega) in target.iter_mut().zip(omega) {
                                    *target += value * omega;
                                }
                            }
                        }
                    });
            }
            PcaPartial::Product { product, sums } => {
                let width = self.block.columns;
                // Each centred row's projection: x Q - mu^T Q.
                let mut projected = vec![0.0; n_rows * width];
                project(&self.block, &self.block_means, &mut projected);
                for projected in projected.chunks(width.max(1)).take(n_rows) {
                    add(sums, projected);
                }
                parts
                    .par_iter()
                    .zip(split_features(product, &parts, width))
                    .for_each(|(part, product)| {
                        for index in 0..n_rows {
                            let projected = &projected[index * width..(index + 1) * width];
                            for (feature, value) in part_row(*part, index) {
                                let target = &mut product[feature * width..(feature + 1) * width];
                                for (target, projected) in target.iter_mut().zip(projected) {
                                    *target += value * projected;
                                }
                            }
                        }
                    });
            }
            PcaPartial::GpuSketch { .. } | PcaPartial::GpuProduct { .. } => {
                unreachable!("a GPU leaf is folded by pca/gpu.rs")
            }
            PcaPartial::Rows {
                cells,
                rows,
                squares,
                stored,
            } => {
                let Some(loadings) = &self.loadings else {
                    unreachable!("the Rayleigh-Ritz step ends the product passes")
                };
                let width = self.mean_projection.len();
                cells.extend((0..n_rows).map(cell));
                let mut projected = vec![0.0; n_rows * width];
                project(loadings, &self.mean_projection, &mut projected);
                rows.extend(projected.iter().map(|&value| value as f32));
                drop(projected);
                parts
                    .par_iter()
                    .zip(split_features(squares, &parts, 1))
                    .zip(split_features(stored, &parts, 1))
                    .for_each(|((part, squares), stored)| {
                        let means = &self.means[part.start..part.end];
                        for index in 0..n_rows {
                            for (feature, value) in part_row(*part, index) {
                                let centred = value - means[feature];
                                squares[feature] += centred * centred;
                                stored[feature] += 1;
                            }
                        }
                    });
            }
        }
    }

    /// The features split into ranges of `size` features (the last one shorter).
    fn feature_parts(&self, size: usize) -> Vec<FeaturePart> {
        // The stream feature a position starts at (the stream's end past the last).
        let stream_start = |position: usize| -> u32 {
            let stream = match &self.set_features {
                Some(set_features) => set_features
                    .get(position)
                    .map_or(self.stream_features, |&feature| feature as usize),
                None => position.min(self.stream_features),
            };
            u32::try_from(stream).unwrap_or(u32::MAX)
        };
        (0..self.n_features.div_ceil(size))
            .map(|part| {
                let start = part * size;
                let end = (start + size).min(self.n_features);
                FeaturePart {
                    start,
                    end,
                    stream_start: stream_start(start),
                    stream_end: stream_start(end),
                }
            })
            .collect()
    }

    /// End pass `pass` with its reduction (`None` for a stream without cells).
    ///
    /// # Errors
    /// `CP-E215` if fewer than 2 cells or more components than cells or features (those
    /// of the feature set) reach the node, or the layer holds a value that is not finite.
    pub(crate) fn end_pass(
        &mut self,
        pass: u32,
        reduced: Option<PcaPartial>,
    ) -> Result<(), CytoplexError> {
        match reduced.map(gpu::settle) {
            Some(PcaPartial::Sketch {
                n_cells,
                sums,
                omega_sums,
                mut sketch,
            }) => {
                self.check_cells(n_cells)?;
                self.settle_components(n_cells);
                self.n_cells = n_cells;
                let n = n_cells as f64;
                self.means = sums.iter().map(|sum| sum / n).collect();
                if let Some(feature) = self.means.iter().position(|mean| !mean.is_finite()) {
                    return Err(self.invalid(
                        format!(
                            "feature {feature} holds a value that is not finite (NaN or infinity)"
                        ),
                        "a layer of finite values",
                    ));
                }
                if self.lsi.is_some() {
                    self.means.fill(0.0);
                }
                for (feature, mean) in self.means.iter().enumerate() {
                    let target = &mut sketch[feature * self.width..(feature + 1) * self.width];
                    for (target, omega_sum) in target.iter_mut().zip(&omega_sums) {
                        *target -= mean * omega_sum;
                    }
                }
                let sketch = Dense {
                    rows: self.n_features,
                    columns: self.width,
                    values: sketch,
                };
                let scale = norm(&sketch);
                let (block, _) = orthonormal(&sketch, scale)?;
                if block.columns == 0 {
                    // No variance: nothing to multiply.
                    let ritz = self.krylov.ritz(self.n_components)?;
                    self.finish_basis(&ritz, 0.0);
                } else {
                    self.set_block(block);
                }
            }
            Some(PcaPartial::Product { product, sums }) => {
                let width = self.block.columns;
                let mut product = Dense {
                    rows: self.n_features,
                    columns: width,
                    values: product,
                };
                // C Q = sum (x - mu)^T w = X^T W - mu (sum w), with w = (x - mu) Q per
                // cell: each row centred before the product, so large means cancel only
                // in the last bits (not `X^T X Q - n mu mu^T Q`, bug-hunter).
                for (feature, mean) in self.means.iter().enumerate() {
                    for (target, sum) in product.row_mut(feature).iter_mut().zip(&sums) {
                        *target -= mean * sum;
                    }
                }
                let block = std::mem::replace(&mut self.block, Dense::zeros(self.n_features, 0));
                let growth = self.krylov.grow(block, product)?;
                self.products = pass;
                let last = pass == PCA_PASSES - 2 || growth.next.columns == 0;
                // What the memory estimate counts (issue #69).
                debug_assert!(
                    self.krylov.columns() as u64
                        <= pca_basis_columns(self.width as u64, self.n_features as u64)
                );
                let check = pass >= PCA_FIRST_CHECK
                    && (pass - PCA_FIRST_CHECK).is_multiple_of(PCA_PRODUCTS_PER_CHECK)
                    && self.krylov.columns() >= self.n_components;
                if last || check {
                    let kept = usize::try_from(pca_kept_directions(self.width as u64))
                        .unwrap_or(usize::MAX);
                    let pairs = self.krylov.ritz(kept)?;
                    let ritz = pairs.leading(self.n_components);
                    let residual = ritz.residual(&growth);
                    if last || residual <= RESIDUAL_TOLERANCE {
                        self.finish_basis(&ritz, residual);
                        return Ok(());
                    }
                    if self.krylov.columns() > kept {
                        self.krylov.restart(&pairs);
                    }
                }
                self.set_block(growth.next);
            }
            Some(PcaPartial::GpuSketch { .. } | PcaPartial::GpuProduct { .. }) => {
                unreachable!("settled above")
            }
            Some(PcaPartial::Rows {
                cells,
                rows,
                squares,
                stored,
            }) => {
                if let Some(at) = rows.iter().position(|value| !value.is_finite()) {
                    return Err(self.invalid(
                        format!(
                            "the coordinates of cell {} are above the largest float32",
                            cells[at / self.n_components]
                        ),
                        "a layer of smaller values",
                    ));
                }
                let n = self.n_cells as f64;
                let sum: f64 = squares
                    .iter()
                    .zip(&stored)
                    .zip(&self.means)
                    .map(|((squares, stored), mean)| {
                        squares + (self.n_cells - stored) as f64 * mean * mean
                    })
                    .sum();
                self.total_variance = sum / (n - 1.0);
                self.cells = cells;
                self.rows = rows;
            }
            None => self.check_cells(0)?,
        }
        Ok(())
    }

    /// The node's statistics.
    pub(crate) fn finish(self) -> PcaStatistics {
        let Some(loadings) = self.loadings else {
            unreachable!("a run's last pass follows the Rayleigh-Ritz step")
        };
        // One row per feature of the stream: zeros outside the feature set.
        let mut loadings: Vec<f32> = match &self.subset {
            Some(subset) => subset
                .iter()
                .flat_map(|&position| {
                    (0..self.n_components).map(move |component| (position, component))
                })
                .map(|(position, component)| match position {
                    u32::MAX => 0.0,
                    position => loadings.row(position as usize)[component] as f32,
                })
                .collect(),
            None => loadings.values.iter().map(|&value| value as f32).collect(),
        };
        let denominator = self.n_cells as f64 - 1.0;
        // Every cell equal (no variance at all): the eigenvalues are rounding, so 0, and
        // each ratio 0 / 0 is NaN as scikit-learn's (bug-hunter: was inf).
        let constant = self.total_variance == 0.0;
        let mut variance: Vec<f64> = self
            .eigenvalues
            .iter()
            .map(|value| if constant { 0.0 } else { value / denominator })
            .collect();
        let mut variance_ratio: Vec<f64> = variance
            .iter()
            .map(|value| value / self.total_variance)
            .collect();
        let mut rows = self.rows;
        let mut n_components = self.n_components;
        if let Some(lsi) = self.lsi {
            scale_components(&mut rows, &self.eigenvalues, lsi.scale_embeddings);
            if lsi.drop_first {
                rows = without_first(rows, n_components);
                loadings = without_first(loadings, n_components);
                variance.remove(0);
                variance_ratio.remove(0);
                n_components -= 1;
            }
        }
        // The layer's own means: those of the passes and the baseline they left out.
        let mut means = self.means;
        if let Some(baseline) = &self.baseline {
            for (feature, mean) in means.iter_mut().enumerate() {
                let stream_feature = match &self.set_features {
                    Some(set_features) => set_features[feature] as usize,
                    None => feature,
                };
                *mean += f64::from(baseline.values()[stream_feature]);
            }
        }
        PcaStatistics {
            n_components,
            cells: Arc::new(self.cells),
            features: Arc::new(Vec::new()),
            embedding: Arc::new(rows),
            loadings: Arc::new(loadings),
            variance,
            variance_ratio,
            means: Arc::new(means),
            products: self.products,
            residual: self.residual,
            lsi: self.lsi,
        }
    }

    /// End the products with the pairs `ritz` of the basis, whose largest residual is
    /// `residual`: eigenvalues, loadings, `mu^T V`. The basis is freed.
    fn finish_basis(&mut self, ritz: &Ritz, residual: f64) {
        let (eigenvalues, loadings) =
            self.krylov
                .loadings(ritz, self.n_features, self.n_components);
        let mut mean_projection = vec![0.0; self.n_components];
        for (feature, mean) in self.means.iter().enumerate() {
            for (target, loading) in mean_projection.iter_mut().zip(loadings.row(feature)) {
                *target += mean * loading;
            }
        }
        self.residual = residual;
        self.eigenvalues = eigenvalues;
        self.loadings = Some(loadings);
        self.mean_projection = mean_projection;
        self.krylov = Krylov::new();
        self.set_block(Dense::zeros(self.n_features, 0));
    }

    /// Make `block` the one the next product pass multiplies.
    fn set_block(&mut self, block: Dense) {
        let mut block_means = vec![0.0; block.columns];
        for (feature, mean) in self.means.iter().enumerate() {
            for (target, value) in block_means.iter_mut().zip(block.row(feature)) {
                *target += mean * value;
            }
        }
        self.block = block;
        self.block_means = block_means;
    }

    fn check_cells(&self, n_cells: u64) -> Result<(), CytoplexError> {
        let method = method(self.lsi);
        if n_cells < 2 {
            let reach = if n_cells == 1 {
                "1 cell reaches".to_owned()
            } else {
                format!("{n_cells} cells reach")
            };
            return Err(self.invalid(
                format!("{reach} {method} (the filters before it keep fewer than 2)"),
                &format!("a plan keeping at least 2 cells before {method}"),
            ));
        }
        if self.subset.is_some() && self.n_features == 0 {
            // An empty feature set (bug-hunter: the range "1 to 0" said nothing).
            return Err(CytoplexError::InvalidArgument {
                function: "pca".to_owned(),
                parameter: "features".to_owned(),
                value: "a feature set without features".to_owned(),
                problem: "the predicate is true for none of the features reaching pca".to_owned(),
                accepted: if self.asked {
                    format!(
                        "a predicate true for at least {} features (n_components)",
                        self.n_components
                    )
                } else {
                    "a predicate true for some of the features".to_owned()
                },
            });
        }
        let limit = (n_cells as usize).min(self.n_features);
        if limit == 0 || (self.asked && self.n_components > limit) {
            return Err(CytoplexError::InvalidArgument {
                function: method.to_owned(),
                parameter: "n_components".to_owned(),
                value: if self.asked {
                    self.n_components.to_string()
                } else {
                    "None".to_owned()
                },
                problem: format!(
                    "{n_cells} cells and {} features{} reach {method}, so it has at most {limit} components",
                    self.n_features,
                    if self.subset.is_some() {
                        " (those of its feature set, `features`)"
                    } else {
                        ""
                    }
                ),
                accepted: format!("an int from 1 to {limit}"),
            });
        }
        // The default for so few cells or features may be the one component left out.
        if self.lsi.is_some_and(|lsi| lsi.drop_first)
            && !self.asked
            && pca_components(None, limit as u64) < 2
        {
            return Err(CytoplexError::InvalidArgument {
                function: method.to_owned(),
                parameter: "drop_first".to_owned(),
                value: "True".to_owned(),
                problem: format!(
                    "{n_cells} cells and {} features reach {method}, so it computes 1 \
                     component by default, and that one would be left out",
                    self.n_features
                ),
                accepted: "False".to_owned(),
            });
        }
        Ok(())
    }

    /// The default's number of components, now that the cells are counted (issue #66).
    fn settle_components(&mut self, n_cells: u64) {
        if !self.asked {
            let limit = n_cells.min(self.n_features as u64);
            self.n_components = usize::try_from(pca_components(None, limit)).unwrap_or(usize::MAX);
        }
    }

    fn invalid(&self, problem: String, accepted: &str) -> CytoplexError {
        CytoplexError::InvalidArgument {
            function: method(self.lsi).to_owned(),
            parameter: "layer".to_owned(),
            value: format!("'{}'", self.layer),
            problem,
            accepted: accepted.to_owned(),
        }
    }
}

/// Fill `out` with the row of `Omega` for the cell at table position `cell`: uniform
/// values in `[-1, 1)` from SplitMix64 seeded by `seed` and `cell` (integer arithmetic
/// only, so the same values on every platform).
fn omega_row(seed: u64, cell: u64, out: &mut [f64]) {
    let mut state = mix(seed ^ mix(cell.wrapping_add(0x9E37_79B9_7F4A_7C15)));
    for value in out {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        // 53 random bits as a multiple of 2^-52 in [0, 2), shifted to [-1, 1).
        *value = (mix(state) >> 11) as f64 * f64::powi(2.0, -52) - 1.0;
    }
}

/// SplitMix64's output function.
pub(crate) fn mix(mut value: u64) -> u64 {
    value = (value ^ (value >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    value = (value ^ (value >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    value ^ (value >> 31)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn omega_is_uniform_in_minus_one_to_one_and_depends_on_seed_and_cell() {
        let mut row = vec![0.0; 1000];
        omega_row(0, 7, &mut row);
        assert!(row.iter().all(|value| (-1.0..1.0).contains(value)));
        let mean = row.iter().sum::<f64>() / 1000.0;
        assert!(mean.abs() < 0.1);
        let mut other = vec![0.0; 1000];
        omega_row(0, 8, &mut other);
        assert_ne!(row, other);
        omega_row(1, 7, &mut other);
        assert_ne!(row, other);
        omega_row(0, 7, &mut other);
        assert_eq!(row, other);
    }

    /// Stream features of the split-fold tests: several of `FEATURES_PER_PART` and
    /// `FEATURES_PER_TILE`, so a fold crosses parts and tiles.
    const FEATURES: usize = 700;

    /// Seeded sparse rows (strictly increasing features) with values over many orders of
    /// magnitude, so any change in the order of additions shows in the bits.
    fn sparse_rows(n_rows: usize, seed: u64) -> Vec<(Vec<u32>, Vec<f32>)> {
        let mut state = seed;
        let mut next = || {
            state = mix(state.wrapping_add(0x9E37_79B9_7F4A_7C15));
            state
        };
        (0..n_rows)
            .map(|_| {
                let (mut features, mut values) = (Vec::new(), Vec::new());
                for feature in 0..FEATURES as u32 {
                    if next() % 7 == 0 {
                        features.push(feature);
                        let exponent = (next() % 9) as i32 - 4;
                        values.push((next() % 1000) as f32 / 997.0 * 10_f32.powi(exponent));
                    }
                }
                (features, values)
            })
            .collect()
    }

    /// A block of `rows` over cells starting at `first`.
    fn block(rows: &[(Vec<u32>, Vec<f32>)], first: u64) -> (CellBlock, PipelineBlock) {
        let mut parts = cytoplex_store::CellBlockParts::new(cytoplex_store::ValueDtype::F32);
        parts.indptr.push(0);
        for (features, values) in rows {
            parts.indices.extend_from_slice(features);
            if let cytoplex_store::CellData::F32(data) = &mut parts.data {
                data.extend_from_slice(values);
            }
            parts.indptr.push(parts.indices.len() as u64);
        }
        let layer = CellBlock::from_parts(parts, FEATURES as u64).unwrap();
        let pipeline = PipelineBlock {
            cell_block: 0,
            cells: (first..first + rows.len() as u64).collect(),
            layers: std::collections::BTreeMap::new(),
            columns: polars::prelude::DataFrame::empty_with_height(rows.len()),
        };
        (layer, pipeline)
    }

    /// The fold before task 5.15: one row at a time, each row's values in feature order.
    fn reference_fold(pca: &PcaAccumulator, leaf: &mut PcaPartial, rows: &[(u64, &[u32], &[f32])]) {
        let row = |features: &[u32], values: &[f32]| -> Vec<(usize, f64)> {
            features
                .iter()
                .zip(values)
                .filter_map(|(&feature, &value)| {
                    let position = match &pca.subset {
                        Some(subset) => match subset[feature as usize] {
                            u32::MAX => return None,
                            position => position as usize,
                        },
                        None => feature as usize,
                    };
                    Some((position, f64::from(value)))
                })
                .collect()
        };
        match leaf {
            PcaPartial::Sketch {
                n_cells,
                sums,
                omega_sums,
                sketch,
            } => {
                let mut omega = vec![0.0; pca.width];
                for &(cell, features, values) in rows {
                    omega_row(pca.seed, cell, &mut omega);
                    *n_cells += 1;
                    add(omega_sums, &omega);
                    for (feature, value) in row(features, values) {
                        sums[feature] += value;
                        let target = &mut sketch[feature * pca.width..(feature + 1) * pca.width];
                        for (target, omega) in target.iter_mut().zip(&omega) {
                            *target += value * omega;
                        }
                    }
                }
            }
            PcaPartial::Product { product, sums } => {
                let width = pca.block.columns;
                for &(_, features, values) in rows {
                    let mut projected: Vec<f64> =
                        pca.block_means.iter().map(|mean| -mean).collect();
                    let entries = row(features, values);
                    for &(feature, value) in &entries {
                        for (target, basis) in projected.iter_mut().zip(pca.block.row(feature)) {
                            *target += value * basis;
                        }
                    }
                    for &(feature, value) in &entries {
                        let target = &mut product[feature * width..(feature + 1) * width];
                        for (target, projected) in target.iter_mut().zip(&projected) {
                            *target += value * projected;
                        }
                    }
                    add(sums, &projected);
                }
            }
            PcaPartial::Rows {
                cells,
                rows: out,
                squares,
                stored,
            } => {
                let loadings = pca.loadings.as_ref().unwrap();
                for &(cell, features, values) in rows {
                    cells.push(cell);
                    let mut projected: Vec<f64> =
                        pca.mean_projection.iter().map(|value| -value).collect();
                    for (feature, value) in row(features, values) {
                        for (target, loading) in projected.iter_mut().zip(loadings.row(feature)) {
                            *target += value * loading;
                        }
                        let centred = value - pca.means[feature];
                        squares[feature] += centred * centred;
                        stored[feature] += 1;
                    }
                    out.extend(projected.iter().map(|&value| value as f32));
                }
            }
            PcaPartial::GpuSketch { .. } | PcaPartial::GpuProduct { .. } => {
                unreachable!("the reference folds CPU leaves")
            }
        }
    }

    /// Every pass kind folds a group of blocks with the bits of the row-by-row fold, on
    /// 1 and 4 threads, with and without a feature set, and one block at a time too.
    #[test]
    fn the_split_fold_gives_the_bits_of_folding_row_by_row() {
        let sizes = [150, 7, 203];
        let all: Vec<_> = sizes
            .iter()
            .enumerate()
            .map(|(index, &n)| sparse_rows(n, index as u64 + 1))
            .collect();
        let mut first = 0;
        let blocks: Vec<_> = all
            .iter()
            .map(|rows| {
                let built = block(rows, first);
                first += rows.len() as u64;
                built
            })
            .collect();
        let group: Vec<_> = blocks.iter().map(|(layer, block)| (layer, block)).collect();
        let reference_rows: Vec<(u64, &[u32], &[f32])> = all
            .iter()
            .flatten()
            .zip(0_u64..)
            .map(|((features, values), cell)| (cell, features.as_slice(), values.as_slice()))
            .collect();
        let flags: Vec<bool> = (0..FEATURES).map(|feature| feature % 3 != 1).collect();
        for feature_set in [None, Some(flags.as_slice())] {
            for threads in [1, 4] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                pool.install(|| {
                    let mut pca =
                        PcaAccumulator::new("x", Some(5), 3, FEATURES, feature_set, None, None);
                    for pass in [0, 1, PCA_PASSES - 1] {
                        if pass == PCA_PASSES - 1 {
                            let ritz = pca.krylov.ritz(pca.n_components).unwrap();
                            pca.finish_basis(&ritz, 0.0);
                        }
                        let mut expected = pca.leaf(pass);
                        reference_fold(&pca, &mut expected, &reference_rows);
                        let mut grouped = pca.leaf(pass);
                        pca.fold(&mut grouped, &group).unwrap();
                        assert_eq!(grouped, expected, "pass {pass}, {threads} threads");
                        let mut one_by_one = pca.leaf(pass);
                        for pair in &group {
                            pca.fold(&mut one_by_one, std::slice::from_ref(pair))
                                .unwrap();
                        }
                        assert_eq!(
                            one_by_one, expected,
                            "pass {pass} by block, {threads} threads"
                        );
                        if pass < PCA_PASSES - 1 {
                            pca.end_pass(pass, Some(grouped)).unwrap();
                        }
                    }
                });
            }
        }
    }
}
