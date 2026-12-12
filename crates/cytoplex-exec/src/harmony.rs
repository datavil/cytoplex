//! Harmony batch correction of a cell embedding (task 6.21).
//!
//! Does: run Harmony as harmonypy 2.1 (its C++ core, which follows R's harmony2) runs
//! it for one batch column, in `float32` with `float64` sums where harmonypy has them.
//! The cells are scaled to unit length; `k` centroids start from harmony2's k-means
//! seeding (each picked from a cell's `-log(u) / distance` to a random cell, then 10
//! Lloyd steps); then each round soft-clusters the cells (cosine distance with a
//! diversity penalty `theta` per batch, reassigned in blocks of `block_size` of the
//! cells in a shuffled order, the batch counts updated after each block) and corrects
//! them: per cluster, a ridge regression of the original coordinates on the batches
//! (penalty `alpha` times each batch's expected weight) gives each batch a direction,
//! and every cell moves by its assignment-weighted directions; the regression's
//! intercepts are the next round's centroids. It stops when the objective changes by
//! less than `epsilon_harmony` (relative) or after `max_iter_harmony` rounds. The seed
//! draws from harmonypy's generator (`harmony_random.rs`).
//! Deterministic (R7, R11): the cells are cut into fixed tasks (runs of at most 1,024
//! cells, of one batch where it matters, or one cluster), whatever the thread count,
//! each task sums in cell order and the tasks are added in task order, as harmonypy
//! does; so the bits are the same on any number of threads.
//! Does not: take several batch columns, a fixed ridge penalty or `tau`, or read the
//! embedding (the pipeline hands the rows and batch labels over).

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::HarmonyIntegrate;
use rayon::prelude::*;

use crate::harmony_random::Mt19937;
use crate::run_control::RunControl;

/// Cells per task (harmonypy's `kCellsPerTask`).
const CELLS_PER_TASK: usize = 1024;
/// Cells added per pass over a cluster-by-coordinate sum (harmonypy's `kCellsPerPass`).
const CELLS_PER_PASS: usize = 4;
/// Lloyd steps after the seeding (harmony2's `kmeans_init`).
const LLOYD_STEPS: usize = 10;
/// The clustering's convergence window (harmonypy's `window_size`).
const WINDOW: usize = 3;
/// A batch takes part in a cluster's correction above this mean assignment
/// (harmonypy's `batch_prop_cutoff`).
const BATCH_PROPORTION_CUTOFF: f32 = 1e-5;
/// The most clusters harmonypy's default picks.
const MAX_DEFAULT_CLUSTERS: f64 = 100.0;

/// What Harmony returned: the corrected embedding and how it got there.
#[derive(Debug, Clone, PartialEq)]
pub struct HarmonyResult {
    corrected: Vec<f32>,
    width: usize,
    n_clusters: usize,
    batches: Vec<String>,
    objectives: Vec<f32>,
    kmeans_rounds: Vec<usize>,
}

impl HarmonyResult {
    /// The corrected embedding, row-major, [`HarmonyResult::width`] values a cell, in
    /// the rows' order (harmonypy's `Z_corr`).
    pub fn corrected(&self) -> &[f32] {
        &self.corrected
    }

    /// The values a cell.
    pub fn width(&self) -> usize {
        self.width
    }

    /// The number of soft clusters.
    pub fn n_clusters(&self) -> usize {
        self.n_clusters
    }

    /// The batches, in the order of their codes (sorted labels).
    pub fn batches(&self) -> &[String] {
        &self.batches
    }

    /// The objective after the seeding and after each round (harmonypy's
    /// `objective_harmony`).
    pub fn objectives(&self) -> &[f32] {
        &self.objectives
    }

    /// The clustering rounds of each correction round (harmonypy's `kmeans_rounds`).
    pub fn kmeans_rounds(&self) -> &[usize] {
        &self.kmeans_rounds
    }
}

/// What a `harmony_integrate` node computed: the corrected rows of the cells reaching
/// it.
#[derive(Debug, Clone, PartialEq)]
pub struct HarmonyStatistics {
    pub(crate) cells: Arc<Vec<u64>>,
    pub(crate) result: HarmonyResult,
}

impl HarmonyStatistics {
    /// The store table position of each row.
    pub fn cells(&self) -> &[u64] {
        &self.cells
    }

    /// The correction.
    pub fn result(&self) -> &HarmonyResult {
        &self.result
    }
}

/// Harmony on `values` (row-major, `width` values a cell, one row per label of
/// `labels`, each cell's batch) with `params`' settings (its `key`, `embedding` and
/// `into` are not read). Runs its parallel parts on the current rayon pool.
///
/// # Errors
/// `CP-E215` for no cells, a non-finite value, `n_clusters` (or harmonypy's default
/// `min(round(n / 30), 100)`) of 0 or above the cells, a ridge system that is singular
/// (`alpha` 0 when a cluster corrects every batch), or a soft assignment that is not
/// finite (a `sigma` far too small); `CP-E503` if the run is cancelled.
pub fn harmony(
    values: &[f32],
    width: usize,
    labels: &[String],
    params: &HarmonyIntegrate,
    control: &RunControl,
) -> Result<HarmonyResult, CytoplexError> {
    let n = labels.len();
    if n == 0 || width == 0 || values.len() != n * width {
        return Err(invalid(
            "embedding",
            &format!("{n} cells x {width} components"),
            "Harmony needs at least one cell and one component, one row per cell",
            "a plan whose cells reach the step",
        ));
    }
    if let Some(position) = values.iter().position(|value| !value.is_finite()) {
        return Err(invalid(
            "embedding",
            &format!("{}", values[position]),
            &format!("cell {} has a value that is not finite", position / width),
            "a finite embedding",
        ));
    }
    let n_clusters = cluster_count(n, params.n_clusters)?;
    let distinct: BTreeSet<&String> = labels.iter().collect();
    let batches: Vec<String> = distinct.iter().map(|label| (*label).clone()).collect();
    let code: BTreeMap<&String, u32> = distinct
        .into_iter()
        .enumerate()
        .map(|(index, label)| (label, index as u32))
        .collect();
    let batch: Vec<u32> = labels.iter().map(|label| code[label]).collect();
    let mut state = Harmony::new(values, width, batch, batches.len(), n_clusters, params);
    state.run(control)?;
    Ok(HarmonyResult {
        corrected: state.z_corr,
        width,
        n_clusters,
        batches,
        objectives: state.objective_harmony,
        kmeans_rounds: state.kmeans_rounds,
    })
}

/// The number of clusters: `n_clusters`, or harmonypy's `min(round(n / 30), 100)`
/// (Python's `round`, half to even).
fn cluster_count(n: usize, n_clusters: Option<u64>) -> Result<usize, CytoplexError> {
    let k = match n_clusters {
        Some(k) => usize::try_from(k).unwrap_or(usize::MAX),
        None => (n as f64 / 30.0)
            .round_ties_even()
            .min(MAX_DEFAULT_CLUSTERS) as usize,
    };
    if k == 0 || k > n {
        let problem = match n_clusters {
            Some(_) => format!("{n} cells reach the step; each cluster starts at a cell"),
            None => {
                format!("the default, min(round(n / 30), 100), gives {k} clusters for {n} cells")
            }
        };
        return Err(invalid(
            "n_clusters",
            &k.to_string(),
            &problem,
            &format!("an int from 1 to {n}"),
        ));
    }
    Ok(k)
}

/// Harmony's state: the embedding (cell-major), the soft assignments `r` and distances
/// `dist` (cell-major, `k` a cell), the centroids `y` (`k` rows of `d`), and the
/// observed and expected batch weights `o` and `e` (`n_batches` rows of `k`).
struct Harmony {
    n: usize,
    d: usize,
    k: usize,
    n_batches: usize,
    z_orig: Vec<f32>,
    z_corr: Vec<f32>,
    r: Vec<f32>,
    dist: Vec<f32>,
    y: Vec<f32>,
    o: Vec<f32>,
    e: Vec<f32>,
    batch: Vec<u32>,
    /// The cells of each batch, in increasing order.
    batch_cells: Vec<Vec<u32>>,
    batch_sizes: Vec<f32>,
    pr_b: Vec<f32>,
    theta: Vec<f32>,
    sigma: Vec<f32>,
    alpha: f32,
    block_size: f32,
    max_iter_harmony: u64,
    max_iter_kmeans: u64,
    epsilon_kmeans: f32,
    epsilon_harmony: f32,
    rng: Mt19937,
    objective_harmony: Vec<f32>,
    objective_kmeans: Vec<f32>,
    kmeans_rounds: Vec<usize>,
}

impl Harmony {
    // The parameters arrive as harmonypy hands them to its core: rounded to float.
    #[allow(clippy::cast_possible_truncation)]
    fn new(
        values: &[f32],
        width: usize,
        batch: Vec<u32>,
        n_batches: usize,
        k: usize,
        params: &HarmonyIntegrate,
    ) -> Self {
        let n = batch.len();
        let mut batch_cells = vec![Vec::new(); n_batches];
        for (cell, &b) in batch.iter().enumerate() {
            batch_cells[b as usize].push(cell as u32);
        }
        let batch_sizes: Vec<f32> = batch_cells.iter().map(|cells| cells.len() as f32).collect();
        // numpy: (N_b / N).astype(float32) with N_b float32 (NEP 50: a float32 divide).
        let pr_b = batch_sizes.iter().map(|&size| size / n as f32).collect();
        Self {
            n,
            d: width,
            k,
            n_batches,
            z_orig: values.to_vec(),
            z_corr: Vec::new(),
            r: vec![0.0; n * k],
            dist: vec![0.0; n * k],
            y: vec![0.0; k * width],
            o: vec![0.0; n_batches * k],
            e: vec![0.0; n_batches * k],
            batch,
            batch_cells,
            batch_sizes,
            pr_b,
            theta: vec![params.theta as f32; n_batches],
            sigma: vec![params.sigma as f32; k],
            alpha: params.alpha as f32,
            block_size: params.block_size as f32,
            max_iter_harmony: params.max_iter_harmony,
            max_iter_kmeans: params.max_iter_kmeans,
            epsilon_kmeans: params.epsilon_cluster as f32,
            epsilon_harmony: params.epsilon_harmony as f32,
            rng: Mt19937::new(params.seed as u32),
            objective_harmony: Vec::new(),
            objective_kmeans: Vec::new(),
            kmeans_rounds: Vec::new(),
        }
    }

    fn run(&mut self, control: &RunControl) -> Result<(), CytoplexError> {
        self.z_corr = self.z_orig.clone();
        normalise_rows(&mut self.z_corr, self.d);
        // init_cluster
        self.y = self.kmeans_init();
        normalise_rows(&mut self.y, self.d);
        self.assign_without_diversity()?;
        self.rebuild_o_e();
        self.compute_objective();
        self.objective_harmony
            .push(*self.objective_kmeans.last().unwrap_or(&0.0));
        // harmonize
        for _ in 0..self.max_iter_harmony {
            control.check()?;
            self.cluster(control)?;
            self.moe_correct_ridge()?;
            if self.harmony_converged() {
                break;
            }
        }
        Ok(())
    }

    /// harmony2's seeding: a random cell per centroid, then for each the cell with the
    /// smallest `-log(u) / distance` to it (each cell picked once), then Lloyd steps.
    fn kmeans_init(&mut self) -> Vec<f32> {
        let (n, d, k) = (self.n, self.d, self.k);
        let x = &self.z_corr;
        let mut y = vec![0.0_f32; k * d];
        for i in 0..k {
            let position = (self.rng.uniform_f32() * n as f32).round() as usize;
            let position = position.min(n - 1);
            y[i * d..(i + 1) * d].copy_from_slice(&x[position * d..(position + 1) * d]);
        }
        let mut chosen = BTreeSet::new();
        let mut draws = vec![0.0_f32; n];
        let mut prob = vec![0.0_f32; n];
        for i in 0..k {
            for draw in &mut draws {
                *draw = self.rng.uniform_f32();
            }
            let centre = &y[i * d..(i + 1) * d];
            prob.par_chunks_mut(CELLS_PER_TASK)
                .zip(draws.par_chunks(CELLS_PER_TASK))
                .enumerate()
                .for_each(|(task, (prob, draws))| {
                    for (offset, (p, &u)) in prob.iter_mut().zip(draws).enumerate() {
                        let cell = task * CELLS_PER_TASK + offset;
                        let similarity = dot(centre, &x[cell * d..(cell + 1) * d]);
                        let distance = ((1.0 - similarity) * 2.0).abs();
                        *p = (-u.ln()) / (distance + 1e-10);
                    }
                });
            let best = index_min_unchosen(&prob, &chosen);
            chosen.insert(best);
            y[i * d..(i + 1) * d].copy_from_slice(&x[best * d..(best + 1) * d]);
        }
        for _ in 0..LLOYD_STEPS {
            if !lloyd_step(&mut y, x, d, k) {
                break;
            }
        }
        y
    }

    /// `dist` the distances `2 (1 - cosine)` to each centroid and `r` the softmax of
    /// `-dist / sigma` per cell, without the diversity penalty.
    fn assign_without_diversity(&mut self) -> Result<(), CytoplexError> {
        let (d, k) = (self.d, self.k);
        let y_t = transpose(&self.y, k, d);
        let sigma = &self.sigma;
        let z = &self.z_corr;
        let bad = self
            .dist
            .par_chunks_mut(CELLS_PER_TASK * k)
            .zip(self.r.par_chunks_mut(CELLS_PER_TASK * k))
            .enumerate()
            .map(|(task, (dist, r))| {
                let mut bad = false;
                for (offset, (dist, logits)) in dist.chunks_mut(k).zip(r.chunks_mut(k)).enumerate()
                {
                    let cell = task * CELLS_PER_TASK + offset;
                    let x = &z[cell * d..(cell + 1) * d];
                    dist.fill(0.0);
                    for (a, &x_a) in x.iter().enumerate() {
                        for (distance, &y_a) in dist.iter_mut().zip(&y_t[a * k..(a + 1) * k]) {
                            *distance += x_a * y_a;
                        }
                    }
                    for ((distance, logit), &s) in dist.iter_mut().zip(logits.iter_mut()).zip(sigma)
                    {
                        *distance = 2.0 * (1.0 - *distance);
                        *logit = (-*distance) / s;
                    }
                    bad |= !softmax(logits);
                }
                bad
            })
            .reduce(|| false, |left, right| left || right);
        if bad {
            return Err(numerical(
                "the soft assignments' normalizers are not finite and positive",
            ));
        }
        Ok(())
    }

    /// `e` each cluster's total weight times each batch's share of the cells, `o` each
    /// batch's weight in each cluster.
    fn rebuild_o_e(&mut self) {
        let k = self.k;
        let parts: Vec<Vec<f32>> = self
            .r
            .par_chunks(CELLS_PER_TASK * k)
            .map(|r| {
                let mut sum = vec![0.0_f32; k];
                for cell in r.chunks(k) {
                    add_to(&mut sum, cell);
                }
                sum
            })
            .collect();
        let mut totals = vec![0.0_f32; k];
        for part in &parts {
            add_to(&mut totals, part);
        }
        for b in 0..self.n_batches {
            for (expected, &total) in self.e[b * k..(b + 1) * k].iter_mut().zip(&totals) {
                *expected = total * self.pr_b[b];
            }
        }
        let runs: Vec<(usize, &[u32])> = self
            .batch_cells
            .iter()
            .enumerate()
            .flat_map(|(b, cells)| cells.chunks(CELLS_PER_TASK).map(move |run| (b, run)))
            .collect();
        let sums = run_sums(&self.r, k, &runs);
        self.o.fill(0.0);
        for ((b, _), sum) in runs.iter().zip(&sums) {
            add_to(&mut self.o[b * k..(b + 1) * k], sum);
        }
    }

    /// The objective of the assignments and distances (the seeding's).
    fn compute_objective(&mut self) {
        let k = self.k;
        let sigma = &self.sigma;
        let parts: Vec<(f64, f64)> = self
            .r
            .par_chunks(CELLS_PER_TASK * k)
            .zip(self.dist.par_chunks(CELLS_PER_TASK * k))
            .map(|(r, dist)| {
                let (mut error, mut entropy) = (0.0_f64, 0.0_f64);
                for (&r, (&dist, &s)) in r.iter().zip(dist.iter().zip(sigma.iter().cycle())) {
                    error += f64::from(r) * f64::from(dist);
                    if r > 0.0 {
                        entropy += f64::from(s) * f64::from(r * r.ln());
                    }
                }
                (error, entropy)
            })
            .collect();
        let (mut error, mut entropy) = (0.0, 0.0);
        for (part_error, part_entropy) in parts {
            error += part_error;
            entropy += part_entropy;
        }
        self.record_objective(error, entropy);
    }

    /// Add the cross-entropy term to `error` and `entropy` and record the objective.
    #[allow(clippy::cast_possible_truncation)]
    fn record_objective(&mut self, error: f64, entropy: f64) {
        let k = self.k;
        let norm = 2000.0_f32 / self.n as f32;
        let mut cross = 0.0_f64;
        for b in 0..self.n_batches {
            for cluster in 0..k {
                let expected = self.e[b * k + cluster];
                let observed = self.o[b * k + cluster];
                let ratio = (observed + expected + 1.0) / (2.0 * expected + 1.0);
                let term = ratio.ln() * self.theta[b] * self.sigma[cluster] * observed;
                cross += f64::from(term);
            }
        }
        self.objective_kmeans
            .push((error as f32 + entropy as f32 + cross as f32) * norm);
    }

    /// One correction round's clustering: rounds of reassignment until the objective
    /// settles (over a window) or `max_iter_kmeans`.
    fn cluster(&mut self, control: &RunControl) -> Result<(), CytoplexError> {
        if self.objective_harmony.len() > 1 {
            normalise_rows(&mut self.z_corr, self.d);
            self.assign_without_diversity()?;
            self.rebuild_o_e();
        }
        let mut rounds = 0;
        for i in 0..self.max_iter_kmeans as usize {
            control.check()?;
            let (error, entropy) = self.update_r()?;
            self.record_objective(error, entropy);
            rounds = i + 1;
            if i > WINDOW && self.kmeans_converged() {
                break;
            }
        }
        self.kmeans_rounds.push(rounds);
        self.objective_harmony
            .push(*self.objective_kmeans.last().unwrap_or(&0.0));
        Ok(())
    }

    /// Reassign every cell once, a block at a time in a shuffled order, with the batch
    /// weights of the other cells; returns the cells' error and entropy terms.
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    fn update_r(&mut self) -> Result<(f64, f64), CytoplexError> {
        let (n, k) = (self.n, self.k);
        let mut order: Vec<u32> = (0..n as u32).collect();
        self.rng.shuffle(&mut order);
        let n_blocks = (1.0 / f64::from(self.block_size)).ceil() as usize;
        let cells_per_block = ((n as f32 * self.block_size) as usize).max(1);
        let (mut error, mut entropy) = (0.0_f64, 0.0_f64);
        let mut log_div = vec![0.0_f32; self.n_batches * k];
        for i in 0..n_blocks {
            let first = i * cells_per_block;
            if first >= n {
                break;
            }
            let last = if i == n_blocks - 1 {
                n - 1
            } else {
                ((i + 1) * cells_per_block - 1).min(n - 1)
            };
            let runs = self.group_block(&order[first..=last]);
            // Take the block's cells out of o and e.
            let before = run_sums(&self.r, k, &runs);
            self.move_block(&runs, &before, false);
            // e and o stay as they are while the block is reassigned.
            for b in 0..self.n_batches {
                let theta = self.theta[b];
                for cluster in 0..k {
                    let expected = self.e[b * k + cluster];
                    let observed = self.o[b * k + cluster];
                    let diff = (2.0 * expected + 1.0).ln() - (observed + expected + 1.0).ln();
                    log_div[b * k + cluster] = diff * theta;
                }
            }
            let reassigned = self.reassign(&runs, &log_div);
            let mut after = Vec::with_capacity(runs.len());
            for ((_, cells), run) in runs.iter().zip(reassigned) {
                if run.bad {
                    return Err(numerical(
                        "the soft assignments' normalizers are not finite and positive",
                    ));
                }
                for (&cell, column) in cells.iter().zip(run.r.chunks(k)) {
                    let cell = cell as usize;
                    self.r[cell * k..(cell + 1) * k].copy_from_slice(column);
                }
                error += run.error;
                entropy += run.entropy;
                after.push(run.sums);
            }
            // Put them back.
            self.move_block(&runs, &after, true);
        }
        Ok((error, entropy))
    }

    /// The block's cells grouped by batch (stably), in runs of at most
    /// [`CELLS_PER_TASK`].
    fn group_block(&self, cells: &[u32]) -> Vec<(usize, Vec<u32>)> {
        let mut by_batch = vec![Vec::new(); self.n_batches];
        for &cell in cells {
            by_batch[self.batch[cell as usize] as usize].push(cell);
        }
        by_batch
            .into_iter()
            .enumerate()
            .flat_map(|(b, cells)| {
                cells
                    .chunks(CELLS_PER_TASK)
                    .map(|run| (b, run.to_vec()))
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// Subtract (or add) the runs' assignment sums from `o` and their total times each
    /// batch's share from `e`.
    fn move_block(&mut self, runs: &[(usize, Vec<u32>)], sums: &[Vec<f32>], add: bool) {
        let k = self.k;
        let mut totals = vec![0.0_f32; k];
        for ((b, _), sum) in runs.iter().zip(sums) {
            let observed = &mut self.o[b * k..(b + 1) * k];
            for (o, &s) in observed.iter_mut().zip(sum) {
                if add {
                    *o += s;
                } else {
                    *o -= s;
                }
            }
            add_to(&mut totals, sum);
        }
        for b in 0..self.n_batches {
            let share = self.pr_b[b];
            for (expected, &total) in self.e[b * k..(b + 1) * k].iter_mut().zip(&totals) {
                let moved = total * share;
                if add {
                    *expected += moved;
                } else {
                    *expected -= moved;
                }
            }
        }
    }

    /// The new assignments of each run's cells: logits from the distances plus the
    /// diversity penalty of the run's batch, then a softmax.
    fn reassign(&self, runs: &[(usize, Vec<u32>)], log_div: &[f32]) -> Vec<RunAssignments> {
        let k = self.k;
        runs.par_iter()
            .map(|(b, cells)| {
                let penalty = &log_div[b * k..(b + 1) * k];
                let mut run = RunAssignments {
                    r: vec![0.0; cells.len() * k],
                    sums: vec![0.0; k],
                    error: 0.0,
                    entropy: 0.0,
                    bad: false,
                };
                for (&cell, logits) in cells.iter().zip(run.r.chunks_mut(k)) {
                    let cell = cell as usize;
                    let dist = &self.dist[cell * k..(cell + 1) * k];
                    for (((logit, &distance), &s), &penalty) in
                        logits.iter_mut().zip(dist).zip(&self.sigma).zip(penalty)
                    {
                        *logit = (-distance) / s + penalty;
                    }
                    let max_logit = logits.iter().fold(f32::NEG_INFINITY, |max, &value| {
                        if value > max { value } else { max }
                    });
                    let (mut weighted, mut weighted_shifted) = (0.0_f64, 0.0_f64);
                    for (logit, &s) in logits.iter_mut().zip(&self.sigma) {
                        let shifted = *logit - max_logit;
                        let exponential = shifted.exp();
                        *logit = exponential;
                        let weight = f64::from(s) * f64::from(exponential);
                        weighted += weight;
                        weighted_shifted += weight * f64::from(shifted);
                    }
                    let total = accumulate(logits);
                    if !(total.is_finite() && total > 0.0) {
                        run.bad = true;
                        continue;
                    }
                    let mut cell_error = 0.0_f64;
                    for ((logit, sum), &distance) in
                        logits.iter_mut().zip(run.sums.iter_mut()).zip(dist)
                    {
                        let p = *logit / total;
                        *logit = p;
                        *sum += p;
                        cell_error += f64::from(p) * f64::from(distance);
                    }
                    run.error += cell_error;
                    run.entropy +=
                        (weighted_shifted - f64::from(total).ln() * weighted) / f64::from(total);
                }
                run
            })
            .collect()
    }

    /// Whether the clustering objective, summed over the last [`WINDOW`] rounds,
    /// changed by less than `epsilon_cluster` (relative) from the window before.
    fn kmeans_converged(&self) -> bool {
        let objectives = &self.objective_kmeans;
        let n = objectives.len();
        if n <= WINDOW + 1 {
            return false;
        }
        let (mut old, mut new) = (0.0_f32, 0.0_f32);
        for i in 0..WINDOW {
            old += objectives[n - 2 - i];
            new += objectives[n - 1 - i];
        }
        (old - new).abs() / old.abs() < self.epsilon_kmeans
    }

    /// Whether the last correction round lowered the objective by less than
    /// `epsilon_harmony` (relative).
    fn harmony_converged(&self) -> bool {
        let objectives = &self.objective_harmony;
        let n = objectives.len();
        if n < 2 {
            return false;
        }
        let (old, new) = (objectives[n - 2], objectives[n - 1]);
        if !old.is_finite() || !new.is_finite() || !self.epsilon_harmony.is_finite() {
            return false;
        }
        if old == 0.0 {
            return new == 0.0;
        }
        let delta = (old - new) / old.abs();
        (0.0..self.epsilon_harmony).contains(&delta)
    }

    /// The correction: per cluster, a ridge regression of the original coordinates on
    /// the batches it holds, then every cell moved by its assignment-weighted batch
    /// directions; the intercepts become the centroids.
    fn moe_correct_ridge(&mut self) -> Result<(), CytoplexError> {
        let (d, k, n_batches) = (self.d, self.k, self.n_batches);
        // The batches each cluster corrects: those whose mean assignment passes the
        // cutoff, when there are at least two.
        let keeps: Vec<Vec<usize>> = (0..k)
            .map(|cluster| {
                let keep: Vec<usize> = (0..n_batches)
                    .filter(|&b| {
                        self.o[b * k + cluster] / self.batch_sizes[b] > BATCH_PROPORTION_CUTOFF
                    })
                    .collect();
                if keep.len() > 1 { keep } else { Vec::new() }
            })
            .collect();
        let mut used = vec![false; n_batches];
        for &b in keeps.iter().flatten() {
            used[b] = true;
        }
        let sums = self.batch_coordinate_sums(&used);
        let solved: Vec<Option<RidgeSolution>> = keeps
            .par_iter()
            .enumerate()
            .map(|(cluster, keep)| {
                if keep.is_empty() {
                    return Ok(None);
                }
                self.solve_ridge(cluster, keep, &sums).map(Some)
            })
            .collect::<Result<_, CytoplexError>>()?;
        let mut directions: Vec<Option<Vec<f32>>> = used
            .iter()
            .map(|&used| used.then(|| vec![0.0_f32; k * d]))
            .collect();
        for (cluster, solution) in solved.into_iter().enumerate() {
            let Some(solution) = solution else { continue };
            self.y[cluster * d..(cluster + 1) * d].copy_from_slice(&solution.centroid);
            for (b, direction) in keeps[cluster].iter().zip(solution.directions) {
                if let Some(directions) = &mut directions[*b] {
                    directions[cluster * d..(cluster + 1) * d].copy_from_slice(&direction);
                }
            }
        }
        // z_corr = z_orig - sum over clusters of r * the cell's batch direction.
        let (z_orig, r, batch) = (&self.z_orig, &self.r, &self.batch);
        self.z_corr
            .par_chunks_mut(CELLS_PER_TASK * d)
            .enumerate()
            .for_each(|(task, rows)| {
                let mut sum = vec![0.0_f32; d];
                for (offset, out) in rows.chunks_mut(d).enumerate() {
                    let cell = task * CELLS_PER_TASK + offset;
                    let z = &z_orig[cell * d..(cell + 1) * d];
                    let Some(direction) = &directions[batch[cell] as usize] else {
                        out.copy_from_slice(z);
                        continue;
                    };
                    sum.fill(0.0);
                    for (cluster, &weight) in r[cell * k..(cell + 1) * k].iter().enumerate() {
                        for (s, &m) in sum
                            .iter_mut()
                            .zip(&direction[cluster * d..(cluster + 1) * d])
                        {
                            *s += m * weight;
                        }
                    }
                    for ((out, &z), &s) in out.iter_mut().zip(z).zip(&sum) {
                        *out = z - s;
                    }
                }
            });
        normalise_rows(&mut self.y, d);
        Ok(())
    }

    /// For each batch in use: per cluster, the assignment-weighted sum of the original
    /// coordinates (`k` rows of `d`) and the cluster's total weight (`k` more), summed
    /// in `f64` over runs of the batch's cells (at least 1,024, about 1,024 runs in
    /// all), the runs added in order.
    fn batch_coordinate_sums(&self, used: &[bool]) -> Vec<Option<Vec<f64>>> {
        let (n, d, k) = (self.n, self.d, self.k);
        let run_size = CELLS_PER_TASK.max(n.div_ceil(1024));
        let runs: Vec<(usize, &[u32])> = self
            .batch_cells
            .iter()
            .enumerate()
            .filter(|(b, _)| used[*b])
            .flat_map(|(b, cells)| cells.chunks(run_size).map(move |run| (b, run)))
            .collect();
        let (z, r) = (&self.z_orig, &self.r);
        let parts: Vec<Vec<f64>> = runs
            .par_iter()
            .map(|(_, cells)| {
                // sums[i * k + cluster] for coordinate i, then the k totals.
                let mut sums = vec![0.0_f64; (d + 1) * k];
                let mut weights = vec![0.0_f64; CELLS_PER_PASS * k];
                for group in cells.chunks(CELLS_PER_PASS) {
                    let mut rows: [&[f32]; CELLS_PER_PASS] = [&[]; CELLS_PER_PASS];
                    for slot in 0..CELLS_PER_PASS {
                        let weights = &mut weights[slot * k..(slot + 1) * k];
                        match group.get(slot) {
                            Some(&cell) => {
                                let cell = cell as usize;
                                rows[slot] = &z[cell * d..(cell + 1) * d];
                                let totals = &mut sums[d * k..];
                                for ((weight, total), &value) in weights
                                    .iter_mut()
                                    .zip(totals.iter_mut())
                                    .zip(&r[cell * k..(cell + 1) * k])
                                {
                                    *weight = f64::from(value);
                                    *total += *weight;
                                }
                            }
                            None => {
                                rows[slot] = rows[0];
                                weights.fill(0.0);
                            }
                        }
                    }
                    add_outer_products(&mut sums[..d * k], k, &weights, &rows);
                }
                sums
            })
            .collect();
        let mut by_batch: Vec<Option<Vec<f64>>> = vec![None; self.n_batches];
        for ((b, _), part) in runs.iter().zip(parts) {
            match &mut by_batch[*b] {
                Some(sum) => {
                    for (sum, value) in sum.iter_mut().zip(part) {
                        *sum += value;
                    }
                }
                None => by_batch[*b] = Some(part),
            }
        }
        by_batch
    }

    /// Cluster `cluster`'s ridge system for the batches `keep` (one row for the
    /// intercept, one per batch: an arrowhead, solved by eliminating the batches'
    /// diagonal block), as harmonypy's `solve_ridge_cluster` with one batch column.
    #[allow(clippy::cast_possible_truncation)]
    fn solve_ridge(
        &self,
        cluster: usize,
        keep: &[usize],
        sums: &[Option<Vec<f64>>],
    ) -> Result<RidgeSolution, CytoplexError> {
        let (d, k) = (self.d, self.k);
        let mut total = 0.0_f64;
        let mut coupling = Vec::with_capacity(keep.len());
        let mut diagonal = Vec::with_capacity(keep.len());
        let mut right: Vec<Vec<f64>> = Vec::with_capacity(keep.len());
        let mut intercept = vec![0.0_f64; d];
        for &b in keep {
            let Some(sum) = &sums[b] else {
                return Err(numerical("a batch's sums are missing"));
            };
            let weight = sum[d * k + cluster];
            total += weight;
            coupling.push(weight);
            let penalty = f64::from(self.alpha * self.e[b * k + cluster]);
            diagonal.push(weight + penalty);
            right.push((0..d).map(|i| sum[i * k + cluster]).collect());
        }
        for row in &right {
            for (value, &add) in intercept.iter_mut().zip(row) {
                *value += add;
            }
        }
        let mut pivot = total;
        let largest_diagonal = pivot;
        for ((&c, &diag), row) in coupling.iter().zip(&diagonal).zip(&right) {
            if c == 0.0 {
                continue;
            }
            let scale = c / diag;
            pivot -= scale * c;
            for (value, &r) in intercept.iter_mut().zip(row) {
                *value -= scale * r;
            }
        }
        // Also refuses a pivot that is NaN.
        if pivot.partial_cmp(&(1e-10 * largest_diagonal)) != Some(std::cmp::Ordering::Greater) {
            return Err(invalid(
                "alpha",
                &self.alpha.to_string(),
                "Harmony's ridge system is singular (a cluster corrects every batch with no \
                 penalty)",
                "a positive alpha (harmonypy's default is 0.2)",
            ));
        }
        // The Cholesky solve of the 1 x 1 system: divide by its square root twice.
        let root = pivot.sqrt();
        for value in &mut intercept {
            *value /= root;
        }
        for value in &mut intercept {
            *value /= root;
        }
        let centroid = intercept.iter().map(|&value| value as f32).collect();
        let directions = coupling
            .iter()
            .zip(&diagonal)
            .zip(&right)
            .map(|((&c, &diag), row)| {
                row.iter()
                    .zip(&intercept)
                    .map(|(&r, &w)| {
                        let value = if c == 0.0 { r } else { r - c * w };
                        (value / diag) as f32
                    })
                    .collect()
            })
            .collect();
        Ok(RidgeSolution {
            centroid,
            directions,
        })
    }
}

/// One run's new assignments (cell-major), their sums, and the cells' objective terms.
struct RunAssignments {
    r: Vec<f32>,
    sums: Vec<f32>,
    error: f64,
    entropy: f64,
    bad: bool,
}

/// A cluster's centroid and its kept batches' directions.
struct RidgeSolution {
    centroid: Vec<f32>,
    directions: Vec<Vec<f32>>,
}

/// Per run (cells of one batch), the sum of the cells' rows of `values` (`width` a
/// row), in cell order.
fn run_sums<R: AsRef<[u32]> + Sync>(
    values: &[f32],
    width: usize,
    runs: &[(usize, R)],
) -> Vec<Vec<f32>> {
    runs.par_iter()
        .map(|(_, cells)| {
            let mut sum = vec![0.0_f32; width];
            for &cell in cells.as_ref() {
                let cell = cell as usize;
                add_to(&mut sum, &values[cell * width..(cell + 1) * width]);
            }
            sum
        })
        .collect()
}

/// `sums[i * k + cluster] += sum over the pass's cells of rows[c][i] * weights[c][cluster]`
/// (harmonypy's `add_outer_products`, four cells a pass).
fn add_outer_products(
    sums: &mut [f64],
    k: usize,
    weights: &[f64],
    rows: &[&[f32]; CELLS_PER_PASS],
) {
    let (w0, rest) = weights.split_at(k);
    let (w1, rest) = rest.split_at(k);
    let (w2, w3) = rest.split_at(k);
    for (i, row) in sums.chunks_mut(k).enumerate() {
        let (z0, z1, z2, z3) = (
            f64::from(rows[0][i]),
            f64::from(rows[1][i]),
            f64::from(rows[2][i]),
            f64::from(rows[3][i]),
        );
        for (cluster, sum) in row.iter_mut().enumerate() {
            *sum += z0 * w0[cluster] + z1 * w1[cluster] + z2 * w2[cluster] + z3 * w3[cluster];
        }
    }
}

/// One Lloyd step on `means` (`k` rows of `d`), as Armadillo's `kmeans` with
/// `keep_existing`: each cell to its nearest mean (squared distance, the first on
/// ties), each mean the average of its cells in cell order; a mean with no cell takes
/// the last cell of a mean with at least two, the highest-numbered first. Returns false
/// (leaving `means` as they were) where Armadillo would draw a random cell instead, or
/// on a mean that is not finite.
fn lloyd_step(means: &mut [f32], x: &[f32], d: usize, k: usize) -> bool {
    let assignment: Vec<u32> = x
        .par_chunks(CELLS_PER_TASK * d)
        .flat_map_iter(|rows| {
            rows.chunks(d).map(|row| {
                let mut best = 0;
                let mut min_distance = f32::INFINITY;
                for (mean, centre) in means.chunks(d).enumerate() {
                    let distance = squared_distance(row, centre);
                    if distance < min_distance {
                        min_distance = distance;
                        best = mean as u32;
                    }
                }
                best
            })
        })
        .collect();
    let mut members = vec![Vec::new(); k];
    for (cell, &mean) in assignment.iter().enumerate() {
        members[mean as usize].push(cell);
    }
    let mut new_means: Vec<f32> = members
        .par_iter()
        .flat_map_iter(|cells| {
            let mut sum = vec![0.0_f32; d];
            for &cell in cells {
                add_to(&mut sum, &x[cell * d..(cell + 1) * d]);
            }
            let count = cells.len() as f32;
            sum.into_iter()
                .map(move |value| if count >= 1.0 { value / count } else { 0.0 })
        })
        .collect();
    let dead: Vec<usize> = (0..k).filter(|&mean| members[mean].is_empty()).collect();
    if !dead.is_empty() {
        let live: Vec<usize> = (0..k)
            .rev()
            .filter(|&mean| members[mean].len() >= 2)
            .collect();
        if live.len() < dead.len() {
            return false;
        }
        for (&dead, &live) in dead.iter().zip(&live) {
            let Some(&cell) = members[live].last() else {
                return false;
            };
            new_means[dead * d..(dead + 1) * d].copy_from_slice(&x[cell * d..(cell + 1) * d]);
        }
    }
    if new_means.iter().any(|value| !value.is_finite()) || new_means.len() != means.len() {
        return false;
    }
    means.copy_from_slice(&new_means);
    true
}

/// Armadillo's squared distance as harmonypy unrolls it: the even and odd coordinates
/// summed apart (an odd last one with the even), then added.
fn squared_distance(row: &[f32], centre: &[f32]) -> f32 {
    let (mut even, mut odd) = (0.0_f32, 0.0_f32);
    let (row_pairs, _) = row.as_chunks::<2>();
    let (centre_pairs, _) = centre.as_chunks::<2>();
    for (a, b) in row_pairs.iter().zip(centre_pairs) {
        let (first, second) = (a[0] - b[0], a[1] - b[1]);
        even += first * first;
        odd += second * second;
    }
    if row.len() % 2 == 1 {
        let last = row[row.len() - 1] - centre[centre.len() - 1];
        even += last * last;
    }
    even + odd
}

/// The dot product in eight partial sums combined in a fixed order (harmonypy's `dot`).
fn dot(a: &[f32], b: &[f32]) -> f32 {
    let mut acc = [0.0_f32; 8];
    let (a_blocks, _) = a.as_chunks::<8>();
    let (b_blocks, _) = b.as_chunks::<8>();
    for (a, b) in a_blocks.iter().zip(b_blocks) {
        for lane in 0..8 {
            acc[lane] += a[lane] * b[lane];
        }
    }
    let tail = a.len() - a.len() % 8;
    for (lane, (x, y)) in a[tail..].iter().zip(&b[tail..]).enumerate() {
        acc[lane] += x * y;
    }
    ((acc[0] + acc[1]) + (acc[2] + acc[3])) + ((acc[4] + acc[5]) + (acc[6] + acc[7]))
}

/// The sum of `values` in two interleaved partial sums (Armadillo's `sum` order).
fn accumulate(values: &[f32]) -> f32 {
    let (mut first, mut second) = (0.0_f32, 0.0_f32);
    let (pairs, remainder) = values.as_chunks::<2>();
    for pair in pairs {
        first += pair[0];
        second += pair[1];
    }
    if let [last] = remainder {
        first += last;
    }
    first + second
}

/// A softmax of `logits` in place; false (leaving them unnormalised) if the sum is not
/// finite and positive.
fn softmax(logits: &mut [f32]) -> bool {
    let max_logit = logits.iter().fold(
        f32::NEG_INFINITY,
        |max, &value| {
            if value > max { value } else { max }
        },
    );
    for logit in logits.iter_mut() {
        *logit = (*logit - max_logit).exp();
    }
    let total = accumulate(logits);
    if !(total.is_finite() && total > 0.0) {
        return false;
    }
    for logit in logits.iter_mut() {
        *logit /= total;
    }
    true
}

/// Each row of `values` (`width` a row) scaled to unit length; the squares summed in
/// `f64`, a zero row left as it is.
#[allow(clippy::cast_possible_truncation)]
fn normalise_rows(values: &mut [f32], width: usize) {
    values
        .par_chunks_mut(CELLS_PER_TASK * width)
        .for_each(|rows| {
            for row in rows.chunks_mut(width) {
                let sum: f64 = row
                    .iter()
                    .map(|&value| f64::from(value) * f64::from(value))
                    .fold(0.0, |sum, square| sum + square);
                if sum == 0.0 {
                    continue;
                }
                let norm = sum.sqrt() as f32;
                for value in row.iter_mut() {
                    *value /= norm;
                }
            }
        });
}

/// `rows` x `columns` row-major, transposed.
fn transpose(values: &[f32], rows: usize, columns: usize) -> Vec<f32> {
    let mut transposed = vec![0.0_f32; values.len()];
    for row in 0..rows {
        for column in 0..columns {
            transposed[column * rows + row] = values[row * columns + column];
        }
    }
    transposed
}

fn add_to(sum: &mut [f32], values: &[f32]) {
    for (sum, &value) in sum.iter_mut().zip(values) {
        *sum += value;
    }
}

/// The position of the first smallest value not in `chosen` (the first position not in
/// `chosen` if all their values are NaN or infinite; 0 if every position is chosen).
fn index_min_unchosen(values: &[f32], chosen: &BTreeSet<usize>) -> usize {
    let mut best = None;
    let mut min = f32::INFINITY;
    for (position, &value) in values.iter().enumerate() {
        if (value < min || best.is_none()) && !chosen.contains(&position) {
            if value < min {
                min = value;
            }
            best = Some(position);
        }
    }
    best.unwrap_or(0)
}

fn invalid(parameter: &str, value: &str, problem: &str, accepted: &str) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: "harmony_integrate".to_owned(),
        parameter: parameter.to_owned(),
        value: value.to_owned(),
        problem: problem.to_owned(),
        accepted: accepted.to_owned(),
    }
}

fn numerical(problem: &str) -> CytoplexError {
    invalid(
        "sigma",
        "the given sigma",
        &format!("Harmony's arithmetic broke down: {problem}"),
        "a larger sigma (harmonypy's default is 0.1) on an embedding of normal scale",
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two batches of three blobs each in 10 dimensions; batch "b" shifted.
    fn blobs(n_per_blob: usize) -> (Vec<f32>, Vec<String>) {
        let d = 10;
        let mut rng = Mt19937::new(3);
        let mut values = Vec::new();
        let mut labels = Vec::new();
        for (b, label) in ["a", "b"].iter().enumerate() {
            for blob in 0..3 {
                for _ in 0..n_per_blob {
                    for i in 0..d {
                        let centre = if i == blob { 5.0 } else { 0.0 };
                        let shift = if b == 1 && i == 4 { 3.0 } else { 0.0 };
                        let noise = rng.uniform_f32() - 0.5;
                        values.push(centre + shift + noise);
                    }
                    labels.push((*label).to_owned());
                }
            }
        }
        (values, labels)
    }

    fn params() -> HarmonyIntegrate {
        HarmonyIntegrate::new("batch", "X_pca")
    }

    #[test]
    fn the_same_bits_on_one_and_many_threads() {
        let (values, labels) = blobs(700);
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| harmony(&values, 10, &labels, &params(), &RunControl::new()))
                .unwrap()
        };
        let one = run(1);
        for threads in [2, 3, 8] {
            let many = run(threads);
            assert_eq!(
                one.corrected()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                many.corrected()
                    .iter()
                    .map(|value| value.to_bits())
                    .collect::<Vec<_>>(),
                "{threads} threads"
            );
            assert_eq!(one.objectives(), many.objectives());
        }
    }

    #[test]
    fn the_batches_mix_after_correction() {
        let (values, labels) = blobs(200);
        let result = harmony(&values, 10, &labels, &params(), &RunControl::new()).unwrap();
        assert_eq!(result.batches(), ["a", "b"]);
        assert_eq!(result.n_clusters(), 40);
        // The shift along coordinate 4 between the batches mostly goes.
        let mean = |values: &[f32], batch: &str| {
            let rows: Vec<f32> = values
                .chunks(10)
                .zip(&labels)
                .filter(|(_, label)| *label == batch)
                .map(|(row, _)| row[4])
                .collect();
            rows.iter().sum::<f32>() / rows.len() as f32
        };
        let before = mean(&values, "b") - mean(&values, "a");
        let after = mean(result.corrected(), "b") - mean(result.corrected(), "a");
        assert!(before > 2.5, "{before}");
        assert!(after.abs() < before / 4.0, "{before} -> {after}");
        assert!(result.objectives().len() >= 2);
    }

    #[test]
    fn one_batch_is_left_as_it_is() {
        let (values, _) = blobs(50);
        let labels = vec!["a".to_owned(); values.len() / 10];
        let result = harmony(&values, 10, &labels, &params(), &RunControl::new()).unwrap();
        assert_eq!(result.corrected(), &values[..]);
    }

    #[test]
    fn as_many_clusters_as_cells_finish() {
        // The seeding's last free cell often holds the largest value too: the draw must
        // still find it (it looped forever, issue #6). On a thread, so that a loop fails
        // the test instead of hanging it.
        let (done, finished) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            for n in 2..=12_usize {
                for seed in 0..6_u32 {
                    let mut rng = Mt19937::new(seed);
                    let values: Vec<f32> = (0..n * 3).map(|_| rng.uniform_f32() - 0.5).collect();
                    let labels: Vec<String> = (0..n).map(|cell| (cell % 3).to_string()).collect();
                    let mut params = params();
                    params.n_clusters = Some(n as u64);
                    params.seed = u64::from(seed);
                    let result = harmony(&values, 3, &labels, &params, &RunControl::new());
                    let corrected = result.map(|result| result.corrected().to_vec());
                    done.send((n, seed, corrected)).unwrap();
                }
            }
        });
        for _ in 0..11 * 6 {
            let (n, seed, corrected) = finished
                .recv_timeout(std::time::Duration::from_secs(60))
                .expect("the seeding finishes");
            let corrected = corrected.unwrap();
            assert_eq!(corrected.len(), n * 3);
            assert!(
                corrected.iter().all(|value| value.is_finite()),
                "{n} cells, seed {seed}"
            );
        }
    }

    #[test]
    fn the_smallest_value_is_taken_from_the_free_cells() {
        let chosen = BTreeSet::from([0, 2]);
        assert_eq!(index_min_unchosen(&[0.1, 3.0, 0.2, 2.0, 2.0], &chosen), 3);
        // The one free cell holds the largest value, or no comparable one.
        for last in [5.0, f32::INFINITY, f32::NAN] {
            assert_eq!(index_min_unchosen(&[5.0, last, 5.0], &chosen), 1);
        }
    }

    #[test]
    fn bad_inputs_are_coded() {
        let labels = vec!["a".to_owned(); 10];
        let values = vec![1.0_f32; 100];
        // round(10 / 30) = 0 clusters.
        let error = harmony(&values, 10, &labels, &params(), &RunControl::new()).unwrap_err();
        assert_eq!(error.code(), "CP-E215");
        assert!(error.to_string().contains("n_clusters"), "{error}");
        let mut nan = values.clone();
        nan[3] = f32::NAN;
        let error = harmony(&nan, 10, &labels, &params(), &RunControl::new()).unwrap_err();
        assert!(error.to_string().contains("not finite"), "{error}");
        let mut alpha_zero = params();
        alpha_zero.alpha = 0.0;
        let (values, labels) = blobs(100);
        let error = harmony(&values, 10, &labels, &alpha_zero, &RunControl::new()).unwrap_err();
        assert!(error.to_string().contains("singular"), "{error}");
    }

    #[test]
    fn python_rounding_picks_the_default_cluster_count() {
        assert_eq!(cluster_count(45, None).unwrap(), 2); // round(1.5) = 2
        assert_eq!(cluster_count(75, None).unwrap(), 2); // round(2.5) = 2
        assert_eq!(cluster_count(100_000, None).unwrap(), 100);
        assert!(cluster_count(15, None).is_err()); // round(0.5) = 0
        assert_eq!(cluster_count(15, Some(3)).unwrap(), 3);
    }
}
