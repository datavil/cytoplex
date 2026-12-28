//! Weighted nearest neighbours (issue #62): one neighbour graph from two embeddings of the
//! same cells, Seurat's `FindMultiModalNeighbors` (Hao et al. 2021).
//!
//! Does: scale every row of both embeddings to length 1; then
//! 1. in each modality, find each cell's `n_neighbors` nearest cells, itself included, and
//!    from the cells that share the fewest neighbours with it, but at least one, a bandwidth
//!    ([`Modality::bandwidth`]);
//! 2. weigh the modalities per cell ([`weigh`]): the more a modality's own neighbours tell
//!    about the cell in it than the other modality's neighbours do, the higher its weight;
//! 3. among the `n_candidates` nearest cells of either modality, take the `n_neighbors` most
//!    similar by the weighted sum of both modalities' kernels ([`Weighted::rank`]);
//! 4. connect the cells that share enough of those neighbours ([`shared_neighbors`],
//!    Seurat's `wsnn`).
//!
//! The searches are exact with ties to the earlier cell, and everything else is computed for
//! each cell alone in `f64`: the same bits on any number of threads (R11). The candidates
//! are searched for [`WINDOW_CELLS`] cells at a time and never held for all, so beside the
//! embeddings the memory is about 48 bytes per cell and neighbour (cytoplex-plan's estimate
//! has the count). A bandwidth of 0 makes a kernel 1 at distance 0 and 0 elsewhere, its
//! limit, where Seurat divides by 0.
//! Does not: weight the graph for UMAP (`connectivities.rs`), take more than two
//! modalities, or search approximately (Seurat's Annoy misses some neighbours).

use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use cytoplex_error::CytoplexError;
use cytoplex_plan::{Metric, WeightedNeighbors};
use cytoplex_store::FloatValues;
use rayon::prelude::*;

use crate::connectivities::{ConnectivityGraph, connectivities};
use crate::neighbors::NeighborGraph;
use crate::neighbors_between::Points;
use crate::run_control::RunControl;

/// The most cells whose candidates are searched and ranked together, and the most
/// candidates of a modality they may have in all (fewer cells then, but at least 16).
const WINDOW_CELLS: usize = 4096;
const WINDOW_CANDIDATES: usize = 8 << 20;
/// Cells a parallel task computes together (one cancellation check each).
const TASK_CELLS: usize = 64;
/// Added to the other modality's kernel in a score (Seurat's `cross.contant.list`).
const CROSS_CONSTANT: f64 = 1e-4;
/// The largest score of a modality (Seurat's `MinMax`).
const LARGEST_SCORE: f64 = 200.0;

/// What a `weighted_neighbors` node computed, over the rows of the embeddings it read.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightedNeighborStatistics {
    pub(crate) cells: Arc<Vec<u64>>,
    pub(crate) result: WeightedNeighborGraphs,
}

impl WeightedNeighborStatistics {
    /// The store table position of each graph row (and column).
    pub fn cells(&self) -> &[u64] {
        &self.cells
    }

    /// The graphs and the weights.
    pub fn result(&self) -> &WeightedNeighborGraphs {
        &self.result
    }
}

/// The graphs of [`weighted_neighbors`] and the weights of the two modalities.
#[derive(Debug, Clone, PartialEq)]
pub struct WeightedNeighborGraphs {
    distances: NeighborGraph,
    connectivities: ConnectivityGraph,
    shared: ConnectivityGraph,
    weights: [Vec<f32>; 2],
}

impl WeightedNeighborGraphs {
    /// Each cell's neighbours in both modalities together (Seurat's `weighted.nn`).
    pub fn distances(&self) -> &NeighborGraph {
        &self.distances
    }

    /// UMAP's fuzzy weights on [`WeightedNeighborGraphs::distances`].
    pub fn connectivities(&self) -> &ConnectivityGraph {
        &self.connectivities
    }

    /// The share of neighbours two cells have in common (Seurat's `wsnn`), without the
    /// cells themselves.
    pub fn shared(&self) -> &ConnectivityGraph {
        &self.shared
    }

    /// Each cell's weight of the first and of the second modality, which add up to 1.
    pub fn weights(&self) -> &[Vec<f32>; 2] {
        &self.weights
    }
}

/// The weighted nearest neighbours of the rows of two embeddings (row-major, each with its
/// width), as `params` asks (its names are used in errors only), on the current rayon pool.
///
/// # Errors
/// `CP-E215` unless there are more rows than `n_neighbors`, every value is finite, and the
/// shared neighbours stay within [`WeightedNeighbors::shared_bound`]; `CP-E503` if the run
/// was cancelled.
pub(crate) fn weighted_neighbors(
    embeddings: [(&FloatValues, usize); 2],
    params: &WeightedNeighbors,
    control: &RunControl,
) -> Result<WeightedNeighborGraphs, CytoplexError> {
    let (values, width) = embeddings[0];
    let n_cells = values.len() / width;
    let k = usize::try_from(params.n_neighbors).unwrap_or(usize::MAX);
    if n_cells <= k {
        return Err(invalid(
            "n_neighbors",
            &params.n_neighbors.to_string(),
            &format!("{n_cells} cells reach the step, and a cell needs that many others"),
            &format!("an int from 2 to {}, or more cells", n_cells.max(3) - 1),
        ));
    }
    if u32::try_from(n_cells).is_err() {
        return Err(invalid(
            "embeddings",
            &format!("{n_cells} cells"),
            "graph indices are uint32 (format.md §7)",
            "fewer than 2^32 cells",
        ));
    }
    let mut rows = Vec::with_capacity(2);
    for ((values, width), modality) in embeddings.into_iter().zip(&params.modalities) {
        rows.push((unit_rows(values, width, &modality.embedding)?, width));
    }
    let first = Modality::new(&rows[0].0, rows[0].1, k, control)?;
    let second = Modality::new(&rows[1].0, rows[1].1, k, control)?;
    let weights = weigh(&first, &second, control)?;
    let weighted = Weighted {
        modalities: [&first, &second],
        weights: &weights,
    };
    let n_candidates = usize::try_from(params.n_candidates).unwrap_or(usize::MAX);
    let ranked = weighted.neighbors(k, n_candidates.min(n_cells), control)?;
    let members: Vec<u32> = ranked.iter().map(|&(_, cell)| cell).collect();
    let shared = shared_neighbors(&members, k, params.shared_bound(n_cells as u64), control)?;
    drop(members);
    let distances = graph(ranked, k)?;
    let connectivities = connectivities(&distances);
    #[allow(clippy::cast_possible_truncation)]
    let weights = [0, 1].map(|at| weights.iter().map(|pair| pair[at] as f32).collect());
    Ok(WeightedNeighborGraphs {
        distances,
        connectivities,
        shared,
        weights,
    })
}

/// The rows of `values`, each divided by its length; a row of zeros stays.
fn unit_rows(
    values: &FloatValues,
    width: usize,
    embedding: &str,
) -> Result<Vec<f32>, CytoplexError> {
    let mut unit = vec![0.0_f32; values.len()];
    let bad = unit
        .par_chunks_mut(width)
        .enumerate()
        .filter_map(|(row, out)| {
            let at = row * width..(row + 1) * width;
            let given: Vec<f64> = match values {
                FloatValues::F32(values) => values[at].iter().copied().map(f64::from).collect(),
                FloatValues::F64(values) => values[at].to_vec(),
            };
            if let Some(column) = given.iter().position(|value| !value.is_finite()) {
                return Some((row, column, given[column]));
            }
            // Divided by the largest value first, so that no square overflows or vanishes.
            let largest = given
                .iter()
                .fold(0.0_f64, |most, value| most.max(value.abs()));
            if largest > 0.0 {
                let scaled = given.iter().map(|value| value / largest);
                let length = scaled
                    .clone()
                    .map(|value| value * value)
                    .sum::<f64>()
                    .sqrt();
                for (out, value) in out.iter_mut().zip(scaled) {
                    #[allow(clippy::cast_possible_truncation)]
                    let value = (value / length) as f32;
                    *out = value;
                }
            }
            None
        })
        .min_by_key(|&(row, column, _)| (row, column));
    match bad {
        None => Ok(unit),
        Some((row, column, value)) => Err(invalid(
            "embeddings",
            &format!("'{embedding}'"),
            &format!("row {row}, component {column} is {value}"),
            "embeddings of finite values",
        )),
    }
}

/// One modality: its cells, their nearest cells in it and their bandwidths.
struct Modality<'a> {
    points: Points<'a>,
    rows: &'a [f32],
    width: usize,
    /// Each cell's nearest other cells, ranked, `per_cell` a cell.
    nearest: Vec<u32>,
    per_cell: usize,
    /// The distance to each cell's nearest other cell.
    closest: Vec<f64>,
    bandwidths: Vec<f64>,
}

impl<'a> Modality<'a> {
    fn new(
        rows: &'a [f32],
        width: usize,
        k: usize,
        control: &RunControl,
    ) -> Result<Self, CytoplexError> {
        let points = Points::new(rows, width, Metric::Euclidean);
        let nearest = others(points.nearest(rows, k, control)?, k, 0);
        let mut modality = Self {
            points,
            rows,
            width,
            nearest,
            per_cell: k - 1,
            closest: Vec::new(),
            bandwidths: Vec::new(),
        };
        let n_cells = rows.len() / width;
        modality.closest = (0..n_cells)
            .into_par_iter()
            .map(|cell| {
                distance(
                    modality.row(cell),
                    modality.row(modality.neighbors(cell)[0] as usize),
                )
            })
            .collect();
        // Seurat's lists hold the cell itself.
        let with_self: Vec<u32> = (0..n_cells)
            .flat_map(|cell| {
                std::iter::once(cell as u32).chain(modality.neighbors(cell).iter().copied())
            })
            .collect();
        let lists = Lists::new(&with_self, k);
        modality.bandwidths = per_cell(
            n_cells,
            control,
            || Common::new(n_cells),
            |common, cell| {
                lists.count_common(cell, common);
                modality.bandwidth(cell, common, k)
            },
        )?;
        Ok(modality)
    }

    fn row(&self, cell: usize) -> &[f32] {
        &self.rows[cell * self.width..(cell + 1) * self.width]
    }

    /// The nearest other cells of `cell`, the nearest first.
    fn neighbors(&self, cell: usize) -> &[u32] {
        &self.nearest[cell * self.per_cell..(cell + 1) * self.per_cell]
    }

    /// How much farther than its nearest cell `other` is from `cell`, at least 0.
    fn beyond_closest(&self, cell: usize, other: usize) -> f64 {
        (distance(self.row(cell), self.row(other)) - self.closest[cell]).max(0.0)
    }

    /// The kernel's width at `cell` (Seurat's `SNN_SmallestNonzero_Dist`): the mean
    /// distance to the `k` cells with the fewest neighbours in `common`; of the cells that
    /// tie with the `k`-th in that, the farthest count.
    fn bandwidth(&self, cell: usize, common: &mut Common, k: usize) -> f64 {
        let counts = &common.counts;
        let mut fewest: Vec<u32> = common.cells.iter().map(|&c| counts[c as usize]).collect();
        let taken = k.min(fewest.len());
        let (_, &mut limit, _) = fewest.select_nth_unstable(taken - 1);
        let mut away: Vec<f64> = (common.cells.iter())
            .filter(|&&other| counts[other as usize] <= limit)
            .map(|&other| self.beyond_closest(cell, other as usize))
            .collect();
        // Largest first: the sum does not depend on the order the cells were found in.
        away.sort_unstable_by(|left, right| right.total_cmp(left));
        away[..taken].iter().sum::<f64>() / taken as f64
    }

    /// The kernel of `cell` at the mean of the rows of `neighbors`.
    fn predicted(&self, cell: usize, neighbors: &[u32], mean: &mut Vec<f64>) -> f64 {
        mean.clear();
        mean.resize(self.width, 0.0);
        for &neighbor in neighbors {
            for (sum, &value) in mean.iter_mut().zip(self.row(neighbor as usize)) {
                *sum += f64::from(value);
            }
        }
        let count = neighbors.len() as f64;
        let square: f64 = (self.row(cell).iter().zip(mean.iter()))
            .map(|(&value, &sum)| (f64::from(value) - sum / count).powi(2))
            .sum();
        1.0 - self.unlike(cell, (square.sqrt() - self.closest[cell]).max(0.0))
    }

    /// `1 - exp(-away / bandwidth)`: 0 for a cell as near as the nearest, exactly.
    fn unlike(&self, cell: usize, away: f64) -> f64 {
        if away == 0.0 {
            0.0
        } else if self.bandwidths[cell] == 0.0 {
            1.0
        } else {
            -(-away / self.bandwidths[cell]).exp_m1()
        }
    }
}

/// Each cell's weights of both modalities. A modality's score is how well its own
/// neighbours predict the cell in it, over how well the other's do; the weights are the
/// softmax of the scores.
fn weigh(
    first: &Modality<'_>,
    second: &Modality<'_>,
    control: &RunControl,
) -> Result<Vec<[f64; 2]>, CytoplexError> {
    let score = |own: &Modality<'_>, other: &Modality<'_>, cell: usize, mean: &mut Vec<f64>| {
        let within = own.predicted(cell, own.neighbors(cell), mean);
        let across = own.predicted(cell, other.neighbors(cell), mean);
        (within / (across + CROSS_CONSTANT)).clamp(0.0, LARGEST_SCORE)
    };
    per_cell(first.closest.len(), control, Vec::new, |mean, cell| {
        let difference = score(second, first, cell, mean) - score(first, second, cell, mean);
        // Each from the scores: 1 - weight would lose a small weight's digits.
        [
            1.0 / (1.0 + difference.exp()),
            1.0 / (1.0 + (-difference).exp()),
        ]
    })
}

/// Both modalities with the weights of the cells.
struct Weighted<'a> {
    modalities: [&'a Modality<'a>; 2],
    weights: &'a [[f64; 2]],
}

impl Weighted<'_> {
    /// Each cell's `k` most similar cells of those among the `n_candidates` nearest of
    /// either modality, as (dissimilarity, cell), the most similar first.
    fn neighbors(
        &self,
        k: usize,
        n_candidates: usize,
        control: &RunControl,
    ) -> Result<Vec<(f64, u32)>, CytoplexError> {
        let n_cells = self.weights.len();
        let mut found = vec![(0.0, 0_u32); n_cells * k];
        let window_cells = (WINDOW_CANDIDATES / n_candidates).clamp(16, WINDOW_CELLS);
        for (window, out) in found.chunks_mut(window_cells * k).enumerate() {
            let start = window * window_cells;
            let cells = start..start + out.len() / k;
            let mut candidates = Vec::with_capacity(2);
            for modality in self.modalities {
                let queries =
                    &modality.rows[cells.start * modality.width..cells.end * modality.width];
                let nearest = modality.points.nearest(queries, n_candidates, control)?;
                candidates.push(others(nearest, n_candidates, start));
            }
            let each = n_candidates - 1;
            out.par_chunks_mut(TASK_CELLS * k)
                .enumerate()
                .try_for_each(|(task, out)| {
                    control.check()?;
                    let mut union = Vec::with_capacity(2 * each);
                    for (offset, out) in out.chunks_exact_mut(k).enumerate() {
                        let row = task * TASK_CELLS + offset;
                        union.clear();
                        for candidates in &candidates {
                            union.extend_from_slice(&candidates[row * each..(row + 1) * each]);
                        }
                        union.sort_unstable();
                        union.dedup();
                        self.rank(start + row, &union, out);
                    }
                    Ok::<_, CytoplexError>(())
                })?;
        }
        Ok(found)
    }

    /// The most similar of `candidates` to `cell` into `out`, ties to the earlier cell.
    fn rank(&self, cell: usize, candidates: &[u32], out: &mut [(f64, u32)]) {
        let mut ranked: Vec<(f64, u32)> = candidates
            .iter()
            .map(|&other| {
                let unlike: f64 = (self.modalities.iter().zip(self.weights[cell]))
                    .map(|(modality, weight)| {
                        let away = modality.beyond_closest(cell, other as usize);
                        weight * modality.unlike(cell, away)
                    })
                    .sum();
                (unlike, other)
            })
            .collect();
        let order = |left: &(f64, u32), right: &(f64, u32)| {
            left.0.total_cmp(&right.0).then(left.1.cmp(&right.1))
        };
        ranked.select_nth_unstable_by(out.len() - 1, order);
        ranked.truncate(out.len());
        ranked.sort_unstable_by(order);
        out.copy_from_slice(&ranked);
    }
}

/// `nearest` (`k` ranked cells for each of the cells from `start` on, themselves among them)
/// without the cells themselves, `k - 1` a cell. A cell with more than `k` duplicates may
/// miss itself: then the last goes.
fn others(mut nearest: Vec<u32>, k: usize, start: usize) -> Vec<u32> {
    let mut kept = 0;
    for row in 0..nearest.len() / k {
        let own = row * k..(row + 1) * k;
        let own_cell = (start + row) as u32;
        let left_out = (nearest[own.clone()].iter())
            .position(|&cell| cell == own_cell)
            .unwrap_or(k - 1);
        for at in own.clone().filter(|&at| at != own.start + left_out) {
            nearest[kept] = nearest[at];
            kept += 1;
        }
    }
    nearest.truncate(kept);
    nearest
}

/// The Euclidean distance between two rows, summed in column order.
fn distance(left: &[f32], right: &[f32]) -> f64 {
    (left.iter().zip(right))
        .map(|(&left, &right)| (f64::from(left) - f64::from(right)).powi(2))
        .sum::<f64>()
        .sqrt()
}

/// `compute` for each of `n` cells, in parallel, with a state per task of `init`.
fn per_cell<T: Send, S>(
    n: usize,
    control: &RunControl,
    init: impl Fn() -> S + Sync + Send,
    compute: impl Fn(&mut S, usize) -> T + Sync + Send,
) -> Result<Vec<T>, CytoplexError> {
    (0..n)
        .into_par_iter()
        .with_min_len(TASK_CELLS)
        .map_init(init, |state, cell| {
            if cell % TASK_CELLS == 0 {
                control.check()?;
            }
            Ok(compute(state, cell))
        })
        .collect()
}

/// Lists of `k` cells, one a cell, and for each cell the lists it is in.
struct Lists<'a> {
    members: &'a [u32],
    k: usize,
    offsets: Vec<usize>,
    lists_with: Vec<u32>,
}

impl<'a> Lists<'a> {
    fn new(members: &'a [u32], k: usize) -> Self {
        let n = members.len() / k;
        let mut offsets = vec![0_usize; n + 1];
        for &member in members {
            offsets[member as usize + 1] += 1;
        }
        for cell in 0..n {
            offsets[cell + 1] += offsets[cell];
        }
        let mut next = offsets.clone();
        let mut lists_with = vec![0_u32; members.len()];
        for (at, &member) in members.iter().enumerate() {
            let slot = &mut next[member as usize];
            lists_with[*slot] = (at / k) as u32;
            *slot += 1;
        }
        Self {
            members,
            k,
            offsets,
            lists_with,
        }
    }

    /// Into `common`: how many members each list has in common with that of `cell`, for the
    /// lists that have any.
    fn count_common(&self, cell: usize, common: &mut Common) {
        for &found in &common.cells {
            common.counts[found as usize] = 0;
        }
        common.cells.clear();
        for &member in &self.members[cell * self.k..(cell + 1) * self.k] {
            let lists = self.offsets[member as usize]..self.offsets[member as usize + 1];
            for &list in &self.lists_with[lists] {
                let count = &mut common.counts[list as usize];
                if *count == 0 {
                    common.cells.push(list);
                }
                *count += 1;
            }
        }
    }
}

/// The counts of [`Lists::count_common`]: `cells` are those whose count is not 0.
struct Common {
    counts: Vec<u32>,
    cells: Vec<u32>,
}

impl Common {
    fn new(n_cells: usize) -> Self {
        Self {
            counts: vec![0; n_cells],
            cells: Vec::new(),
        }
    }
}

/// The graph between the cells whose lists of `k` neighbours (`members`) have some in
/// common: `common / (2 k - common)`, at least 1/15 (Seurat's `prune.SNN`), without the
/// cells themselves.
fn shared_neighbors(
    members: &[u32],
    k: usize,
    bound: u64,
    control: &RunControl,
) -> Result<ConnectivityGraph, CytoplexError> {
    let lists = Lists::new(members, k);
    let n = members.len() / k;
    // common / (2k - common) >= 1/15, in whole numbers.
    let kept = |common: &Common, cell: usize, other: u32| {
        other as usize != cell && 16 * common.counts[other as usize] as usize >= 2 * k
    };
    // Counted first, so that a graph above its bound is never in memory.
    let edges = AtomicU64::new(0);
    let counted = per_cell(
        n,
        control,
        || Common::new(n),
        |common, cell| {
            if edges.load(Ordering::Relaxed) > bound {
                return None;
            }
            lists.count_common(cell, common);
            let count = (common.cells.iter())
                .filter(|&&other| kept(common, cell, other))
                .count() as u64;
            edges.fetch_add(count, Ordering::Relaxed);
            Some(count)
        },
    )?;
    if edges.into_inner() > bound {
        return Err(invalid(
            "embeddings",
            &format!("{n} cells"),
            &format!(
                "most cells have the same few neighbours, as with many copies of a cell or rows \
                 of zeros, and shared_neighbors would have more than {bound} edges"
            ),
            "embeddings that tell cells apart, without the cells that have no counts",
        ));
    }
    let mut indptr = Vec::with_capacity(n + 1);
    indptr.push(0_u64);
    for count in counted {
        indptr.push(indptr[indptr.len() - 1] + count.unwrap_or(0));
    }
    let mut indices = vec![0_u32; indptr[n] as usize];
    let mut weights = vec![0.0_f32; indices.len()];
    let mut rows = Vec::with_capacity(n);
    let (mut left_indices, mut left_weights) = (&mut indices[..], &mut weights[..]);
    for cell in 0..n {
        let length = (indptr[cell + 1] - indptr[cell]) as usize;
        let (row_indices, rest) = left_indices.split_at_mut(length);
        left_indices = rest;
        let (row_weights, rest) = left_weights.split_at_mut(length);
        left_weights = rest;
        rows.push((row_indices, row_weights));
    }
    rows.into_par_iter()
        .enumerate()
        .with_min_len(TASK_CELLS)
        .try_for_each_init(
            || Common::new(n),
            |common, (cell, (row_indices, row_weights))| {
                if cell % TASK_CELLS == 0 {
                    control.check()?;
                }
                lists.count_common(cell, common);
                common.cells.sort_unstable();
                let others = (common.cells.iter()).filter(|&&other| kept(common, cell, other));
                for ((index, weight), &other) in row_indices.iter_mut().zip(row_weights).zip(others)
                {
                    let count = common.counts[other as usize];
                    let share = f64::from(count) / (2 * k - count as usize) as f64;
                    *index = other;
                    #[allow(clippy::cast_possible_truncation)]
                    let share = share as f32;
                    *weight = share;
                }
                Ok::<_, CytoplexError>(())
            },
        )?;
    Ok(ConnectivityGraph::from_parts(indptr, indices, weights))
}

/// The distance graph of `ranked`, `k` cells a cell: Seurat's `sqrt((1 - similarity) / 2)`.
fn graph(mut ranked: Vec<(f64, u32)>, k: usize) -> Result<NeighborGraph, CytoplexError> {
    ranked
        .par_chunks_mut(k)
        .for_each(|row| row.sort_unstable_by_key(|&(_, cell)| cell));
    let indptr = (0..=ranked.len() / k).map(|row| (row * k) as u64).collect();
    let indices = ranked.iter().map(|&(_, cell)| cell).collect();
    #[allow(clippy::cast_possible_truncation)]
    let distances = (ranked.iter())
        .map(|&(unlike, _)| (unlike / 2.0).clamp(0.0, 1.0).sqrt() as f32)
        .collect();
    NeighborGraph::from_csr(k + 1, indptr, indices, distances)
}

fn invalid(parameter: &str, value: &str, problem: &str, accepted: &str) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: "weighted_neighbors".to_owned(),
        parameter: parameter.to_owned(),
        value: value.to_owned(),
        problem: problem.to_owned(),
        accepted: accepted.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_cell_is_left_out_of_its_own_neighbours_or_the_last_one_is() {
        // Cells 5, 6 and 7: the last has more equals than its list holds.
        let nearest = vec![5, 1, 2, 3, 6, 2, 1, 2, 3];
        assert_eq!(others(nearest, 3, 5), [1, 2, 3, 2, 1, 2]);
    }

    #[test]
    fn shared_neighbors_equal_comparing_every_two_lists() {
        // 60 lists of 9 of 60 cells, more often of the first ones.
        let (n, k) = (60_u32, 9_usize);
        let members: Vec<u32> = (0..n)
            .flat_map(|cell| {
                let mut all: Vec<u32> = (0..n).collect();
                all.sort_by_key(|&other| (other * 37 + cell * cell * 11) % 61 + other / 4);
                all.truncate(k);
                all
            })
            .collect();
        let list = |cell: u32| &members[cell as usize * k..(cell as usize + 1) * k];
        let mut expected = Vec::new();
        for cell in 0..n {
            for other in (0..n).filter(|&other| other != cell) {
                let common = list(cell)
                    .iter()
                    .filter(|&c| list(other).contains(c))
                    .count();
                let share = common as f64 / (2 * k - common) as f64;
                if share >= 1.0 / 15.0 {
                    expected.push((cell, other, share as f32));
                }
            }
        }
        let bound = expected.len() as u64;
        let control = RunControl::new();
        let graph = shared_neighbors(&members, k, bound, &control).unwrap();
        let found: Vec<(u32, u32, f32)> = (0..n)
            .flat_map(|cell| {
                let row = graph.indptr()[cell as usize] as usize
                    ..graph.indptr()[cell as usize + 1] as usize;
                row.map(|at| (cell, graph.indices()[at], graph.weights()[at]))
                    .collect::<Vec<_>>()
            })
            .collect();
        assert_eq!(found, expected);
        assert!(bound < 60 * 59, "some pairs are left out");
        let error = shared_neighbors(&members, k, bound - 1, &control).unwrap_err();
        assert_eq!(error.code(), "CP-E215");
    }

    #[test]
    fn rows_of_any_finite_size_get_length_1() {
        for size in [1e-320, 1e-200, 1.0, 1e200, 1e308] {
            let values = FloatValues::F64(vec![size, -size, 0.0, 0.0]);
            let unit = unit_rows(&values, 2, "x").unwrap();
            let side = std::f32::consts::FRAC_1_SQRT_2;
            assert!((unit[0] - side).abs() < 1e-7 && (unit[1] + side).abs() < 1e-7);
            assert_eq!(unit[2..], [0.0, 0.0]);
        }
        let values = FloatValues::F32(vec![1.0, 2.0, 3.0, f32::NAN]);
        let error = unit_rows(&values, 2, "x").unwrap_err();
        assert!(error.to_string().contains("row 1, component 1 is NaN"));
    }
}
