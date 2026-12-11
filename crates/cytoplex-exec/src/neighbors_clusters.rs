//! Approximate nearest neighbours by cluster blocks on the matrix unit (task 12.11).
//!
//! Does: cluster the rows with Lloyd's k-means into `ceil(sqrt(n))` clusters, give each
//! row the [`APPROXIMATE_PROBES`] clusters whose centres are nearest to it, and search
//! each cluster's rows, as blocks of queries, against every row of every cluster that
//! any of its rows probes (the union of its rows' lists). The search inside those rows
//! is 12.4's (`neighbors_exact.rs`): an `f32` matrix-product filter with a proven slack,
//! then the candidates ranked by their exact `f64` keys and (key, row). So each row gets
//! the exact `k` nearest among the rows its cluster searches, every distance written is
//! the exact one, and only the choice of rows searched is approximate. With at most
//! [`APPROXIMATE_PROBES`] non-empty clusters (about 1,600 rows or fewer) every cluster
//! is searched and the result is the exact search's.
//! The clustering runs on the filter's rows (centred for Euclidean, scaled to unit
//! length for cosine) in Euclidean distance. The first centres are rows drawn by the
//! seed (SplitMix64); each assignment and each probe list is decided as 12.4 decides
//! neighbours, an `f32` product filter then the fixed-order `f64` distance to the
//! surviving centres, ties to the lower centre; each centre is the mean of its rows,
//! summed in `f64` in row order; [`CLUSTER_ITERATIONS`] rounds at most, fewer once an
//! assignment repeats. None of it depends on the thread count or on the matrix product's
//! summation order, so the graph is the same on any thread count (R11). Empty clusters
//! are dropped. A row whose cluster searches fewer than `k` other rows, or whose filter
//! fails its guards, is searched against every row.
//! Recall against exact search (12.11, 40 probes): 1.0 on 10.8's 50k data, 0.9997 to
//! 1.0 on 200k and 1M cells of the 1M run's embedding, 0.9999 on 17,041 bone-marrow
//! cells (minimum 0.5); measured by `tests/it/neighbors_parity.rs` and
//! `tests/it/neighbors_recall.rs`.
//! Does not: guarantee the exact neighbours of a row whose neighbours lie in clusters
//! its cluster does not probe, or answer queries for rows outside the embedding.

use cytoplex_error::CytoplexError;
use cytoplex_plan::Metric;
use rayon::prelude::*;

use crate::kernels::{Kernels, f32_products};
use crate::neighbors::{Space, brute_force, search_row};
use crate::neighbors_exact::{
    POINT_ROWS, Prepared, QUERY_ROWS, Query, approximate_keys, rank, scan,
};
use crate::pca::mix;
use crate::run_control::RunControl;

/// Clusters whose centres each row lists; a cluster searches the union of its rows'
/// lists (task 12.11: the fewest that kept every cell at recall 0.5 or more on the real
/// data measured).
pub const APPROXIMATE_PROBES: usize = 40;
/// Lloyd rounds at most (fewer once an assignment repeats).
pub const CLUSTER_ITERATIONS: usize = 10;

/// `f32`'s unit roundoff, `2^-24`.
const UNIT_ROUNDOFF: f64 = 1.0 / 16_777_216.0;

/// Each row's `k` nearest other rows among the rows its cluster searches, ranked, `k`
/// entries a row (module doc).
///
/// # Errors
/// `CP-E503` if the run was cancelled.
pub(crate) fn approximate(
    space: &Space<'_>,
    k: usize,
    seed: u64,
    control: &RunControl,
) -> Result<Vec<(f64, u32)>, CytoplexError> {
    let Some(prepared) = Prepared::new(space) else {
        return brute_force(space, k, control);
    };
    let n = space.n_rows();
    let width = prepared.width;
    let kernels = Kernels::detected();
    let clusters = Clusters::fit(&prepared.rows, width, seed, kernels, control)?;
    let probes = APPROXIMATE_PROBES.min(clusters.count());
    let lists = nearest_centres(
        &prepared.rows,
        width,
        &clusters.centres,
        probes,
        kernels,
        control,
    )?;
    let searched = clusters.searched(&lists, probes);

    // The filter's rows in cluster order, so each cluster is one run of rows.
    // The row-order copy is dropped once this one exists.
    let Prepared {
        metric,
        rows: filter_rows,
        offsets: filter_offsets,
        slack,
        ..
    } = prepared;
    drop(lists);
    let order = &clusters.order;
    let mut rows = Vec::with_capacity(n * width);
    for &row in order {
        rows.extend_from_slice(&filter_rows[row as usize * width..(row as usize + 1) * width]);
    }
    drop(filter_rows);
    let offsets: Vec<f32> = match metric {
        Metric::Euclidean => order
            .iter()
            .map(|&row| filter_offsets[row as usize])
            .collect(),
        Metric::Cosine => Vec::new(),
    };
    drop(filter_offsets);
    let ordered = Ordered {
        metric,
        width,
        rows,
        offsets,
        slack: &slack,
        order,
        starts: &clusters.starts,
    };

    // Blocks of at most QUERY_ROWS queries inside each cluster, in cluster order, each
    // with its slice of the result (in cluster order too).
    let mut found = vec![(0.0, 0_u32); n * k];
    let mut blocks = Vec::new();
    let mut rest: &mut [(f64, u32)] = &mut found;
    for cluster in 0..clusters.count() {
        let (first, end) = (clusters.starts[cluster], clusters.starts[cluster + 1]);
        for start in (first..end).step_by(QUERY_ROWS) {
            let queries = start..(start + QUERY_ROWS).min(end);
            let (out, tail) = std::mem::take(&mut rest).split_at_mut(queries.len() * k);
            rest = tail;
            blocks.push((cluster, queries, out));
        }
    }
    blocks.into_par_iter().try_for_each_init(
        || vec![0.0_f32; QUERY_ROWS * POINT_ROWS.min(n)],
        |products, (cluster, queries, out)| {
            control.check()?;
            search_block(
                space,
                &ordered,
                k,
                &searched[cluster],
                queries,
                products,
                out,
            );
            Ok(())
        },
    )?;

    // Back to row order (the ordered rows are no longer needed).
    drop(ordered);
    let mut nearest = vec![(0.0, 0_u32); n * k];
    for (position, &row) in order.iter().enumerate() {
        nearest[row as usize * k..(row as usize + 1) * k]
            .copy_from_slice(&found[position * k..(position + 1) * k]);
    }
    Ok(nearest)
}

/// The filter's rows in cluster order.
struct Ordered<'a> {
    metric: Metric,
    width: usize,
    /// Row-major, position `i` holding row `order[i]`.
    rows: Vec<f32>,
    /// Each position's offset (Euclidean; empty for cosine).
    offsets: Vec<f32>,
    /// Each row's slack, in row order.
    slack: &'a [f64],
    /// The row at each position.
    order: &'a [u32],
    /// Cluster `c` holds positions `starts[c]..starts[c + 1]`.
    starts: &'a [usize],
}

impl Ordered<'_> {
    fn rows(&self, range: std::ops::Range<usize>) -> &[f32] {
        &self.rows[range.start * self.width..range.end * self.width]
    }
}

/// Filter, then rank, the queries at positions `queries` against the rows of the
/// clusters `searched`; their `k` nearest go to `out`.
fn search_block(
    space: &Space<'_>,
    ordered: &Ordered<'_>,
    k: usize,
    searched: &[u32],
    queries: std::ops::Range<usize>,
    products: &mut [f32],
    out: &mut [(f64, u32)],
) {
    let mut states: Vec<Query> = queries
        .clone()
        .map(|position| Query::new(k, ordered.slack[ordered.order[position] as usize]))
        .collect();
    let query_rows = ordered.rows(queries.clone());
    for &cluster in searched {
        let cluster = cluster as usize;
        let (first, last) = (ordered.starts[cluster], ordered.starts[cluster + 1]);
        for start in (first..last).step_by(POINT_ROWS) {
            let end = (start + POINT_ROWS).min(last);
            let columns = end - start;
            let products = &mut products[..queries.len() * columns];
            f32_products(
                query_rows,
                ordered.rows(start..end),
                ordered.width,
                products,
            );
            for ((position, state), keys) in queries
                .clone()
                .zip(&mut states)
                .zip(products.chunks_exact_mut(columns))
            {
                match ordered.metric {
                    Metric::Euclidean => approximate_keys(
                        Metric::Euclidean,
                        ordered.offsets[position],
                        &ordered.offsets[start..end],
                        keys,
                    ),
                    Metric::Cosine => approximate_keys(Metric::Cosine, 0.0, &[], keys),
                }
                scan(state, keys, start, position, |at| ordered.order[at]);
            }
        }
    }
    for ((position, state), out) in queries.zip(states).zip(out.chunks_exact_mut(k)) {
        let row = ordered.order[position] as usize;
        let found = rank(space, k, row, &state).unwrap_or_else(|| search_row(space, k, row));
        out.copy_from_slice(found.entries());
    }
}

/// A k-means clustering of the rows: non-empty clusters only, numbered in the order of
/// their first centres.
struct Clusters {
    width: usize,
    /// Row-major centres, one per cluster.
    centres: Vec<f32>,
    /// Each row's cluster.
    assignment: Vec<u32>,
    /// The rows ordered by (cluster, row).
    order: Vec<u32>,
    /// Cluster `c` holds `order[starts[c]..starts[c + 1]]`.
    starts: Vec<usize>,
}

impl Clusters {
    /// Lloyd's k-means with `ceil(sqrt(n))` centres drawn by `seed` (module doc).
    fn fit(
        rows: &[f32],
        width: usize,
        seed: u64,
        kernels: Kernels,
        control: &RunControl,
    ) -> Result<Self, CytoplexError> {
        let n = rows.len() / width;
        let wanted = cluster_count(n);
        let mut centres: Vec<f32> = seeded_rows(n, wanted, seed)
            .into_iter()
            .flat_map(|row| rows[row * width..(row + 1) * width].iter().copied())
            .collect();
        let mut assignment: Vec<u32> = Vec::new();
        for round in 0..=CLUSTER_ITERATIONS {
            control.check()?;
            let next = nearest_centres(rows, width, &centres, 1, kernels, control)?;
            let settled = next == assignment;
            assignment = next;
            if settled || round == CLUSTER_ITERATIONS {
                break;
            }
            let (order, starts) = group(&assignment, wanted);
            centres
                .par_chunks_mut(width)
                .enumerate()
                .for_each(|(cluster, centre)| {
                    let members = &order[starts[cluster]..starts[cluster + 1]];
                    if members.is_empty() {
                        return;
                    }
                    let mut sums = vec![0.0_f64; width];
                    for &row in members {
                        let row = row as usize;
                        for (sum, &value) in
                            sums.iter_mut().zip(&rows[row * width..(row + 1) * width])
                        {
                            *sum += f64::from(value);
                        }
                    }
                    for (value, sum) in centre.iter_mut().zip(&sums) {
                        *value = (sum / members.len() as f64) as f32;
                    }
                });
        }
        // Drop empty clusters, keeping the others' order (so ties still go to the lower).
        let (_, starts) = group(&assignment, wanted);
        let mut renumber = vec![u32::MAX; wanted];
        let mut kept = Vec::with_capacity(centres.len());
        let mut count = 0_usize;
        for cluster in 0..wanted {
            if starts[cluster + 1] > starts[cluster] {
                renumber[cluster] = count as u32;
                kept.extend_from_slice(&centres[cluster * width..(cluster + 1) * width]);
                count += 1;
            }
        }
        for cluster in &mut assignment {
            *cluster = renumber[*cluster as usize];
        }
        let (order, starts) = group(&assignment, count);
        Ok(Self {
            width,
            centres: kept,
            assignment,
            order,
            starts,
        })
    }

    fn count(&self) -> usize {
        self.centres.len() / self.width
    }

    /// For each cluster, the clusters its rows list (`probes` a row in `lists`), the
    /// union in increasing order.
    fn searched(&self, lists: &[u32], probes: usize) -> Vec<Vec<u32>> {
        let count = self.count();
        (0..count)
            .into_par_iter()
            .map(|cluster| {
                let mut listed = vec![false; count];
                for &row in &self.order[self.starts[cluster]..self.starts[cluster + 1]] {
                    let row = row as usize;
                    for &other in &lists[row * probes..(row + 1) * probes] {
                        listed[other as usize] = true;
                    }
                }
                debug_assert!(
                    self.order[self.starts[cluster]..self.starts[cluster + 1]]
                        .iter()
                        .all(|&row| self.assignment[row as usize] as usize == cluster)
                );
                (0..count as u32)
                    .filter(|&other| listed[other as usize])
                    .collect()
            })
            .collect()
    }
}

/// Clusters for `n` rows: `ceil(sqrt(n))`, at least one.
fn cluster_count(n: usize) -> usize {
    let mut count = (n as f64).sqrt().ceil() as usize;
    while count > 1 && (count - 1) * (count - 1) >= n {
        count -= 1;
    }
    while count * count < n {
        count += 1;
    }
    count.clamp(1, n.max(1))
}

/// `count` distinct rows of `0..n`, in the seed's order (a partial Fisher-Yates shuffle
/// on SplitMix64).
fn seeded_rows(n: usize, count: usize, seed: u64) -> Vec<usize> {
    let mut order: Vec<usize> = (0..n).collect();
    let mut state = mix(seed);
    for first in 0..count.min(n) {
        state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let span = (n - first) as u128;
        let pick = first + ((u128::from(mix(state)) * span) >> 64) as usize;
        order.swap(first, pick);
    }
    order.truncate(count.min(n));
    order
}

/// The rows ordered by (cluster, row), and where each of `count` clusters starts.
fn group(assignment: &[u32], count: usize) -> (Vec<u32>, Vec<usize>) {
    let mut starts = vec![0_usize; count + 1];
    for &cluster in assignment {
        starts[cluster as usize + 1] += 1;
    }
    for cluster in 0..count {
        starts[cluster + 1] += starts[cluster];
    }
    let mut next = starts.clone();
    let mut order = vec![0_u32; assignment.len()];
    for (row, &cluster) in assignment.iter().enumerate() {
        order[next[cluster as usize]] = row as u32;
        next[cluster as usize] += 1;
    }
    (order, starts)
}

/// Each row's `probes` nearest centres (`probes` entries a row, nearest first), by the
/// `f64` squared distance of [`Kernels::squared_distances`] and then the lower centre.
///
/// An `f32` product gives approximate keys `|q|^2 + |c|^2 - 2 fl32(q.c)` (norms in `f64`)
/// within `E_q = 2 (w + 8) u (|q| + max |c|)^2` plus an underflow term of the exact ones
/// (the bound of `neighbors_exact.rs`'s `Prepared`, which covers the product's error in
/// any summation order and the kernel's own `f64` rounding). Every centre among the
/// `probes` nearest has an approximate key at most the `probes`-th smallest plus `2 E_q`,
/// ties included, so ranking those candidates by their exact keys gives the list
/// whatever the product's bits. A candidate farther than `E_q` from its approximate key
/// (a library below `f32` precision) makes the row rank every centre exactly.
///
/// # Errors
/// `CP-E503` if the run was cancelled.
fn nearest_centres(
    rows: &[f32],
    width: usize,
    centres: &[f32],
    probes: usize,
    kernels: Kernels,
    control: &RunControl,
) -> Result<Vec<u32>, CytoplexError> {
    let n = rows.len() / width;
    let count = centres.len() / width;
    let squares = |values: &[f32]| -> Vec<f64> {
        values
            .chunks_exact(width)
            .map(|row| row.iter().map(|&value| f64::from(value).powi(2)).sum())
            .collect()
    };
    let centre_squares = squares(centres);
    let largest = centre_squares
        .iter()
        .fold(0.0_f64, |most, &square| most.max(square))
        .sqrt();
    let factor = 2.0 * (width as f64 + 8.0) * UNIT_ROUNDOFF;
    let underflow = 4.0 * (width as f64 + 8.0) * f64::from(f32::MIN_POSITIVE);
    let mut lists = vec![0_u32; n * probes];
    lists
        .par_chunks_mut(QUERY_ROWS * probes)
        .enumerate()
        .try_for_each_init(
            || {
                (
                    vec![0.0_f32; QUERY_ROWS * count],
                    vec![0.0_f64; count],
                    vec![0.0_f64; count],
                    Vec::<(f64, u32)>::new(),
                )
            },
            |(products, keys, scratch, candidates), (block, out)| {
                control.check()?;
                let first = block * QUERY_ROWS;
                let end = (first + QUERY_ROWS).min(n);
                let block_rows = &rows[first * width..end * width];
                let products = &mut products[..(end - first) * count];
                f32_products(block_rows, centres, width, products);
                let row_squares = squares(block_rows);
                for (((query, dots), out), &square) in block_rows
                    .chunks_exact(width)
                    .zip(products.chunks_exact(count))
                    .zip(out.chunks_exact_mut(probes))
                    .zip(&row_squares)
                {
                    let slack = factor * (square.sqrt() + largest).powi(2) + underflow;
                    for ((key, &dot), &centre_square) in
                        keys.iter_mut().zip(dots).zip(&centre_squares)
                    {
                        *key = square + centre_square - 2.0 * f64::from(dot);
                    }
                    // The `probes`-th smallest approximate key.
                    let last = if probes == 1 {
                        keys.iter()
                            .fold(f64::INFINITY, |least, &key| least.min(key))
                    } else {
                        scratch.copy_from_slice(keys);
                        *scratch.select_nth_unstable_by(probes - 1, f64::total_cmp).1
                    };
                    let threshold = last + 2.0 * slack;
                    candidates.clear();
                    let mut exact = [0.0];
                    let mut sound = true;
                    for (centre, &approximate) in keys.iter().enumerate() {
                        if approximate <= threshold {
                            kernels.squared_distances(
                                query,
                                &centres[centre * width..(centre + 1) * width],
                                &mut exact,
                            );
                            sound &= (exact[0] - approximate).abs() <= slack;
                            candidates.push((exact[0], centre as u32));
                        }
                    }
                    if !sound {
                        candidates.clear();
                        for centre in 0..count {
                            kernels.squared_distances(
                                query,
                                &centres[centre * width..(centre + 1) * width],
                                &mut exact,
                            );
                            candidates.push((exact[0], centre as u32));
                        }
                    }
                    candidates.sort_unstable_by(|a: &(f64, u32), b| {
                        a.0.total_cmp(&b.0).then(a.1.cmp(&b.1))
                    });
                    for (slot, &(_, centre)) in out.iter_mut().zip(candidates.iter()) {
                        *slot = centre;
                    }
                }
                Ok(())
            },
        )?;
    Ok(lists)
}

#[cfg(test)]
mod tests {
    use std::borrow::Cow;

    use super::*;

    /// A seeded xorshift stream of values in `[0, 1)`.
    struct Stream(u64);

    impl Stream {
        fn next(&mut self) -> f32 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            (self.0 >> 40) as f32 / (1_u64 << 24) as f32
        }
    }

    /// Rows around `clusters` centres, `width` values a row.
    fn clustered(seed: u64, n: usize, width: usize, clusters: usize) -> Vec<f32> {
        let mut stream = Stream(seed);
        let centres: Vec<f32> = (0..clusters * width)
            .map(|_| 10.0 * stream.next() - 5.0)
            .collect();
        (0..n)
            .flat_map(|row| {
                let centre = row % clusters;
                (0..width)
                    .map(|component| {
                        let noise = stream.next() + stream.next() + stream.next() - 1.5;
                        centres[centre * width + component] + noise
                    })
                    .collect::<Vec<f32>>()
            })
            .collect()
    }

    fn on_threads<T: Send>(threads: usize, work: impl FnOnce() -> T + Send) -> T {
        rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap()
            .install(work)
    }

    fn same(a: &[(f64, u32)], b: &[(f64, u32)]) -> bool {
        a.len() == b.len()
            && a.iter()
                .zip(b)
                .all(|(x, y)| x.0.to_bits() == y.0.to_bits() && x.1 == y.1)
    }

    /// The `k` nearest of each row among the rows its cluster searches, by brute force:
    /// what [`approximate`] must return, bit for bit.
    fn reference(space: &Space<'_>, k: usize, seed: u64) -> Vec<(f64, u32)> {
        let control = RunControl::new();
        let prepared = Prepared::new(space).unwrap();
        let kernels = Kernels::detected();
        let clusters =
            Clusters::fit(&prepared.rows, prepared.width, seed, kernels, &control).unwrap();
        let probes = APPROXIMATE_PROBES.min(clusters.count());
        let lists = nearest_centres(
            &prepared.rows,
            prepared.width,
            &clusters.centres,
            probes,
            kernels,
            &control,
        )
        .unwrap();
        let searched = clusters.searched(&lists, probes);
        let n = space.n_rows();
        let mut out = Vec::with_capacity(n * k);
        let mut key = [0.0];
        for query in 0..n {
            let cluster = clusters.assignment[query] as usize;
            let mut found = crate::neighbors::Nearest::new(k);
            for &other in &searched[cluster] {
                let other = other as usize;
                for &row in &clusters.order[clusters.starts[other]..clusters.starts[other + 1]] {
                    if row as usize != query {
                        space.keys(query, row as usize, &mut key);
                        found.offer(key[0], row);
                    }
                }
            }
            if found.entries().len() < k {
                found = search_row(space, k, query);
            }
            out.extend_from_slice(found.entries());
        }
        out
    }

    /// Recall of `found` against `exact` (shares of exact neighbours found), per row.
    fn recall(found: &[(f64, u32)], exact: &[(f64, u32)], k: usize) -> Vec<f64> {
        found
            .chunks_exact(k)
            .zip(exact.chunks_exact(k))
            .map(|(found, exact)| {
                let hits = exact
                    .iter()
                    .filter(|entry| found.iter().any(|other| other.1 == entry.1))
                    .count();
                hits as f64 / k as f64
            })
            .collect()
    }

    #[test]
    fn equals_the_reference_on_any_thread_count() {
        // 3,000 rows: 55 clusters, so 40 probes leave some unsearched.
        for (seed, n, width, k, metric) in [
            (1, 3000, 50, 14, Metric::Euclidean),
            (2, 3000, 50, 14, Metric::Cosine),
            (3, 2500, 7, 5, Metric::Euclidean),
        ] {
            let points = clustered(seed, n, width, 8);
            let space = Space::new(Cow::Borrowed(&points), width, metric);
            let expected = reference(&space, k, seed);
            let control = RunControl::new();
            for threads in [1, 4] {
                let found = on_threads(threads, || approximate(&space, k, seed, &control)).unwrap();
                assert!(same(&found, &expected), "{metric:?}, {threads} threads");
            }
        }
    }

    #[test]
    fn small_inputs_give_the_exact_search() {
        // At most 40 clusters: every cluster is searched.
        let control = RunControl::new();
        for (n, width, k) in [(2, 1, 1), (16, 4, 15), (1600, 9, 14)] {
            let points = clustered(4, n, width, 3);
            for metric in [Metric::Euclidean, Metric::Cosine] {
                let space = Space::new(Cow::Borrowed(&points), width, metric);
                let exact = brute_force(&space, k, &control).unwrap();
                let found = approximate(&space, k, 0, &control).unwrap();
                assert!(same(&found, &exact), "n {n}, {metric:?}");
            }
        }
    }

    #[test]
    fn ties_duplicates_and_identical_rows() {
        let control = RunControl::new();
        // Small integers: many identical rows (seeded centres coincide; clusters empty).
        let mut stream = Stream(5);
        let tied: Vec<f32> = (0..6000 * 2)
            .map(|_| (stream.next() * 4.0).floor())
            .collect();
        let space = Space::new(Cow::Borrowed(&tied), 2, Metric::Euclidean);
        let one = on_threads(1, || approximate(&space, 14, 3, &control)).unwrap();
        let four = on_threads(4, || approximate(&space, 14, 3, &control)).unwrap();
        assert!(same(&one, &four));
        // Every row the same: one cluster, the exact search.
        let flat = vec![0.25_f32; 3 * 2000];
        let space = Space::new(Cow::Borrowed(&flat), 3, Metric::Euclidean);
        let exact = brute_force(&space, 7, &control).unwrap();
        assert!(same(&approximate(&space, 7, 0, &control).unwrap(), &exact));
    }

    #[test]
    fn recall_on_clusters() {
        let control = RunControl::new();
        let points = clustered(6, 6000, 30, 12);
        let space = Space::new(Cow::Borrowed(&points), 30, Metric::Euclidean);
        let exact = brute_force(&space, 14, &control).unwrap();
        let found = approximate(&space, 14, 0, &control).unwrap();
        let recall = recall(&found, &exact, 14);
        let mean = recall.iter().sum::<f64>() / recall.len() as f64;
        assert!(mean >= 0.99, "mean recall {mean}");
        assert!(recall.iter().all(|&value| value >= 0.5));
        // Every distance written is the exact one.
        let mut key = [0.0];
        for (query, row) in found.as_chunks::<14>().0.iter().enumerate() {
            for &(value, other) in row {
                space.keys(query, other as usize, &mut key);
                assert_eq!(value.to_bits(), key[0].to_bits());
            }
        }
    }

    #[test]
    fn nearest_centres_ranks_by_exact_distance_then_centre() {
        // Centres at 0, 1, 1 (a duplicate) and 3 on a line; rows at 0.5 and 2.
        let centres = [0.0_f32, 1.0, 1.0, 3.0];
        let rows = [0.5_f32, 2.0];
        let control = RunControl::new();
        let lists = nearest_centres(&rows, 1, &centres, 3, Kernels::detected(), &control).unwrap();
        assert_eq!(lists, [0, 1, 2, 1, 2, 3]);
    }

    #[test]
    fn seeded_rows_are_distinct_and_seeded() {
        let a = seeded_rows(100, 10, 1);
        let mut sorted = a.clone();
        sorted.sort_unstable();
        sorted.dedup();
        assert_eq!(sorted.len(), 10);
        assert_eq!(a, seeded_rows(100, 10, 1));
        assert_ne!(a, seeded_rows(100, 10, 2));
        assert_eq!(seeded_rows(3, 5, 0).len(), 3);
    }

    #[test]
    fn cluster_count_is_the_ceiling_of_the_root() {
        for (n, count) in [
            (1, 1),
            (2, 2),
            (4, 2),
            (5, 3),
            (1600, 40),
            (1601, 41),
            (997_730, 999),
        ] {
            assert_eq!(cluster_count(n), count, "{n}");
        }
    }
}
