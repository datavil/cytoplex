//! The nearest rows of one embedding to each row of another (issue #88): the reference
//! cells nearest to a new cell.
//!
//! Does: for every query row, find the `k` nearest of the points by the exact `f64` keys
//! `neighbors` ranks with (`Space::keys_of`), ties to the earlier point. As the search
//! within one embedding (`neighbors_exact.rs`), an `f32` matrix-product filter proves which
//! points can be among them and only those are ranked, so the result is that of comparing
//! every pair, bit for bit, on any thread count (R11). A query the filter cannot serve (too
//! many ties, or values too large for `f32` keys) is compared with every point.
//! Does not: approximate search, a graph, or leaving out a point (no query is a point).

use std::borrow::Cow;

use cytoplex_error::CytoplexError;
use cytoplex_plan::Metric;
use rayon::prelude::*;

use crate::kernels::{Kernels, f32_products};
use crate::neighbors::{Nearest, POINT_TILE, Space};
use crate::neighbors_exact::{
    POINT_ROWS, Prepared, QUERY_ROWS, Query, approximate_keys, rank_by, scan,
};
use crate::run_control::RunControl;

/// Each query's `k` nearest of `points`, ranked by (key, point), `k` points a query; both
/// hold rows of `width` finite values. `k` is from 1 to the number of points.
///
/// # Errors
/// `CP-E503` if the run was cancelled.
pub(crate) fn nearest_between(
    queries: &[f32],
    points: &[f32],
    width: usize,
    metric: Metric,
    k: usize,
    control: &RunControl,
) -> Result<Vec<u32>, CytoplexError> {
    Points::new(points, width, metric).nearest(queries, k, control)
}

/// Points made ready for searches by several sets of queries.
pub(crate) struct Points<'a> {
    space: Space<'a>,
    prepared: Option<Prepared>,
}

impl<'a> Points<'a> {
    /// The rows of `width` finite values in `points`.
    pub(crate) fn new(points: &'a [f32], width: usize, metric: Metric) -> Self {
        let space = Space::new(Cow::Borrowed(points), width, metric);
        let prepared = Prepared::new(&space);
        Self { space, prepared }
    }

    /// As [`nearest_between`], of these points.
    pub(crate) fn nearest(
        &self,
        queries: &[f32],
        k: usize,
        control: &RunControl,
    ) -> Result<Vec<u32>, CytoplexError> {
        let width = self.space.width();
        let mut nearest = vec![0_u32; queries.len() / width * k];
        nearest
            .par_chunks_mut(QUERY_ROWS * k)
            .zip(queries.par_chunks(QUERY_ROWS * width))
            .try_for_each(|(out, queries)| {
                control.check()?;
                search_block(&self.space, self.prepared.as_ref(), queries, k, out);
                Ok::<_, CytoplexError>(())
            })?;
        Ok(nearest)
    }
}

/// The `k` nearest points of each of `queries` (at most [`QUERY_ROWS`]) into `out`.
fn search_block(
    space: &Space<'_>,
    prepared: Option<&Prepared>,
    queries: &[f32],
    k: usize,
    out: &mut [u32],
) {
    let (n, width) = (space.n_rows(), space.width());
    let norms: Vec<f64> = queries.chunks_exact(width).map(norm).collect();
    let mut states: Vec<Option<Query>> = Vec::with_capacity(norms.len());
    if let Some(prepared) = prepared {
        let mut rows = Vec::with_capacity(queries.len());
        let mut offsets = Vec::with_capacity(norms.len());
        for (query, &norm) in queries.chunks_exact(width).zip(&norms) {
            let found = prepared.query(query, norm, &mut rows);
            offsets.push(found.map_or(0.0, |(offset, _)| offset));
            states.push(found.map(|(_, slack)| Query::new(k, slack)));
        }
        let mut products = vec![0.0_f32; norms.len() * POINT_ROWS.min(n)];
        for start in (0..n).step_by(POINT_ROWS) {
            let end = (start + POINT_ROWS).min(n);
            let columns = end - start;
            let products = &mut products[..norms.len() * columns];
            f32_products(&rows, prepared.rows(start..end), width, products);
            for ((state, &offset), keys) in states
                .iter_mut()
                .zip(&offsets)
                .zip(products.chunks_exact_mut(columns))
            {
                let Some(state) = state else { continue };
                let others = match prepared.metric {
                    Metric::Euclidean => &prepared.offsets[start..end],
                    Metric::Cosine => &[],
                };
                approximate_keys(prepared.metric, offset, others, keys);
                // No position is the query's own.
                scan(state, keys, start, usize::MAX, |row| row as u32);
            }
        }
    }
    states.resize_with(norms.len(), || None);
    for (((query, &norm), state), out) in queries
        .chunks_exact(width)
        .zip(&norms)
        .zip(&states)
        .zip(out.chunks_exact_mut(k))
    {
        let found = state
            .as_ref()
            .and_then(|state| {
                rank_by(k, state, |row, exact| {
                    space.keys_of(query, norm, row, exact);
                })
            })
            .unwrap_or_else(|| compare_with_all(space, query, norm, k));
        for (out, &(_, point)) in out.iter_mut().zip(found.entries()) {
            *out = point;
        }
    }
}

/// The `k` nearest points of `query`, compared with every one.
fn compare_with_all(space: &Space<'_>, query: &[f32], norm: f64, k: usize) -> Nearest {
    let n = space.n_rows();
    let mut found = Nearest::new(k);
    let mut keys = vec![0.0; POINT_TILE.min(n)];
    for start in (0..n).step_by(POINT_TILE) {
        let keys = &mut keys[..POINT_TILE.min(n - start)];
        space.keys_of(query, norm, start, keys);
        for (offset, &key) in keys.iter().enumerate() {
            found.offer(key, (start + offset) as u32);
        }
    }
    found
}

/// The Euclidean norm of a row, as `Space` computes its own rows'.
fn norm(row: &[f32]) -> f64 {
    let mut square = [0.0];
    Kernels::detected().dot_products(row, row, &mut square);
    square[0].sqrt()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A seeded xorshift stream of values in `[0, 1)`.
    fn values(seed: u64, n: usize) -> Vec<f32> {
        let mut state = seed;
        (0..n)
            .map(|_| {
                state ^= state << 13;
                state ^= state >> 7;
                state ^= state << 17;
                (state >> 40) as f32 / (1_u64 << 24) as f32
            })
            .collect()
    }

    /// The search equals comparing every pair, on 1 and 4 threads.
    fn assert_equal(queries: &[f32], points: &[f32], width: usize, k: usize) {
        for metric in [Metric::Euclidean, Metric::Cosine] {
            let space = Space::new(Cow::Borrowed(points), width, metric);
            let expected: Vec<u32> = queries
                .chunks_exact(width)
                .flat_map(|query| {
                    let found = compare_with_all(&space, query, norm(query), k);
                    let points: Vec<u32> = found.entries().iter().map(|entry| entry.1).collect();
                    points
                })
                .collect();
            for threads in [1, 4] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let control = RunControl::new();
                let found = pool
                    .install(|| nearest_between(queries, points, width, metric, k, &control))
                    .unwrap();
                assert_eq!(found, expected, "{metric:?}, {threads} threads");
            }
        }
    }

    #[test]
    fn equals_comparing_every_pair() {
        assert_equal(&values(1, 300 * 20), &values(2, 2500 * 20), 20, 15);
        assert_equal(&values(3, 7), &values(4, 40), 1, 40);
        // Queries far from every point, and points far from the origin.
        let far: Vec<f32> = values(5, 200 * 8).iter().map(|v| v * 1e4 - 5e3).collect();
        let points: Vec<f32> = values(6, 1500 * 8).iter().map(|v| v + 1e3).collect();
        assert_equal(&far, &points, 8, 10);
    }

    #[test]
    fn equals_comparing_every_pair_on_ties_zeros_and_huge_values() {
        let whole =
            |seed, n| -> Vec<f32> { values(seed, n).iter().map(|v| (v * 3.0).floor()).collect() };
        // 9 distinct points, each about 670 times: past the filter's candidate limit.
        assert_equal(&whole(7, 200), &whole(8, 6000 * 2), 2, 12);
        // One query too large for the filter, and points that are.
        let mut queries = values(9, 30);
        queries[4] = 1e30;
        assert_equal(&queries, &values(10, 900), 3, 5);
        let huge: Vec<f32> = values(11, 900).iter().map(|v| v * 1e20).collect();
        assert_equal(&values(12, 30), &huge, 3, 5);
    }

    #[test]
    fn a_query_equal_to_a_point_finds_it_first() {
        let points = values(13, 500 * 4);
        let control = RunControl::new();
        let found =
            nearest_between(&points[40..48], &points, 4, Metric::Euclidean, 3, &control).unwrap();
        assert_eq!((found[0], found[3]), (10, 11));
    }
}
