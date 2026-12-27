//! The k-nearest-neighbour graph of the cells in an embedding (task 6.6).
//!
//! Does: for every row of a dense `float32` embedding (its leading `n_components`
//! columns), find the `n_neighbors - 1` nearest other rows, as scanpy's `distances`
//! graph holds them (the cell itself is excluded by its position, so a duplicate cell is
//! a neighbour at distance 0). Exact search ([`NeighborSearch::Exact`]) ranks rows by
//! the SIMD distance kernels ([`Kernels::squared_distances`], [`Kernels::dot_products`],
//! `f64` in a fixed lane order), keeping each query's nearest rows in a sorted list. Its
//! result is the brute-force search's ([`brute_force`]: blocks of [`QUERY_BLOCK`] query
//! rows in parallel, each against tiles of [`POINT_TILE`] rows); since task 12.4 the
//! CPU computes it by ranking only the candidates an `f32` matrix-product filter
//! proves sufficient (`neighbors_exact.rs`), the same graph bit for bit. Approximate search ([`NeighborSearch::Approximate`], task 12.11)
//! clusters the rows and searches each cluster's rows only against the clusters nearest
//! to them, with the same filter and the same exact distances (`neighbors_clusters.rs`). Rows are ranked by (distance, row position), so ties go to the earlier
//! cell, and every row's result is computed alone: the same graph on any thread count
//! (R11). Euclidean distance is `sqrt` of the `f64` squared distance; cosine distance
//! is `1 - dot / (|a| |b|)` in `f64`, clipped to `[0, 2]`, and 1 when either row is
//! zero (scikit-learn's `cosine_distances`). Both are rounded once to `float32`.
//! The result is a CSR graph ([`NeighborGraph`]) with column indices increasing within
//! each row (format.md §7).
//! On a GPU (task 9.8), exact search takes each row's candidates from cytoplex-gpu's tiled
//! distances and top-k and ranks them here with the same exact distances, searching a
//! row again on the CPU when the candidates cannot be shown to hold its neighbours
//! (`neighbors_gpu.rs`): the same graph as on the CPU.
//! Does not: weight the graph (`connectivities.rs`, 6.7), read embeddings from the store
//! (5.11), or adjust `n_neighbors` to small data as scanpy does (`CP-E215` instead).

use std::borrow::Cow;
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_gpu::DeviceKernels;
use cytoplex_plan::{Metric, NeighborSearch, Neighbors};
use rayon::prelude::*;

use crate::connectivities::ConnectivityGraph;
use crate::kernels::Kernels;
use crate::neighbors_clusters;
use crate::neighbors_exact;
use crate::neighbors_gpu;
use crate::run_control::RunControl;

/// Query rows a parallel task searches together (one cancellation check each).
pub(crate) const QUERY_BLOCK: usize = 64;
/// Rows a block of queries compares against at once (`POINT_TILE x n_components`
/// `float32` values stay in cache while the block's queries pass over them).
pub(crate) const POINT_TILE: usize = 1024;

/// A k-nearest-neighbour graph in CSR: row `i` holds the `n_neighbors - 1` nearest
/// other rows of row `i`, column indices increasing, `float32` distances.
#[derive(Debug, Clone, PartialEq)]
pub struct NeighborGraph {
    n_neighbors: usize,
    indptr: Vec<u64>,
    indices: Vec<u32>,
    distances: Vec<f32>,
}

impl NeighborGraph {
    /// A graph from CSR arrays found elsewhere (such as scanpy's `distances`), so
    /// [`connectivities`](crate::connectivities) can weight the same neighbours.
    ///
    /// # Errors
    /// `CP-E215` unless `n_neighbors` is at least 2, `indptr` starts at 0 and gives each
    /// of at least one row exactly `n_neighbors - 1` entries, `indices` and `distances`
    /// have that many values, the indices of a row increase and lie below the number
    /// of rows, and every distance is finite and not negative.
    pub fn from_csr(
        n_neighbors: usize,
        indptr: Vec<u64>,
        indices: Vec<u32>,
        distances: Vec<f32>,
    ) -> Result<Self, CytoplexError> {
        let refuse = |parameter: &str, value: String, problem: String, accepted: &str| {
            CytoplexError::InvalidArgument {
                function: "NeighborGraph::from_csr".to_owned(),
                parameter: parameter.to_owned(),
                value,
                problem,
                accepted: accepted.to_owned(),
            }
        };
        if n_neighbors < 2 {
            return Err(refuse(
                "n_neighbors",
                n_neighbors.to_string(),
                "it counts the cell itself".to_owned(),
                "an int of at least 2",
            ));
        }
        let k = n_neighbors - 1;
        let n_cells = indptr.len().saturating_sub(1);
        if u32::try_from(n_cells.saturating_sub(1)).is_err() {
            return Err(refuse(
                "indptr",
                format!("{n_cells} rows"),
                "graph indices are uint32 (format.md §7)".to_owned(),
                "at most 2^32 rows",
            ));
        }
        let regular = n_cells > 0
            && n_cells.checked_mul(k).is_some()
            && indptr
                .iter()
                .enumerate()
                .all(|(row, &offset)| offset == (row * k) as u64);
        if !regular {
            return Err(refuse(
                "indptr",
                format!("{} offsets", indptr.len()),
                format!("its rows do not each hold n_neighbors - 1 = {k} entries from 0"),
                "the offsets 0, k, 2k, ... of at least one row",
            ));
        }
        if indices.len() != n_cells * k || distances.len() != n_cells * k {
            return Err(refuse(
                "indices",
                format!("{} indices, {} distances", indices.len(), distances.len()),
                format!("indptr gives {} entries", n_cells * k),
                "one index and one distance an entry",
            ));
        }
        for (row, columns) in indices.chunks_exact(k).enumerate() {
            let increasing = columns.windows(2).all(|pair| pair[0] < pair[1]);
            if !increasing || columns.iter().any(|&column| column as usize >= n_cells) {
                return Err(refuse(
                    "indices",
                    format!("{columns:?}"),
                    format!("row {row} does not increase below {n_cells}"),
                    "increasing row positions in each row",
                ));
            }
        }
        if let Some(entry) = distances.iter().position(|d| !d.is_finite() || *d < 0.0) {
            return Err(refuse(
                "distances",
                distances[entry].to_string(),
                format!("entry {entry} is not a finite distance"),
                "finite values of at least 0",
            ));
        }
        Ok(Self {
            n_neighbors,
            indptr,
            indices,
            distances,
        })
    }

    /// The number of rows (and columns): the cells searched.
    pub fn n_cells(&self) -> usize {
        self.indptr.len() - 1
    }

    /// Neighbours per cell, the cell itself included (each row stores one fewer).
    pub fn n_neighbors(&self) -> usize {
        self.n_neighbors
    }

    /// The row pointer: `n_cells() + 1` offsets into [`NeighborGraph::indices`].
    pub fn indptr(&self) -> &[u64] {
        &self.indptr
    }

    /// Each row's neighbours (row positions), increasing within a row.
    pub fn indices(&self) -> &[u32] {
        &self.indices
    }

    /// The distance to each neighbour, as [`NeighborGraph::indices`] orders them (0 to a
    /// duplicate cell is a stored entry).
    pub fn distances(&self) -> &[f32] {
        &self.distances
    }
}

/// What a `neighbors` node computed (tasks 6.6, 6.7): the distance graph over the rows
/// of the embedding it searched, and its connectivities.
#[derive(Debug, Clone, PartialEq)]
pub struct NeighborStatistics {
    pub(crate) cells: Arc<Vec<u64>>,
    pub(crate) distances: NeighborGraph,
    pub(crate) connectivities: ConnectivityGraph,
}

impl NeighborStatistics {
    /// The store table position of each graph row (and column): the embedding's rows,
    /// in stream order (for a `pca` embedding, its `cells()`).
    pub fn cells(&self) -> &[u64] {
        &self.cells
    }

    /// scanpy's `distances` graph.
    pub fn distances(&self) -> &NeighborGraph {
        &self.distances
    }

    /// scanpy's `connectivities` graph: UMAP's fuzzy weights on
    /// [`NeighborStatistics::distances`] (task 6.7, [`crate::connectivities`]).
    pub fn connectivities(&self) -> &ConnectivityGraph {
        &self.connectivities
    }
}

/// The neighbour graph of the rows of `embedding` (row-major, `width` values a row) as
/// `params` asks (`params.embedding` and `params.key` are not read), on the current
/// rayon pool.
///
/// # Errors
/// `CP-E215` if `width` is 0 or does not divide the embedding, `n_components` is 0 or
/// above `width`, `n_neighbors` is below 2 or above the number of rows, there are more
/// than 2^32 rows, or a value of the used components is not finite.
pub fn nearest_neighbors(
    embedding: &[f32],
    width: usize,
    params: &Neighbors,
) -> Result<NeighborGraph, CytoplexError> {
    search(embedding, width, params, None, &RunControl::new())
}

/// [`nearest_neighbors`], cancelled through `control` (`CP-E503`); exact search takes
/// its candidates from `gpu` when given (task 9.8, `neighbors_gpu.rs`: the same graph).
///
/// # Errors
/// As [`nearest_neighbors`]; `CP-E505` if the GPU fails.
pub(crate) fn search(
    embedding: &[f32],
    width: usize,
    params: &Neighbors,
    gpu: Option<&DeviceKernels>,
    control: &RunControl,
) -> Result<NeighborGraph, CytoplexError> {
    if width == 0 || !embedding.len().is_multiple_of(width) {
        return Err(invalid(
            "embedding",
            &format!("{} values", embedding.len()),
            &format!("they are not rows of {width} components"),
            "a row-major embedding with at least one component",
        ));
    }
    let n_rows = embedding.len() / width;
    let used = match params.n_components {
        None => width,
        Some(n) => match usize::try_from(n) {
            Ok(n) if (1..=width).contains(&n) => n,
            _ => {
                return Err(invalid(
                    "n_components",
                    &n.to_string(),
                    &format!("the embedding has {width} components"),
                    &format!("an int from 1 to {width}, or None for all"),
                ));
            }
        },
    };
    let n_neighbors = usize::try_from(params.n_neighbors).unwrap_or(usize::MAX);
    if n_neighbors < 2 || n_neighbors > n_rows {
        return Err(invalid(
            "n_neighbors",
            &params.n_neighbors.to_string(),
            &format!(
                "it counts the cell itself, and {n_rows} cells reach neighbors (scanpy \
                 would lower it to {}; cytoplex asks)",
                1 + n_rows / 2
            ),
            &format!("an int from 2 to {}", n_rows.max(2)),
        ));
    }
    if u32::try_from(n_rows - 1).is_err() {
        return Err(invalid(
            "embedding",
            &format!("{n_rows} cells"),
            "graph indices are uint32 (format.md §7)",
            "at most 2^32 cells",
        ));
    }
    let points: Cow<'_, [f32]> = if used == width {
        Cow::Borrowed(embedding)
    } else {
        Cow::Owned(
            embedding
                .chunks_exact(width)
                .flat_map(|row| &row[..used])
                .copied()
                .collect(),
        )
    };
    if let Some(position) = points.iter().position(|value| !value.is_finite()) {
        return Err(invalid(
            "embedding",
            &points[position].to_string(),
            &format!(
                "row {}, component {} is not finite",
                position / used,
                position % used
            ),
            "finite values",
        ));
    }
    let space = Space::new(points, used, params.metric);
    let k = n_neighbors - 1;
    let nearest = match params.search {
        NeighborSearch::Exact => match gpu {
            Some(gpu) => neighbors_gpu::exact(&space, k, gpu, control)?,
            None => neighbors_exact::exact(&space, k, control)?,
        },
        NeighborSearch::Approximate => {
            neighbors_clusters::approximate(&space, k, params.seed, control)?
        }
    };
    Ok(space.graph(nearest, n_neighbors))
}

fn invalid(parameter: &str, value: &str, problem: &str, accepted: &str) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: "neighbors".to_owned(),
        parameter: parameter.to_owned(),
        value: value.to_owned(),
        problem: problem.to_owned(),
        accepted: accepted.to_owned(),
    }
}

/// The rows searched, with what ranking them needs.
pub(crate) struct Space<'a> {
    points: Cow<'a, [f32]>,
    width: usize,
    n_rows: usize,
    metric: Metric,
    /// Each row's Euclidean norm (cosine only).
    norms: Vec<f64>,
    kernels: Kernels,
}

impl<'a> Space<'a> {
    pub(crate) fn new(points: Cow<'a, [f32]>, width: usize, metric: Metric) -> Self {
        let kernels = Kernels::detected();
        let n_rows = points.len() / width;
        let norms = match metric {
            Metric::Euclidean => Vec::new(),
            Metric::Cosine => {
                let mut squares = [0.0];
                points
                    .chunks_exact(width)
                    .map(|row| {
                        kernels.dot_products(row, row, &mut squares);
                        squares[0].sqrt()
                    })
                    .collect()
            }
        };
        Self {
            points,
            width,
            n_rows,
            metric,
            norms,
            kernels,
        }
    }

    pub(crate) fn n_rows(&self) -> usize {
        self.n_rows
    }

    pub(crate) fn width(&self) -> usize {
        self.width
    }

    pub(crate) fn metric(&self) -> Metric {
        self.metric
    }

    /// Every row, row-major.
    pub(crate) fn rows(&self) -> &[f32] {
        &self.points
    }

    pub(crate) fn row(&self, row: usize) -> &[f32] {
        &self.points[row * self.width..(row + 1) * self.width]
    }

    pub(crate) fn norm(&self, row: usize) -> f64 {
        self.norms[row]
    }

    /// The ranking key of `query` against rows `start..start + out.len()`, into `out`:
    /// the squared Euclidean distance, or the cosine distance.
    pub(crate) fn keys(&self, query: usize, start: usize, out: &mut [f64]) {
        let norm = self.norms.get(query).copied().unwrap_or(0.0);
        self.keys_of(self.row(query), norm, start, out);
    }

    /// As [`Space::keys`], of a row `query` that need not be one of the space's, whose
    /// Euclidean norm is `query_norm` (cosine only).
    pub(crate) fn keys_of(&self, query: &[f32], query_norm: f64, start: usize, out: &mut [f64]) {
        let points = &self.points[start * self.width..(start + out.len()) * self.width];
        match self.metric {
            Metric::Euclidean => self.kernels.squared_distances(query, points, out),
            Metric::Cosine => {
                self.kernels.dot_products(query, points, out);
                for (key, &norm) in out.iter_mut().zip(&self.norms[start..]) {
                    *key = cosine_distance(*key, query_norm, norm);
                }
            }
        }
    }

    /// The distance a ranking key stands for.
    fn distance(&self, key: f64) -> f64 {
        match self.metric {
            Metric::Euclidean => key.sqrt(),
            Metric::Cosine => key,
        }
    }

    /// The CSR graph of `nearest` (`k` entries a row, each row ranked).
    fn graph(&self, nearest: Vec<(f64, u32)>, n_neighbors: usize) -> NeighborGraph {
        let k = n_neighbors - 1;
        let mut indptr = Vec::with_capacity(self.n_rows + 1);
        let mut indices = Vec::with_capacity(nearest.len());
        let mut distances = Vec::with_capacity(nearest.len());
        let mut row = Vec::with_capacity(k);
        indptr.push(0);
        for ranked in nearest.chunks_exact(k) {
            row.clear();
            row.extend_from_slice(ranked);
            row.sort_unstable_by_key(|&(_, index)| index);
            for &(key, index) in &row {
                indices.push(index);
                distances.push(self.distance(key) as f32);
            }
            indptr.push(indices.len() as u64);
        }
        NeighborGraph {
            n_neighbors,
            indptr,
            indices,
            distances,
        }
    }
}

/// `1 - dot / (|a| |b|)` clipped to `[0, 2]`; 1 when either norm is 0 (scikit-learn
/// normalises a zero row to zero, so its similarity to anything is 0).
fn cosine_distance(dot: f64, left: f64, right: f64) -> f64 {
    if left == 0.0 || right == 0.0 {
        return 1.0;
    }
    (1.0 - dot / (left * right)).clamp(0.0, 2.0)
}

/// The `k` nearest rows offered so far, ranked by (key, row).
pub(crate) struct Nearest {
    k: usize,
    entries: Vec<(f64, u32)>,
}

impl Nearest {
    pub(crate) fn new(k: usize) -> Self {
        Self {
            k,
            entries: Vec::with_capacity(k + 1),
        }
    }

    /// Keep row `index` at `key` if it ranks among the `k` nearest.
    #[inline]
    pub(crate) fn offer(&mut self, key: f64, index: u32) {
        let before = |entry: &(f64, u32)| entry.0 < key || (entry.0 == key && entry.1 < index);
        if self.entries.len() == self.k {
            match self.entries.last() {
                Some(worst) if before(worst) => return,
                _ => {}
            }
            self.entries.pop();
        }
        let at = self.entries.partition_point(before);
        self.entries.insert(at, (key, index));
    }

    pub(crate) fn entries(&self) -> &[(f64, u32)] {
        &self.entries
    }
}

/// Brute-force exact search: each row's `k` nearest other rows, ranked, `k` entries a
/// row, every row against every row. The reference the filtered search
/// (`neighbors_exact.rs`) equals, and its fallback.
pub(crate) fn brute_force(
    space: &Space<'_>,
    k: usize,
    control: &RunControl,
) -> Result<Vec<(f64, u32)>, CytoplexError> {
    let n = space.n_rows();
    let mut nearest = vec![(0.0, 0_u32); n * k];
    nearest
        .par_chunks_mut(QUERY_BLOCK * k)
        .enumerate()
        .try_for_each(|(block, out)| {
            control.check()?;
            let queries = block * QUERY_BLOCK..(block * QUERY_BLOCK + QUERY_BLOCK).min(n);
            let mut found: Vec<Nearest> = queries.clone().map(|_| Nearest::new(k)).collect();
            let mut keys = vec![0.0; POINT_TILE.min(n)];
            for start in (0..n).step_by(POINT_TILE) {
                let keys = &mut keys[..POINT_TILE.min(n - start)];
                for (query, found) in queries.clone().zip(&mut found) {
                    space.keys(query, start, keys);
                    for (offset, &key) in keys.iter().enumerate() {
                        let row = start + offset;
                        if row != query {
                            found.offer(key, row as u32);
                        }
                    }
                }
            }
            for (found, out) in found.iter().zip(out.chunks_exact_mut(k)) {
                out.copy_from_slice(found.entries());
            }
            Ok(())
        })?;
    Ok(nearest)
}

/// Row `query`'s `k` nearest other rows, searched against every row as
/// [`brute_force`] does.
pub(crate) fn search_row(space: &Space<'_>, k: usize, query: usize) -> Nearest {
    let n = space.n_rows();
    let mut found = Nearest::new(k);
    let mut keys = vec![0.0; POINT_TILE.min(n)];
    for start in (0..n).step_by(POINT_TILE) {
        let keys = &mut keys[..POINT_TILE.min(n - start)];
        space.keys(query, start, keys);
        for (offset, &key) in keys.iter().enumerate() {
            let row = start + offset;
            if row != query {
                found.offer(key, row as u32);
            }
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(n_neighbors: u64, metric: Metric, search: NeighborSearch) -> Neighbors {
        Neighbors {
            embedding: "X_pca".to_owned(),
            n_components: None,
            n_neighbors,
            metric,
            search,
            seed: 0,
            key: None,
        }
    }

    #[test]
    fn nearest_keeps_the_k_smallest_ties_to_the_earlier_row() {
        let mut nearest = Nearest::new(2);
        for (key, index) in [(3.0, 0), (1.0, 5), (1.0, 2), (0.5, 9), (1.0, 1)] {
            nearest.offer(key, index);
        }
        assert_eq!(nearest.entries(), [(0.5, 9), (1.0, 1)]);
    }

    #[test]
    fn a_line_of_points() {
        // Rows at 0, 1, 3, 7 on a line.
        let embedding = [0.0, 1.0, 3.0, 7.0];
        let graph = nearest_neighbors(
            &embedding,
            1,
            &params(3, Metric::Euclidean, NeighborSearch::Exact),
        )
        .unwrap();
        assert_eq!(graph.indptr(), [0, 2, 4, 6, 8]);
        assert_eq!(graph.indices(), [1, 2, 0, 2, 0, 1, 1, 2]);
        assert_eq!(graph.distances(), [1.0, 3.0, 1.0, 2.0, 3.0, 2.0, 6.0, 4.0]);
    }

    #[test]
    fn from_csr_refuses_malformed_graphs() {
        let code = |result: Result<NeighborGraph, CytoplexError>| result.unwrap_err().code();
        let graph = |n: usize, indptr: &[u64], indices: &[u32], distances: &[f32]| {
            NeighborGraph::from_csr(n, indptr.to_vec(), indices.to_vec(), distances.to_vec())
        };
        assert!(graph(2, &[0, 1, 2], &[1, 0], &[1.0, 1.0]).is_ok());
        assert_eq!(code(graph(1, &[0, 0], &[], &[])), "CP-E215");
        assert_eq!(code(graph(2, &[0], &[], &[])), "CP-E215");
        assert_eq!(code(graph(2, &[0, 2, 2], &[1, 0], &[1.0, 1.0])), "CP-E215");
        assert_eq!(code(graph(2, &[0, 1, 2], &[1, 2], &[1.0, 1.0])), "CP-E215");
        assert_eq!(
            code(graph(2, &[0, 1, 2], &[1, 0], &[1.0, f32::NAN])),
            "CP-E215"
        );
        assert_eq!(code(graph(2, &[0, 1, 2], &[1, 0], &[1.0, -1.0])), "CP-E215");
        assert_eq!(
            code(graph(3, &[0, 2, 4], &[1, 1, 0, 0], &[1.0; 4])),
            "CP-E215"
        );
        assert_eq!(code(graph(usize::MAX, &[0, 0, 0], &[], &[])), "CP-E215");
    }

    #[test]
    fn cosine_of_a_zero_row_is_one() {
        assert_eq!(cosine_distance(0.0, 0.0, 2.0), 1.0);
        assert_eq!(cosine_distance(4.0, 2.0, 2.0), 0.0);
        assert_eq!(cosine_distance(-4.0, 2.0, 2.0), 2.0);
    }

    #[test]
    fn refuses_bad_arguments() {
        let embedding = [0.0_f32; 6];
        let message =
            |result: Result<NeighborGraph, CytoplexError>| result.unwrap_err().to_string();
        let euclidean = params(4, Metric::Euclidean, NeighborSearch::Exact);
        assert!(message(nearest_neighbors(&embedding, 2, &euclidean)).contains("n_neighbors"));
        assert!(message(nearest_neighbors(&embedding, 4, &euclidean)).contains("rows of 4"));
        let mut wide = params(2, Metric::Euclidean, NeighborSearch::Exact);
        wide.n_components = Some(3);
        assert!(message(nearest_neighbors(&embedding, 2, &wide)).contains("n_components"));
        let not_finite = [0.0, f32::NAN, 1.0, 2.0];
        assert!(
            message(nearest_neighbors(
                &not_finite,
                2,
                &params(2, Metric::Euclidean, NeighborSearch::Exact)
            ))
            .contains("row 0, component 1")
        );
    }
}
