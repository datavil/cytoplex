//! The eigenpairs of largest absolute value of a sparse symmetric matrix (issue #41), as
//! scipy's `eigsh(which="LM")` gives scanpy.
//!
//! Does: a thick-restart Lanczos method with full reorthogonalisation. One basis of
//! [`basis_columns`] vectors is grown one product at a time; Rayleigh-Ritz on it gives the
//! pairs, the leading ones are kept, and the basis grows again until every wanted pair
//! has a residual of at most [`TOLERANCE`]. A Krylov basis holds one direction of a
//! repeated eigenvalue only (a graph of several components repeats 1), so the method
//! then starts again from a random vector orthogonal to what it found, until that
//! finds nothing larger. Small matrices are solved densely. Pairs come sorted by falling
//! eigenvalue, each vector of norm 1 and signed so its largest absolute value is positive.
//! Start vectors come from the seed; sums run over fixed chunks of rows in row order: the
//! same bits on any thread count (R11).
//! Does not: match ARPACK's basis of a repeated eigenvalue (any basis is right).

use cytoplex_error::CytoplexError;
use cytoplex_plan::diffmap_basis_columns;
use faer::{Mat, Side};
use rayon::prelude::*;

use crate::run_control::RunControl;
use crate::transition_matrix::{ROW_CHUNK, TransitionMatrix};
use crate::umap_spectral::Draws;

/// A pair has converged when `||T v - theta v||` is at most this (`T` has norm 1).
const TOLERANCE: f64 = 1e-10;

/// The same for the first pair not wanted, before a restart is trusted to have found
/// nothing larger.
const CHECK_TOLERANCE: f64 = 1e-3;

/// Two eigenvalues this close are the same (their error is far below the residual's).
const SAME_VALUE: f64 = 1e-9;

/// Restarts before giving up.
const MAX_RESTARTS: usize = 5000;

/// The most vectors the basis holds for `wanted` pairs (the estimate prices the same).
fn basis_columns(wanted: usize) -> usize {
    usize::try_from(diffmap_basis_columns(wanted as u64)).unwrap_or(usize::MAX)
}

/// Eigenvalues, falling, and their vectors (one `Vec` each).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Eigenpairs {
    pub(crate) values: Vec<f64>,
    pub(crate) vectors: Vec<Vec<f64>>,
}

/// The `wanted` eigenpairs of `matrix` of largest absolute value, sorted by falling
/// eigenvalue. `wanted` is at most the matrix's size.
///
/// # Errors
/// `CP-E215` if they do not converge; `CP-E503` when cancelled.
pub(crate) fn largest_eigenpairs(
    matrix: &TransitionMatrix,
    wanted: usize,
    seed: u64,
    control: &RunControl,
) -> Result<Eigenpairs, CytoplexError> {
    let n = matrix.n();
    if n <= 4 * basis_columns(wanted) {
        return dense(matrix, wanted);
    }
    let columns = basis_columns(wanted);
    let mut draws = Draws::new(seed, 0x4449_4646);
    let mut basis = Basis::new(n, columns + 1);
    let mut projected = vec![0.0; columns * columns];
    // The vectors kept from the restart before, and what grows the basis next.
    let mut kept = 0;
    basis.push_random(0, &mut draws)?;
    // The values found when the search last started again from a random vector.
    let mut before: Option<Vec<f64>> = None;
    for _ in 0..MAX_RESTARTS {
        let mut norm = 0.0;
        for column in kept..columns {
            control.check()?;
            let coefficients;
            (coefficients, norm) = basis.extend(matrix, column);
            for (row, &value) in coefficients.iter().enumerate() {
                projected[row * columns + column] = value;
                projected[column * columns + row] = value;
            }
            if norm <= f64::EPSILON * 16.0 {
                // The basis holds an invariant space: go on in its complement.
                basis.push_random(column + 1, &mut draws)?;
                norm = 0.0;
            }
        }
        let ritz = Ritz::new(&projected, columns)?;
        // The last row of the small eigenvectors gives each pair's residual.
        let residual = |rank: usize| (norm * ritz.vector(rank, columns - 1)).abs();
        let converged = (0..wanted).all(|rank| residual(rank) <= TOLERANCE);
        let values = ritz.values(wanted);
        // The values and not the vectors: with more parts than `wanted`, every search
        // finds other vectors of the eigenvalue 1, as good as those before.
        let nothing_larger = before.as_ref().is_some_and(|before| {
            (before.iter().zip(&values)).all(|(a, b)| b.abs() - a.abs() <= SAME_VALUE)
        });
        if converged && nothing_larger && residual(wanted) <= CHECK_TOLERANCE {
            basis.rotate(&ritz, wanted);
            return Ok(sorted(values, &basis, wanted));
        }
        let fresh = converged && !nothing_larger;
        let keep = if fresh {
            wanted
        } else {
            wanted + (columns - wanted) / 3
        };
        basis.rotate(&ritz, keep);
        projected.fill(0.0);
        for (rank, value) in ritz.values(keep).into_iter().enumerate() {
            projected[rank * columns + rank] = value;
        }
        if fresh {
            before = Some(values);
            basis.push_random(keep, &mut draws)?;
        } else {
            basis.move_last(columns, keep);
        }
        kept = keep;
    }
    Err(not_converged())
}

/// Every eigenpair of a small matrix, the `wanted` of largest absolute value kept.
fn dense(matrix: &TransitionMatrix, wanted: usize) -> Result<Eigenpairs, CytoplexError> {
    let n = matrix.n();
    let ritz = Ritz::new(&matrix.to_dense(), n)?;
    let mut basis = Basis::new(n, wanted);
    for column in 0..wanted {
        let vector: Vec<f64> = (0..n).map(|row| ritz.vector(column, row)).collect();
        basis.set(column, &vector);
    }
    Ok(sorted(ritz.values(wanted), &basis, wanted))
}

/// The first `wanted` columns of `basis` with their `values`, by falling value, signed.
fn sorted(values: Vec<f64>, basis: &Basis, wanted: usize) -> Eigenpairs {
    let mut order: Vec<usize> = (0..wanted).collect();
    order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));
    let vectors = order
        .iter()
        .map(|&column| {
            let mut vector = basis.column(column);
            let norm = vector.iter().map(|value| value * value).sum::<f64>().sqrt();
            let (mut largest, mut sign) = (0.0_f64, 1.0);
            for &value in &vector {
                if value.abs() > largest {
                    (largest, sign) = (value.abs(), value.signum());
                }
            }
            for value in &mut vector {
                *value *= sign / norm;
            }
            vector
        })
        .collect();
    Eigenpairs {
        values: order.iter().map(|&column| values[column]).collect(),
        vectors,
    }
}

/// The eigenpairs of a small dense symmetric matrix, by falling absolute value.
struct Ritz {
    values: Vec<f64>,
    vectors: Mat<f64>,
    order: Vec<usize>,
}

impl Ritz {
    fn new(matrix: &[f64], n: usize) -> Result<Self, CytoplexError> {
        let matrix = Mat::from_fn(n, n, |row, column| matrix[row * n + column]);
        let eigen = matrix
            .self_adjoint_eigen(Side::Lower)
            .map_err(|_| not_converged())?;
        let values: Vec<f64> = eigen.S().column_vector().iter().copied().collect();
        if values.iter().any(|value| !value.is_finite()) {
            return Err(not_converged());
        }
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| {
            (values[b].abs().total_cmp(&values[a].abs())).then(values[b].total_cmp(&values[a]))
        });
        Ok(Self {
            values,
            vectors: eigen.U().to_owned(),
            order,
        })
    }

    fn values(&self, count: usize) -> Vec<f64> {
        (self.order[..count].iter())
            .map(|&index| self.values[index])
            .collect()
    }

    /// Entry `row` of the vector of rank `rank`.
    fn vector(&self, rank: usize, row: usize) -> f64 {
        self.vectors[(row, self.order[rank])]
    }
}

/// Up to `capacity` vectors over `n` rows, stored by chunks of [`ROW_CHUNK`] rows, each
/// chunk column by column, so that a task works on all vectors of its rows.
struct Basis {
    n: usize,
    capacity: usize,
    values: Vec<f64>,
}

impl Basis {
    fn new(n: usize, capacity: usize) -> Self {
        Self {
            n,
            capacity,
            values: vec![0.0; n * capacity],
        }
    }

    fn chunks(&self) -> rayon::slice::Chunks<'_, f64> {
        self.values.par_chunks(ROW_CHUNK * self.capacity)
    }

    fn chunks_mut(&mut self) -> rayon::slice::ChunksMut<'_, f64> {
        self.values.par_chunks_mut(ROW_CHUNK * self.capacity)
    }

    fn column(&self, column: usize) -> Vec<f64> {
        let mut found = Vec::with_capacity(self.n);
        for chunk in self.values.chunks(ROW_CHUNK * self.capacity) {
            let rows = chunk.len() / self.capacity;
            found.extend_from_slice(&chunk[column * rows..(column + 1) * rows]);
        }
        found
    }

    fn set(&mut self, column: usize, vector: &[f64]) {
        let capacity = self.capacity;
        self.chunks_mut()
            .zip(vector.par_chunks(ROW_CHUNK))
            .for_each(|(chunk, part)| {
                let rows = chunk.len() / capacity;
                chunk[column * rows..(column + 1) * rows].copy_from_slice(part);
            });
    }

    /// `vector` less its projection on the first `count` vectors, twice (the second
    /// removes the first's rounding); the coefficients and the norm of what is left.
    fn orthogonalise(&self, vector: &mut [f64], count: usize) -> (Vec<f64>, f64) {
        let mut coefficients = vec![0.0; count];
        for _ in 0..2 {
            let parts: Vec<Vec<f64>> = self
                .chunks()
                .zip(vector.par_chunks(ROW_CHUNK))
                .map(|(chunk, part)| {
                    let rows = part.len();
                    (0..count)
                        .map(|column| dot(&chunk[column * rows..(column + 1) * rows], part))
                        .collect()
                })
                .collect();
            let mut sums = vec![0.0; count];
            for part in parts {
                for (sum, value) in sums.iter_mut().zip(part) {
                    *sum += value;
                }
            }
            self.chunks()
                .zip(vector.par_chunks_mut(ROW_CHUNK))
                .for_each(|(chunk, part)| {
                    let rows = part.len();
                    for (column, &sum) in sums.iter().enumerate() {
                        let other = &chunk[column * rows..(column + 1) * rows];
                        for (value, o) in part.iter_mut().zip(other) {
                            *value -= sum * o;
                        }
                    }
                });
            for (coefficient, sum) in coefficients.iter_mut().zip(sums) {
                *coefficient += sum;
            }
        }
        let squares: Vec<f64> = vector
            .par_chunks(ROW_CHUNK)
            .map(|part| dot(part, part))
            .collect();
        (coefficients, squares.into_iter().sum::<f64>().sqrt())
    }

    /// Multiply vector `column` by `matrix` and store what the vectors up to it do not
    /// span, normalised, as vector `column + 1`; the product's coefficients on them and
    /// the norm before normalising.
    fn extend(&mut self, matrix: &TransitionMatrix, column: usize) -> (Vec<f64>, f64) {
        let mut product = vec![0.0; self.n];
        matrix.multiply(&self.column(column), &mut product);
        let (coefficients, norm) = self.orthogonalise(&mut product, column + 1);
        if norm > 0.0 {
            product.par_iter_mut().for_each(|value| *value /= norm);
        }
        self.set(column + 1, &product);
        (coefficients, norm)
    }

    /// Set vector `column` to a random direction orthogonal to those before it.
    fn push_random(&mut self, column: usize, draws: &mut Draws) -> Result<(), CytoplexError> {
        for _ in 0..8 {
            let mut vector: Vec<f64> = (0..self.n).map(|_| draws.uniform_in(-1.0, 1.0)).collect();
            let (_, norm) = self.orthogonalise(&mut vector, column);
            if norm > 1e-6 {
                vector.iter_mut().for_each(|value| *value /= norm);
                self.set(column, &vector);
                return Ok(());
            }
        }
        Err(not_converged())
    }

    /// Replace the first vectors by the `count` leading combinations of `ritz`.
    fn rotate(&mut self, ritz: &Ritz, count: usize) {
        let capacity = self.capacity;
        let old = ritz.vectors.nrows();
        self.chunks_mut().for_each(|chunk| {
            let rows = chunk.len() / capacity;
            let mut rotated = vec![0.0; rows * count];
            for (rank, out) in rotated.chunks_mut(rows).enumerate() {
                for column in 0..old {
                    let factor = ritz.vector(rank, column);
                    let values = &chunk[column * rows..(column + 1) * rows];
                    for (value, v) in out.iter_mut().zip(values) {
                        *value += factor * v;
                    }
                }
            }
            chunk[..rows * count].copy_from_slice(&rotated);
        });
    }

    /// Copy vector `from` to vector `to`.
    fn move_last(&mut self, from: usize, to: usize) {
        let capacity = self.capacity;
        self.chunks_mut().for_each(|chunk| {
            let rows = chunk.len() / capacity;
            chunk.copy_within(from * rows..(from + 1) * rows, to * rows);
        });
    }
}

/// `x . y` in eight running sums (the compiler vectorises them; the same bits anywhere).
fn dot(x: &[f64], y: &[f64]) -> f64 {
    let mut lanes = [0.0; 8];
    let (x_parts, y_parts) = (x.chunks_exact(8), y.chunks_exact(8));
    let rest: f64 = (x_parts.remainder().iter())
        .zip(y_parts.remainder())
        .map(|(a, b)| a * b)
        .sum();
    for (a, b) in x_parts.zip(y_parts) {
        for lane in 0..8 {
            lanes[lane] += a[lane] * b[lane];
        }
    }
    lanes.iter().sum::<f64>() + rest
}

fn not_converged() -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: "diffmap".to_owned(),
        parameter: "graph".to_owned(),
        value: "the graph's transition matrix".to_owned(),
        problem: "its eigenvectors did not converge: too many eigenvalues lie next to 1, as \
                  in a graph of long chains of cells"
            .to_owned(),
        accepted: "a graph with more neighbours per cell (neighbors(n_neighbors=...))".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `copies` separate rings of `size` cells, each cell joined to the ones `offsets`
    /// away with weights varying by edge (the same in every copy).
    fn rings(copies: usize, size: usize, offsets: &[usize]) -> TransitionMatrix {
        let (mut indptr, mut indices, mut weights) = (vec![0_u64], Vec::new(), Vec::new());
        for copy in 0..copies {
            for cell in 0..size {
                let mut row = Vec::new();
                for &offset in offsets {
                    for (other, low) in [
                        ((cell + offset) % size, cell),
                        ((cell + size - offset) % size, (cell + size - offset) % size),
                    ] {
                        let weight = 0.2 + ((low * 7919 + offset * 31) % 997) as f32 / 997.0;
                        row.push(((copy * size + other) as u32, weight));
                    }
                }
                row.sort_by_key(|&(other, _)| other);
                for (other, weight) in row {
                    indices.push(other);
                    weights.push(weight);
                }
                indptr.push(indices.len() as u64);
            }
        }
        TransitionMatrix::new(&indptr, &indices, &weights, "diffmap").unwrap()
    }

    fn residual(matrix: &TransitionMatrix, value: f64, vector: &[f64]) -> f64 {
        let mut product = vec![0.0; matrix.n()];
        matrix.multiply(vector, &mut product);
        (product.iter().zip(vector))
            .map(|(p, v)| (p - value * v).powi(2))
            .sum::<f64>()
            .sqrt()
    }

    #[test]
    fn the_iteration_finds_the_dense_solution() {
        for (copies, matrix) in [
            (1, rings(1, 300, &[1, 2, 40])),
            // Every eigenvalue three times: a Krylov basis alone finds each once.
            (3, rings(3, 100, &[1, 2, 17])),
            // More parts than vectors wanted: any 15 of the 20 for eigenvalue 1.
            (20, rings(20, 15, &[1, 2])),
        ] {
            let control = RunControl::new();
            let found = largest_eigenpairs(&matrix, 15, 3, &control).unwrap();
            let reference = dense(&matrix, 15).unwrap();
            for (rank, (a, b)) in found.values.iter().zip(&reference.values).enumerate() {
                assert!(
                    (a - b).abs() < 1e-10,
                    "copies {copies} rank {rank}: {a} {b}"
                );
            }
            for (value, vector) in found.values.iter().zip(&found.vectors) {
                let residual = residual(&matrix, *value, vector);
                assert!(residual < 1e-9, "copies {copies} {value}: {residual}");
            }
            for (i, a) in found.vectors.iter().enumerate() {
                for (j, b) in found.vectors.iter().enumerate() {
                    let expected = f64::from(u8::from(i == j));
                    assert!((dot(a, b) - expected).abs() < 1e-9, "{copies}: {i} {j}");
                }
            }
        }
    }

    #[test]
    fn the_same_bits_on_any_thread_count() {
        let matrix = rings(2, 5000, &[1, 3, 90]);
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| largest_eigenpairs(&matrix, 5, 9, &RunControl::new()).unwrap())
        };
        assert_eq!(run(1), run(4));
    }

    #[test]
    fn a_cancelled_run_stops() {
        let control = RunControl::new();
        control.cancel();
        let error = largest_eigenpairs(&rings(1, 2000, &[1]), 3, 0, &control).unwrap_err();
        assert_eq!(error.code(), "CP-E503");
    }
}
