//! The symmetric transition matrix of a cell graph (issue #41): scanpy's
//! `compute_transitions` with its density normalisation.
//!
//! Does: from connectivities `K` with row sums `d`, build
//! `T = Z^-1 D^-1 K D^-1 Z^-1`, `Z` the square roots of the row sums of `D^-1 K D^-1`
//! (Coifman and Lafon's density rescaling, then the symmetric form of the transition
//! matrix: the same eigenvalues), in `float64` (scanpy keeps the graph's `float32`); give
//! its products and connected components. A cell without edges has an empty row
//! (scanpy divides by 0). Refuses a graph that is not symmetric (`CP-E215`): its
//! eigenvectors would not be those the callers want.
//! Does not: find eigenvectors (`eigen_symmetric.rs`).

use cytoplex_error::CytoplexError;
use rayon::prelude::*;

/// The rows a parallel task handles; sums over cells add these parts in row order, so
/// they have the same bits on any thread count (R11).
pub(crate) const ROW_CHUNK: usize = 4096;

/// How far the weights of an edge's two directions may differ, relative to the larger
/// (`float32` rounding of a graph symmetrised elsewhere).
const SYMMETRY_TOLERANCE: f64 = 1e-5;

/// `T` in CSR over `n` cells.
#[derive(Debug, Clone)]
pub(crate) struct TransitionMatrix {
    indptr: Vec<usize>,
    indices: Vec<u32>,
    weights: Vec<f64>,
}

impl TransitionMatrix {
    /// `T` of the graph of these CSR arrays, whose invariants `CellGraph::new` checked;
    /// `method` names the step in errors.
    ///
    /// # Errors
    /// `CP-E215` for a graph that is not symmetric.
    pub(crate) fn new(
        indptr: &[u64],
        indices: &[u32],
        weights: &[f32],
        method: &str,
    ) -> Result<Self, CytoplexError> {
        let indptr: Vec<usize> = indptr.iter().map(|&offset| offset as usize).collect();
        check_symmetric(&indptr, indices, weights, method)?;
        let row_sums = |values: &[f64]| -> Vec<f64> {
            indptr
                .par_windows(2)
                .map(|ends| values[ends[0]..ends[1]].iter().sum())
                .collect()
        };
        // `K_ij / (scale_i scale_j)`, 0 where a scale is 0 (an edge of weight 0).
        let rescale = |values: &mut [f64], scale: &[f64]| {
            let rows = split_rows(&indptr, values);
            rows.into_par_iter().enumerate().for_each(|(row, values)| {
                for (value, &column) in values.iter_mut().zip(&indices[indptr[row]..]) {
                    let divisor = scale[row] * scale[column as usize];
                    *value = if divisor > 0.0 { *value / divisor } else { 0.0 };
                }
            });
        };
        let mut values: Vec<f64> = weights.par_iter().map(|&w| f64::from(w)).collect();
        let density = row_sums(&values);
        rescale(&mut values, &density);
        let roots: Vec<f64> = row_sums(&values).into_iter().map(f64::sqrt).collect();
        rescale(&mut values, &roots);
        Ok(Self {
            indptr,
            indices: indices.to_vec(),
            weights: values,
        })
    }

    /// The number of cells.
    pub(crate) fn n(&self) -> usize {
        self.indptr.len() - 1
    }

    /// `out = T x`.
    pub(crate) fn multiply(&self, x: &[f64], out: &mut [f64]) {
        out.par_chunks_mut(ROW_CHUNK)
            .enumerate()
            .for_each(|(chunk, out)| {
                for (offset, value) in out.iter_mut().enumerate() {
                    let row = chunk * ROW_CHUNK + offset;
                    let entries = self.indptr[row]..self.indptr[row + 1];
                    *value = self.weights[entries.clone()]
                        .iter()
                        .zip(&self.indices[entries])
                        .map(|(weight, &column)| weight * x[column as usize])
                        .sum();
                }
            });
    }

    /// `T` as a dense row-major matrix (small graphs only).
    pub(crate) fn to_dense(&self) -> Vec<f64> {
        let n = self.n();
        let mut dense = vec![0.0; n * n];
        for row in 0..n {
            for entry in self.indptr[row]..self.indptr[row + 1] {
                dense[row * n + self.indices[entry] as usize] += self.weights[entry];
            }
        }
        dense
    }
}

/// The connected component of each cell of the graph, numbered by their first cell
/// (every stored edge connects, as in scipy's `connected_components`).
pub(crate) fn connected_components(indptr: &[u64], indices: &[u32]) -> Vec<u32> {
    let n = indptr.len() - 1;
    let mut labels = vec![u32::MAX; n];
    let mut count = 0;
    let mut stack = Vec::new();
    for start in 0..n {
        if labels[start] != u32::MAX {
            continue;
        }
        labels[start] = count;
        stack.push(start);
        while let Some(cell) = stack.pop() {
            for &next in &indices[indptr[cell] as usize..indptr[cell + 1] as usize] {
                if labels[next as usize] == u32::MAX {
                    labels[next as usize] = count;
                    stack.push(next as usize);
                }
            }
        }
        count += 1;
    }
    labels
}

/// `values` cut into its rows.
fn split_rows<'a>(indptr: &[usize], mut values: &'a mut [f64]) -> Vec<&'a mut [f64]> {
    let mut rows = Vec::with_capacity(indptr.len() - 1);
    for ends in indptr.windows(2) {
        let (row, rest) = values.split_at_mut(ends[1] - ends[0]);
        rows.push(row);
        values = rest;
    }
    rows
}

/// `CP-E215` unless every edge has its mirror with the same weight.
fn check_symmetric(
    indptr: &[usize],
    indices: &[u32],
    weights: &[f32],
    method: &str,
) -> Result<(), CytoplexError> {
    let n = indptr.len() - 1;
    // The transpose, its rows sorted by column (a counting sort).
    let mut starts = vec![0_usize; n + 1];
    for &column in indices {
        starts[column as usize + 1] += 1;
    }
    for row in 0..n {
        starts[row + 1] += starts[row];
    }
    let mut next = starts.clone();
    let mut mirrored = vec![(0_u32, 0.0_f32); indices.len()];
    for row in 0..n {
        for entry in indptr[row]..indptr[row + 1] {
            let slot = &mut next[indices[entry] as usize];
            mirrored[*slot] = (row as u32, weights[entry]);
            *slot += 1;
        }
    }
    let asymmetric = (0..n).into_par_iter().find_first(|&row| {
        let mut entries: Vec<(u32, f32)> = indices[indptr[row]..indptr[row + 1]]
            .iter()
            .copied()
            .zip(weights[indptr[row]..indptr[row + 1]].iter().copied())
            .collect();
        entries.sort_by_key(|&(column, _)| column);
        let other = &mirrored[starts[row]..starts[row + 1]];
        entries.len() != other.len()
            || entries.iter().zip(other).any(|(&(a, x), &(b, y))| {
                let (x, y) = (f64::from(x), f64::from(y));
                a != b || (x - y).abs() > SYMMETRY_TOLERANCE * x.max(y)
            })
    });
    match asymmetric {
        None => Ok(()),
        Some(row) => Err(CytoplexError::InvalidArgument {
            function: method.to_owned(),
            parameter: "graph".to_owned(),
            value: format!("a graph whose row {row} differs from its column {row}"),
            problem: "it is not symmetric".to_owned(),
            accepted: "the connectivities graph of a neighbors() step".to_owned(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rows_of_the_transition_matrix_match_the_definition() {
        // Three cells in a triangle with weights 1, 2, 3 and one cell alone.
        let indptr = [0_u64, 2, 4, 6, 6];
        let indices = [1_u32, 2, 0, 2, 0, 1];
        let weights = [1.0_f32, 2.0, 1.0, 3.0, 2.0, 3.0];
        let matrix = TransitionMatrix::new(&indptr, &indices, &weights, "diffmap").unwrap();
        let k = [[0.0, 1.0, 2.0], [1.0, 0.0, 3.0], [2.0, 3.0, 0.0]];
        let d: Vec<f64> = k.iter().map(|row| row.iter().sum()).collect();
        let scaled = |i: usize, j: usize| k[i][j] / (d[i] * d[j]);
        let z: Vec<f64> = (0..3)
            .map(|i| (0..3).map(|j| scaled(i, j)).sum::<f64>().sqrt())
            .collect();
        let dense = matrix.to_dense();
        for i in 0..4 {
            for j in 0..4 {
                let expected = if i < 3 && j < 3 {
                    scaled(i, j) / (z[i] * z[j])
                } else {
                    0.0
                };
                assert!((dense[i * 4 + j] - expected).abs() < 1e-14, "{i} {j}");
            }
        }
        // The square roots of the degrees are the eigenvector of eigenvalue 1.
        let mut out = vec![0.0; 4];
        let x = [z[0], z[1], z[2], 0.0];
        matrix.multiply(&x, &mut out);
        for (a, b) in out.iter().zip(&x) {
            assert!((a - b).abs() < 1e-14);
        }
        assert_eq!(connected_components(&indptr, &indices), [0, 0, 0, 1]);
    }

    #[test]
    fn an_asymmetric_graph_is_refused() {
        for (indptr, indices, weights) in [
            (vec![0_u64, 1, 1], vec![1_u32], vec![1.0_f32]),
            (vec![0, 1, 2], vec![1, 0], vec![1.0, 0.5]),
        ] {
            let error = TransitionMatrix::new(&indptr, &indices, &weights, "diffmap").unwrap_err();
            assert_eq!(error.code(), "CP-E215");
            assert!(error.to_string().contains("not symmetric"), "{error}");
        }
    }
}
