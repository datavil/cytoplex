//! Diffusion maps and diffusion pseudotime (issue #41), as scanpy 1.12.5's `tl.diffmap`
//! and `tl.dpt` (without branchings).
//!
//! Does: a diffusion map is the eigenvectors of the graph's symmetric transition matrix
//! (`transition_matrix.rs`) with the largest absolute eigenvalues, by falling eigenvalue,
//! in `float32`: column 0 is the steady state. Pseudotime is the distance from the root
//! cell in the map with column `j` scaled by `l_j / (1 - l_j)` (by 1 from an eigenvalue
//! of [`STEADY_STATE`], as scanpy), divided by the largest finite one; a cell in another
//! connected component than the root is at infinity.
//! The map does not carry its eigenvalues (the store has no place for them): `dpt` takes
//! each column's Rayleigh quotient on the graph, which is the eigenvalue to `float64`
//! rounding, and refuses columns that are not eigenvectors of it (`CP-E215`).
//! Does not: detect branchings (scanpy's `n_branchings`).

use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::Dpt;
use rayon::prelude::*;

use crate::eigen_symmetric::largest_eigenpairs;
use crate::run_control::RunControl;
use crate::transition_matrix::{TransitionMatrix, connected_components};

/// Eigenvalues from here on count as 1 (scanpy's bound "to account for float32
/// precision").
const STEADY_STATE: f64 = 0.9994;

/// The largest `||T v - l v|| / ||v||` of a column `v` of a diffusion map (`float32`
/// rounding gives below 1e-7, scanpy's own maps too; one cell removed from the graph of
/// 100,000 gives 4e-4).
const EIGENVECTOR_TOLERANCE: f64 = 1e-5;

/// What a `diffmap` node computed: the diffusion map of its graph's rows.
#[derive(Debug, Clone, PartialEq)]
pub struct DiffmapStatistics {
    pub(crate) cells: Arc<Vec<u64>>,
    pub(crate) eigenvalues: Vec<f64>,
    pub(crate) embedding: Vec<f32>,
}

impl DiffmapStatistics {
    /// The store table position of each row.
    pub fn cells(&self) -> &[u64] {
        &self.cells
    }

    /// The eigenvalue of each column, falling (scanpy's `uns['diffmap_evals']`).
    pub fn eigenvalues(&self) -> &[f64] {
        &self.eigenvalues
    }

    /// The map, row-major, one value per eigenvalue a row (scanpy's `X_diffmap`).
    pub fn embedding(&self) -> &[f32] {
        &self.embedding
    }
}

/// What a `dpt` node computed.
#[derive(Debug, Clone, PartialEq)]
pub struct DptStatistics {
    pub(crate) cells: Arc<Vec<u64>>,
    pub(crate) pseudotime: Arc<Vec<f32>>,
}

impl DptStatistics {
    /// The store table position of each value.
    pub fn cells(&self) -> &[u64] {
        &self.cells
    }

    /// The pseudotime: 0 at the root, 1 at the farthest cell of its component,
    /// infinity in the other components.
    pub fn pseudotime(&self) -> &[f32] {
        &self.pseudotime
    }
}

/// The eigenvalues and the row-major `float32` eigenvectors of the diffusion map of
/// `matrix` with `n_components` columns, on the current rayon pool.
///
/// # Errors
/// `CP-E215` for no fewer components than cells, or eigenvectors that do not converge;
/// `CP-E503` when cancelled.
pub(crate) fn diffusion_map(
    matrix: &TransitionMatrix,
    n_components: u64,
    seed: u64,
    control: &RunControl,
) -> Result<(Vec<f64>, Vec<f32>), CytoplexError> {
    let n = matrix.n();
    let wanted = usize::try_from(n_components).unwrap_or(usize::MAX);
    if wanted >= n {
        return Err(CytoplexError::InvalidArgument {
            function: "diffmap".to_owned(),
            parameter: "n_components".to_owned(),
            value: n_components.to_string(),
            problem: format!("{n} cells reach the step when the plan runs"),
            accepted: "fewer components than cells".to_owned(),
        });
    }
    let pairs = largest_eigenpairs(matrix, wanted, seed, control)?;
    #[allow(clippy::cast_possible_truncation)]
    let embedding = (0..n)
        .flat_map(|row| pairs.vectors.iter().map(move |vector| vector[row] as f32))
        .collect();
    Ok((pairs.values, embedding))
}

/// The eigenvalues of the first `used` columns of `map` (row-major, `width` a row) on
/// `matrix`: their Rayleigh quotients.
///
/// # Errors
/// `CP-E215` for a column that is no eigenvector of `matrix`.
pub(crate) fn map_eigenvalues(
    matrix: &TransitionMatrix,
    map: &[f32],
    width: usize,
    used: usize,
    params: &Dpt,
) -> Result<Vec<f64>, CytoplexError> {
    (0..used)
        .into_par_iter()
        .map(|column| {
            let vector: Vec<f64> = (map.chunks(width))
                .map(|row| f64::from(row[column]))
                .collect();
            let mut product = vec![0.0; vector.len()];
            matrix.multiply(&vector, &mut product);
            let sum = |values: &mut dyn Iterator<Item = f64>| values.sum::<f64>();
            let norm = sum(&mut vector.iter().map(|v| v * v));
            let value = sum(&mut vector.iter().zip(&product).map(|(v, p)| v * p)) / norm;
            let residual = sum(&mut vector
                .iter()
                .zip(&product)
                .map(|(v, p)| (p - value * v).powi(2)));
            // Not `>`: a column of zeros or NaN has no eigenvalue.
            if (residual / norm).sqrt() <= EIGENVECTOR_TOLERANCE {
                return Ok(value);
            }
            Err(CytoplexError::InvalidArgument {
                function: "dpt".to_owned(),
                parameter: "embedding".to_owned(),
                value: format!("'{}'", params.embedding),
                problem: format!(
                    "its column {column} is not an eigenvector of the graph '{}': it is no \
                     diffusion map, or the graph or the cells changed since it was computed",
                    params.graph
                ),
                accepted: "the embedding a diffmap() step computes on this graph".to_owned(),
            })
        })
        .collect()
}

/// Each cell's pseudotime from row `root`: `map` (row-major, `width` a row) at the graph's
/// rows, its leading columns' `eigenvalues`, and the graph's connected components.
pub(crate) fn pseudotime(
    map: &[f32],
    width: usize,
    eigenvalues: &[f64],
    (indptr, indices): (&[u64], &[u32]),
    root: usize,
) -> Vec<f32> {
    let components = connected_components(indptr, indices);
    let scales: Vec<f64> = eigenvalues
        .iter()
        .map(|&value| {
            if value < STEADY_STATE {
                value / (1.0 - value)
            } else {
                1.0
            }
        })
        .collect();
    let origin = &map[root * width..(root + 1) * width];
    let distances: Vec<f64> = map
        .chunks(width)
        .zip(&components)
        .map(|(row, component)| {
            if *component != components[root] {
                return f64::INFINITY;
            }
            let squares: f64 = (scales.iter().zip(row).zip(origin))
                .map(|((scale, &a), &b)| (scale * (f64::from(a) - f64::from(b))).powi(2))
                .sum();
            squares.sqrt()
        })
        .collect();
    let largest = (distances.iter().copied())
        .filter(|distance| distance.is_finite())
        .fold(0.0, f64::max);
    // A root alone in its component: 0 (scanpy divides 0 by 0).
    let divisor = if largest > 0.0 { largest } else { 1.0 };
    #[allow(clippy::cast_possible_truncation)]
    distances
        .into_iter()
        .map(|distance| (distance / divisor) as f32)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pseudotime_scales_components_and_leaves_other_ones_at_infinity() {
        // Cells 0, 1, 2 in a path; cell 3 alone.
        let graph: (&[u64], &[u32]) = (&[0, 1, 3, 4, 4], &[1, 0, 2, 1]);
        let map = [1.0_f32, 0.0, 1.0, 1.0, 1.0, 3.0, 5.0, 9.0];
        let found = pseudotime(&map, 2, &[1.0, 0.5], graph, 0);
        assert_eq!(found, [0.0, 1.0_f32 / 3.0, 1.0, f32::INFINITY]);
        // From the cell alone, everything else is in another component.
        let found = pseudotime(&map, 2, &[1.0, 0.5], graph, 3);
        assert_eq!(found[3], 0.0);
        assert!(found[..3].iter().all(|value| value.is_infinite()));
    }

    #[test]
    fn a_map_of_another_graph_is_refused() {
        let indptr = [0_u64, 1, 3, 4];
        let indices = [1_u32, 0, 2, 1];
        let matrix = TransitionMatrix::new(&indptr, &indices, &[1.0; 4], "dpt").unwrap();
        let params = Dpt::new("a");
        for map in [[1.0_f32, 2.0, 3.0], [0.0; 3], [f32::NAN; 3]] {
            let error = map_eigenvalues(&matrix, &map, 1, 1, &params).unwrap_err();
            assert_eq!(error.code(), "CP-E215", "{map:?}");
        }
        let (values, map) = diffusion_map(&matrix, 2, 0, &RunControl::new()).unwrap();
        let found = map_eigenvalues(&matrix, &map, 2, 2, &params).unwrap();
        for (a, b) in values.iter().zip(&found) {
            assert!((a - b).abs() < 1e-12, "{a} {b}");
        }
    }
}
