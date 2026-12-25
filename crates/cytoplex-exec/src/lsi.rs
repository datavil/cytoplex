//! What `lsi` (issue #46) writes of the decomposition `pca.rs` computes for it.
//!
//! Does: turn the projections `X V = U S` into muon's `X_lsi`: each component scaled to
//! mean 0 and standard deviation 1 (`ddof=0`) over the cells, or `U` itself; and leave the
//! first component out if asked. A component with nothing in it (a singular value that is
//! rounding of the first, or the same value in every cell) is 0, where scaling would turn
//! the rounding into noise as large as any other component.
//! Does not: compute the singular vectors (`pca.rs`, with means of 0).

/// An eigenvalue of `X^T X` at most this times the largest one is rounding.
const RANK_TOLERANCE: f64 = 1e-12;

/// A standard deviation at most this times the mean is the rounding of `f32` rows.
const CONSTANT_TOLERANCE: f64 = 1e-6;

/// Scale the columns of `rows` (row-major, a column per eigenvalue of `X^T X`, largest
/// first) in place: standardised if `standardise`, else divided by the singular values.
pub(crate) fn scale_components(rows: &mut [f32], eigenvalues: &[f64], standardise: bool) {
    let width = eigenvalues.len();
    if width == 0 {
        return;
    }
    let n = (rows.len() / width) as f64;
    let largest = eigenvalues.iter().copied().fold(0.0, f64::max);
    // Each component's shift, and its divisor; an infinite one makes the component 0.
    let mut shifts = vec![0.0; width];
    let mut divisors: Vec<f64> = eigenvalues.iter().map(|value| value.sqrt()).collect();
    if standardise {
        for row in rows.chunks(width) {
            for (sum, &value) in shifts.iter_mut().zip(row) {
                *sum += f64::from(value);
            }
        }
        shifts.iter_mut().for_each(|sum| *sum /= n);
        let mut squares = vec![0.0; width];
        for row in rows.chunks(width) {
            for ((square, &value), mean) in squares.iter_mut().zip(row).zip(&shifts) {
                *square += (f64::from(value) - mean).powi(2);
            }
        }
        for ((divisor, square), mean) in divisors.iter_mut().zip(&squares).zip(&shifts) {
            *divisor = (square / n).sqrt();
            if *divisor <= CONSTANT_TOLERANCE * mean.abs() {
                *divisor = f64::INFINITY;
            }
        }
    }
    for (divisor, &eigenvalue) in divisors.iter_mut().zip(eigenvalues) {
        if eigenvalue <= RANK_TOLERANCE * largest {
            *divisor = f64::INFINITY;
        }
    }
    for row in rows.chunks_mut(width) {
        for ((value, shift), divisor) in row.iter_mut().zip(&shifts).zip(&divisors) {
            *value = ((f64::from(*value) - shift) / divisor) as f32;
        }
    }
}

/// `rows` (row-major, `width` columns) without its first column.
pub(crate) fn without_first(mut rows: Vec<f32>, width: usize) -> Vec<f32> {
    let mut position = 0;
    rows.retain(|_| {
        position += 1;
        (position - 1) % width != 0
    });
    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn components_are_standardised_or_of_length_one() {
        // Two components of 4 cells, the third nothing but rounding.
        let rows = [
            [1.0, 2.0, 1e-9],
            [2.0, -2.0, -1e-9],
            [3.0, 2.0, 2e-9],
            [4.0, -2.0, 0.0],
        ];
        let eigenvalues = [30.0, 16.0, 6e-18];
        let mut scaled = rows.concat();
        scale_components(&mut scaled, &eigenvalues, true);
        let std = 1.25_f64.sqrt();
        for (row, (cell, sign)) in
            scaled
                .chunks(3)
                .zip([(-1.5, 1.0), (-0.5, -1.0), (0.5, 1.0), (1.5, -1.0)])
        {
            assert_eq!(row, [(cell / std) as f32, sign, 0.0]);
        }
        let mut vectors = rows.concat();
        scale_components(&mut vectors, &eigenvalues, false);
        assert_eq!(vectors[..3], [(1.0 / 30_f64.sqrt()) as f32, 0.5, 0.0]);
    }

    #[test]
    fn a_component_of_one_value_is_zero() {
        let mut rows = vec![0.1_f32, 0.1, 0.1];
        scale_components(&mut rows, &[0.03], true);
        assert_eq!(rows, [0.0; 3]);
        let mut empty = vec![0.0_f32; 3];
        scale_components(&mut empty, &[0.0], false);
        assert_eq!(empty, [0.0; 3]);
    }

    #[test]
    fn the_first_column_is_left_out() {
        let rows = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(without_first(rows, 3), [2.0, 3.0, 5.0, 6.0]);
    }
}
