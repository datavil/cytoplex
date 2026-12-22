//! The negative-binomial GLM of task 6.20's DESeq2 fit, one feature at a time.
//!
//! Does: the design matrix ([`Design`]: samples x coefficients, its weighted Gram
//! matrix, least squares, replicate counts), small dense linear algebra (LU solve,
//! inverse, log-determinant of a `p x p` matrix), the negative-binomial negative
//! log-likelihood and its dispersion derivative (PyDESeq2's `nb_nll`, `dnb_nll`), and
//! PyDESeq2 0.7's `irls_solver`: iteratively reweighted least squares on the log link
//! with the size factors as offsets, a `1e-6` ridge, `mu` floored at `min_mu`, stopped
//! when the deviance changes by less than `beta_tol` relatively; past a coefficient of
//! 30 or 250 iterations, a box-constrained minimisation (projected Newton here, scipy's
//! L-BFGS-B there) within `+-30 ln 2`. Then the hat matrix's diagonal for Cook's
//! distances. Plus `fit_lin_mu` (the group means a one-row-per-group design fits).
//! Does not: estimate dispersions (`deseq2_dispersions.rs`) or test (`deseq2_wald.rs`).

/// The ridge PyDESeq2 adds to `X^T W X` in the IRLS and the Wald test.
pub(crate) const RIDGE: f64 = 1e-6;

/// A design matrix: one row per sample, one column per coefficient (intercept first).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Design {
    n_samples: usize,
    width: usize,
    /// Row-major, `n_samples x width`.
    values: Vec<f64>,
}

impl Design {
    /// The design with `rows` (each `width` long).
    pub(crate) fn new(rows: &[Vec<f64>], width: usize) -> Self {
        Self {
            n_samples: rows.len(),
            width,
            values: rows.iter().flat_map(|row| row.iter().copied()).collect(),
        }
    }

    pub(crate) fn n_samples(&self) -> usize {
        self.n_samples
    }

    pub(crate) fn width(&self) -> usize {
        self.width
    }

    pub(crate) fn row(&self, sample: usize) -> &[f64] {
        &self.values[sample * self.width..(sample + 1) * self.width]
    }

    /// `X beta`, one value per sample.
    pub(crate) fn times(&self, beta: &[f64]) -> Vec<f64> {
        (0..self.n_samples)
            .map(|sample| dot(self.row(sample), beta))
            .collect()
    }

    /// `X^T v`, one value per coefficient.
    pub(crate) fn transpose_times(&self, vector: &[f64]) -> Vec<f64> {
        let mut out = vec![0.0; self.width];
        for (sample, value) in vector.iter().enumerate() {
            for (slot, x) in out.iter_mut().zip(self.row(sample)) {
                *slot += x * value;
            }
        }
        out
    }

    /// `X^T diag(weights) X`, row-major `width x width`.
    pub(crate) fn weighted_gram(&self, weights: &[f64]) -> Vec<f64> {
        let width = self.width;
        let mut gram = vec![0.0; width * width];
        for (sample, weight) in weights.iter().enumerate() {
            let row = self.row(sample);
            for left in 0..width {
                let scaled = row[left] * weight;
                for right in 0..width {
                    gram[left * width + right] += scaled * row[right];
                }
            }
        }
        gram
    }

    /// The least-squares coefficients of `y` on the design (normal equations; the
    /// design has full column rank). `None` if `X^T X` is singular.
    pub(crate) fn least_squares(&self, y: &[f64]) -> Option<Vec<f64>> {
        let gram = self.weighted_gram(&vec![1.0; self.n_samples]);
        solve(&gram, &self.transpose_times(y), self.width)
    }

    /// Whether the design has full column rank (its Gram matrix is invertible, by a
    /// relative pivot tolerance).
    pub(crate) fn full_rank(&self) -> bool {
        let gram = self.weighted_gram(&vec![1.0; self.n_samples]);
        lu(&gram, self.width).is_some()
    }

    /// Each sample's design row as a key, the distinct rows numbered in the order of
    /// their first sample.
    pub(crate) fn row_groups(&self) -> (Vec<usize>, usize) {
        let mut distinct: Vec<&[f64]> = Vec::new();
        let groups = (0..self.n_samples)
            .map(|sample| {
                let row = self.row(sample);
                distinct
                    .iter()
                    .position(|other| {
                        other
                            .iter()
                            .zip(row)
                            .all(|(a, b)| a.to_bits() == b.to_bits())
                    })
                    .unwrap_or_else(|| {
                        distinct.push(row);
                        distinct.len() - 1
                    })
            })
            .collect();
        (groups, distinct.len())
    }

    /// Whether each sample's design row is shared by at least `n` samples (PyDESeq2's
    /// `n_or_more_replicates`).
    pub(crate) fn replicated(&self, n: usize) -> Vec<bool> {
        let (groups, n_groups) = self.row_groups();
        let mut sizes = vec![0; n_groups];
        for group in &groups {
            sizes[*group] += 1;
        }
        groups.iter().map(|group| sizes[*group] >= n).collect()
    }
}

pub(crate) fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

/// The LU factorisation of the `n x n` row-major `matrix` with partial pivoting: the
/// packed factors, the row permutation and its sign; `None` if a pivot is zero
/// (relative to the matrix's largest entry, `1e-13`).
fn lu(matrix: &[f64], n: usize) -> Option<(Vec<f64>, Vec<usize>, f64)> {
    let mut a = matrix.to_vec();
    let mut permutation: Vec<usize> = (0..n).collect();
    let mut sign = 1.0;
    let scale = a
        .iter()
        .fold(0.0_f64, |largest, value| largest.max(value.abs()));
    if !scale.is_finite() || scale <= 0.0 {
        return None;
    }
    for column in 0..n {
        let pivot = (column..n)
            .max_by(|&left, &right| {
                a[left * n + column]
                    .abs()
                    .total_cmp(&a[right * n + column].abs())
            })
            .unwrap_or(column);
        if a[pivot * n + column].abs() <= 1e-13 * scale {
            return None;
        }
        if pivot != column {
            for index in 0..n {
                a.swap(pivot * n + index, column * n + index);
            }
            permutation.swap(pivot, column);
            sign = -sign;
        }
        let diagonal = a[column * n + column];
        for row in column + 1..n {
            let factor = a[row * n + column] / diagonal;
            a[row * n + column] = factor;
            for index in column + 1..n {
                a[row * n + index] -= factor * a[column * n + index];
            }
        }
    }
    Some((a, permutation, sign))
}

fn lu_solve(factors: &[f64], permutation: &[usize], b: &[f64], n: usize) -> Vec<f64> {
    let mut x: Vec<f64> = permutation.iter().map(|&row| b[row]).collect();
    for row in 0..n {
        for column in 0..row {
            x[row] -= factors[row * n + column] * x[column];
        }
    }
    for row in (0..n).rev() {
        for column in row + 1..n {
            x[row] -= factors[row * n + column] * x[column];
        }
        x[row] /= factors[row * n + row];
    }
    x
}

/// `matrix^-1 b` for an `n x n` matrix; `None` if it is singular.
pub(crate) fn solve(matrix: &[f64], b: &[f64], n: usize) -> Option<Vec<f64>> {
    let (factors, permutation, _) = lu(matrix, n)?;
    Some(lu_solve(&factors, &permutation, b, n))
}

/// The inverse of an `n x n` matrix, row-major; `None` if it is singular.
pub(crate) fn inverse(matrix: &[f64], n: usize) -> Option<Vec<f64>> {
    let (factors, permutation, _) = lu(matrix, n)?;
    let mut out = vec![0.0; n * n];
    let mut unit = vec![0.0; n];
    for column in 0..n {
        unit.fill(0.0);
        unit[column] = 1.0;
        let solved = lu_solve(&factors, &permutation, &unit, n);
        for row in 0..n {
            out[row * n + column] = solved[row];
        }
    }
    Some(out)
}

/// `ln |det(matrix)|` of an `n x n` matrix (numpy's `slogdet(...)[1]`); `-inf` if it
/// is singular.
pub(crate) fn log_abs_det(matrix: &[f64], n: usize) -> f64 {
    match lu(matrix, n) {
        Some((factors, ..)) => (0..n)
            .map(|index| factors[index * n + index].abs().ln())
            .sum(),
        None => f64::NEG_INFINITY,
    }
}

/// The negative-binomial negative log-likelihood of `counts` with means `mu` and
/// dispersion `alpha` (PyDESeq2's `nb_nll`, scalar `alpha`).
pub(crate) fn nb_nll(counts: &[f64], mu: &[f64], alpha: f64) -> f64 {
    let inverse_alpha = 1.0 / alpha;
    let lgamma_inverse = libm::lgamma(inverse_alpha);
    let mut sum = counts.len() as f64 * inverse_alpha * alpha.ln();
    for (&count, &mean) in counts.iter().zip(mu) {
        let log_binomial =
            libm::lgamma(count + inverse_alpha) - libm::lgamma(count + 1.0) - lgamma_inverse;
        sum += -log_binomial + (count + inverse_alpha) * (inverse_alpha + mean).ln();
        if count != 0.0 {
            sum -= count * mean.ln();
        }
    }
    sum
}

/// The derivative of [`nb_nll`] in `alpha` (PyDESeq2's `dnb_nll`).
pub(crate) fn dnb_nll(counts: &[f64], mu: &[f64], alpha: f64) -> f64 {
    let inverse_alpha = 1.0 / alpha;
    let digamma_inverse = crate::distributions::digamma(inverse_alpha);
    let mut sum = 0.0;
    for (&count, &mean) in counts.iter().zip(mu) {
        sum += digamma_inverse - crate::distributions::digamma(count + inverse_alpha)
            + (mean * alpha).ln_1p()
            + (count - mean) / (mean + inverse_alpha);
    }
    -(inverse_alpha * inverse_alpha) * sum
}

/// One feature's GLM fit.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GlmFit {
    /// The coefficients (natural log scale).
    pub beta: Vec<f64>,
    /// `size_factors * exp(X beta)`, not floored.
    pub mu: Vec<f64>,
    /// The hat matrix's diagonal, one value per sample.
    pub hat_diagonals: Vec<f64>,
    /// Whether the fit converged.
    pub converged: bool,
}

/// The GLM's settings (PyDESeq2's `min_mu`, `beta_tol`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct GlmOptions {
    pub min_mu: f64,
    pub beta_tol: f64,
}

const MAX_BETA: f64 = 30.0;
const MAX_ITERATIONS: usize = 250;

/// PyDESeq2's `irls_solver` for one feature: `counts` (one per sample), the size factors,
/// the design and the feature's dispersion.
pub(crate) fn irls(
    counts: &[f64],
    size_factors: &[f64],
    design: &Design,
    dispersion: f64,
    options: GlmOptions,
) -> GlmFit {
    let width = design.width();
    let floor = |eta: &[f64]| -> Vec<f64> {
        eta.iter()
            .zip(size_factors)
            .map(|(eta, size)| (size * eta.exp()).max(options.min_mu))
            .collect()
    };
    // The design always has full rank here (checked once), so the least-squares start.
    let start: Vec<f64> = counts
        .iter()
        .zip(size_factors)
        .map(|(count, size)| (count / size + 0.1).ln())
        .collect();
    let beta_init = design
        .least_squares(&start)
        .unwrap_or_else(|| vec![0.0; width]);
    let mut beta = beta_init.clone();
    let mut mu = floor(&design.times(&beta));
    let mut deviance = 1000.0;
    let mut deviance_ratio = 1.0;
    let mut converged = true;
    let mut iteration = 0;
    while deviance_ratio > options.beta_tol {
        let weights: Vec<f64> = mu.iter().map(|m| m / (1.0 + m * dispersion)).collect();
        let z: Vec<f64> = mu
            .iter()
            .zip(size_factors)
            .zip(counts)
            .map(|((m, size), count)| (m / size).ln() + (count - m) / m)
            .collect();
        let mut gram = design.weighted_gram(&weights);
        for index in 0..width {
            gram[index * width + index] += RIDGE;
        }
        let weighted_z: Vec<f64> = weights.iter().zip(&z).map(|(w, z)| w * z).collect();
        let beta_hat = solve(&gram, &design.transpose_times(&weighted_z), width);
        iteration += 1;
        let diverged = beta_hat
            .as_ref()
            .is_none_or(|beta_hat| beta_hat.iter().any(|value| value.abs() > MAX_BETA));
        if diverged || iteration >= MAX_ITERATIONS {
            let (bounded, success) =
                bounded_fit(counts, size_factors, design, dispersion, &beta_init);
            beta = bounded;
            mu = floor(&design.times(&beta));
            converged = success;
            break;
        }
        beta = beta_hat.unwrap_or_default();
        mu = floor(&design.times(&beta));
        let old_deviance = deviance;
        deviance = -2.0 * nb_nll(counts, &mu, dispersion);
        deviance_ratio = (deviance - old_deviance).abs() / (deviance.abs() + 0.1);
    }
    let weights: Vec<f64> = mu.iter().map(|m| m / (1.0 + m * dispersion)).collect();
    let mut gram = design.weighted_gram(&weights);
    for index in 0..width {
        gram[index * width + index] += RIDGE;
    }
    let hat_diagonals = match inverse(&gram, width) {
        Some(inverse) => (0..design.n_samples())
            .map(|sample| {
                let row = design.row(sample);
                let quadratic: f64 = (0..width)
                    .map(|left| row[left] * dot(&inverse[left * width..(left + 1) * width], row))
                    .sum();
                weights[sample] * quadratic
            })
            .collect(),
        None => vec![f64::NAN; design.n_samples()],
    };
    let mu = design
        .times(&beta)
        .iter()
        .zip(size_factors)
        .map(|(eta, size)| size * eta.exp())
        .collect();
    GlmFit {
        beta,
        mu,
        hat_diagonals,
        converged,
    }
}

/// The objective of the bounded fit: `nb_nll + 0.5 * ridge * |beta|^2`, its gradient
/// and its Hessian, at `beta` (`mu` not floored, as PyDESeq2's fallback).
fn penalised(
    counts: &[f64],
    size_factors: &[f64],
    design: &Design,
    dispersion: f64,
    beta: &[f64],
) -> (f64, Vec<f64>, Vec<f64>) {
    let width = design.width();
    let mu: Vec<f64> = design
        .times(beta)
        .iter()
        .zip(size_factors)
        .map(|(eta, size)| size * eta.exp())
        .collect();
    let inverse_alpha = 1.0 / dispersion;
    let value = nb_nll(counts, &mu, dispersion) + 0.5 * RIDGE * dot(beta, beta);
    let residual: Vec<f64> = counts
        .iter()
        .zip(&mu)
        .map(|(count, m)| (inverse_alpha + count) * m / (inverse_alpha + m) - count)
        .collect();
    let mut gradient = design.transpose_times(&residual);
    for (slot, b) in gradient.iter_mut().zip(beta) {
        *slot += RIDGE * b;
    }
    let curvature: Vec<f64> = counts
        .iter()
        .zip(&mu)
        .map(|(count, m)| {
            let denominator = inverse_alpha + m;
            (inverse_alpha + count) * m * inverse_alpha / (denominator * denominator)
        })
        .collect();
    let mut hessian = design.weighted_gram(&curvature);
    for index in 0..width {
        hessian[index * width + index] += RIDGE;
    }
    (value, gradient, hessian)
}

/// The penalised likelihood minimised within `[-30 ln 2, 30 ln 2]` per coefficient
/// from `start`: projected Newton steps on the free coefficients (those not held at a
/// bound by their gradient), with a backtracking line search. The coefficients and
/// whether it converged.
fn bounded_fit(
    counts: &[f64],
    size_factors: &[f64],
    design: &Design,
    dispersion: f64,
    start: &[f64],
) -> (Vec<f64>, bool) {
    let width = design.width();
    let bound = MAX_BETA * std::f64::consts::LN_2;
    let project = |beta: &mut Vec<f64>| {
        for value in beta.iter_mut() {
            *value = value.clamp(-bound, bound);
        }
    };
    let mut beta = start.to_vec();
    project(&mut beta);
    let (mut value, mut gradient, mut hessian) =
        penalised(counts, size_factors, design, dispersion, &beta);
    for _ in 0..500 {
        // Held: at a bound with the gradient pushing outward.
        let free: Vec<usize> = (0..width)
            .filter(|&index| {
                !((beta[index] <= -bound && gradient[index] > 0.0)
                    || (beta[index] >= bound && gradient[index] < 0.0))
            })
            .collect();
        let projected_gradient = free
            .iter()
            .map(|&index| gradient[index].abs())
            .fold(0.0, f64::max);
        if free.is_empty() || projected_gradient <= 1e-10 * (1.0 + value.abs()) {
            return (beta, true);
        }
        let n = free.len();
        let sub: Vec<f64> = free
            .iter()
            .flat_map(|&row| free.iter().map(move |&column| (row, column)))
            .map(|(row, column)| hessian[row * width + column])
            .collect();
        let sub_gradient: Vec<f64> = free.iter().map(|&index| gradient[index]).collect();
        let direction = solve(&sub, &sub_gradient, n)
            .filter(|step| dot(step, &sub_gradient) > 0.0)
            .unwrap_or(sub_gradient);
        let mut step = 1.0;
        let mut improved = false;
        while step > 1e-20 {
            let mut candidate = beta.clone();
            for (position, &index) in free.iter().enumerate() {
                candidate[index] -= step * direction[position];
            }
            project(&mut candidate);
            let (next_value, next_gradient, next_hessian) =
                penalised(counts, size_factors, design, dispersion, &candidate);
            if next_value.is_finite() && next_value <= value {
                let change = value - next_value;
                beta = candidate;
                value = next_value;
                gradient = next_gradient;
                hessian = next_hessian;
                improved = true;
                if change <= 1e-15 * (1.0 + value.abs()) {
                    return (beta, true);
                }
                break;
            }
            step *= 0.5;
        }
        if !improved {
            return (beta, true);
        }
    }
    (beta, false)
}

/// PyDESeq2's `fit_lin_mu` for one feature: the least-squares fit of the normalised
/// counts on the design, times the size factors, floored at `min_mu`.
pub(crate) fn linear_mu(
    counts: &[f64],
    size_factors: &[f64],
    design: &Design,
    min_mu: f64,
) -> Vec<f64> {
    let normed: Vec<f64> = counts
        .iter()
        .zip(size_factors)
        .map(|(count, size)| count / size)
        .collect();
    let beta = design
        .least_squares(&normed)
        .unwrap_or_else(|| vec![0.0; design.width()]);
    design
        .times(&beta)
        .iter()
        .zip(size_factors)
        .map(|(fitted, size)| (size * fitted).max(min_mu))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn two_groups() -> Design {
        Design::new(
            &[
                vec![1.0, 0.0],
                vec![1.0, 0.0],
                vec![1.0, 0.0],
                vec![1.0, 1.0],
                vec![1.0, 1.0],
                vec![1.0, 1.0],
            ],
            2,
        )
    }

    #[test]
    fn linear_algebra_solves_inverts_and_takes_determinants() {
        let matrix = [4.0, 1.0, 2.0, 3.0];
        let solved = solve(&matrix, &[1.0, 2.0], 2).unwrap_or_default();
        assert!((solved[0] - 0.1).abs() < 1e-15 && (solved[1] - 0.6).abs() < 1e-15);
        let inverted = inverse(&matrix, 2).unwrap_or_default();
        assert!((inverted[0] - 0.3).abs() < 1e-15 && (inverted[1] + 0.1).abs() < 1e-15);
        assert!((log_abs_det(&matrix, 2) - 10.0_f64.ln()).abs() < 1e-15);
        assert!(solve(&[1.0, 2.0, 2.0, 4.0], &[1.0, 1.0], 2).is_none());
    }

    #[test]
    fn design_counts_replicates() {
        let design = two_groups();
        assert_eq!(design.row_groups(), (vec![0, 0, 0, 1, 1, 1], 2));
        assert_eq!(design.replicated(3), vec![true; 6]);
        assert_eq!(design.replicated(4), vec![false; 6]);
        assert!(design.full_rank());
    }

    #[test]
    fn irls_fits_group_means_on_the_log_scale() {
        // Group means 10 and 40 with unit size factors: beta = (ln 10, ln 4).
        let counts = [9.0, 10.0, 11.0, 38.0, 40.0, 42.0];
        let fit = irls(
            &counts,
            &[1.0; 6],
            &two_groups(),
            0.01,
            GlmOptions {
                min_mu: 0.5,
                beta_tol: 1e-8,
            },
        );
        assert!(fit.converged);
        assert!((fit.beta[0] - 10.0_f64.ln()).abs() < 1e-5, "{:?}", fit.beta);
        assert!((fit.beta[1] - 4.0_f64.ln()).abs() < 1e-5, "{:?}", fit.beta);
        // Hat diagonals of a two-group design sum to its width.
        let trace: f64 = fit.hat_diagonals.iter().sum();
        assert!((trace - 2.0).abs() < 1e-4, "{trace}");
    }

    #[test]
    fn irls_matches_pydeseq2_for_an_all_zero_group() {
        // pydeseq2.glm.irls_solver: mu floored at 0.5 keeps the fit finite.
        let fit = irls(
            &[0.0, 0.0, 0.0, 30.0, 40.0, 50.0],
            &[1.0; 6],
            &two_groups(),
            0.05,
            GlmOptions {
                min_mu: 0.5,
                beta_tol: 1e-8,
            },
        );
        assert!(fit.converged);
        assert!((fit.beta[0] + 1.693_142_35).abs() < 1e-7, "{:?}", fit.beta);
        assert!((fit.beta[1] - 5.382_021_67).abs() < 1e-7, "{:?}", fit.beta);
    }

    #[test]
    fn the_bounded_fit_matches_scipy() {
        // scipy's L-BFGS-B on PyDESeq2's fallback objective from (0, 0) stops at
        // (-11.6205968, 15.30947567); the ridge keeps the zero group's intercept finite.
        let (beta, converged) = bounded_fit(
            &[0.0, 0.0, 0.0, 30.0, 40.0, 50.0],
            &[1.0; 6],
            &two_groups(),
            0.05,
            &[0.0, 0.0],
        );
        assert!(converged);
        assert!((beta[0] + 11.620_596_8).abs() < 1e-3, "{beta:?}");
        assert!((beta[1] - 15.309_475_67).abs() < 1e-3, "{beta:?}");
    }
}
