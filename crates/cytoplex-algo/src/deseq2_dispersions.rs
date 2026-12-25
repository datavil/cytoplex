//! Dispersion estimates of task 6.20's DESeq2 fit (PyDESeq2 0.7's `dispersions.py` and
//! the dispersion steps of `DeseqDataSet`).
//!
//! Does: the rough and moments estimates that start the fit (`fit_rough_dispersions`,
//! `fit_moments_dispersions`); the Cox-Reid adjusted maximum-likelihood dispersion of
//! one feature, with or without the log-normal prior (`fit_alpha_mle`, minimised over
//! `ln alpha` in `[ln min_disp, ln max_disp]` by scipy's L-BFGS-B as PyDESeq2 runs it,
//! its grid search where that fails); the
//! parametric trend `a0 + a1 / mean` (a gamma GLM with identity link, on the features R's
//! DESeq2 takes, falling back to the trimmed mean of
//! the dispersions as PyDESeq2 does); the prior's variance (the MAD of the log
//! residuals, less `trigamma((n - p) / 2)`, at least 0.25; with 3 or fewer residual degrees
//! of freedom R's own estimate, `deseq2_prior.rs`); and the robust estimate
//! Cook's distances use (`robust_method_of_moments_disp`).
//! Does not: fit the GLM's coefficients (`deseq2_glm.rs`).

use crate::deseq2_glm::{Design, dnb_nll, inverse, log_abs_det, nb_nll};
use crate::deseq2_prior::{FEW_DEGREES, matched_variance};
use crate::distributions::{NORMAL_UPPER_QUARTILE, trigamma};

/// The rough dispersion of one feature's normalised counts (PyDESeq2's
/// `fit_rough_dispersions`): the least-squares fit `y_hat` (at least 1), then
/// `sum(((y - y_hat)^2 - y_hat) / ((n - p) y_hat^2))`, at least 0.
pub(crate) fn rough(normed: &[f64], design: &Design) -> f64 {
    let n = design.n_samples() as f64;
    let p = design.width() as f64;
    let Some(beta) = design.least_squares(normed) else {
        return f64::NAN;
    };
    let fitted = design.times(&beta);
    let sum: f64 = normed
        .iter()
        .zip(&fitted)
        .map(|(y, fitted)| {
            let fitted = fitted.max(1.0);
            ((y - fitted).powi(2) - fitted) / ((n - p) * fitted * fitted)
        })
        .sum();
    sum.max(0.0)
}

/// The moments dispersion of one feature (PyDESeq2's `fit_moments_dispersions`):
/// `(var - mean(1 / s) mean) / mean^2`, `NaN` read as 0.
pub(crate) fn moments(normed: &[f64], inverse_size_mean: f64) -> f64 {
    let n = normed.len() as f64;
    let mean = normed.iter().sum::<f64>() / n;
    let variance = normed.iter().map(|y| (y - mean).powi(2)).sum::<f64>() / (n - 1.0);
    let value = (variance - inverse_size_mean * mean) / (mean * mean);
    if value.is_nan() {
        0.0
    } else if value.is_infinite() {
        value.signum() * f64::MAX
    } else {
        value
    }
}

/// What [`alpha_mle`] adds to the likelihood.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Regularisation {
    /// The prior's variance of `ln alpha` around the start, or none.
    pub prior_variance: Option<f64>,
}

/// The bounds of the dispersion (PyDESeq2's `min_disp`, `max_disp`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct DispersionBounds {
    pub min: f64,
    pub max: f64,
}

/// The Cox-Reid adjusted negative log-likelihood of `ln alpha` and its derivative.
fn loss(
    counts: &[f64],
    design: &Design,
    mu: &[f64],
    log_alpha: f64,
    log_alpha_hat: f64,
    regularisation: Regularisation,
) -> (f64, f64) {
    let alpha = log_alpha.exp();
    let width = design.width();
    let weights: Vec<f64> = mu.iter().map(|m| m / (1.0 + m * alpha)).collect();
    let gram = design.weighted_gram(&weights);
    let mut value = nb_nll(counts, mu, alpha) + 0.5 * log_abs_det(&gram, width);
    let squared: Vec<f64> = weights.iter().map(|w| -w * w).collect();
    let derivative_gram = design.weighted_gram(&squared);
    let trace = inverse(&gram, width).map_or(f64::NAN, |inverse| {
        inverse
            .iter()
            .zip(&derivative_gram)
            .map(|(a, b)| a * b)
            .sum::<f64>()
    });
    let mut derivative = alpha * dnb_nll(counts, mu, alpha) + 0.5 * trace * alpha;
    if let Some(variance) = regularisation.prior_variance {
        let offset = log_alpha - log_alpha_hat;
        value += offset * offset / (2.0 * variance);
        derivative += offset / variance;
    }
    (value, derivative)
}

/// One feature's dispersion (PyDESeq2's `fit_alpha_mle` with Cox-Reid regularisation):
/// [`loss`] over `ln alpha` in the bounds, minimised from `ln alpha_hat` by scipy's
/// L-BFGS-B ([`crate::lbfgsb_1d`]), or by PyDESeq2's grid search (`grid_fit_alpha`)
/// where that fails; the dispersion (not yet clipped) and whether L-BFGS-B succeeded.
pub(crate) fn alpha_mle(
    counts: &[f64],
    design: &Design,
    mu: &[f64],
    alpha_hat: f64,
    bounds: DispersionBounds,
    regularisation: Regularisation,
) -> (f64, bool) {
    let low = bounds.min.ln();
    let high = bounds.max.ln();
    let log_alpha_hat = alpha_hat.ln();
    let evaluate =
        |log_alpha: f64| loss(counts, design, mu, log_alpha, log_alpha_hat, regularisation);
    let found = crate::lbfgsb_1d::minimize(evaluate, log_alpha_hat, low, high);
    if found.success {
        return (found.x.exp(), true);
    }
    // PyDESeq2's `grid_fit_alpha`: 100 points over the bounds, then 100 around the best.
    let value = |log_alpha: f64| evaluate(log_alpha).0;
    let best = |grid: &[f64]| {
        grid.iter()
            .copied()
            .map(|point| (point, value(point)))
            .fold((grid[0], f64::INFINITY), |best, (point, loss)| {
                if loss < best.1 { (point, loss) } else { best }
            })
            .0
    };
    let grid = linspace(low, high, 100);
    let center = best(&grid);
    let delta = grid[1] - grid[0];
    (
        best(&linspace(center - delta, center + delta, 100)).exp(),
        false,
    )
}

/// numpy's `linspace(start, stop, n)` for `n >= 2`.
pub(crate) fn linspace(start: f64, stop: f64, n: usize) -> Vec<f64> {
    let step = (stop - start) / (n - 1) as f64;
    (0..n)
        .map(|index| {
            if index == n - 1 {
                stop
            } else {
                index as f64 * step + start
            }
        })
        .collect()
}

/// The fitted dispersion trend.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum Trend {
    /// `a0 + a1 / mean`.
    Parametric { a0: f64, a1: f64 },
    /// One value for every feature.
    Mean(f64),
}

impl Trend {
    /// The trend's dispersion at a feature's mean of normalised counts.
    pub(crate) fn at(self, normed_mean: f64) -> f64 {
        match self {
            Self::Parametric { a0, a1 } => a0 + a1 / normed_mean,
            Self::Mean(value) => value,
        }
    }
}

/// The gamma GLM `y ~ a0 + a1 x` with identity link (PyDESeq2's
/// `dispersion_trend_gamma_glm`, which minimises `mean(y / mu + ln mu)` with scipy's
/// L-BFGS-B from `(1, 1)`): Fisher scoring with a backtracking line search keeping
/// `mu > 0`. `None` if it does not converge.
fn gamma_glm(x: &[f64], y: &[f64]) -> Option<[f64; 2]> {
    let objective = |coefficients: [f64; 2]| -> f64 {
        let mut sum = 0.0;
        for (x, y) in x.iter().zip(y) {
            let mu = coefficients[0] + coefficients[1] * x;
            if mu <= 0.0 {
                return f64::INFINITY;
            }
            sum += y / mu + mu.ln();
        }
        sum / x.len() as f64
    };
    let mut coefficients = [1.0, 1.0];
    let mut value = objective(coefficients);
    for _ in 0..1000 {
        // Gradient and Fisher information of the mean loss.
        let (mut g0, mut g1, mut i00, mut i01, mut i11) = (0.0, 0.0, 0.0, 0.0, 0.0);
        for (x, y) in x.iter().zip(y) {
            let mu = coefficients[0] + coefficients[1] * x;
            let factor = -(y / mu - 1.0) / mu;
            g0 += factor;
            g1 += factor * x;
            let weight = 1.0 / (mu * mu);
            i00 += weight;
            i01 += weight * x;
            i11 += weight * x * x;
        }
        let determinant = i00 * i11 - i01 * i01;
        if determinant == 0.0 || !determinant.is_finite() {
            return None;
        }
        let step = [
            (i11 * g0 - i01 * g1) / determinant,
            (i00 * g1 - i01 * g0) / determinant,
        ];
        let mut scale = 1.0;
        let mut moved = false;
        while scale > 1e-20 {
            let candidate = [
                coefficients[0] - scale * step[0],
                coefficients[1] - scale * step[1],
            ];
            let next = objective(candidate);
            if next <= value {
                let change =
                    (candidate[0] - coefficients[0]).abs() + (candidate[1] - coefficients[1]).abs();
                coefficients = candidate;
                value = next;
                moved = true;
                if change <= 1e-14 * (coefficients[0].abs() + coefficients[1].abs()) {
                    return Some(coefficients);
                }
                break;
            }
            scale *= 0.5;
        }
        if !moved {
            return Some(coefficients);
        }
    }
    None
}

/// The parametric trend of `dispersions` against `normed_means` (features with a
/// dispersion), on the features R's DESeq2 1.54.2 fits it to (`estimateDispersionsFit` and
/// `parametricDispersionFit`, `R/core.R`; issue #65): those above `100 * min_disp`, and
/// before every fit, the first included, those of them more than 1e-4 and less than 15
/// times the curve so far, which starts at `0.1 + 1 / mean`. A feature left out of one fit
/// can come back in the next. The mean trend of [`mean_trend`] when a fit fails, a
/// coefficient falls to `1e-10` or below, or the curve still moves after 11 fits (where
/// DESeq2 takes a local regression).
pub(crate) fn fit_trend(dispersions: &[f64], normed_means: &[f64], min_disp: f64) -> Trend {
    let usable: Vec<(f64, f64)> = dispersions
        .iter()
        .zip(normed_means)
        .map(|(dispersion, mean)| (1.0 / mean, *dispersion))
        .filter(|(covariate, dispersion)| {
            covariate.is_finite() && dispersion.is_finite() && *dispersion > 100.0 * min_disp
        })
        .collect();
    let mut coefficients = [0.1_f64, 1.0];
    for _ in 0..11 {
        let (x, y): (Vec<f64>, Vec<f64>) = usable
            .iter()
            .filter(|(covariate, dispersion)| {
                let ratio = dispersion / (coefficients[0] + coefficients[1] * covariate);
                ratio > 1e-4 && ratio < 15.0
            })
            .copied()
            .unzip();
        let Some(fitted) = gamma_glm(&x, &y).filter(|fitted| fitted.iter().all(|c| *c > 1e-10))
        else {
            break;
        };
        let moved: f64 = fitted
            .iter()
            .zip(&coefficients)
            .map(|(new, old)| (new / old).ln().powi(2))
            .sum();
        coefficients = fitted;
        if moved < 1e-6 {
            return Trend::Parametric {
                a0: coefficients[0],
                a1: coefficients[1],
            };
        }
    }
    mean_trend(dispersions, min_disp)
}

/// The mean trend (PyDESeq2's `_fit_mean_dispersion_trend`): scipy's `trim_mean` with
/// `proportiontocut=0.001` of the dispersions above `10 * min_disp`; `min_disp` when there
/// is none (counts that vary no more than Poisson counts).
pub(crate) fn mean_trend(dispersions: &[f64], min_disp: f64) -> Trend {
    let mut kept: Vec<f64> = dispersions
        .iter()
        .copied()
        .filter(|value| *value > 10.0 * min_disp)
        .collect();
    if kept.is_empty() {
        return Trend::Mean(min_disp);
    }
    kept.sort_by(f64::total_cmp);
    let cut = (0.001 * kept.len() as f64) as usize;
    let middle = &kept[cut..kept.len() - cut];
    Trend::Mean(middle.iter().sum::<f64>() / middle.len() as f64)
}

/// numpy's median (the mean of the two middle values for an even count); `NaN` when
/// empty.
pub(crate) fn median(values: &[f64]) -> f64 {
    if values.is_empty() {
        return f64::NAN;
    }
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    if n % 2 == 1 {
        sorted[n / 2]
    } else {
        0.5 * (sorted[n / 2 - 1] + sorted[n / 2])
    }
}

/// The prior's squared log residual and variance (PyDESeq2's `fit_dispersion_prior`):
/// the scaled MAD of `ln genewise - ln fitted` over the features whose gene-wise
/// dispersion is at least `100 * min_disp`, squared; less `trigamma((n - p) / 2)`, at
/// least 0.25, or R's [`matched_variance`] when `n - p` is 3 or less (issue #65).
pub(crate) fn prior(
    genewise: &[f64],
    fitted: &[f64],
    min_disp: f64,
    residual_degrees: usize,
) -> (f64, f64) {
    let residuals: Vec<f64> = genewise
        .iter()
        .zip(fitted)
        .filter(|(genewise, _)| **genewise >= 100.0 * min_disp)
        .map(|(genewise, fitted)| genewise.ln() - fitted.ln())
        .collect();
    let center = median(&residuals);
    let deviations: Vec<f64> = residuals.iter().map(|r| (r - center).abs()).collect();
    let mad = median(&deviations) / NORMAL_UPPER_QUARTILE;
    let squared = mad * mad;
    let variance = if residual_degrees <= FEW_DEGREES {
        matched_variance(&residuals, residual_degrees)
    } else {
        (squared - trigamma(residual_degrees as f64 / 2.0)).max(0.25)
    };
    (squared, variance)
}

/// PyDESeq2's `trimmed_mean` of `values`: sorted, `floor(n * trim)` dropped at each end.
pub(crate) fn trimmed_mean(values: &[f64], trim: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_by(f64::total_cmp);
    let n = sorted.len();
    let cut = (n as f64 * trim).floor() as usize;
    let kept = &sorted[cut.min(n)..n.saturating_sub(cut)];
    kept.iter().sum::<f64>() / kept.len() as f64
}

/// The robust dispersion of one feature's normalised counts for Cook's distances
/// (PyDESeq2's `robust_method_of_moments_disp`): the largest trimmed variance within
/// the design's groups of 3 or more samples (`trimmed_cell_variance`), or the trimmed
/// variance of every sample when no group has 3; `(v - mean) / mean^2`, at least 0.04.
/// `groups` gives each sample's design group, `None` outside groups of 3 or more.
pub(crate) fn robust_moments(normed: &[f64], groups: &[Option<usize>], n_groups: usize) -> f64 {
    let mean = normed.iter().sum::<f64>() / normed.len() as f64;
    let variance = if groups.iter().any(Option::is_some) {
        let mut largest = f64::NEG_INFINITY;
        for group in 0..n_groups {
            let members: Vec<f64> = normed
                .iter()
                .zip(groups)
                .filter(|(_, g)| **g == Some(group))
                .map(|(value, _)| *value)
                .collect();
            if members.is_empty() {
                continue;
            }
            let size = members.len() as f64;
            let index = if size >= 23.5 {
                2
            } else if size >= 3.5 {
                1
            } else {
                0
            };
            let trim = [1.0 / 3.0, 1.0 / 4.0, 1.0 / 8.0][index];
            let scale = [2.04, 1.86, 1.51][index];
            let center = trimmed_mean(&members, trim);
            let squared: Vec<f64> = members.iter().map(|v| (v - center).powi(2)).collect();
            largest = largest.max(scale * trimmed_mean(&squared, trim));
        }
        largest
    } else {
        let center = trimmed_mean(normed, 0.125);
        let squared: Vec<f64> = normed.iter().map(|v| (v - center).powi(2)).collect();
        1.51 * trimmed_mean(&squared, 0.125)
    };
    ((variance - mean) / (mean * mean)).max(0.04)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn median_and_trimmed_mean_follow_numpy() {
        assert_eq!(median(&[3.0, 1.0, 2.0]), 2.0);
        assert_eq!(median(&[4.0, 1.0, 2.0, 3.0]), 2.5);
        assert!(median(&[]).is_nan());
        assert_eq!(trimmed_mean(&[1.0, 2.0, 3.0, 100.0], 0.25), 2.5);
    }

    /// Issue #65: the curve is fitted to the features R's DESeq2 takes. The expected
    /// coefficients are those of DESeq2 1.54.2's `parametricDispersionFit`, its source run
    /// unchanged in base R 4.5.2 on the dispersions above `100 * min_disp`; R's `glm` stops
    /// within about 1e-5 of the solution.
    #[test]
    fn the_trend_uses_the_features_deseq2_takes() {
        let means: Vec<f64> = (1..=300).map(|i| 0.7 * f64::from(i)).collect();
        let dispersions: Vec<f64> = (1..=300)
            .zip(&means)
            .map(|(i, mean)| {
                let curve = 0.05 + 2.0 / mean;
                match i {
                    // More than 15 times the first curve, not the last: they come back.
                    6 | 16 => 18.0 * (0.1 + 1.0 / mean),
                    _ if i % 50 == 9 => 5e-7,
                    // Always too far above.
                    _ if i % 50 == 7 => 40.0 * curve,
                    // At the minimum: never used.
                    _ if i % 10 == 3 => 1e-8,
                    _ if i % 2 == 0 => 1.4 * curve,
                    _ => 0.6 * curve,
                }
            })
            .collect();
        let Trend::Parametric { a0, a1 } = fit_trend(&dispersions, &means, 1e-8) else {
            panic!("expected a parametric trend")
        };
        assert!(
            (a0 / 0.040_845_855 - 1.0).abs() < 1e-4 && (a1 / 3.585_629_5 - 1.0).abs() < 1e-4,
            "{a0} {a1}"
        );
    }

    #[test]
    fn dispersions_all_at_the_minimum_give_the_minimum() {
        assert_eq!(
            fit_trend(&[1e-8; 5], &[1.0, 2.0, 3.0, 4.0, 5.0], 1e-8),
            Trend::Mean(1e-8)
        );
    }

    #[test]
    fn trend_recovers_a_parametric_curve() {
        let means: Vec<f64> = (1..200).map(|i| f64::from(i) * 0.7).collect();
        let dispersions: Vec<f64> = means
            .iter()
            .enumerate()
            .map(|(i, m)| (0.05 + 2.0 / m) * if i % 2 == 0 { 1.1 } else { 0.9 })
            .collect();
        let Trend::Parametric { a0, a1 } = fit_trend(&dispersions, &means, 1e-8) else {
            panic!("expected a parametric trend")
        };
        assert!(
            (a0 - 0.05).abs() < 0.01 && (a1 - 2.0).abs() < 0.3,
            "{a0} {a1}"
        );
    }
}
