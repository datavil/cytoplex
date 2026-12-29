//! limma's moderated variances (issue #93): the residual variances of many linear models with
//! the same design, each drawn towards what all of them share.
//!
//! Does: limma 3.66's `squeezeVar` for equal residual degrees of freedom, without a trend
//! ([`moderate`]): the prior variance and its degrees of freedom from the moments of the log
//! variances (`fitFDist`; Smyth 2004), or, with `robust`, from their winsorized moments, where
//! a model whose variance is far above the others gets fewer prior degrees of freedom and so
//! keeps more of its own (`fitFDistRobustly`; Phipson et al. 2016).
//! Does not: fit the models or test them (`propeller.rs`).

use crate::distributions::{
    digamma, f_density, f_quantile, f_upper_tail, ln_f_upper_tail, trigamma,
};

/// The shares of the log variances winsorized below and above (limma's `winsor.tail.p`).
const WINSORIZED: [f64; 2] = [0.05, 0.1];

/// The moderated variances and, for each, the degrees of freedom the prior adds (infinite if
/// the variances differ by no more than chance: each is then the prior's).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Moderated {
    pub variances: Vec<f64>,
    pub prior_df: Vec<f64>,
}

/// The prior: its variance, and its degrees of freedom for each model.
struct Prior {
    variance: f64,
    df: Vec<f64>,
}

/// Moderate `variances`, each with `df` residual degrees of freedom. Fewer than 3 are
/// returned as they are, as limma does. `None` if half of them or more are 0, which leaves no
/// scale to moderate with.
pub(crate) fn moderate(variances: &[f64], df: f64, robust: bool) -> Option<Moderated> {
    let n = variances.len();
    if n < 3 {
        return Some(Moderated {
            variances: variances.to_vec(),
            prior_df: vec![0.0; n],
        });
    }
    let median = quantile(&sorted(variances), 0.5);
    if median.is_nan() || median <= 0.0 {
        return None;
    }
    let prior = if robust {
        robust_prior(variances, df, median)
    } else {
        moment_prior(variances, df, median)
    };
    let moderated = variances
        .iter()
        .zip(&prior.df)
        .map(|(variance, prior_df)| {
            if prior_df.is_infinite() {
                prior.variance
            } else {
                (df * variance + prior_df * prior.variance) / (df + prior_df)
            }
        })
        .collect();
    Some(Moderated {
        variances: moderated,
        prior_df: prior.df,
    })
}

/// limma's `fitFDist`.
fn moment_prior(variances: &[f64], df: f64, median: f64) -> Prior {
    let n = variances.len();
    let raised: Vec<f64> = variances.iter().map(|v| v.max(1e-5 * median)).collect();
    let logs: Vec<f64> = raised
        .iter()
        .map(|v| v.ln() + log_minus_digamma(df / 2.0))
        .collect();
    let center = mean(&logs);
    let spread = logs.iter().map(|e| (e - center).powi(2)).sum::<f64>() / (n - 1) as f64
        - trigamma(df / 2.0);
    let (variance, prior_df) = if spread > 0.0 {
        let prior_df = 2.0 * trigamma_inverse(spread);
        ((center - log_minus_digamma(prior_df / 2.0)).exp(), prior_df)
    } else {
        (mean(&raised), f64::INFINITY)
    };
    Prior {
        variance,
        df: vec![prior_df; n],
    }
}

/// limma's `fitFDistRobustly`.
fn robust_prior(variances: &[f64], df: f64, median: f64) -> Prior {
    let n = variances.len();
    let count = n as f64;
    let raised: Vec<f64> = variances.iter().map(|v| v.max(1e-12 * median)).collect();
    let plain = moment_prior(&raised, df, quantile(&sorted(&raised), 0.5));
    // Too few models for a tail to hold one: nothing to winsorize.
    if WINSORIZED.iter().all(|share| *share < 1.0 / count) {
        return plain;
    }
    let logs: Vec<f64> = raised.iter().map(|v| v.ln()).collect();
    let center = trimmed_mean(&logs, WINSORIZED[1]);
    let residuals: Vec<f64> = logs.iter().map(|z| z - center).collect();
    let ordered = sorted(&residuals);
    let (low, high) = (
        quantile(&ordered, WINSORIZED[0]),
        quantile(&ordered, 1.0 - WINSORIZED[1]),
    );
    let winsorized: Vec<f64> = residuals.iter().map(|z| z.max(low).min(high)).collect();
    let winsorized_mean = mean(&winsorized);
    let winsorized_variance = winsorized
        .iter()
        .map(|z| (z - winsorized_mean).powi(2))
        .sum::<f64>()
        / (count - 1.0);
    let rule = gauss_legendre(128);
    // Above 0 where the variances spread more than an F distribution with this prior's.
    let excess = |prior_df: f64| {
        let (_, variance) = winsorized_moments(df, prior_df, &rule);
        (winsorized_variance / variance).ln()
    };
    let no_spread = excess(f64::INFINITY);
    // NaN (variances all equal have a log of -inf, never NaN) counts as no spread.
    let prior_df = if no_spread.is_nan() || no_spread <= 0.0 {
        f64::INFINITY
    } else if plain.df[0].is_infinite() {
        return plain;
    } else if excess(plain.df[0]) >= 0.0 {
        plain.df[0]
    } else {
        // On x = d / (1 + d), as limma, but until the interval has no number inside.
        let (mut below, mut above) = (plain.df[0] / (1.0 + plain.df[0]), 1.0_f64);
        loop {
            let middle = 0.5 * (below + above);
            if middle <= below || middle >= above {
                break;
            }
            if excess(middle / (1.0 - middle)) < 0.0 {
                below = middle;
            } else {
                above = middle;
            }
        }
        below / (1.0 - below)
    };
    let (expected_mean, _) = winsorized_moments(df, prior_df, &rule);
    let log_variance = center + winsorized_mean - expected_mean;
    let ratios: Vec<f64> = logs.iter().map(|z| (z - log_variance).exp()).collect();
    let tails: Vec<f64> = ratios
        .iter()
        .map(|ratio| f_upper_tail(*ratio, df, prior_df))
        .collect();
    // The chance that a model is no outlier: its tail probability over its rank's.
    let regular: Vec<f64> = tails
        .iter()
        .zip(average_ranks(&ratios))
        .map(|(tail, rank)| (tail / ((count - rank + 0.5) / count)).min(1.0))
        .collect();
    Prior {
        variance: log_variance.exp(),
        df: outlier_df(df, prior_df, &ratios, &tails, &regular),
    }
}

/// The prior degrees of freedom of each model, fewer for the outliers.
fn outlier_df(df: f64, prior_df: f64, ratios: &[f64], tails: &[f64], regular: &[f64]) -> Vec<f64> {
    let n = ratios.len();
    if regular.iter().all(|chance| *chance >= 1.0) {
        return vec![prior_df; n];
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&left, &right| tails[left].total_cmp(&tails[right]));
    let mut shrunk: Vec<f64> = if prior_df.is_infinite() {
        let pooled = n as f64 * df;
        regular
            .iter()
            .map(|chance| {
                if *chance < 1.0 {
                    chance * pooled
                } else {
                    f64::INFINITY
                }
            })
            .collect()
    } else {
        // The prior with which the most extreme variance would be a median one.
        let largest = ratios.iter().copied().fold(0.0, f64::max);
        let ln_smallest = ln_f_upper_tail(largest, df, prior_df);
        let outlier = if ln_smallest.is_infinite() {
            0.0
        } else {
            let first = 0.5_f64.ln() / ln_smallest * prior_df;
            0.5_f64.ln() / ln_f_upper_tail(largest, df, first) * first
        };
        regular
            .iter()
            .map(|chance| chance * prior_df + (1.0 - chance) * outlier)
            .collect()
    };
    let mut running = 0.0_f64;
    if prior_df.is_finite() {
        // The first models share the smallest running mean.
        let mut sum = 0.0;
        let mut smallest = (f64::INFINITY, 0);
        for (position, &model) in order.iter().enumerate() {
            sum += shrunk[model];
            let mean = sum / (position + 1) as f64;
            if mean < smallest.0 {
                smallest = (mean, position);
            }
        }
        for &model in &order[..=smallest.1] {
            shrunk[model] = smallest.0;
        }
    }
    for &model in &order {
        running = running.max(shrunk[model]);
        shrunk[model] = running;
    }
    shrunk
}

/// The mean and variance of the log of an F(`df`, `prior_df`) variable whose tails are
/// winsorized, by quadrature on `f / (1 + f)`.
fn winsorized_moments(df: f64, prior_df: f64, rule: &[(f64, f64)]) -> (f64, f64) {
    let quantiles = [
        f_quantile(WINSORIZED[0], df, prior_df),
        f_quantile(1.0 - WINSORIZED[1], df, prior_df),
    ];
    let [low, high] = quantiles.map(|f| f / (1.0 + f));
    let points: Vec<(f64, f64)> = rule
        .iter()
        .map(|(node, weight)| {
            let x = low + (high - low) * node;
            let f = x / (1.0 - x);
            let density = f_density(f, df, prior_df) / (1.0 - x).powi(2);
            (f.ln(), (high - low) * weight * density)
        })
        .chain(quantiles.map(f64::ln).into_iter().zip(WINSORIZED))
        .collect();
    let mean = points.iter().map(|(z, weight)| z * weight).sum::<f64>();
    let variance = points
        .iter()
        .map(|(z, weight)| (z - mean).powi(2) * weight)
        .sum();
    (mean, variance)
}

/// The nodes and weights of Gauss-Legendre quadrature with `n` points on (0, 1).
fn gauss_legendre(n: u32) -> Vec<(f64, f64)> {
    let size = f64::from(n);
    (0..n)
        .map(|index| {
            let mut x = (std::f64::consts::PI * (f64::from(index) + 0.75) / (size + 0.5)).cos();
            let mut slope = 1.0;
            for _ in 0..100 {
                let (mut previous, mut value) = (1.0, x);
                for degree in 2..=n {
                    let k = f64::from(degree);
                    let next = ((2.0 * k - 1.0) * x * value - (k - 1.0) * previous) / k;
                    previous = value;
                    value = next;
                }
                slope = size * (x * value - previous) / (x * x - 1.0);
                let step = value / slope;
                x -= step;
                if step.abs() < 1e-15 {
                    break;
                }
            }
            (0.5 * (1.0 + x), 1.0 / ((1.0 - x * x) * slope * slope))
        })
        .collect()
}

/// `ln(x) - digamma(x)`, statmod's `logmdigamma`.
fn log_minus_digamma(x: f64) -> f64 {
    x.ln() - digamma(x)
}

/// The `y` with `trigamma(y) = value`, for `value > 0` (limma's `trigammaInverse`), by
/// bisection on `ln y`: `1 / y < trigamma(y) < 1 / y + 1 / y^2`.
fn trigamma_inverse(value: f64) -> f64 {
    let mut low = -value.ln();
    let mut high = ((1.0 + (1.0 + 4.0 * value).sqrt()) / (2.0 * value)).ln();
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if middle <= low || middle >= high {
            break;
        }
        if trigamma(middle.exp()) > value {
            low = middle;
        } else {
            high = middle;
        }
    }
    (0.5 * (low + high)).exp()
}

fn mean(values: &[f64]) -> f64 {
    values.iter().sum::<f64>() / values.len() as f64
}

fn sorted(values: &[f64]) -> Vec<f64> {
    let mut ordered = values.to_vec();
    ordered.sort_by(f64::total_cmp);
    ordered
}

/// The mean without the `trim` share of values at each end (R's `mean(x, trim)`).
fn trimmed_mean(values: &[f64], trim: f64) -> f64 {
    let cut = (values.len() as f64 * trim).floor() as usize;
    mean(&sorted(values)[cut..values.len() - cut])
}

/// The quantile of `ordered` values, interpolated (R's default, type 7).
fn quantile(ordered: &[f64], probability: f64) -> f64 {
    let position = (ordered.len() - 1) as f64 * probability;
    let below = position.floor() as usize;
    let above = (below + 1).min(ordered.len() - 1);
    ordered[below] + (position - below as f64) * (ordered[above] - ordered[below])
}

/// The rank of each value from 1, equal ones sharing their mean rank.
fn average_ranks(values: &[f64]) -> Vec<f64> {
    values
        .iter()
        .map(|value| {
            let smaller = values.iter().filter(|other| *other < value).count();
            let equal = values.iter().filter(|other| *other == value).count();
            smaller as f64 + 0.5 * (equal as f64 + 1.0)
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_close(found: &[f64], expected: &[f64], relative: f64) {
        assert_eq!(found.len(), expected.len());
        for (found, expected) in found.iter().zip(expected) {
            let equal = found == expected || (found - expected).abs() <= relative * expected.abs();
            assert!(equal, "{found} vs {expected}");
        }
    }

    /// limma 3.66's `squeezeVar(v, rep(4, 20), robust = TRUE)`: variances that differ by
    /// chance, so an infinite prior, but for one, which keeps its own.
    #[test]
    fn an_outlier_among_equal_variances_is_not_moderated() {
        let variances = [
            0.889, 0.455, 0.408, 2.086, 1.231, 0.171, 0.683, 2.233, 1.137, 0.76, 1.003, 0.723,
            0.796, 0.378, 0.723, 0.952, 3.07, 0.587, 1.381, 30.0,
        ];
        let found = moderate(&variances, 4.0, true).unwrap();
        let mut variance = [1.181_238_924_217_049; 20];
        let mut prior_df = [f64::INFINITY; 20];
        for (index, post, df) in [
            (3, 1.230_293_195_313_197_3, 69.776_334_297_951_75),
            (7, 1.238_263_230_766_915, 69.776_334_297_951_75),
            (16, 1.367_570_672_915_810_6, 36.546_199_753_354_28),
            (19, 30.0, 1.444_845_476_793_386e-17),
        ] {
            variance[index] = post;
            prior_df[index] = df;
        }
        assert_close(&found.variances, &variance, 1e-12);
        assert_close(&found.prior_df, &prior_df, 1e-10);
    }

    #[test]
    fn few_or_constant_variances() {
        let two = moderate(&[1.0, 0.0], 3.0, true).unwrap();
        assert_eq!(
            (two.variances, two.prior_df),
            (vec![1.0, 0.0], vec![0.0; 2])
        );
        for robust in [false, true] {
            assert_eq!(moderate(&[0.0, 0.0, 1.0], 3.0, robust), None);
            let equal = moderate(&[2.0; 12], 3.0, robust).unwrap();
            assert!(equal.prior_df.iter().all(|df| df.is_infinite()));
        }
    }

    #[test]
    fn quadrature_and_inverse() {
        let rule = gauss_legendre(128);
        let square: f64 = rule.iter().map(|(x, weight)| x * x * weight).sum();
        assert!((square - 1.0 / 3.0).abs() < 1e-14);
        for y in [1e-4, 0.3, 2.0, 77.0, 1e7] {
            assert_close(&[trigamma_inverse(trigamma(y))], &[y], 1e-12);
        }
    }
}
