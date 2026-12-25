//! The Wald test of task 6.20 and its p-value adjustment (PyDESeq2 0.7's
//! `DeseqStats.summary()` with its defaults).
//!
//! Does: per feature, the contrast's log fold change and its standard error from the
//! fitted model (`wald_test`: `mu` floored at `min_mu`, a `1e-6` ridge), the statistic
//! and its two-sided normal p-value; the p-values of Cook's outliers discarded,
//! and 1 for the features they leave without a count, as in R; then
//! DESeq2's independent filtering: Benjamini-Hochberg (scipy's
//! `false_discovery_control`) over the features whose base mean reaches each of 50
//! quantile cutoffs, the cutoff picked from a lowess fit of the rejections at `alpha`
//! (PyDESeq2's own `lowess`), the adjusted p-values of that cutoff kept.
//! Does not: fit anything (`deseq2_fit.rs`).

use crate::deseq2_dispersions::linspace;
use crate::deseq2_fit::Fit;
use crate::deseq2_glm::{Design, RIDGE, dot, inverse};
use crate::distributions::normal_two_sided;

/// One feature's test, `NaN` where PyDESeq2 gives `NaN`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct FeatureTest {
    pub base_mean: f64,
    pub log2_fold_change: f64,
    pub standard_error: f64,
    pub statistic: f64,
    pub p_value: f64,
    pub adjusted_p_value: f64,
}

/// Test `contrast` (one weight per coefficient) on every feature of `fit`, adjusting at
/// `alpha`.
pub(crate) fn wald(
    fit: &Fit,
    design: &Design,
    contrast: &[f64],
    min_mu: f64,
    alpha: f64,
) -> Vec<FeatureTest> {
    let width = design.width();
    let mut tests: Vec<FeatureTest> = fit
        .coefficients
        .iter()
        .zip(&fit.dispersions)
        .zip(&fit.normed_means)
        .map(|((beta, &dispersion), &base_mean)| {
            let log_fold_change = dot(contrast, beta);
            let weights: Vec<f64> = design
                .times(beta)
                .iter()
                .zip(&fit.size_factors)
                .map(|(eta, size)| {
                    let mu = (eta.exp() * size).max(min_mu);
                    mu / (1.0 + mu * dispersion)
                })
                .collect();
            let gram = design.weighted_gram(&weights);
            let mut ridged = gram.clone();
            for index in 0..width {
                ridged[index * width + index] += RIDGE;
            }
            let standard_error = inverse(&ridged, width).map_or(f64::NAN, |h| {
                let hc: Vec<f64> = (0..width)
                    .map(|row| dot(&h[row * width..(row + 1) * width], contrast))
                    .collect();
                let mhc: Vec<f64> = (0..width)
                    .map(|row| dot(&gram[row * width..(row + 1) * width], &hc))
                    .collect();
                dot(&hc, &mhc).sqrt()
            });
            let statistic = log_fold_change / standard_error;
            FeatureTest {
                base_mean,
                log2_fold_change: log_fold_change / std::f64::consts::LN_2,
                standard_error: standard_error / std::f64::consts::LN_2,
                statistic,
                p_value: normal_two_sided(statistic),
                adjusted_p_value: f64::NAN,
            }
        })
        .collect();
    for (test, &outlier) in tests.iter_mut().zip(&fit.cooks_outlier) {
        if outlier {
            test.p_value = f64::NAN;
        }
    }
    // After the Cook's distance filter, as in DESeq2's `results` (`R/results.R`): the filter
    // still sees the replaced outliers of these features (issue #65).
    for (test, &all_zero) in tests.iter_mut().zip(&fit.new_all_zero) {
        if all_zero {
            test.standard_error = 0.0;
            test.statistic = 0.0;
            test.p_value = 1.0;
        }
    }
    let p_values: Vec<f64> = tests.iter().map(|test| test.p_value).collect();
    let base_means: Vec<f64> = tests.iter().map(|test| test.base_mean).collect();
    for (test, adjusted) in
        tests
            .iter_mut()
            .zip(independent_filtering(&p_values, &base_means, alpha))
    {
        test.adjusted_p_value = adjusted;
    }
    tests
}

/// numpy's `quantile(values, q)` (linear interpolation) of sorted `values`.
fn quantile(sorted: &[f64], q: f64) -> f64 {
    let position = q * (sorted.len() - 1) as f64;
    let below = position.floor();
    let index = below as usize;
    let fraction = position - below;
    let low = sorted[index];
    let high = sorted[(index + 1).min(sorted.len() - 1)];
    let difference = high - low;
    // numpy's `_lerp`: from the nearer end.
    if fraction >= 0.5 {
        high - difference * (1.0 - fraction)
    } else {
        low + difference * fraction
    }
}

/// scipy's `false_discovery_control(p, method="bh")`.
fn benjamini_hochberg(p_values: &[f64]) -> Vec<f64> {
    let m = p_values.len();
    let mut order: Vec<usize> = (0..m).collect();
    order.sort_by(|&left, &right| p_values[left].total_cmp(&p_values[right]));
    let mut scaled: Vec<f64> = order
        .iter()
        .enumerate()
        .map(|(rank, &index)| p_values[index] * (m as f64 / (rank + 1) as f64))
        .collect();
    for rank in (0..m.saturating_sub(1)).rev() {
        scaled[rank] = scaled[rank].min(scaled[rank + 1]);
    }
    let mut adjusted = vec![0.0; m];
    for (rank, &index) in order.iter().enumerate() {
        adjusted[index] = scaled[rank].clamp(0.0, 1.0);
    }
    adjusted
}

/// PyDESeq2's `lowess(features, targets, frac, iter=3)`.
fn lowess(features: &[f64], targets: &[f64], fraction: f64) -> Vec<f64> {
    let n = features.len();
    let r = (fraction * n as f64).ceil() as usize;
    let widths: Vec<f64> = features
        .iter()
        .map(|x| {
            let mut distances: Vec<f64> = features.iter().map(|other| (other - x).abs()).collect();
            distances.sort_by(f64::total_cmp);
            distances[r.min(n - 1)].max(1e-12)
        })
        .collect();
    // w[j][i]: the weight of point j for the fit at point i.
    let weight = |j: usize, i: usize| {
        let scaled = (features[j] - features[i]) / widths[i];
        let scaled = if scaled.is_nan() { 0.0 } else { scaled };
        let clipped = scaled.abs().clamp(0.0, 1.0);
        (1.0 - clipped.powi(3)).powi(3)
    };
    let mut estimate = vec![0.0; n];
    let mut robustness = vec![1.0; n];
    for _ in 0..3 {
        for i in 0..n {
            let (mut s0, mut s1, mut s2, mut t0, mut t1) = (0.0, 0.0, 0.0, 0.0, 0.0);
            for j in 0..n {
                let w = robustness[j] * weight(j, i);
                s0 += w;
                s1 += w * features[j];
                s2 += w * features[j] * features[j];
                t0 += w * targets[j];
                t1 += w * targets[j] * features[j];
            }
            let (b0, b1) = least_squares_2x2([s0, s1, s1, s2], [t0, t1]);
            estimate[i] = b0 + b1 * features[i];
        }
        let residuals: Vec<f64> = targets.iter().zip(&estimate).map(|(t, e)| t - e).collect();
        let absolute: Vec<f64> = residuals.iter().map(|r| r.abs()).collect();
        let s = crate::deseq2_dispersions::median(&absolute);
        robustness = residuals
            .iter()
            .map(|r| {
                let delta = if s == 0.0 {
                    if r.abs() > 0.0 { 1.0 } else { 0.0 }
                } else {
                    (r / (6.0 * s)).clamp(-1.0, 1.0)
                };
                (1.0 - delta * delta).powi(2)
            })
            .collect();
    }
    estimate
}

/// numpy's `lstsq` of the symmetric 2 x 2 system `a x = b`: the solution, or the
/// minimum-norm one (singular values below `2 eps` times the largest dropped).
fn least_squares_2x2(a: [f64; 4], b: [f64; 2]) -> (f64, f64) {
    let (p, q, r) = (a[0], a[1], a[3]);
    // Eigen-decomposition of [[p, q], [q, r]].
    let mean = 0.5 * (p + r);
    let radius = (0.25 * (p - r).powi(2) + q * q).sqrt();
    let eigenvalues = [mean + radius, mean - radius];
    let largest = eigenvalues[0].abs().max(eigenvalues[1].abs());
    let vectors = if q.abs() > 0.0 {
        let first = [eigenvalues[0] - r, q];
        let norm = (first[0] * first[0] + first[1] * first[1]).sqrt();
        let first = [first[0] / norm, first[1] / norm];
        [first, [-first[1], first[0]]]
    } else if p >= r {
        [[1.0, 0.0], [0.0, 1.0]]
    } else {
        [[0.0, 1.0], [1.0, 0.0]]
    };
    let mut x = (0.0, 0.0);
    for (value, vector) in eigenvalues.iter().zip(&vectors) {
        if value.abs() > 2.0 * f64::EPSILON * largest && *value != 0.0 {
            let projection = (vector[0] * b[0] + vector[1] * b[1]) / value;
            x.0 += projection * vector[0];
            x.1 += projection * vector[1];
        }
    }
    x
}

/// DESeq2's independent filtering (PyDESeq2's `_independent_filtering`).
fn independent_filtering(p_values: &[f64], base_means: &[f64], alpha: f64) -> Vec<f64> {
    let n_features = p_values.len();
    let mut sorted: Vec<f64> = base_means.iter().copied().filter(|m| !m.is_nan()).collect();
    if sorted.is_empty() {
        return vec![f64::NAN; n_features];
    }
    sorted.sort_by(f64::total_cmp);
    let lower = sorted.iter().filter(|m| **m == 0.0).count() as f64 / sorted.len() as f64;
    let upper = if lower < 0.95 { 0.95 } else { 1.0 };
    let theta = linspace(lower, upper, 50);
    let mut results: Vec<Vec<f64>> = Vec::with_capacity(theta.len());
    let mut rejections = Vec::with_capacity(theta.len());
    for &q in &theta {
        let cutoff = quantile(&sorted, q);
        let used: Vec<usize> = (0..n_features)
            .filter(|&feature| base_means[feature] >= cutoff && !p_values[feature].is_nan())
            .collect();
        let mut column = vec![f64::NAN; n_features];
        let adjusted = benjamini_hochberg(
            &used
                .iter()
                .map(|&feature| p_values[feature])
                .collect::<Vec<_>>(),
        );
        for (&feature, value) in used.iter().zip(adjusted) {
            column[feature] = value;
        }
        rejections.push(column.iter().filter(|value| **value < alpha).count() as f64);
        results.push(column);
    }
    let fitted = lowess(&theta, &rejections, 1.0 / 5.0);
    let most = rejections.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    let chosen = if most <= 10.0 {
        0
    } else {
        let residuals: Vec<f64> = rejections
            .iter()
            .zip(&fitted)
            .filter(|(count, _)| **count > 0.0)
            .map(|(count, fit)| count - fit)
            .collect();
        let rmse = (residuals.iter().map(|r| r * r).sum::<f64>() / residuals.len() as f64).sqrt();
        let threshold = fitted.iter().copied().fold(f64::NEG_INFINITY, f64::max) - rmse;
        rejections
            .iter()
            .position(|count| *count > threshold)
            .unwrap_or(0)
    };
    results.swap_remove(chosen)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deseq2_fit::{Counts, FitOptions, fit};

    /// Samples per group of [`refit_counts`]: enough for outliers to be replaced (7).
    const PER_GROUP: usize = 8;
    /// The outliers of [`refit_counts`]: feature, sample. Feature 33 has two.
    const OUTLIERS: [(usize, usize); 9] = [
        (2, 0),
        (9, 15),
        (15, 3),
        (21, 8),
        (27, 12),
        (33, 5),
        (33, 6),
        (42, 4),
        (46, 1),
    ];

    /// 50 features in 8 + 8 samples: means from 40 to about 4000, depths from 0.7 to 1.4,
    /// bounded noise (so no count is an outlier by chance), every third feature changed 2.5
    /// times up or down in the second group, then the [`OUTLIERS`] multiplied by 60.
    fn refit_counts() -> Counts {
        let n = 2 * PER_GROUP;
        let mut state = 64_u64;
        let mut uniform = || {
            // splitmix64
            state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            ((z ^ (z >> 31)) >> 11) as f64 / (1_u64 << 53) as f64
        };
        let depths: Vec<f64> = (0..n).map(|_| 0.7 + 0.7 * uniform()).collect();
        let mut values = Vec::with_capacity(50 * n);
        for feature in 0..50_usize {
            let mean = 40.0 * (feature as f64 * 0.094).exp();
            let fold: f64 = match feature % 6 {
                0 => 2.5,
                3 => 1.0 / 2.5,
                _ => 1.0,
            };
            for (sample, depth) in depths.iter().enumerate() {
                let fold = if sample < PER_GROUP { 1.0 } else { fold };
                let noise = 1.0 + 0.8 * (uniform() - 0.5);
                let outlier = if OUTLIERS.contains(&(feature, sample)) {
                    60.0
                } else {
                    1.0
                };
                values.push((mean * depth * fold * noise * outlier).round());
            }
        }
        Counts {
            n_samples: n,
            values,
        }
    }

    /// The Wald test of the second group against the first, from the model alone: log2
    /// fold change, its standard error and the p-value. With a fixed dispersion each
    /// group's log mean solves its own score equation
    /// `sum((k - mu) / (1 + dispersion mu)) = 0` (found by bisection, no IRLS), and the
    /// variance of their difference is the sum of the inverse Fisher informations.
    fn exact_two_group_wald(
        counts: &[f64],
        size_factors: &[f64],
        dispersion: f64,
    ) -> (f64, f64, f64) {
        let group = |samples: std::ops::Range<usize>| {
            let sum = |log_mean: f64, term: fn(f64, f64) -> f64| -> f64 {
                samples
                    .clone()
                    .map(|sample| {
                        let mu = size_factors[sample] * log_mean.exp();
                        term(counts[sample], mu) / (1.0 + dispersion * mu)
                    })
                    .sum()
            };
            let (mut low, mut high) = (-20.0, 30.0);
            for _ in 0..200 {
                let middle = 0.5 * (low + high);
                if sum(middle, |count, mu| count - mu) > 0.0 {
                    low = middle;
                } else {
                    high = middle;
                }
            }
            let log_mean = 0.5 * (low + high);
            (log_mean, sum(log_mean, |_, mu| mu))
        };
        let (first, first_information) = group(0..PER_GROUP);
        let (second, second_information) = group(PER_GROUP..2 * PER_GROUP);
        let fold = second - first;
        let error = (1.0 / first_information + 1.0 / second_information).sqrt();
        (
            fold / std::f64::consts::LN_2,
            error / std::f64::consts::LN_2,
            libm::erfc((fold / error).abs() / std::f64::consts::SQRT_2),
        )
    }

    /// Issue #64: a feature refitted without its count outliers is tested on the replaced
    /// counts throughout. DESeq2's `lfcShrink` paired the original counts with the
    /// refit's dispersions (thelovelab/DESeq2#136), and PyDESeq2 0.7's `lfc_shrink` does
    /// too, so this compares with the model itself, not with PyDESeq2.
    #[test]
    fn refitted_features_are_tested_on_the_replaced_counts() {
        let counts = refit_counts();
        let n = counts.n_samples;
        let rows: Vec<Vec<f64>> = (0..n)
            .map(|sample| vec![1.0, if sample < PER_GROUP { 0.0 } else { 1.0 }])
            .collect();
        let design = Design::new(&rows, 2);
        let options = FitOptions::default();
        let without_refit = FitOptions {
            refit_cooks: false,
            ..options
        };
        let (Ok(fitted), Ok(first)) = (
            fit(&counts, &design, options),
            fit(&counts, &design, without_refit),
        ) else {
            panic!("the counts can be fitted")
        };
        let tests = wald(&fitted, &design, &[0.0, 1.0], options.min_mu, 0.05);

        // Exactly the features given an outlier are refitted.
        let refitted: Vec<usize> = (0..counts.n_features())
            .filter(|&feature| fitted.coefficients[feature] != first.coefficients[feature])
            .collect();
        let mut injected: Vec<usize> = OUTLIERS.iter().map(|(feature, _)| *feature).collect();
        injected.dedup();
        assert_eq!(refitted, injected);

        let close = |value: f64, expected: f64, relative: f64| {
            (value - expected).abs() <= relative * expected.abs()
        };
        let mut wrong_signs = 0;
        for &feature in &refitted {
            let original = counts.feature(feature);
            let normed: Vec<f64> = original
                .iter()
                .zip(&fitted.size_factors)
                .map(|(count, size)| count / size)
                .collect();
            // An outlier becomes the mean of the middle 10 of the 16 normalised counts,
            // at the sample's depth, cut to a whole number.
            let mut sorted = normed.clone();
            sorted.sort_by(f64::total_cmp);
            let middle = sorted[3..13].iter().sum::<f64>() / 10.0;
            let replaced: Vec<f64> = (0..n)
                .map(|sample| {
                    if OUTLIERS.contains(&(feature, sample)) {
                        (middle * fitted.size_factors[sample]).floor()
                    } else {
                        original[sample]
                    }
                })
                .collect();
            let test = &tests[feature];
            let mean = replaced
                .iter()
                .zip(&fitted.size_factors)
                .map(|(count, size)| count / size)
                .sum::<f64>()
                / n as f64;
            assert!(
                close(test.base_mean, mean, 1e-12),
                "feature {feature}: {test:?}"
            );

            let dispersion = fitted.dispersions[feature];
            let (fold, error, p_value) =
                exact_two_group_wald(&replaced, &fitted.size_factors, dispersion);
            assert!(
                (test.log2_fold_change - fold).abs() < 1e-6
                    && close(test.standard_error, error, 1e-6)
                    && close(test.p_value, p_value, 1e-5),
                "feature {feature}: {test:?}, expected {fold}, {error}, {p_value}"
            );

            // The dispersion is the replaced counts' too, far below the one the outlier
            // gave.
            assert!(
                dispersion < 0.2 * first.dispersions[feature],
                "feature {feature}: {dispersion} after {}",
                first.dispersions[feature]
            );
            // The mix-up would show: the original counts with the refit's dispersion give
            // another fold change, some of the opposite sign.
            let (mixed, ..) = exact_two_group_wald(original, &fitted.size_factors, dispersion);
            assert!(
                (mixed - fold).abs() > 1.0,
                "feature {feature}: {mixed}, {fold}"
            );
            wrong_signs += usize::from(mixed * fold < 0.0);
        }
        assert!(wrong_signs > 0);
    }

    #[test]
    fn linspace_and_quantile_follow_numpy() {
        let points = linspace(0.0, 0.95, 50);
        assert_eq!(points.len(), 50);
        assert_eq!(points[49], 0.95);
        let sorted = [1.0, 2.0, 4.0, 8.0];
        assert_eq!(quantile(&sorted, 0.0), 1.0);
        assert_eq!(quantile(&sorted, 0.5), 3.0);
        assert_eq!(quantile(&sorted, 1.0), 8.0);
    }

    #[test]
    fn benjamini_hochberg_follows_scipy() {
        // scipy.stats.false_discovery_control([0.01, 0.04, 0.03, 0.2])
        let adjusted = benjamini_hochberg(&[0.01, 0.04, 0.03, 0.2]);
        let expected = [
            0.04,
            0.053_333_333_333_333_33,
            0.053_333_333_333_333_33,
            0.2,
        ];
        for (cytoplex, expected) in adjusted.iter().zip(expected) {
            assert!((cytoplex - expected).abs() < 1e-15, "{adjusted:?}");
        }
    }

    #[test]
    fn lowess_matches_pydeseq2() {
        // pydeseq2.stats.lowess(x, y, 0.2) at indices 0, 7, 23 and 49.
        let x = linspace(0.0, 0.95, 50);
        let y: Vec<f64> = [
            0, 10, 20, 29, 36, 43, 49, 54, 58, 62, 65, 67, 69, 71, 72, 74, 75, 76, 78, 79, 81, 83,
            85, 87, 89, 91, 93, 95, 97, 98, 99, 100, 100, 100, 100, 99, 99, 98, 97, 96, 95, 94, 94,
            94, 94, 94, 95, 96, 97, 98,
        ]
        .iter()
        .map(|value: &i32| f64::from(*value))
        .collect();
        let fit = lowess(&x, &y, 1.0 / 5.0);
        for (index, expected) in [
            (0, 4.553_678_303_194_733),
            (7, 53.389_098_254_978_784),
            (23, 87.0),
            (49, 97.429_000_222_102_62),
        ] {
            assert!(
                (fit[index] - expected).abs() < 1e-9,
                "{index}: {}",
                fit[index]
            );
        }
    }

    #[test]
    fn singular_least_squares_takes_the_minimum_norm() {
        // [[1, 1], [1, 1]] x = [2, 2]: x = (1, 1).
        let (a, b) = least_squares_2x2([1.0, 1.0, 1.0, 1.0], [2.0, 2.0]);
        assert!(
            (a - 1.0).abs() < 1e-12 && (b - 1.0).abs() < 1e-12,
            "{a} {b}"
        );
    }
}
