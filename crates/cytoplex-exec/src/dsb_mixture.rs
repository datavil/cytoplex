//! The background of one cell (issue #61): the mean of the first of two normal
//! distributions mixed in its proteins' values, as the R package `dsb` takes it from
//! `mclust::Mclust(x, G = 2)`.
//!
//! Does: what mclust 6 does for one dimension and two components, written anew from what its
//! source does. Split the values at their median (`qclass`); from there run the EM algorithm
//! with one variance for both components (model `E`) and with one each (`V`), until the log
//! likelihood changes by at most 1e-5 of itself; keep the model of larger BIC, `E` on a tie.
//! There is no random start, so nothing to seed. Every logarithm and exponential is `libm`'s,
//! in Rust, so the number of iterations and the result do not depend on the platform.
//! Does not: fail for a cell neither model fits (mclust then gives nothing, and dsb stops):
//! it takes the first component's mean where model `E` ended (deviations.md).

/// mclust's `emControl()`: the least variance, and the change that ends the iterations.
const LEAST_VARIANCE: f64 = f64::EPSILON;
const TOLERANCE: f64 = 1e-5;
/// The square root of `f64::EPSILON`: the least weight of a component, and the difference
/// between the shares of the last two steps above which mclust updates the means once more.
const SMALL: f64 = 1.490_116_119_384_765_6e-8;
/// `ln(2 pi)`.
const LN_2_PI: f64 = 1.837_877_066_409_345;
/// The logarithm below which mclust takes a probability as 0.
const LEAST_LOG: f64 = -708.0;

/// Buffers for the values of one cell, reused for the next.
#[derive(Debug, Default)]
pub(crate) struct Mixture {
    sorted: Vec<f64>,
    /// Per value, the probability of the first component and of the second.
    start: Vec<[f64; 2]>,
    weights: Vec<[f64; 2]>,
}

/// Where the iterations of a model ended.
#[derive(Debug, Clone, Copy)]
struct Fit {
    /// `None` if the model does not fit: a variance or a component vanished.
    log_likelihood: Option<f64>,
    first_mean: f64,
}

impl Mixture {
    /// The background of a cell with these values, all finite; NaN for no values.
    pub(crate) fn background(&mut self, values: &[f64]) -> f64 {
        let Some(split) = self.split(values) else {
            // All values are the same, or next to it.
            return values.iter().sum::<f64>() / values.len() as f64;
        };
        self.start.clear();
        self.start.extend(values.iter().map(|&value| {
            if value < split {
                [1.0, 0.0]
            } else {
                [0.0, 1.0]
            }
        }));
        let equal = self.fit(values, true);
        let own = self.fit(values, false);
        // Twice the log likelihood less ln(n) for each parameter: 4 for one variance, 5 for
        // two. Only their difference decides.
        let penalty = libm::log(values.len() as f64);
        match (equal.log_likelihood, own.log_likelihood) {
            (Some(equal), Some(own_one)) if 2.0 * own_one - penalty > 2.0 * equal => own,
            (None, Some(_)) => own,
            _ => equal,
        }
        .first_mean
    }

    /// mclust's `qclass` for two groups: the value from which the second group starts. The
    /// median, if it is not also the least or the largest value; `None` if there are no two
    /// groups.
    fn split(&mut self, values: &[f64]) -> Option<f64> {
        self.sorted.clear();
        self.sorted.extend_from_slice(values);
        self.sorted.sort_unstable_by(f64::total_cmp);
        let (first, last) = (*self.sorted.first()?, *self.sorted.last()?);
        // From the median on, finer quantiles until there are three different ones: with
        // steps of half a place, the last tried, any two values have one between them.
        for n_quantiles in 3..=2 * values.len() + 1 {
            let mut quantiles: Vec<f64> = (0..n_quantiles)
                .map(|index| self.quantile(index, n_quantiles - 1))
                .collect();
            quantiles.dedup();
            if quantiles.len() < 3 {
                continue;
            }
            // Those with the smallest step to the next are dropped until three are left.
            let mut steps: Vec<(f64, usize)> = quantiles
                .windows(2)
                .enumerate()
                .map(|(index, pair)| (pair[1] - pair[0], index))
                .collect();
            steps.sort_by(|left, right| left.0.total_cmp(&right.0));
            let dropped: Vec<usize> = (steps.iter().take(quantiles.len() - 3))
                .map(|&(_, index)| index)
                .collect();
            let split = (quantiles.iter().enumerate())
                .filter(|(index, _)| !dropped.contains(index))
                .map(|(_, &quantile)| quantile)
                .nth(1);
            // The outer two become the least and the largest value.
            return split.filter(|&split| first < split && split <= last);
        }
        None
    }

    /// Quantile `index / parts` of the sorted values, as R's default (type 7).
    fn quantile(&self, index: usize, parts: usize) -> f64 {
        let place = (self.sorted.len() - 1) as f64 * (index as f64 / parts as f64);
        let low = place.floor();
        let share = place - low;
        // A place in the slice.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let low = low as usize;
        let value = self.sorted[low];
        match self.sorted.get(low + 1) {
            Some(&next) if share > 0.0 && next != value => (1.0 - share) * value + share * next,
            _ => value,
        }
    }

    /// Fit one model from the split: `equal` for one variance (mclust's `me1e`), else one
    /// for each component (`me1v`).
    fn fit(&mut self, values: &[f64], equal: bool) -> Fit {
        self.weights.clone_from(&self.start);
        let n = values.len() as f64;
        let (mut means, mut before) = ([f64::NAN; 2], f64::MAX / 2.0);
        loop {
            // The M step.
            let sums = sums(&self.weights);
            for component in 0..2 {
                if sums[component] > SMALL {
                    means[component] = mean(values, &self.weights, component, sums[component]);
                }
            }
            let ended = |log_likelihood, first_mean| Fit {
                log_likelihood,
                first_mean,
            };
            if sums[0].min(sums[1]) <= SMALL {
                return ended(None, means[0]);
            }
            let mut spread = [0.0; 2];
            for (value, weights) in values.iter().zip(&self.weights) {
                for component in 0..2 {
                    let distance = value - means[component];
                    spread[component] += weights[component] * (distance * distance);
                }
            }
            let variances = if equal {
                [(spread[0] + spread[1]) / n; 2]
            } else {
                [spread[0] / sums[0], spread[1] / sums[1]]
            };
            if variances[0].min(variances[1]) <= LEAST_VARIANCE {
                return ended(None, means[0]);
            }
            // The E step.
            let shares = [sums[0] / n, sums[1] / n];
            let logs: [f64; 2] = std::array::from_fn(|component| {
                libm::log(shares[component]) - (LN_2_PI + libm::log(variances[component])) / 2.0
            });
            let mut log_likelihood = 0.0;
            for (value, weights) in values.iter().zip(&mut self.weights) {
                let density: [f64; 2] = std::array::from_fn(|component| {
                    let distance = value - means[component];
                    logs[component] - distance * distance / variances[component] / 2.0
                });
                let most = density[0].max(density[1]);
                // The larger is 1 beside it.
                let other = density[0].min(density[1]) - most;
                let other = if other >= LEAST_LOG {
                    libm::exp(other)
                } else {
                    0.0
                };
                let total = 1.0 + other;
                log_likelihood += libm::log(total) + most;
                *weights = if density[0] >= density[1] {
                    [1.0 / total, other / total]
                } else {
                    [other / total, 1.0 / total]
                };
            }
            let change = (before - log_likelihood).abs() / (1.0 + log_likelihood.abs());
            before = log_likelihood;
            if change > TOLERANCE {
                continue;
            }
            // mclust's `summary`: once more if the last two steps differ in the shares.
            let sums = self::sums(&self.weights);
            let differ: f64 = (0..2)
                .map(|component| (shares[component] - sums[component] / n).powi(2))
                .sum();
            let first_mean = if differ > SMALL {
                mean(values, &self.weights, 0, sums[0])
            } else {
                means[0]
            };
            return ended(Some(log_likelihood), first_mean);
        }
    }
}

/// The weight of each component over the values.
fn sums(weights: &[[f64; 2]]) -> [f64; 2] {
    weights.iter().fold([0.0; 2], |sums, weights| {
        [sums[0] + weights[0], sums[1] + weights[1]]
    })
}

/// The weighted mean of `component`, whose weights add up to `sum`.
fn mean(values: &[f64], weights: &[[f64; 2]], component: usize, sum: f64) -> f64 {
    let total: f64 = (values.iter().zip(weights))
        .map(|(value, weights)| weights[component] * value)
        .sum();
    total / sum
}

#[cfg(test)]
mod tests {
    use super::*;

    fn background(values: &[f64]) -> f64 {
        Mixture::default().background(values)
    }

    #[test]
    fn it_finds_the_lower_of_two_groups_whatever_their_order_and_size() {
        // 12 values around 0 and 3 around 10; the median is within the first group.
        let mut values: Vec<f64> = (0..12).map(|index| f64::from(index) * 0.1 - 0.55).collect();
        values.extend([9.8, 10.0, 10.3]);
        assert!(background(&values).abs() < 1e-6, "{}", background(&values));
        values.reverse();
        assert!(background(&values).abs() < 1e-6);
        // 3 low and 12 high ones.
        let high: Vec<f64> = values.iter().map(|value| 10.0 - value).collect();
        let expected = (0.2 + 0.0 - 0.3) / 3.0;
        assert!((background(&high) - expected).abs() < 1e-6);
    }

    #[test]
    fn buffers_of_another_cell_change_nothing() {
        let cell: Vec<f64> = (0..40).map(|index| f64::from(index * index % 37)).collect();
        let mut used = Mixture::default();
        used.background(&[1.0, 5.0, 9.0, 2.0]);
        assert_eq!(
            used.background(&cell).to_bits(),
            background(&cell).to_bits()
        );
    }

    #[test]
    fn a_cell_no_mixture_fits_still_has_a_background() {
        assert_eq!(background(&[2.0; 5]), 2.0);
        // Two exact values: the variance of both components vanishes.
        assert_eq!(background(&[1.0, 1.0, 1.0, 4.0, 4.0]), 1.0);
        assert_eq!(background(&[1.0, 1.0, 1.0, 1.0, 4.0]), 1.0);
        assert_eq!(background(&[1.0, 4.0, 4.0, 4.0, 4.0]), 1.0);
        // Neighbouring floats: no value lies between.
        let next = 1.0 + f64::EPSILON;
        assert!((background(&[1.0, 1.0, 1.0, next]) - 1.0).abs() < 1e-15);
        assert!(background(&[]).is_nan());
    }

    #[test]
    fn quantiles_are_those_of_r() {
        // quantile(c(1, 2, 4, 8), c(0, 1/3, 1/2, 1)) is 1 2 3 8.
        let mixture = Mixture {
            sorted: vec![1.0, 2.0, 4.0, 8.0],
            ..Mixture::default()
        };
        for (index, parts, expected) in [(0, 2, 1.0), (1, 3, 2.0), (1, 2, 3.0), (2, 2, 8.0)] {
            assert_eq!(mixture.quantile(index, parts), expected);
        }
    }
}
