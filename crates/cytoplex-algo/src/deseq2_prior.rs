//! The variance of DESeq2's dispersion prior with 1 to 3 residual degrees of freedom
//! (issue #65), as `estimateDispersionsPriorVar` of R's DESeq2 1.54.2 (`R/core.R`).
//!
//! Does: with so few degrees of freedom the log dispersions scatter far from normally, and
//! their median absolute deviation says little about the prior. DESeq2 instead compares
//! the histogram of the log residuals with simulated ones, `ln(chi-squared / df)` plus
//! normal noise, for 200 variances of the noise from 0 to 8; smooths the Kullback-Leibler
//! divergences with a loess; and takes the variance where the curve is lowest, at least
//! 0.25. Its simulation starts from a fixed seed and does not use the data, so the 600
//! histograms it can draw are constants: `deseq2_prior_histograms.txt`, written by
//! `scripts/deseq2_prior_histograms.R`. Nothing is drawn here (R11).
//! Does not: handle 4 or more degrees of freedom (`deseq2_dispersions::prior`).

use cytoplex_exec::loess_at;

/// The most residual degrees of freedom this estimate is for.
pub(crate) const FEW_DEGREES: usize = 3;

/// The simulated histograms, one a line: degrees of freedom, index of the variance, first
/// bin, counts from that bin on.
const HISTOGRAMS: &str = include_str!("deseq2_prior_histograms.txt");
/// Variances tried, from 0 to [`LARGEST_VARIANCE`].
const N_VARIANCES: usize = 200;
const LARGEST_VARIANCE: f64 = 8.0;
/// Points of the smoothed curve its minimum is taken from.
const N_FINE: usize = 1000;
/// Bins of width 0.5 from -10 to 10.
const N_BINS: usize = 40;
const BIN_WIDTH: f64 = 0.5;
const LIMIT: f64 = 10.0;

/// The prior's variance from the log `residuals` (gene-wise dispersion over trend) of a
/// design with `degrees` residual degrees of freedom, 1 to [`FEW_DEGREES`]; 0.25 when no
/// residual lies between -10 and 10.
pub(crate) fn matched_variance(residuals: &[f64], degrees: usize) -> f64 {
    let observed = histogram(residuals);
    if observed.iter().all(|count| *count == 0.0) {
        return 0.25;
    }
    let observed = density(&observed);
    let divergences: Vec<f64> = HISTOGRAMS
        .lines()
        .filter_map(|line| {
            let mut numbers = line
                .split(' ')
                .filter_map(|word| word.parse::<usize>().ok());
            if numbers.next() != Some(degrees) {
                return None;
            }
            let first = numbers.nth(1)?;
            let mut counts = [0.0; N_BINS];
            for (bin, count) in counts.iter_mut().skip(first).zip(numbers) {
                *bin = count as f64;
            }
            Some(divergence(&observed, &density(&counts)))
        })
        .collect();
    let grid = variances(N_VARIANCES);
    let fine = variances(N_FINE);
    let smoothed = loess_at(&grid, &divergences, 0.2, &fine);
    // R's `which.min`: the first of ties, a NaN never.
    let lowest =
        fine.iter()
            .zip(&smoothed)
            .fold((0.0, f64::INFINITY), |best, (variance, value)| {
                if *value < best.1 {
                    (*variance, *value)
                } else {
                    best
                }
            });
    lowest.0.max(0.25)
}

/// R's `seq(0, 8, length.out = n)`.
fn variances(n: usize) -> Vec<f64> {
    let step = LARGEST_VARIANCE / (n - 1) as f64;
    (0..n).map(|index| index as f64 * step).collect()
}

/// The counts of R's `hist` over the values strictly between -10 and 10: bins closed on
/// the right, their breaks moved up by `hist`'s 1e-7 of a bin width.
fn histogram(values: &[f64]) -> [f64; N_BINS] {
    let mut counts = [0.0; N_BINS];
    for value in values {
        if *value > -LIMIT && *value < LIMIT {
            let position = (value - 1e-7 * BIN_WIDTH + LIMIT) / BIN_WIDTH;
            counts[(position.ceil() as usize).clamp(1, N_BINS) - 1] += 1.0;
        }
    }
    counts
}

fn density(counts: &[f64; N_BINS]) -> [f64; N_BINS] {
    let total: f64 = counts.iter().sum();
    counts.map(|count| count / (total * BIN_WIDTH))
}

/// DESeq2's Kullback-Leibler divergence of two densities, the smallest density above 0 of
/// either added to both.
fn divergence(observed: &[f64; N_BINS], simulated: &[f64; N_BINS]) -> f64 {
    let small = observed
        .iter()
        .chain(simulated)
        .copied()
        .filter(|density| *density > 0.0)
        .fold(f64::INFINITY, f64::min);
    observed
        .iter()
        .zip(simulated)
        .map(|(observed, simulated)| {
            observed * ((observed + small).ln() - (simulated + small).ln())
        })
        .sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// DESeq2 1.54.2's `estimateDispersionsPriorVar`, its source run unchanged in base R
    /// 4.5.2 on these residuals (Bioconductor itself was not installed). Each value is a
    /// point of the grid of 1000, so an equal minimum is an equal number.
    #[test]
    fn the_variance_is_the_one_deseq2_finds() {
        let residuals = |scale: f64| -> Vec<f64> {
            (0..500)
                .map(|i| scale * (-(1.0 - (f64::from(i) + 0.5) / 500.0).ln()).ln())
                .collect()
        };
        for (scale, degrees, expected) in [
            (1.3, 1, 0.25),
            (1.3, 2, 0.568_568_568_568_568_5),
            (1.3, 3, 1.049_049_049_049_049),
            (1.8, 1, 0.776_776_776_776_776_8),
            (1.8, 2, 2.442_442_442_442_442_5),
            (1.8, 3, 3.723_723_723_723_723_7),
        ] {
            let variance = matched_variance(&residuals(scale), degrees);
            assert!(
                (variance - expected).abs() < 1e-12,
                "{scale}, {degrees}: {variance}"
            );
        }
        assert_eq!(matched_variance(&[], 2), 0.25);
    }

    /// As above, for variances at both ends of the grid (0.25 and 8), few residuals,
    /// residuals on the bins' breaks and some that no bin holds.
    #[test]
    fn awkward_residuals_give_deseq2s_variance() {
        let spread = |scale: f64| -> Vec<f64> {
            (0..500)
                .map(|i| scale * (-(1.0 - (f64::from(i) + 0.5) / 500.0).ln()).ln())
                .collect()
        };
        let mut beyond = spread(1.3);
        beyond.extend([-15.0, -10.0, 10.0, 12.0]);
        let breaks: Vec<f64> = (-19..=19).map(|i| f64::from(i) / 2.0).collect();
        for (name, residuals, expected) in [
            ("narrow", spread(0.4), [0.25; 3]),
            ("wide", spread(3.0), [4.804_804_804_804_805, 8.0, 8.0]),
            ("one", vec![0.3], [0.25; 3]),
            (
                "two",
                vec![-1.0, 2.0],
                [
                    1.489_489_489_489_489_4,
                    1.793_793_793_793_793_7,
                    2.210_210_210_210_21,
                ],
            ),
            (
                "beyond",
                beyond,
                [0.25, 0.568_568_568_568_568_5, 1.049_049_049_049_049],
            ),
            ("breaks", breaks, [8.0; 3]),
            ("high", vec![9.7; 20], [8.0; 3]),
            ("low", vec![-9.7; 20], [8.0; 3]),
        ] {
            for (degrees, expected) in (1..).zip(expected) {
                let variance = matched_variance(&residuals, degrees);
                assert!(
                    (variance - expected).abs() < 1e-12,
                    "{name}, {degrees}: {variance}"
                );
            }
        }
    }

    #[test]
    fn every_histogram_is_read() {
        for degrees in 1..=FEW_DEGREES {
            let mut lines = 0;
            for line in HISTOGRAMS.lines() {
                let numbers: Vec<usize> = line.split(' ').filter_map(|w| w.parse().ok()).collect();
                if numbers[0] == degrees {
                    assert_eq!(numbers[1], lines);
                    assert!(numbers[2] + numbers.len() - 3 <= N_BINS);
                    let total: usize = numbers[3..].iter().sum();
                    // Of 10,000 draws; the few beyond -10 and 10 are left out.
                    assert!((9_800..=10_000).contains(&total), "{line}");
                    lines += 1;
                }
            }
            assert_eq!(lines, N_VARIANCES);
        }
    }

    #[test]
    fn histogram_bins_are_closed_on_the_right() {
        let counts = histogram(&[-10.0, -9.9, 0.0, 0.5, 0.500_000_01, 0.6, 9.9, 10.0]);
        assert_eq!(counts.iter().sum::<f64>(), 6.0);
        // 0.5 and what lies within hist's fuzz of it belong to (0, 0.5].
        assert_eq!((counts[19], counts[20], counts[21]), (1.0, 2.0, 1.0));
        assert_eq!((counts[0], counts[39]), (1.0, 1.0));
    }
}
