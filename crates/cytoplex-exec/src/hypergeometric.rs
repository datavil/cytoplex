//! How many marked items a draw without replacement holds (issue #86), and how likely it is
//! to hold that many (issue #92).
//!
//! Does: draw from the hypergeometric distribution. Few items are drawn one by one in
//! integers; many by the ratio-of-uniforms rejection NumPy uses (Stadlober's HRUA, 1989),
//! whose cost does not grow with the numbers.
//! Does not: give the draws of NumPy, whose random stream is another one.

use std::sync::LazyLock;

use crate::ambient_rna::hypergeometric_at_least;
use crate::umap_spectral::Draws;

/// The most items drawn one by one.
const FEW: u64 = 32;
/// `2 sqrt(2 / e)` and `3 - 2 sqrt(3 / e)`, HRUA's hat.
const HAT_SCALE: f64 = 1.715_527_769_921_413_5;
const HAT_SHIFT: f64 = 0.898_916_162_058_898_8;

/// `ln(n!)` below its length, summed.
static LOG_FACTORIALS: LazyLock<Vec<f64>> = LazyLock::new(|| {
    let mut sum = 0.0;
    std::iter::once(0.0)
        .chain((1..256).map(|n| {
            sum += f64::from(n).ln();
            sum
        }))
        .collect()
});

/// `ln(n!)`, by Stirling's series beyond the table.
fn log_factorial(n: u64) -> f64 {
    if let Some(value) = usize::try_from(n).ok().and_then(|n| LOG_FACTORIALS.get(n)) {
        return *value;
    }
    let n = n as f64;
    let half_log_tau = 0.5 * std::f64::consts::TAU.ln();
    (n + 0.5) * n.ln() - n + half_log_tau + (1.0 / 12.0 - 1.0 / (360.0 * n * n)) / n
}

/// `P(X >= found)` when `drawn` items are taken without replacement from `all`, of which
/// `marked` are marked: the p-value of the one-sided Fisher's exact test. `marked` and
/// `drawn` must be at most `all`.
pub fn hypergeometric_tail(found: u64, marked: u64, all: u64, drawn: u64) -> f64 {
    if found > marked.min(drawn) {
        return 0.0;
    }
    if found <= (marked + drawn).saturating_sub(all) {
        return 1.0;
    }
    if u128::from(found) * u128::from(all) > u128::from(marked) * u128::from(drawn) {
        return hypergeometric_at_least(found as f64, marked as f64, all as f64, drawn as f64);
    }
    // No more than expected: the unmarked items drawn are more than expected in the rest.
    let fewer = hypergeometric_at_least(
        (drawn - found + 1) as f64,
        (all - marked) as f64,
        all as f64,
        drawn as f64,
    );
    (1.0 - fewer).max(0.0)
}

/// How many of `drawn` items taken without replacement from `marked + others` are marked.
/// `drawn` must be at most `marked + others`.
pub(crate) fn hypergeometric(draws: &mut Draws, marked: u64, others: u64, drawn: u64) -> u64 {
    let all = marked + others;
    let left = all.saturating_sub(drawn);
    // One by one over whichever of the four is the fewest.
    match marked.min(others).min(drawn).min(left) {
        few if few > FEW => by_rejection(draws, marked, others, drawn),
        few if few == marked => one_by_one(draws, drawn, all, marked),
        few if few == drawn => one_by_one(draws, marked, all, drawn),
        few if few == others => drawn - one_by_one(draws, drawn, all, others),
        _ => marked - one_by_one(draws, marked, all, left),
    }
}

/// The marked among `times` items taken one by one from `all`, of which `marked` are.
fn one_by_one(draws: &mut Draws, mut marked: u64, all: u64, times: u64) -> u64 {
    let mut hits = 0;
    for taken in 0..times {
        if draws.below_u64(all - taken) < marked {
            marked -= 1;
            hits += 1;
        }
    }
    hits
}

/// HRUA: draw the rarer kind in the smaller of the sample and the rest, then undo both.
fn by_rejection(draws: &mut Draws, marked: u64, others: u64, drawn: u64) -> u64 {
    let all = marked + others;
    let sample = drawn.min(all - drawn);
    let (rare, common) = (marked.min(others), marked.max(others));
    let share = rare as f64 / all as f64;
    let centre = sample as f64 * share + 0.5;
    let spread = ((all - sample) as f64 * sample as f64 * share * (common as f64 / all as f64)
        / (all - 1) as f64
        + 0.5)
        .sqrt();
    let width = HAT_SCALE * spread + HAT_SHIFT;
    let log_terms = |hits: u64| {
        log_factorial(hits)
            + log_factorial(rare - hits)
            + log_factorial(sample - hits)
            + log_factorial(common - sample + hits)
    };
    // At most `sample`, itself a u64.
    #[allow(clippy::cast_possible_truncation)]
    let mode = (u128::from(sample + 1) * u128::from(rare + 1) / (u128::from(all) + 2)) as u64;
    let peak = log_terms(mode);
    let end = ((sample.min(rare) + 1) as f64).min((centre + 16.0 * spread).floor());
    let hits = loop {
        let height = 1.0 - draws.uniform();
        let place = centre + width * (draws.uniform() - 0.5) / height;
        if !(0.0..end).contains(&place) {
            continue;
        }
        // At least 0 and below `end`.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let hits = place as u64;
        let log_ratio = peak - log_terms(hits);
        if height * (4.0 - height) - 3.0 <= log_ratio {
            break hits;
        }
        if height * (height - log_ratio) >= 1.0 {
            continue;
        }
        if 2.0 * height.ln() <= log_ratio {
            break hits;
        }
    };
    let hits = if marked > others { sample - hits } else { hits };
    if sample < drawn { marked - hits } else { hits }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `ln` of the probability of `hits`.
    fn log_probability(marked: u64, others: u64, drawn: u64, hits: u64) -> f64 {
        let choose = |n, k| log_factorial(n) - log_factorial(k) - log_factorial(n - k);
        choose(marked, hits) + choose(others, drawn - hits) - choose(marked + others, drawn)
    }

    #[test]
    fn tails_add_up_to_the_exact_probabilities() {
        for (marked, all, drawn) in [
            (5, 65, 20),
            (40, 60, 35),
            (7, 7, 3),
            (4, 9, 0),
            (30, 900, 90),
        ] {
            let low = u64::saturating_sub(marked + drawn, all);
            let high = marked.min(drawn);
            for found in 0..=high + 1 {
                let expected: f64 = (found.max(low)..=high)
                    .map(|hits| log_probability(marked, all - marked, drawn, hits).exp())
                    .sum();
                let tail = hypergeometric_tail(found, marked, all, drawn);
                let slack = 1e-11 * expected;
                assert!(
                    (tail - expected).abs() <= slack,
                    "{found}: {tail} {expected}"
                );
            }
        }
    }

    #[test]
    fn draws_follow_the_exact_probabilities() {
        // The one-by-one cases for each of the four, then rejection with every symmetry.
        for (case, (marked, others, drawn)) in [
            (5, 60, 20),
            (60, 5, 20),
            (50, 60, 7),
            (50, 60, 104),
            (100, 300, 80),
            (300, 100, 80),
            (100, 300, 320),
            (300, 100, 320),
            (5_000, 90_000, 40_000),
        ]
        .into_iter()
        .enumerate()
        {
            const TIMES: u32 = 40_000;
            let mut draws = Draws::new(1, case as u64);
            let mut counts = std::collections::BTreeMap::new();
            for _ in 0..TIMES {
                *counts
                    .entry(hypergeometric(&mut draws, marked, others, drawn))
                    .or_insert(0_u32) += 1;
            }
            let (low, high) = (drawn.saturating_sub(others), marked.min(drawn));
            // Pearson's chi-square over the values expected at least 10 times.
            let (mut chi, mut bins) = (0.0, 0.0);
            for hits in low..=high {
                let expected =
                    f64::from(TIMES) * log_probability(marked, others, drawn, hits).exp();
                let count = f64::from(counts.remove(&hits).unwrap_or(0));
                if expected >= 10.0 {
                    chi += (count - expected).powi(2) / expected;
                    bins += 1.0;
                }
            }
            assert!(counts.is_empty(), "impossible values {counts:?}");
            // Five standard deviations above the mean of the chi-square distribution.
            assert!(
                chi < bins + 5.0 * (2.0_f64 * bins).sqrt(),
                "{marked} {others} {drawn}: {chi} over {bins} values"
            );
        }
    }

    #[test]
    fn certain_draws_are_certain() {
        let mut draws = Draws::new(0, 0);
        for (marked, others, drawn, hits) in [
            (0, 9, 4, 0),
            (9, 0, 4, 4),
            (3, 9, 0, 0),
            (3, 9, 12, 3),
            (0, 0, 0, 0),
            (1 << 40, 0, 1 << 39, 1 << 39),
        ] {
            assert_eq!(hypergeometric(&mut draws, marked, others, drawn), hits);
        }
    }

    #[test]
    fn log_factorials_agree_where_the_table_ends() {
        let last = LOG_FACTORIALS.len() as u64 - 1;
        let step = log_factorial(last + 1) - log_factorial(last);
        assert!((step - ((last + 1) as f64).ln()).abs() < 1e-9);
    }
}
