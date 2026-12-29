//! Tail probabilities and p-value corrections for differential expression (task 6.10).
//!
//! Does: the two-sided p-values scanpy's `rank_genes_groups` takes from scipy (the
//! normal distribution's `2 * norm.sf(|z|)` for Wilcoxon, Student's t `2 * t.sf(|t|,
//! df)` for Welch's t-test) and statsmodels' Benjamini-Hochberg correction, in `f64`
//! with full relative precision in the far tails (p-values of `1e-300` keep their
//! digits). For the negative-binomial fit of task 6.20: the digamma and trigamma
//! functions (scipy's `polygamma(0, x)` and `polygamma(1, x)`), the F distribution's
//! quantile (scipy's `f.ppf`) and the normal quartile `norm.ppf(0.75)`. For the moderated
//! variances of issue #93: the F distribution's upper tail and density, whose second degrees
//! of freedom may be infinite.
//! Does not: rank or test anything (`rank_genes.rs`, `deseq2*.rs`, `propeller.rs`).

/// `sqrt(1/2)`, cephes' `SQRTH`.
const SQRT_HALF: f64 = std::f64::consts::FRAC_1_SQRT_2;

/// cephes' `MAXLOG`: `erfc(x)` is 0 once `x^2` exceeds it.
const MAX_LOG: f64 = 7.097_827_128_933_84e2;

/// The two-sided p-value of a standard normal statistic: `2 * norm.sf(|z|)` as scipy
/// computes it (cephes' `ndtr(-|z|)`, then doubled; 0 beyond `|z|` of about 37.7,
/// where cephes' `erfc` underflows instead of going subnormal). `NaN` stays `NaN`.
pub(crate) fn normal_two_sided(z: f64) -> f64 {
    let x = -z.abs() * SQRT_HALF;
    if x * x > MAX_LOG {
        return 0.0;
    }
    let tail = if x.abs() < SQRT_HALF {
        0.5 + 0.5 * libm::erf(x)
    } else {
        0.5 * libm::erfc(x.abs())
    };
    2.0 * tail
}

/// The two-sided p-value of Student's t statistic `t` with `df` degrees of freedom:
/// `2 * t.sf(|t|, df) = I_{df / (df + t^2)}(df / 2, 1 / 2)`. `NaN` in either stays
/// `NaN`; an infinite `t` gives 0, `t = 0` gives 1.
pub(crate) fn student_two_sided(t: f64, df: f64) -> f64 {
    if t.is_nan() || df.is_nan() || df <= 0.0 {
        return f64::NAN;
    }
    if t.is_infinite() {
        return 0.0;
    }
    if t == 0.0 {
        return 1.0;
    }
    let squared = t * t;
    if df.is_infinite() {
        return normal_two_sided(t);
    }
    // x = df / (df + t^2) and 1 - x = t^2 / (df + t^2), each computed without
    // cancellation.
    let denominator = df + squared;
    let x = df / denominator;
    let one_minus_x = squared / denominator;
    regularized_incomplete_beta(0.5 * df, 0.5, x, one_minus_x).clamp(0.0, 1.0)
}

/// The regularized incomplete beta function `I_x(a, b)` for `a, b > 0`, given `x` and
/// `1 - x` separately (so a tail close to 1 keeps its digits). Lentz's continued
/// fraction (Numerical Recipes' `betacf`), on the side where it converges fast.
pub(crate) fn regularized_incomplete_beta(a: f64, b: f64, x: f64, one_minus_x: f64) -> f64 {
    if x <= 0.0 {
        return 0.0;
    }
    if one_minus_x <= 0.0 {
        return 1.0;
    }
    if x > (a + 1.0) / (a + b + 2.0) {
        return 1.0 - regularized_incomplete_beta(b, a, one_minus_x, x);
    }
    beta_ln_front(a, b, x, one_minus_x).exp() / a * beta_continued_fraction(a, b, x)
}

/// `ln(x^a (1 - x)^b / B(a, b))`, `ln x` through `ln_1p` when `x` is close to 1.
fn beta_ln_front(a: f64, b: f64, x: f64, one_minus_x: f64) -> f64 {
    let ln_x = if one_minus_x < 0.5 {
        (-one_minus_x).ln_1p()
    } else {
        x.ln()
    };
    let ln_one_minus_x = if x < 0.5 {
        (-x).ln_1p()
    } else {
        one_minus_x.ln()
    };
    let ln_beta = libm::lgamma(a) + libm::lgamma(b) - libm::lgamma(a + b);
    a * ln_x + b * ln_one_minus_x - ln_beta
}

/// The continued fraction of `I_x(a, b)` (modified Lentz).
fn beta_continued_fraction(a: f64, b: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    const EPSILON: f64 = 1e-16;
    const MAX_TERMS: u32 = 100_000;
    let clamp_tiny = |value: f64| {
        if value.abs() < TINY { TINY } else { value }
    };
    let mut c = 1.0;
    let mut d = 1.0 / clamp_tiny(1.0 - (a + b) * x / (a + 1.0));
    let mut fraction = d;
    for m in 1..=MAX_TERMS {
        let m = f64::from(m);
        let m2 = 2.0 * m;
        // Even step.
        let numerator = m * (b - m) * x / ((a + m2 - 1.0) * (a + m2));
        d = 1.0 / clamp_tiny(1.0 + numerator * d);
        c = clamp_tiny(1.0 + numerator / c);
        fraction *= d * c;
        // Odd step.
        let numerator = -(a + m) * (a + b + m) * x / ((a + m2) * (a + m2 + 1.0));
        d = 1.0 / clamp_tiny(1.0 + numerator * d);
        c = clamp_tiny(1.0 + numerator / c);
        let step = d * c;
        fraction *= step;
        if (step - 1.0).abs() < EPSILON {
            break;
        }
    }
    fraction
}

/// The standard normal's upper quartile, scipy's `norm.ppf(0.75)`.
pub(crate) const NORMAL_UPPER_QUARTILE: f64 = 0.674_489_750_196_081_7;

/// The digamma function `psi(x)` for `x > 0` (scipy's `polygamma(0, x)`): the
/// recurrence `psi(x) = psi(x + 1) - 1 / x` up to `x >= 10`, then the asymptotic
/// series. `NaN` for `x <= 0` or `NaN`.
pub(crate) fn digamma(x: f64) -> f64 {
    if x.is_nan() || x <= 0.0 {
        return f64::NAN;
    }
    if x.is_infinite() {
        return f64::INFINITY;
    }
    let mut x = x;
    let mut shift = 0.0;
    while x < 10.0 {
        shift -= 1.0 / x;
        x += 1.0;
    }
    let inverse_squared = 1.0 / (x * x);
    // Bernoulli terms B_2k / (2k x^2k), k = 1..7.
    let series = inverse_squared
        * (1.0 / 12.0
            - inverse_squared
                * (1.0 / 120.0
                    - inverse_squared
                        * (1.0 / 252.0
                            - inverse_squared
                                * (1.0 / 240.0
                                    - inverse_squared
                                        * (1.0 / 132.0
                                            - inverse_squared
                                                * (691.0 / 32_760.0 - inverse_squared / 12.0))))));
    shift + x.ln() - 0.5 / x - series
}

/// The trigamma function `psi'(x)` for `x > 0` (scipy's `polygamma(1, x)`): the
/// recurrence `psi'(x) = psi'(x + 1) + 1 / x^2` up to `x >= 10`, then the asymptotic
/// series. `NaN` for `x <= 0` or `NaN`.
pub(crate) fn trigamma(x: f64) -> f64 {
    if x.is_nan() || x <= 0.0 {
        return f64::NAN;
    }
    if x.is_infinite() {
        return 0.0;
    }
    let mut x = x;
    let mut shift = 0.0;
    while x < 10.0 {
        shift += 1.0 / (x * x);
        x += 1.0;
    }
    let inverse = 1.0 / x;
    let inverse_squared = inverse * inverse;
    // 1/x + 1/(2x^2) + sum B_2k / x^(2k+1), k = 1..7.
    let series = inverse_squared
        * inverse
        * (1.0 / 6.0
            - inverse_squared
                * (1.0 / 30.0
                    - inverse_squared
                        * (1.0 / 42.0
                            - inverse_squared
                                * (1.0 / 30.0
                                    - inverse_squared
                                        * (5.0 / 66.0
                                            - inverse_squared
                                                * (691.0 / 2730.0
                                                    - inverse_squared * 7.0 / 6.0))))));
    shift + inverse + 0.5 * inverse_squared + series
}

/// The quantile of the F distribution with `d1` and `d2` degrees of freedom at
/// `probability` (scipy's `f.ppf`), by bisection of `I_u(d1 / 2, d2 / 2)` on `u =
/// d1 x / (d1 x + d2)` to full precision; past [`MAX_DF`], that of a chi-squared variable
/// over `d1`. `NaN` unless `d1, d2 > 0` and `0 < probability < 1`.
pub(crate) fn f_quantile(probability: f64, d1: f64, d2: f64) -> f64 {
    if !(d1 > 0.0 && d2 > 0.0 && probability > 0.0 && probability < 1.0) {
        return f64::NAN;
    }
    if d2 > MAX_DF {
        let below = |x: f64| 1.0 - f_upper_tail(x, d1, d2) < probability;
        let (mut low, mut high) = (0.0, 1.0);
        while below(high) {
            low = high;
            high *= 2.0;
        }
        for _ in 0..200 {
            let middle = 0.5 * (low + high);
            if middle <= low || middle >= high {
                break;
            }
            if below(middle) {
                low = middle;
            } else {
                high = middle;
            }
        }
        return 0.5 * (low + high);
    }
    let (mut low, mut high) = (0.0_f64, 1.0_f64);
    for _ in 0..200 {
        let middle = 0.5 * (low + high);
        if middle <= low || middle >= high {
            break;
        }
        if regularized_incomplete_beta(0.5 * d1, 0.5 * d2, middle, 1.0 - middle) < probability {
            low = middle;
        } else {
            high = middle;
        }
    }
    let u = 0.5 * (low + high);
    d2 * u / (d1 * (1.0 - u))
}

/// Second degrees of freedom of an F distribution past which it is taken as its limit, a
/// chi-squared variable over `d1` (as R's `qf`): the two differ by about `1 / d2`.
const MAX_DF: f64 = 4e5;

/// The upper tail of the F distribution, scipy's `f.sf(f, d1, d2)`; `d2` may be infinite
/// (`chi2.sf(d1 * f, d1)`). `NaN` stays `NaN`; 1 for `f <= 0`.
pub(crate) fn f_upper_tail(f: f64, d1: f64, d2: f64) -> f64 {
    if f.is_nan() || d1.is_nan() || d2.is_nan() {
        return f64::NAN;
    }
    if f <= 0.0 {
        return 1.0;
    }
    if f.is_infinite() {
        return 0.0;
    }
    if d2 > MAX_DF {
        return upper_incomplete_gamma(0.5 * d1, 0.5 * d1 * f);
    }
    let denominator = d2 + d1 * f;
    regularized_incomplete_beta(0.5 * d2, 0.5 * d1, d2 / denominator, d1 * f / denominator)
        .clamp(0.0, 1.0)
}

/// `ln` of [`f_upper_tail`], also where the tail is below the smallest `f64` (up to
/// [`MAX_DF`]).
pub(crate) fn ln_f_upper_tail(f: f64, d1: f64, d2: f64) -> f64 {
    let tail = f_upper_tail(f, d1, d2);
    if tail > 0.0 || !f.is_finite() || d2 > MAX_DF {
        return tail.ln();
    }
    // So small a tail is on the side where the continued fraction converges fast.
    let (a, b, denominator) = (0.5 * d2, 0.5 * d1, d2 + d1 * f);
    let x = d2 / denominator;
    beta_ln_front(a, b, x, d1 * f / denominator) - a.ln() + beta_continued_fraction(a, b, x).ln()
}

/// The density of the F distribution at `f > 0`, scipy's `f.pdf(f, d1, d2)`; `d2` may be
/// infinite.
pub(crate) fn f_density(f: f64, d1: f64, d2: f64) -> f64 {
    let half = 0.5 * d1;
    if d2 > MAX_DF {
        let x = half * f;
        return (half * x.ln() - x - libm::lgamma(half)).exp() / f;
    }
    let ratio = d1 * f / d2;
    let ln_beta = libm::lgamma(half) + libm::lgamma(0.5 * d2) - libm::lgamma(half + 0.5 * d2);
    (half * ratio.ln() - (half + 0.5 * d2) * ratio.ln_1p() - ln_beta).exp() / f
}

/// The regularized upper incomplete gamma function `Q(a, x)` for `a, x > 0` (scipy's
/// `gammaincc`): the series of `1 - Q` below `a + 1`, Lentz's continued fraction above.
fn upper_incomplete_gamma(a: f64, x: f64) -> f64 {
    const TINY: f64 = 1e-300;
    const EPSILON: f64 = 1e-16;
    const MAX_TERMS: u32 = 100_000;
    let front = (a * x.ln() - x - libm::lgamma(a)).exp();
    if x < a + 1.0 {
        let mut term = 1.0 / a;
        let mut sum = term;
        for n in 1..=MAX_TERMS {
            term *= x / (a + f64::from(n));
            sum += term;
            if term < EPSILON * sum {
                break;
            }
        }
        return (1.0 - front * sum).clamp(0.0, 1.0);
    }
    let mut b = x + 1.0 - a;
    let mut c = 1.0 / TINY;
    let mut d = 1.0 / b;
    let mut fraction = d;
    for n in 1..=MAX_TERMS {
        let n = f64::from(n);
        let numerator = -n * (n - a);
        b += 2.0;
        let clamp_tiny = |value: f64| if value.abs() < TINY { TINY } else { value };
        d = 1.0 / clamp_tiny(numerator * d + b);
        c = clamp_tiny(b + numerator / c);
        let step = d * c;
        fraction *= step;
        if (step - 1.0).abs() < EPSILON {
            break;
        }
    }
    (front * fraction).clamp(0.0, 1.0)
}

/// Benjamini-Hochberg adjusted p-values, as statsmodels' `multipletests(pvals,
/// method="fdr_bh")` (scanpy sets `NaN` to 1 first): sorted ascending, `p / (i / n)`,
/// the running minimum from the largest down, capped at 1, in the input's order.
pub(crate) fn benjamini_hochberg(p_values: &[f64]) -> Vec<f64> {
    let n = p_values.len();
    let p_values: Vec<f64> = p_values
        .iter()
        .map(|&p| if p.is_nan() { 1.0 } else { p })
        .collect();
    let mut order: Vec<usize> = (0..n).collect();
    // Ties may come in any order: equal p-values end with equal adjusted ones.
    order.sort_by(|&left, &right| p_values[left].total_cmp(&p_values[right]));
    let mut adjusted = vec![0.0; n];
    let mut running = f64::INFINITY;
    for rank in (0..n).rev() {
        let position = order[rank];
        let ecdf = (rank + 1) as f64 / n as f64;
        running = running.min(p_values[position] / ecdf);
        adjusted[position] = running.min(1.0);
    }
    adjusted
}

/// Bonferroni adjusted p-values over `n_tests` tests: `min(p * n_tests, 1)` (scanpy
/// keeps `NaN`, here as scipy's `np.minimum`: `NaN`).
pub(crate) fn bonferroni(p_values: &[f64], n_tests: usize) -> Vec<f64> {
    p_values
        .iter()
        .map(|&p| {
            let scaled = p * n_tests as f64;
            if scaled.is_nan() {
                f64::NAN
            } else {
                scaled.min(1.0)
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(cytoplex: f64, expected: f64, relative: f64) -> bool {
        (cytoplex - expected).abs() <= relative * expected.abs()
    }

    #[test]
    fn digamma_and_trigamma_match_scipy() {
        // scipy.special.polygamma(0, x), polygamma(1, x)
        for (x, expected) in [
            (1e-3, -1_000.575_571_931_810_3),
            (0.5, -1.963_510_026_021_423_5),
            (1.0, -std::f64::consts::EULER_GAMMA),
            (3.7, 1.167_153_539_361_511_3),
            (25.0, 3.198_742_512_851_974),
            (1e8, 18.420_680_738_952_367),
        ] {
            assert!(close(digamma(x), expected, 1e-14), "{x}: {}", digamma(x));
        }
        for (x, expected) in [
            (0.5, 4.934_802_200_544_68),
            (1.0, 1.644_934_066_848_226_6),
            (1.5, 0.934_802_200_544_679_3),
            (3.7, 0.310_037_857_670_038_33),
            (25.0, 0.040_810_663_257_225_58),
            (500.0, 0.002_002_001_333_332_266),
        ] {
            assert!(close(trigamma(x), expected, 1e-14), "{x}: {}", trigamma(x));
        }
        assert!(digamma(0.0).is_nan() && trigamma(-1.0).is_nan());
    }

    #[test]
    fn f_quantiles_match_scipy() {
        // scipy.stats.f.ppf(0.99, d1, d2)
        for (d1, d2, expected) in [
            (2.0, 4.0, 17.999_999_999_999_993),
            (2.0, 10.0, 7.559_432_157_547_899),
            (3.0, 17.0, 5.184_999_917_295_22),
            (4.0, 96.0, 3.521_029_987_436_922),
            (2.0, 1.0, 4_999.499_999_999_992),
        ] {
            let cytoplex = f_quantile(0.99, d1, d2);
            assert!(close(cytoplex, expected, 1e-10), "{d1} {d2}: {cytoplex}");
        }
        assert!(f_quantile(0.99, 2.0, 0.0).is_nan());
    }

    #[test]
    fn f_tails_and_densities_match_scipy() {
        // scipy.stats.f.sf(x, d1, d2) and f.pdf; chi2.sf(d1 * x, d1) and d1 * chi2.pdf for inf
        for (x, d1, d2, tail, density) in [
            (
                2.5,
                3.0,
                7.0,
                0.143_509_456_278_939_32,
                0.094_786_198_964_366_91,
            ),
            (
                0.1,
                4.0,
                2.5,
                0.973_886_694_909_472_6,
                0.444_471_615_323_796,
            ),
            (
                40.0,
                2.0,
                30.0,
                3.435_014_252_937_534e-9,
                9.368_220_689_829_61e-10,
            ),
            (
                300.0,
                5.0,
                60.0,
                4.412_593_520_743_676e-41,
                4.234_677_116_578_406e-42,
            ),
            (
                9.0,
                2.0,
                f64::INFINITY,
                1.234_098_040_866_796_2e-4,
                1.234_098_040_866_795_3e-4,
            ),
            (
                0.2,
                5.0,
                f64::INFINITY,
                0.962_565_773_247_296_4,
                0.403_284_540_865_239,
            ),
        ] {
            let found = (f_upper_tail(x, d1, d2), f_density(x, d1, d2));
            assert!(close(found.0, tail, 1e-12), "{x} {d1} {d2}: {found:?}");
            assert!(close(found.1, density, 1e-12), "{x} {d1} {d2}: {found:?}");
        }
        assert!(close(
            f_quantile(0.05, 4.0, f64::INFINITY),
            0.177_680_755_349_330_98,
            1e-12
        ));
        assert!(close(
            f_quantile(0.9, 7.0, f64::INFINITY),
            1.716_719_517_682_932_6,
            1e-12
        ));
        assert_eq!(f_upper_tail(f64::INFINITY, 2.0, 5.0), 0.0);
        // R: pf(c(3, 1e6), 15, 500, lower.tail = FALSE, log.p = TRUE)
        assert!(close(
            ln_f_upper_tail(3.0, 15.0, 500.0),
            -8.987_010_929_919_963,
            1e-11
        ));
        assert!(close(
            ln_f_upper_tail(1e6, 15.0, 500.0),
            -2_548.794_979_958_662,
            1e-11
        ));
        assert!(f_upper_tail(f64::NAN, 2.0, 5.0).is_nan());
    }

    #[test]
    fn normal_tails_match_scipy() {
        // scipy.stats.norm.sf(z) * 2
        for (z, expected) in [
            (0.0, 1.0),
            (0.5, 0.617_075_077_451_973_8),
            (1.96, 0.049_995_790_296_440_87),
            (-3.0, 0.002_699_796_063_260_186),
            (11.965_752, 5.370_877_888_990_152e-33),
            (37.5, 9.210_706_019_163_912e-308),
            (37.74, 0.0),
        ] {
            let cytoplex = normal_two_sided(z);
            assert!(
                close(cytoplex, expected, 1e-8) || cytoplex == expected,
                "{z}: {cytoplex} vs {expected}"
            );
        }
        assert!(normal_two_sided(f64::NAN).is_nan());
    }

    #[test]
    fn student_tails_match_scipy() {
        // 2 * scipy.stats.t.sf(abs(t), df)
        for (t, df, expected) in [
            (0.0, 10.0, 1.0),
            (1.0, 1.0, 0.500_000_000_000_000_1),
            (2.0, 5.0, 0.101_939_478_829_858_32),
            (-2.5, 3.7, 0.071_822_022_911_826_78),
            (14.917_345, 180.3, 2.672_121_395_767_047_8e-33),
            (0.01, 1e6, 0.992_021_289_365_547_6),
            (40.0, 2000.0, 1.427_861_853_356_283e-257),
        ] {
            let cytoplex = student_two_sided(t, df);
            assert!(
                close(cytoplex, expected, 1e-9),
                "{t} {df}: {cytoplex} vs {expected}"
            );
        }
        assert!(student_two_sided(f64::NAN, 3.0).is_nan());
        assert_eq!(student_two_sided(f64::INFINITY, 3.0), 0.0);
    }

    #[test]
    fn benjamini_hochberg_matches_statsmodels() {
        // statsmodels.stats.multitest.multipletests(p, method="fdr_bh")[1]
        let p = [0.01, 0.04, 0.03, 0.04, 0.5, f64::NAN];
        let expected = [0.06, 0.06, 0.06, 0.06, 0.6, 1.0];
        let adjusted = benjamini_hochberg(&p);
        for (cytoplex, expected) in adjusted.iter().zip(expected) {
            assert!(close(*cytoplex, expected, 1e-15), "{adjusted:?}");
        }
        assert_eq!(bonferroni(&[0.01, 0.5], 4), vec![0.04, 1.0]);
    }
}
