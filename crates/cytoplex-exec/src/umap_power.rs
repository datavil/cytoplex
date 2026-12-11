//! `x^b` for the UMAP SGD (tasks 6.15 and 12.6): cytoplex's own power of an `f32` input,
//! faster than libm's `pow` and with the same bits on every platform (R11).
//!
//! The SGD raises a squared distance, an `f32`, to its curve's `b` and `b - 1`, both fixed
//! for the run, about 480 million times at 50k cells, each on the loop's dependent chain.
//! Writing `x = 2^e m` with `m` in `[1, 2)` and `m = ĉ (1 + r)` for the centre `ĉ` of
//! one of 256 mantissa buckets:
//!
//! `x^b = 2^(b e) · ĉ^b · (1 + r)^b`,
//!
//! where `2^(b e)` comes from a table over the exponents of the `f32` values (subnormals
//! included), `ĉ^b` from a table over the buckets, and `(1 + r)^b` from its binomial
//! series to `r^6` (`|r| < 2^-9`, so the next term is below `2^-60`). The tables are built
//! once per layout in double-double arithmetic from IEEE basic operations and `mul_add`
//! only, never libm, so they and the result have the same bits on every platform. The
//! result is within about 3 ulp of the exact power (libm's `pow` is within 1).
//!
//! Does not: inputs other than `f32` values, or a `b` whose powers overflow `f64` inside
//! the tables (UMAP's `b` is about 0.5 to 2; an overflowing table entry gives `inf`, as
//! `pow` would give for the power itself).

/// Exponents of the positive `f32` values as `f64`: `2^-149` (the least subnormal) to
/// `2^127`.
const LEAST_EXPONENT: i64 = -149;
const EXPONENTS: usize = (127 - LEAST_EXPONENT + 1) as usize;
/// Mantissa buckets: the top 8 bits of the `f64` mantissa.
const BUCKETS: usize = 256;
/// The `f64` mantissa field.
const MANTISSA_BITS: u64 = 0x000F_FFFF_FFFF_FFFF;
/// `1.0`'s bits.
const ONE_BITS: u64 = 0x3FF0_0000_0000_0000;

/// `x = 2^e ĉ (1 + r)`: the exponent table's index, the bucket and `r`.
struct Split {
    exponent: usize,
    bucket: usize,
    r: f64,
}

/// `x` split for the tables, or `None` for 0, infinities and NaN.
#[inline(always)]
fn split(x: f32, inverse_centres: &[f64; BUCKETS]) -> Option<Split> {
    if !(x > 0.0 && x.is_finite()) {
        return None;
    }
    // Every `f32`, subnormals included, is a normal `f64`.
    let bits = f64::from(x).to_bits();
    let exponent = (bits >> 52) as i64 - 1023;
    let bucket = ((bits >> 44) & 0xFF) as usize;
    let mantissa = f64::from_bits((bits & MANTISSA_BITS) | ONE_BITS);
    Some(Split {
        exponent: (exponent - LEAST_EXPONENT) as usize,
        bucket,
        r: mantissa.mul_add(inverse_centres[bucket], -1.0),
    })
}

/// `x^b` for every positive finite `f32` `x`, `b` fixed (see the module docs).
#[derive(Debug, Clone)]
pub(crate) struct Power {
    b: f64,
    exponent: Box<[f64; EXPONENTS]>,
    bucket: Box<[f64; BUCKETS]>,
    /// The binomial coefficients `C(b, n)` for `n` = 1 to 6.
    series: [f64; 6],
}

impl Power {
    /// The tables of `x^b`, the buckets' centres given by `inverse_centres`.
    fn new(b: f64, inverse_centres: &[f64; BUCKETS]) -> Self {
        let mut exponent = Box::new([0.0; EXPONENTS]);
        for (index, value) in exponent.iter_mut().enumerate() {
            // 2^(b e) = exp(b e ln 2), with b e exact as a double-double.
            let e = (index as i64 + LEAST_EXPONENT) as f64;
            let product = Double::product(b, e);
            *value = product.mul(LN_2).exp().to_f64();
        }
        let mut bucket = Box::new([0.0; BUCKETS]);
        for (value, &inverse) in bucket.iter_mut().zip(inverse_centres) {
            // ĉ = 1 / inverse exactly, so ĉ^b = exp(-b ln(inverse)).
            *value = Double::from(inverse).ln().scale(-b).exp().to_f64();
        }
        let mut series = [0.0; 6];
        let mut coefficient = 1.0;
        for (n, value) in series.iter_mut().enumerate() {
            coefficient *= (b - n as f64) / (n as f64 + 1.0);
            *value = coefficient;
        }
        Self {
            b,
            exponent,
            bucket,
            series,
        }
    }

    /// `x^b` from a split `x`.
    #[inline(always)]
    fn of_split(&self, split: &Split) -> f64 {
        let r = split.r;
        let r2 = r * r;
        let [c1, c2, c3, c4, c5, c6] = self.series;
        // Estrin's scheme: C(b, 1) + C(b, 2) r + ... + C(b, 6) r^5, then 1 + r (that).
        let high = r2.mul_add(c6.mul_add(r, c5), c4.mul_add(r, c3));
        let tail = r2.mul_add(high, c2.mul_add(r, c1));
        let series = tail.mul_add(r, 1.0);
        self.exponent[split.exponent] * self.bucket[split.bucket] * series
    }

    /// IEEE `pow`'s value at 0, infinities and NaN (the inputs `split` refuses).
    fn special(&self, x: f32) -> f64 {
        f64::from(x).powf(self.b)
    }
}

/// The two powers of the UMAP SGD, `x^(b - 1)` and `x^b`, from one split of `x`.
#[derive(Debug, Clone)]
pub(crate) struct Powers {
    inverse_centres: Box<[f64; BUCKETS]>,
    below: Power,
    power: Power,
}

impl Powers {
    /// The tables of `x^(b - 1)` and `x^b`.
    pub(crate) fn new(b: f64) -> Self {
        let mut inverse_centres = Box::new([0.0; BUCKETS]);
        for (bucket, value) in inverse_centres.iter_mut().enumerate() {
            *value = 1.0 / (1.0 + (bucket as f64 + 0.5) / BUCKETS as f64);
        }
        let below = Power::new(b - 1.0, &inverse_centres);
        let power = Power::new(b, &inverse_centres);
        Self {
            inverse_centres,
            below,
            power,
        }
    }

    /// `x^b`.
    #[inline(always)]
    pub(crate) fn power(&self, x: f32) -> f64 {
        match split(x, &self.inverse_centres) {
            Some(split) => self.power.of_split(&split),
            None => self.power.special(x),
        }
    }

    /// `(x^(b - 1), x^b)`.
    #[inline(always)]
    pub(crate) fn both(&self, x: f32) -> (f64, f64) {
        match split(x, &self.inverse_centres) {
            Some(split) => (self.below.of_split(&split), self.power.of_split(&split)),
            None => (self.below.special(x), self.power.special(x)),
        }
    }
}

/// `ln 2` as a double-double.
const LN_2: Double = Double {
    hi: std::f64::consts::LN_2,
    lo: 2.319_046_813_846_299_6e-17,
};

/// A double-double: `hi + lo` with `|lo| <= ulp(hi) / 2`, about 106 bits. Built from IEEE
/// operations and `mul_add` (a correctly rounded fused multiply-add on every platform).
#[derive(Debug, Clone, Copy, PartialEq)]
struct Double {
    hi: f64,
    lo: f64,
}

impl From<f64> for Double {
    fn from(value: f64) -> Self {
        Self { hi: value, lo: 0.0 }
    }
}

impl Double {
    /// `a + b` exactly.
    fn sum(a: f64, b: f64) -> Self {
        let hi = a + b;
        let v = hi - a;
        let lo = (a - (hi - v)) + (b - v);
        Self { hi, lo }
    }

    /// `a + b` exactly, `|a| >= |b|`.
    fn quick_sum(a: f64, b: f64) -> Self {
        let hi = a + b;
        Self {
            hi,
            lo: b - (hi - a),
        }
    }

    /// `a b` exactly.
    fn product(a: f64, b: f64) -> Self {
        let hi = a * b;
        Self {
            hi,
            lo: a.mul_add(b, -hi),
        }
    }

    fn add(self, other: Self) -> Self {
        let s = Self::sum(self.hi, other.hi);
        let t = Self::sum(self.lo, other.lo);
        let u = Self::quick_sum(s.hi, s.lo + t.hi);
        Self::quick_sum(u.hi, u.lo + t.lo)
    }

    fn mul(self, other: Self) -> Self {
        let p = Self::product(self.hi, other.hi);
        Self::quick_sum(p.hi, p.lo + (self.hi * other.lo + self.lo * other.hi))
    }

    fn scale(self, factor: f64) -> Self {
        let p = Self::product(self.hi, factor);
        Self::quick_sum(p.hi, p.lo + self.lo * factor)
    }

    fn div(self, other: Self) -> Self {
        let q1 = self.hi / other.hi;
        let r = self.add(other.scale(-q1));
        let q2 = r.hi / other.hi;
        let r = r.add(other.scale(-q2));
        let q3 = r.hi / other.hi;
        Self::quick_sum(q1, q2).add(Self::from(q3))
    }

    fn to_f64(self) -> f64 {
        self.hi + self.lo
    }

    /// `ln(self)` for a positive normal `hi`: `k ln 2 + 2 atanh((y - 1) / (y + 1))` with
    /// `y` in `[sqrt(1/2), sqrt(2))`.
    fn ln(self) -> Self {
        let bits = self.hi.to_bits();
        let mut k = (bits >> 52) as i64 - 1023;
        let mut y = Self {
            hi: f64::from_bits((bits & MANTISSA_BITS) | ONE_BITS),
            lo: self.lo * f64::from_bits(((1023 - k) as u64) << 52),
        };
        if y.hi > std::f64::consts::SQRT_2 {
            y = y.scale(0.5);
            k += 1;
        }
        let s = y.add(Self::from(-1.0)).div(y.add(Self::from(1.0)));
        let s2 = s.mul(s);
        let mut term = s;
        let mut total = s;
        for n in 1..60 {
            term = term.mul(s2);
            let addend = term.div(Self::from((2 * n + 1) as f64));
            if addend.hi.abs() <= 1e-34 * total.hi.abs() {
                break;
            }
            total = total.add(addend);
        }
        total.scale(2.0).add(LN_2.scale(k as f64))
    }

    /// `exp(self)`: `2^k exp(r)` with `r = self - k ln 2`, `|r| <= ln(2) / 2`, by Taylor
    /// series. Saturates to 0 and `inf` far outside `f64`'s range.
    fn exp(self) -> Self {
        if self.hi > 1000.0 {
            return Self::from(f64::INFINITY);
        }
        if self.hi < -1000.0 {
            return Self::from(0.0);
        }
        let k = (self.hi / std::f64::consts::LN_2).round();
        let r = self.add(LN_2.scale(-k));
        let mut term = Self::from(1.0);
        let mut total = Self::from(1.0);
        for n in 1..40 {
            term = term.mul(r).div(Self::from(n as f64));
            total = total.add(term);
            if term.hi.abs() < 1e-40 {
                break;
            }
        }
        // 2^k in two exact steps, so k beyond f64's normal exponents still scales.
        let half = (k / 2.0).floor();
        let rest = k - half;
        total.scale(two_to(half as i64)).scale(two_to(rest as i64))
    }
}

/// `2^k` for `k` in `[-1022, 1023]`.
fn two_to(k: i64) -> f64 {
    f64::from_bits(((k + 1023) as u64) << 52)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// UMAP's `b` at its defaults (`min_dist` 0.5), at `min_dist` 0.1 and others.
    const BS: [f64; 5] = [
        1.334_166_992_130_317_2,
        0.895_060_878_168_034_7,
        0.790_494_973_590_513_9,
        1.929_240_435_347_153,
        0.5,
    ];

    fn ulps(a: f64, b: f64) -> f64 {
        ((a - b) / b).abs() / f64::EPSILON
    }

    /// Positive finite `f32` values across their whole range, subnormals included.
    fn sweep() -> impl Iterator<Item = f32> {
        (1_u32..0x7F80_0000).step_by(4_093).map(f32::from_bits)
    }

    #[test]
    fn powers_are_within_three_ulp_of_libm() {
        for b in BS {
            let powers = Powers::new(b);
            let mut worst = (0.0_f64, 0.0_f32);
            for x in sweep() {
                let (below, power) = powers.both(x);
                for (value, exponent) in [(below, b - 1.0), (power, b)] {
                    let reference = f64::from(x).powf(exponent);
                    if reference == 0.0 || !reference.is_finite() {
                        continue;
                    }
                    let error = ulps(value, reference);
                    if error > worst.0 {
                        worst = (error, x);
                    }
                }
                assert_eq!(powers.power(x).to_bits(), power.to_bits());
            }
            // libm is within 1 ulp; the kernel measured 2.2 (task 12.6).
            assert!(worst.0 <= 3.0, "b {b}: {} ulp at {}", worst.0, worst.1);
        }
    }

    #[test]
    fn tables_are_correctly_rounded_where_exact() {
        // 2^(b e) for b = 0.5 and even e is an exact power of two; b = 1 gives ĉ.
        let powers = Powers::new(0.5);
        for e in (-148_i64..=126).step_by(2) {
            let index = (e - LEAST_EXPONENT) as usize;
            assert_eq!(powers.power.exponent[index], two_to(e / 2), "e {e}");
        }
        let powers = Powers::new(2.0);
        for (bucket, &inverse) in powers.inverse_centres.iter().enumerate() {
            // ĉ^1 is 1 / inverse correctly rounded.
            let centre = Double::from(1.0).div(Double::from(inverse)).to_f64();
            assert_eq!(powers.below.bucket[bucket], centre, "bucket {bucket}");
        }
        let one = Double::from(1.0);
        assert_eq!(one.ln().to_f64(), 0.0);
        assert_eq!(one.exp().to_f64(), std::f64::consts::E);
        assert_eq!(Double::from(2.0).ln().to_f64(), std::f64::consts::LN_2);
        assert_eq!(Double::from(10.0).ln().to_f64(), std::f64::consts::LN_10);
    }

    #[test]
    fn special_inputs_follow_pow() {
        let powers = Powers::new(BS[1]);
        for x in [0.0_f32, f32::INFINITY, f32::NAN] {
            let (below, power) = powers.both(x);
            let expected = (f64::from(x).powf(BS[1] - 1.0), f64::from(x).powf(BS[1]));
            assert_eq!(below.to_bits(), expected.0.to_bits(), "{x}");
            assert_eq!(power.to_bits(), expected.1.to_bits(), "{x}");
        }
        assert_eq!(powers.power(1.0), 1.0);
    }

    #[test]
    fn same_bits_on_every_platform() {
        // A digest of the kernel over the sweep, recorded on aarch64 macOS (task 12.6).
        // Any platform that computes another bit fails here (R11).
        let mut digest = 0_u64;
        for b in BS {
            let powers = Powers::new(b);
            for x in sweep() {
                let (below, power) = powers.both(x);
                digest = digest.rotate_left(5) ^ below.to_bits();
                digest = digest.rotate_left(7) ^ power.to_bits();
            }
        }
        assert_eq!(digest, 0x65c8_f802_0342_1699, "digest {digest:#018x}");
    }
}
