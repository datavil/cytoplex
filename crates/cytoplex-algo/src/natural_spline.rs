//! Natural cubic splines of one variable, for `trend.rs` (issue #91).
//!
//! Does: place the knots of R's `splines::ns(x, df)` (the two ends of the values and, between
//! them, evenly spaced quantiles), and evaluate a basis of the same functions: cubic between
//! two knots, with two continuous derivatives, and straight at both ends. The basis is the one
//! whose functions are 1 at one knot and 0 at the others, which stays well conditioned when
//! the knots are far from evenly spaced.
//! Does not: evaluate outside the range of the values, or fit anything.

/// The knots of a natural spline over values scaled to 0 to 1, and the second derivatives
/// there of each basis function.
#[derive(Debug)]
pub(crate) struct NaturalSpline {
    /// Strictly increasing, from 0 to 1.
    knots: Vec<f64>,
    /// `[function][knot]`: the second derivative of the function that is 1 at its own knot.
    curvatures: Vec<Vec<f64>>,
}

impl NaturalSpline {
    /// The spline with `degrees_of_freedom` functions beside the constant, for `sorted`
    /// values from 0 to 1 of which at least `degrees_of_freedom + 1` are distinct.
    ///
    /// The inner knots are quantiles of the values; where many equal values make two knots
    /// meet, they are quantiles of the distinct values instead.
    pub(crate) fn new(sorted: &[f64], degrees_of_freedom: usize) -> Self {
        let increasing = |knots: &[f64]| knots.windows(2).all(|pair| pair[0] < pair[1]);
        let mut knots = quantiles(sorted, degrees_of_freedom);
        if !increasing(&knots) {
            let mut distinct = sorted.to_vec();
            distinct.dedup();
            knots = quantiles(&distinct, degrees_of_freedom);
        }
        let curvatures = (0..knots.len())
            .map(|function| curvatures(&knots, function))
            .collect();
        Self { knots, curvatures }
    }

    /// Write to `row` the values at `x` (0 to 1) of functions that, with the constant, span
    /// the spline: `x` itself, then those of the inner knots.
    pub(crate) fn evaluate(&self, x: f64, row: &mut [f64]) {
        let last = self.knots.len() - 1;
        let right = self.knots.partition_point(|knot| *knot < x).clamp(1, last);
        let left = right - 1;
        let width = self.knots[right] - self.knots[left];
        let to_right = (self.knots[right] - x) / width;
        let to_left = (x - self.knots[left]) / width;
        let cubic = |share: f64| (share * share * share - share) * width * width / 6.0;
        row[0] = x;
        for (function, value) in row.iter_mut().enumerate().skip(1) {
            let curvature = &self.curvatures[function];
            let straight = match function {
                _ if function == left => to_right,
                _ if function == right => to_left,
                _ => 0.0,
            };
            *value =
                straight + cubic(to_right) * curvature[left] + cubic(to_left) * curvature[right];
        }
    }
}

/// The quantiles of `sorted` at 0, 1/n, ..., 1, as R's `quantile` (type 7).
fn quantiles(sorted: &[f64], n: usize) -> Vec<f64> {
    let last = sorted.len() - 1;
    (0..=n)
        .map(|part| {
            let position = last as f64 * (part as f64 / n as f64);
            let below = (position.floor() as usize).min(last);
            let above = (below + 1).min(last);
            let share = position - below as f64;
            sorted[below] + share * (sorted[above] - sorted[below])
        })
        .collect()
}

/// The second derivatives at `knots` of the natural spline that is 1 at knot `function` and 0
/// at the others: 0 at both ends, the rest from a tridiagonal system (Thomas' algorithm; it is
/// diagonally dominant, so no pivoting is needed).
fn curvatures(knots: &[f64], function: usize) -> Vec<f64> {
    let n = knots.len();
    let mut out = vec![0.0; n];
    if n < 3 {
        return out;
    }
    let value = |knot: usize| f64::from(u8::from(knot == function));
    let slope = |knot: usize| (value(knot + 1) - value(knot)) / (knots[knot + 1] - knots[knot]);
    let mut above = vec![0.0; n];
    for knot in 1..n - 1 {
        let before = (knots[knot] - knots[knot - 1]) / 6.0;
        let after = (knots[knot + 1] - knots[knot]) / 6.0;
        let pivot = 2.0 * (before + after) - before * above[knot - 1];
        above[knot] = after / pivot;
        out[knot] = (slope(knot) - slope(knot - 1) - before * out[knot - 1]) / pivot;
    }
    for knot in (1..n - 1).rev() {
        out[knot] -= above[knot] * out[knot + 1];
    }
    // The first and last stay 0; the sweep above never writes them.
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn quantiles_are_r_type_7() {
        // quantile(c(0, 1, 2, 10) / 10, 0:3 / 3)
        let knots = quantiles(&[0.0, 0.1, 0.2, 1.0], 3);
        assert_eq!(knots.len(), 4);
        for (knot, expected) in knots.iter().zip([0.0, 0.1, 0.2, 1.0]) {
            assert!((knot - expected).abs() < 1e-15, "{knots:?}");
        }
    }

    #[test]
    fn functions_are_one_at_their_knot_smooth_and_straight_at_the_ends() {
        let sorted: Vec<f64> = (0..=40).map(|i| (f64::from(i) / 40.0).powi(3)).collect();
        let spline = NaturalSpline::new(&sorted, 4);
        let at = |x: f64| {
            let mut row = vec![0.0; 4];
            spline.evaluate(x, &mut row);
            row
        };
        for (index, knot) in spline.knots.iter().enumerate() {
            for (function, value) in at(*knot).iter().enumerate().skip(1) {
                let expected = f64::from(u8::from(function == index));
                assert!((value - expected).abs() < 1e-14);
            }
        }
        let h = 1e-4;
        let second = |x: f64, function: usize| {
            (at(x - h)[function] - 2.0 * at(x)[function] + at(x + h)[function]) / (h * h)
        };
        for function in 1..4 {
            // Straight at the ends, and the first derivative has no jump at a knot.
            let steepest = spline.curvatures[function]
                .iter()
                .fold(0.0_f64, |most, value| most.max(value.abs()));
            assert!(second(1.0 - h, function).abs() < 0.01 * steepest);
            let knot = spline.knots[2];
            let before = (at(knot)[function] - at(knot - 1e-7)[function]) / 1e-7;
            let after = (at(knot + 1e-7)[function] - at(knot)[function]) / 1e-7;
            assert!((before - after).abs() < 1e-3 * steepest, "{before} {after}");
        }
    }

    #[test]
    fn knots_that_meet_are_spread_over_the_distinct_values() {
        let mut values = vec![0.0; 90];
        values.extend([0.25, 0.5, 0.75, 1.0]);
        let spline = NaturalSpline::new(&values, 4);
        assert_eq!(spline.knots, [0.0, 0.25, 0.5, 0.75, 1.0]);
    }
}
