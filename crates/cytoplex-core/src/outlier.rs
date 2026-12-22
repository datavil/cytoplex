//! Outlier flags by median absolute deviations (task 6.22): what
//! `qc.is_outlier(expr, n_mads, by=...)` builds.
//!
//! Does: hold the parameters of an outlier leaf ([`Outlier`]): the numeric cell
//! expression it judges, how many MADs away from the median a value must lie, the cell
//! column whose groups get their own median and MAD, the side(s) that count and the
//! constant the MAD is multiplied by; check them when the leaf is built; and compute
//! the limits of one group from its values ([`OutlierLimits::of`]), as scater's
//! `isOutlier` and the sc-best-practices book's `is_outlier` do.
//! Does not: gather the values (a statistics pass of the executor does, over the cells
//! reaching the step), or resolve the expression or the column (the resolver does, R6).

use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::expr::{CellExpr, ExprNode};
use crate::expr_dtype::ExprDtype;
use crate::expr_source::Source;

/// Which values count as outliers: below the lower limit, above the upper one, or
/// either (scater's `type`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum OutlierSide {
    /// Below `median - n_mads * mad` or above `median + n_mads * mad`.
    Both,
    /// Below `median - n_mads * mad` only.
    Lower,
    /// Above `median + n_mads * mad` only.
    Higher,
}

impl OutlierSide {
    /// The name Python and the plan JSON use: `both`, `lower`, `higher`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Both => "both",
            Self::Lower => "lower",
            Self::Higher => "higher",
        }
    }

    /// The side named `name`, if any.
    pub fn from_name(name: &str) -> Option<Self> {
        match name {
            "both" => Some(Self::Both),
            "lower" => Some(Self::Lower),
            "higher" => Some(Self::Higher),
            _ => None,
        }
    }
}

/// An outlier leaf: whether each cell's value of `input` lies more than `n_mads`
/// scaled MADs from the median of its group (every cell reaching the step when `by`
/// is `None`).
#[derive(Debug, Clone, PartialEq)]
pub struct Outlier {
    /// The numeric expression judged. Holds no outlier leaf itself.
    pub input: CellExpr,
    /// How many MADs from the median a value must lie, finite and at least 0.
    pub n_mads: f64,
    /// The cell column whose values form the groups, if any.
    pub by: Option<String>,
    /// The side(s) that count.
    pub side: OutlierSide,
    /// The MAD's constant (R's `mad(constant=)`): 1 for scipy's
    /// `median_abs_deviation` (the book), 1.4826 for R's `mad` (scater). Finite and
    /// above 0.
    pub constant: f64,
}

impl Outlier {
    /// The same leaf judging `input` (a resolved or rewritten expression).
    #[must_use]
    pub fn with_input(&self, input: CellExpr) -> Self {
        Self {
            input,
            ..self.clone()
        }
    }

    /// The same leaf judging the tree `node`, of the input's dtype (the executor's
    /// `.recompute()` substitution, which keeps the dtype).
    #[must_use]
    pub fn with_input_node(&self, node: ExprNode) -> Self {
        self.with_input(CellExpr::from_node(node, self.input.dtype()))
    }
}

/// The limits of one group: a value is an outlier when it is below `lower` or above
/// `upper` (strictly, as scater and the book compare).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OutlierLimits {
    /// The median of the group's values.
    pub median: f64,
    /// The MAD times the constant.
    pub mad: f64,
    /// Below it, an outlier (`-inf` when only higher values count).
    pub lower: f64,
    /// Above it, an outlier (`inf` when only lower values count).
    pub upper: f64,
}

impl OutlierLimits {
    /// The limits of `outlier` for a group whose values (neither null nor `NaN`) are
    /// `values`, in any order (`values` is sorted in place). A group without values
    /// has `NaN` limits, so none of its cells is flagged.
    ///
    /// As scater's `isOutlier`: `median` as R's (the mean of the two middle values for
    /// an even count), `mad = constant * median(|x - median|)`, then
    /// `median -/+ n_mads * mad`.
    pub fn of(outlier: &Outlier, values: &mut [f64]) -> Self {
        let median = median_sorting(values);
        let mut deviations: Vec<f64> = values.iter().map(|value| (value - median).abs()).collect();
        let mad = outlier.constant * median_sorting(&mut deviations);
        let spread = outlier.n_mads * mad;
        let (lower, upper) = match outlier.side {
            OutlierSide::Both => (median - spread, median + spread),
            OutlierSide::Lower => (median - spread, f64::INFINITY),
            OutlierSide::Higher => (f64::NEG_INFINITY, median + spread),
        };
        Self {
            median,
            mad,
            lower,
            upper,
        }
    }

    /// Whether `value` is an outlier; `None` for a null or `NaN` value (scater: `NA`)
    /// or a group without values.
    pub fn flag(&self, value: Option<f64>) -> Option<bool> {
        let value = value.filter(|value| !value.is_nan())?;
        if self.median.is_nan() {
            return None;
        }
        Some(value < self.lower || self.upper < value)
    }
}

/// The median of `values` (sorted in place): the middle value, or the mean of the two
/// middle values, `(a + b) / 2` as numpy computes it; `NaN` for no values.
fn median_sorting(values: &mut [f64]) -> f64 {
    values.sort_unstable_by(f64::total_cmp);
    let count = values.len();
    if count == 0 {
        return f64::NAN;
    }
    if count % 2 == 1 {
        values[count / 2]
    } else {
        (values[count / 2 - 1] + values[count / 2]) / 2.0
    }
}

impl CellExpr {
    /// Whether each cell's value of `input` is an outlier: more than `n_mads` MADs
    /// (times `constant`) from the median over the cells reaching the step, per group
    /// of the cell column `by`. Boolean; null for a null or `NaN` value.
    ///
    /// # Errors
    /// - `CP-E205` if `input` is not numeric (a column of unknown dtype is checked when
    ///   the plan is built) or holds an outlier leaf itself.
    /// - `CP-E215` if `n_mads` is negative or not finite, or `constant` is not a finite
    ///   number above 0.
    /// - `CP-E207` if `input` is as deep as an expression may be.
    pub fn is_outlier(
        input: &CellExpr,
        n_mads: f64,
        by: Option<String>,
        side: OutlierSide,
        constant: f64,
    ) -> Result<Self, CytoplexError> {
        let invalid =
            |parameter: &str, value: f64, accepted: &str| CytoplexError::InvalidArgument {
                function: "is_outlier".to_owned(),
                parameter: parameter.to_owned(),
                value: format!("{value:?}"),
                problem: format!("{parameter} must be {accepted}"),
                accepted: accepted.to_owned(),
            };
        if !(n_mads.is_finite() && n_mads >= 0.0) {
            return Err(invalid("n_mads", n_mads, "a finite number, 0 or more"));
        }
        if !(constant.is_finite() && constant > 0.0) {
            return Err(invalid("constant", constant, "a finite number above 0"));
        }
        check_input(input)?;
        let depth = Self::deeper("is_outlier", input.depth())?;
        let outlier = Outlier {
            input: input.clone(),
            n_mads,
            by,
            side,
            constant,
        };
        Ok(Self::with_depth(
            ExprNode::Source(Source::Outlier(Box::new(outlier))),
            ExprDtype::Boolean,
            depth,
        ))
    }
}

/// `CP-E205` unless `input` is numeric (or of a dtype known only at plan build) and
/// holds no outlier leaf.
pub(crate) fn check_input(input: &CellExpr) -> Result<(), CytoplexError> {
    let error = |got: String| CytoplexError::ExpressionOperand {
        operation: "is_outlier".to_owned(),
        accepted: "a numeric cell expression without is_outlier in it, such as \
                   total_counts().log1p()"
            .to_owned(),
        got,
        operand: input.to_string(),
    };
    if !matches!(input.dtype(), ExprDtype::Numeric | ExprDtype::Unknown) {
        return Err(error(format!("a {} expression", input.dtype().name())));
    }
    if holds_outlier(input.node()) {
        return Err(error("an expression holding is_outlier".to_owned()));
    }
    Ok(())
}

/// Whether the tree under `root` holds an outlier leaf.
pub fn holds_outlier(root: &ExprNode) -> bool {
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        match node {
            ExprNode::Source(Source::Outlier(_)) => return true,
            ExprNode::Source(_) | ExprNode::Literal(_) => {}
            ExprNode::Binary { left, right, .. } => {
                stack.push(left);
                stack.push(right);
            }
            ExprNode::Not(input)
            | ExprNode::Str { input, .. }
            | ExprNode::Null { input, .. }
            | ExprNode::Log1p(input)
            | ExprNode::IsIn { input, .. }
            | ExprNode::Replace { input, .. } => stack.push(input),
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;

    fn outlier(side: OutlierSide, constant: f64) -> Outlier {
        Outlier {
            input: CellExpr::column("x"),
            n_mads: 2.0,
            by: None,
            side,
            constant,
        }
    }

    #[test]
    fn limits_follow_r_median_and_mad() {
        // median 3.5, |x - 3.5| = 2.5 1.5 0.5 0.5 1.5 96.5 -> mad 1.5
        let mut values = vec![100.0, 1.0, 2.0, 3.0, 4.0, 5.0];
        let limits = OutlierLimits::of(&outlier(OutlierSide::Both, 1.0), &mut values);
        assert_eq!(limits.median, 3.5);
        assert_eq!(limits.mad, 1.5);
        assert_eq!((limits.lower, limits.upper), (0.5, 6.5));
        assert_eq!(limits.flag(Some(6.5)), Some(false));
        assert_eq!(limits.flag(Some(6.6)), Some(true));
        assert_eq!(limits.flag(Some(0.4)), Some(true));
        assert_eq!(limits.flag(Some(f64::NAN)), None);
        assert_eq!(limits.flag(None), None);
    }

    #[test]
    fn sides_and_constant() {
        let mut values = vec![1.0, 2.0, 3.0];
        let lower = OutlierLimits::of(&outlier(OutlierSide::Lower, 1.4826), &mut values);
        assert_eq!(lower.mad, 1.4826);
        assert_eq!(lower.upper, f64::INFINITY);
        assert_eq!(lower.flag(Some(1e300)), Some(false));
        let higher = OutlierLimits::of(&outlier(OutlierSide::Higher, 1.0), &mut values);
        assert_eq!(higher.lower, f64::NEG_INFINITY);
        assert_eq!(higher.flag(Some(-1e300)), Some(false));
        assert_eq!(higher.flag(Some(4.1)), Some(true));
    }

    #[test]
    fn empty_group_flags_nothing() {
        let limits = OutlierLimits::of(&outlier(OutlierSide::Both, 1.0), &mut []);
        assert!(limits.median.is_nan());
        assert_eq!(limits.flag(Some(1.0)), None);
    }

    #[test]
    fn checks_arguments() {
        let x = CellExpr::column("x");
        let code = |result: Result<CellExpr, CytoplexError>| result.unwrap_err().code();
        assert_eq!(
            code(CellExpr::is_outlier(&x, -1.0, None, OutlierSide::Both, 1.0)),
            "CP-E215"
        );
        assert_eq!(
            code(CellExpr::is_outlier(
                &x,
                f64::NAN,
                None,
                OutlierSide::Both,
                1.0
            )),
            "CP-E215"
        );
        assert_eq!(
            code(CellExpr::is_outlier(&x, 3.0, None, OutlierSide::Both, 0.0)),
            "CP-E215"
        );
        let flagged = CellExpr::is_outlier(&x, 3.0, None, OutlierSide::Both, 1.0).unwrap();
        assert_eq!(flagged.dtype(), ExprDtype::Boolean);
        assert_eq!(
            code(CellExpr::is_outlier(
                &flagged,
                3.0,
                None,
                OutlierSide::Both,
                1.0
            )),
            "CP-E205"
        );
    }
}
