//! Per-group feature means and variances for differential expression, and Welch's
//! t-test on them (task 6.10), as scanpy 1.12.5's `rank_genes_groups` computes them.
//!
//! Does: fold each cell's stored non-zero values into its group's moments, in cell
//! order (one sequential fold, so the bits do not depend on blocks or threads, R11):
//! for the t-test Welford's running mean and squared deviations (scanpy's
//! `aggregate(func=["mean", "var"])`, `mean_var_csr`), for Wilcoxon plain `f64` sums
//! (`aggregate(func="mean")`, `agg_sum_csr`), and on request for either the sums of the
//! expression (`expm1` of each value, `mean_in_log_space=False`); merge the group's zeros
//! in; derive each group's "rest" (every other cell): means as total minus group,
//! variances by Chan's leave-one-out combine (`_vars_rest`), expression as the sum of the
//! other groups, and the share of cells with a non-zero value likewise; and Welch's t statistic and p-value as
//! `scipy.stats.ttest_ind_from_stats(equal_var=False)`.
//! Does not: read blocks or labels (`rank_genes.rs`), rank (`rank_genes_wilcoxon.rs`).

use crate::distributions::student_two_sided;

/// What a group's moments hold.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MomentKind {
    /// Welford's mean and squared deviations of the stored values (t-test).
    Welford,
    /// Sums of the stored values (Wilcoxon's means).
    Sums,
}

/// The moments of one group's cells, per feature, over the stored non-zero values.
#[derive(Debug, Clone)]
pub(crate) struct GroupMoments {
    /// Kept, not read from `second`: with no features both kinds have empty vectors.
    kind: MomentKind,
    n_cells: u64,
    nonzero: Vec<u64>,
    /// Welford's running mean, or the sum.
    first: Vec<f64>,
    /// Welford's squared deviations (empty for sums).
    second: Vec<f64>,
    /// The sum of `expm1` of the values, when asked for.
    expression: Option<Vec<f64>>,
}

impl GroupMoments {
    /// No cells yet; with `expression`, the sums of `expm1` are kept too.
    pub(crate) fn new(kind: MomentKind, expression: bool, n_features: usize) -> Self {
        Self {
            kind,
            n_cells: 0,
            nonzero: vec![0; n_features],
            first: vec![0.0; n_features],
            second: match kind {
                MomentKind::Welford => vec![0.0; n_features],
                MomentKind::Sums => Vec::new(),
            },
            expression: expression.then(|| vec![0.0; n_features]),
        }
    }

    /// The number of cells folded.
    pub(crate) fn n_cells(&self) -> u64 {
        self.n_cells
    }

    /// The number of non-zero values of each feature.
    pub(crate) fn nonzero(&self) -> &[u64] {
        &self.nonzero
    }

    /// Fold one cell: its features and values (zeros skipped, as scanpy's
    /// `eliminate_zeros`).
    pub(crate) fn add_cell(&mut self, entries: impl Iterator<Item = (usize, f64)>) {
        self.n_cells += 1;
        let welford = self.kind == MomentKind::Welford;
        for (feature, value) in entries {
            if value == 0.0 {
                continue;
            }
            let n = self.nonzero[feature] + 1;
            self.nonzero[feature] = n;
            if welford {
                let mean = self.first[feature];
                let delta = value - mean;
                let mean = mean + delta / n as f64;
                self.first[feature] = mean;
                self.second[feature] += delta * (value - mean);
            } else {
                self.first[feature] += value;
            }
            if let Some(expression) = &mut self.expression {
                expression[feature] += value.exp_m1();
            }
        }
    }

    /// Each feature's mean over the group's cells, zeros included, and (Welford) its
    /// variance with `ddof=1` (`NaN` for one cell); a group without cells has mean and
    /// variance 0 (scanpy fills a missing group with zeros).
    pub(crate) fn mean_var(&self) -> (Vec<f64>, Option<Vec<f64>>) {
        let n_features = self.nonzero.len();
        if self.n_cells == 0 {
            let variances = (self.kind == MomentKind::Welford).then(|| vec![0.0; n_features]);
            return (vec![0.0; n_features], variances);
        }
        let n = self.n_cells as f64;
        if self.kind == MomentKind::Sums {
            return (self.first.iter().map(|sum| sum / n).collect(), None);
        }
        let mut means = vec![0.0; n_features];
        let mut variances = vec![0.0; n_features];
        let denominator = if self.n_cells > 1 { n - 1.0 } else { f64::NAN };
        for feature in 0..n_features {
            let stored = self.nonzero[feature];
            let zeros = self.n_cells - stored;
            let mut mean = self.first[feature];
            let mut squared = self.second[feature];
            if zeros > 0 && stored > 0 {
                let mean_stored = mean;
                mean = mean_stored * stored as f64 / n;
                squared += mean_stored * mean_stored * stored as f64 * zeros as f64 / n;
            }
            means[feature] = mean;
            variances[feature] = squared / n * (n / denominator);
        }
        (means, Some(variances))
    }
}

/// The groups compared, in scanpy's order, and one more group for every other cell
/// (scanpy's "remainder": cells of groups not selected, and cells without a group).
#[derive(Debug, Clone)]
pub(crate) struct GroupStatistics<'a> {
    /// Cells per group, the remainder last.
    pub(crate) counts: Vec<u64>,
    /// Feature means per group, the remainder last.
    pub(crate) means: Vec<Vec<f64>>,
    /// Feature variances (`ddof=1`) per group, the remainder last (t-test only).
    pub(crate) variances: Option<Vec<Vec<f64>>>,
    /// Sums of the expression (`expm1` of the values) per group, the remainder last, when
    /// the moments kept them.
    expression: Option<Vec<&'a [f64]>>,
    /// Cells with a non-zero value per group, the remainder last.
    nonzero: Vec<&'a [u64]>,
}

impl<'a> GroupStatistics<'a> {
    /// The statistics of `groups` (selected, in order, then the remainder).
    pub(crate) fn new(groups: &[&'a GroupMoments]) -> Self {
        let mut counts = Vec::with_capacity(groups.len());
        let mut means = Vec::with_capacity(groups.len());
        let mut variances = Vec::with_capacity(groups.len());
        for group in groups {
            counts.push(group.n_cells());
            let (mean, variance) = group.mean_var();
            means.push(mean);
            if let Some(variance) = variance {
                variances.push(variance);
            }
        }
        let variances = (variances.len() == groups.len()).then_some(variances);
        Self {
            counts,
            means,
            variances,
            expression: groups
                .iter()
                .map(|group| group.expression.as_deref())
                .collect(),
            nonzero: groups.iter().map(|group| group.nonzero()).collect(),
        }
    }

    /// The number of selected groups (without the remainder).
    fn selected(&self) -> usize {
        self.counts.len() - 1
    }

    /// The mean of every cell outside selected group `group`, per feature
    /// (`_derive_rest_stats`): the total of `count * mean` over every group (the
    /// remainder included), minus the group's, over the other cells.
    pub(crate) fn rest_means(&self, group: usize, n_cells: u64) -> Vec<f64> {
        let n_features = self.means[group].len();
        let n_rest = (n_cells - self.counts[group]) as f64;
        (0..n_features)
            .map(|feature| {
                let total = self
                    .counts
                    .iter()
                    .zip(&self.means)
                    .fold(0.0, |total, (count, means)| {
                        total + *count as f64 * means[feature]
                    });
                (total - self.counts[group] as f64 * self.means[group][feature]) / n_rest
            })
            .collect()
    }

    /// The mean expression (`expm1` of the values, averaged over the cells) of group
    /// `group` and of what it is compared with (the group `reference`, or every other
    /// cell), per feature; `None` when the moments kept no expression.
    pub(crate) fn expression_means(
        &self,
        group: usize,
        reference: Option<usize>,
    ) -> Option<(Vec<f64>, Vec<f64>)> {
        let expression = self.expression.as_ref()?;
        let mean = |sums: &[f64], cells: u64| -> Vec<f64> {
            sums.iter().map(|sum| sum / cells as f64).collect()
        };
        Some((
            mean(expression[group], self.counts[group]),
            mean(
                &self.compared_totals(expression, group, reference),
                self.compared_cells(group, reference),
            ),
        ))
    }

    /// The share (0 to 1) of the cells of group `group`, and of the cells it is compared
    /// with (the group `reference`, or every other cell), whose value is not zero, per
    /// feature (scanpy's `pts` and `pts_rest`).
    pub(crate) fn nonzero_fractions(
        &self,
        group: usize,
        reference: Option<usize>,
    ) -> (Vec<f64>, Vec<f64>) {
        let fraction = |nonzero: &[u64], cells: u64| -> Vec<f64> {
            nonzero
                .iter()
                .map(|count| *count as f64 / cells as f64)
                .collect()
        };
        (
            fraction(self.nonzero[group], self.counts[group]),
            fraction(
                &self.compared_totals(&self.nonzero, group, reference),
                self.compared_cells(group, reference),
            ),
        )
    }

    /// The groups that `group` is compared with: `reference`, or every other one.
    fn compared_with(
        &self,
        group: usize,
        reference: Option<usize>,
    ) -> impl Iterator<Item = usize> + use<> {
        (0..self.counts.len())
            .filter(move |other| reference.map_or(*other != group, |chosen| *other == chosen))
    }

    /// The number of cells `group` is compared with.
    fn compared_cells(&self, group: usize, reference: Option<usize>) -> u64 {
        self.compared_with(group, reference)
            .map(|other| self.counts[other])
            .sum()
    }

    /// The totals of `values` (`[group][feature]`) over the cells `group` is compared
    /// with. Added up from the other groups, not as total minus group: a gene only
    /// `group` expresses has a total of exactly 0 here, not what is left of rounding.
    fn compared_totals<T: Copy + Default + std::ops::AddAssign>(
        &self,
        values: &[&[T]],
        group: usize,
        reference: Option<usize>,
    ) -> Vec<T> {
        let mut totals = vec![T::default(); values[group].len()];
        for other in self.compared_with(group, reference) {
            for (total, value) in totals.iter_mut().zip(values[other]) {
                *total += *value;
            }
        }
        totals
    }

    /// The variance (`ddof=1`) of every cell outside each selected group, per feature, by
    /// Chan's leave-one-out combine of the other groups (`_vars_rest`): `[group][feature]`.
    pub(crate) fn rest_variances(&self) -> Vec<Vec<f64>> {
        let Some(variances) = &self.variances else {
            unreachable!("rest variances are the t-test's, which has variances")
        };
        let n_groups = self.counts.len();
        let selected = self.selected();
        let n_features = self.means[0].len();
        let counts: Vec<f64> = self.counts.iter().map(|count| *count as f64).collect();
        // M2 = var * (count - 1), 0 for groups of at most one cell.
        let squared: Vec<Vec<f64>> = (0..n_groups)
            .map(|group| {
                variances[group]
                    .iter()
                    .map(|variance| {
                        if self.counts[group] <= 1 {
                            0.0
                        } else {
                            variance * (counts[group] - 1.0)
                        }
                    })
                    .collect()
            })
            .collect();
        let mut rest = vec![vec![0.0; n_features]; selected];
        let mut forward = vec![(0.0, 0.0, 0.0); n_groups];
        let mut backward = vec![(0.0, 0.0, 0.0); n_groups];
        for feature in 0..n_features {
            let stats = |group: usize| {
                (
                    counts[group],
                    self.means[group][feature],
                    squared[group][feature],
                )
            };
            let mut running = (0.0, 0.0, 0.0);
            for (group, combined) in forward.iter_mut().enumerate() {
                running = chan_combine(running, stats(group));
                *combined = running;
            }
            let mut running = (0.0, 0.0, 0.0);
            for (group, combined) in backward.iter_mut().enumerate().rev() {
                running = chan_combine(running, stats(group));
                *combined = running;
            }
            for (group, rest) in rest.iter_mut().enumerate() {
                let after = backward[group + 1];
                let (n, _, m2) = if group >= 1 {
                    chan_combine(forward[group - 1], after)
                } else {
                    after
                };
                rest[feature] = m2 / (n - 1.0);
            }
        }
        rest
    }
}

/// Combine two `(count, mean, M2)` groups (scanpy's `_chan_combine`).
fn chan_combine(a: (f64, f64, f64), b: (f64, f64, f64)) -> (f64, f64, f64) {
    let (n_a, mean_a, m2_a) = a;
    let (n_b, mean_b, m2_b) = b;
    if n_a == 0.0 {
        return b;
    }
    if n_b == 0.0 {
        return a;
    }
    let n = n_a + n_b;
    let delta = mean_b - mean_a;
    (
        n,
        (n_a * mean_a + n_b * mean_b) / n,
        m2_a + m2_b + delta * delta * n_a * n_b / n,
    )
}

/// Welch's t statistic and two-sided p-value of one feature, as
/// `ttest_ind_from_stats(mean1, sqrt(var1), n1, mean2, sqrt(var2), n2,
/// equal_var=False)`, with scanpy's `NaN` statistic 0 and `NaN` p-value 1.
pub(crate) fn welch(
    (mean_1, variance_1, n_1): (f64, f64, f64),
    (mean_2, variance_2, n_2): (f64, f64, f64),
) -> (f64, f64) {
    let squared = |variance: f64| {
        let std = variance.sqrt();
        std * std
    };
    let vn_1 = squared(variance_1) / n_1;
    let vn_2 = squared(variance_2) / n_2;
    let sum = vn_1 + vn_2;
    let mut df = sum * sum / (vn_1 * vn_1 / (n_1 - 1.0) + vn_2 * vn_2 / (n_2 - 1.0));
    if df.is_nan() {
        df = 1.0;
    }
    let t = (mean_1 - mean_2) / sum.sqrt();
    let p = student_two_sided(t, df);
    (
        if t.is_nan() { 0.0 } else { t },
        if p.is_nan() { 1.0 } else { p },
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn welford_with_zeros_matches_two_pass() {
        let mut moments = GroupMoments::new(MomentKind::Welford, false, 2);
        for row in [[1.0, 0.0], [2.0, 3.0], [0.0, 1.0], [4.0, 0.0]] {
            moments.add_cell(row.into_iter().enumerate());
        }
        let (means, variances) = moments.mean_var();
        let variances = variances.unwrap();
        assert!((means[0] - 1.75).abs() < 1e-15 && (means[1] - 1.0).abs() < 1e-15);
        // numpy var(ddof=1): [2.916666..., 2.0]
        assert!((variances[0] - 2.916_666_666_666_667).abs() < 1e-14);
        assert!((variances[1] - 2.0).abs() < 1e-14);
        let mut sums = GroupMoments::new(MomentKind::Sums, false, 2);
        sums.add_cell([(0, 1.0), (1, 0.0)].into_iter());
        sums.add_cell([(0, 2.0)].into_iter());
        assert_eq!(sums.mean_var(), (vec![1.5, 0.0], None));
        assert_eq!(sums.nonzero(), &[2, 0]);
    }

    /// Task 10.1: with no features the t-test's moments still have (empty) variances; the
    /// kind was read from the empty squared deviations, and `t_test` panicked.
    #[test]
    fn welford_without_features_has_variances() {
        let mut moments = GroupMoments::new(MomentKind::Welford, false, 0);
        moments.add_cell(std::iter::empty());
        assert_eq!(moments.mean_var(), (Vec::new(), Some(Vec::new())));
        let statistics = GroupStatistics::new(&[&moments, &moments]);
        assert_eq!(statistics.variances, Some(vec![Vec::new(), Vec::new()]));
        assert_eq!(statistics.rest_variances(), vec![Vec::<f64>::new()]);
    }

    #[test]
    fn rest_variance_is_the_variance_of_the_other_cells() {
        // Groups: a = [1, 2], b = [4, 6, 8], remainder = [10]; rest of a = [4, 6, 8, 10]
        // (variance 6.666...), rest of b = [1, 2, 10] (variance 24.333...).
        let mut groups = Vec::new();
        for values in [&[1.0, 2.0][..], &[4.0, 6.0, 8.0], &[10.0]] {
            let mut moments = GroupMoments::new(MomentKind::Welford, false, 1);
            for value in values {
                moments.add_cell([(0, *value)].into_iter());
            }
            groups.push(moments);
        }
        let statistics = GroupStatistics::new(&groups.iter().collect::<Vec<_>>());
        let rest = statistics.rest_variances();
        assert!((rest[0][0] - 20.0 / 3.0).abs() < 1e-12, "{rest:?}");
        assert!((rest[1][0] - 73.0 / 3.0).abs() < 1e-12, "{rest:?}");
        let means = statistics.rest_means(0, 6);
        assert!((means[0] - 7.0).abs() < 1e-12);
    }

    #[test]
    fn expression_is_averaged_after_expm1() {
        // Two features; groups [0, ln 3], [ln 2], remainder [ln 5]: expm1 0, 2; 1; 4. Only
        // the first group has the second feature.
        let mut groups = Vec::new();
        for cells in [&[[0.0, 0.7], [3.0, 0.0]][..], &[[2.0, 0.0]], &[[5.0, 0.0]]] {
            let mut moments = GroupMoments::new(MomentKind::Sums, true, 2);
            for [first, second] in cells {
                let first = if *first == 0.0 { 0.0 } else { f64::ln(*first) };
                moments.add_cell([(0, first), (1, *second)].into_iter());
            }
            groups.push(moments);
        }
        let statistics = GroupStatistics::new(&groups.iter().collect::<Vec<_>>());
        let (group, rest) = statistics.expression_means(0, None).unwrap();
        assert!((group[0] - 1.0).abs() < 1e-15 && (rest[0] - 2.5).abs() < 1e-15);
        assert_eq!(rest[1], 0.0);
        let (_, reference) = statistics.expression_means(0, Some(1)).unwrap();
        assert!((reference[0] - 1.0).abs() < 1e-15);
        assert_eq!(
            statistics.nonzero_fractions(0, None),
            (vec![0.5, 0.5], vec![1.0, 0.0])
        );
        assert_eq!(statistics.nonzero_fractions(1, Some(0)).1, vec![0.5, 0.5]);
        let without = GroupMoments::new(MomentKind::Sums, false, 2);
        assert_eq!(
            GroupStatistics::new(&[&without]).expression_means(0, None),
            None
        );
    }

    #[test]
    fn welch_matches_scipy() {
        // scipy.stats.ttest_ind_from_stats(1.0, 1.0, 10, 0.5, 2.0, 20, equal_var=False)
        let (t, p) = welch((1.0, 1.0, 10.0), (0.5, 4.0, 20.0));
        assert!((t - 0.912_870_929_175_276_8).abs() < 1e-12, "{t}");
        assert!((p - 0.369_109_117_862_548_6).abs() < 1e-9, "{p}");
        // Both variances 0, equal means: NaN statistic -> 0, p -> 1.
        assert_eq!(welch((1.0, 0.0, 3.0), (1.0, 0.0, 3.0)), (0.0, 1.0));
    }
}
