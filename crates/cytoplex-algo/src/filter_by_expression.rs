//! edgeR's `filterByExpr` (task 6.20): which features of a pseudobulk count matrix have
//! enough counts to test.
//!
//! Does: edgeR's default rule (as decoupler's `pp.filter_by_expression` ports it): each
//! sample's library size is its total count; a feature is kept when its counts per
//! million reach `min_count / median library size * 1e6` in at least the smallest
//! group's sample count (beyond `large_n` samples, `large_n + (n - large_n) *
//! min_proportion`), and its total count is at least `min_total_count` (both with edgeR's
//! `1e-14` tolerance).
//! Does not: subset anything (the caller keeps the features) or normalise.

/// `filterByExpr`'s settings, edgeR's defaults by [`Default`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FilterByExpression {
    /// The count a feature needs in a sample of median library size.
    pub min_count: f64,
    /// The total count a feature needs over all samples.
    pub min_total_count: f64,
    /// The group size beyond which only `min_proportion` of the further samples count.
    pub large_n: f64,
    /// The share of samples beyond `large_n` a feature must be expressed in.
    pub min_proportion: f64,
}

impl Default for FilterByExpression {
    fn default() -> Self {
        Self {
            min_count: 10.0,
            min_total_count: 15.0,
            large_n: 10.0,
            min_proportion: 0.7,
        }
    }
}

const TOLERANCE: f64 = 1e-14;

impl FilterByExpression {
    /// Whether each feature is kept: `counts` feature-major (`counts[feature * n_samples +
    /// sample]`), `groups` each sample's group (the condition's level).
    pub(crate) fn keep(&self, counts: &[f64], n_samples: usize, groups: &[usize]) -> Vec<bool> {
        let n_features = counts.len().checked_div(n_samples).unwrap_or(0);
        let mut library_sizes = vec![0.0; n_samples];
        for feature in 0..n_features {
            for (sample, size) in library_sizes.iter_mut().enumerate() {
                *size += counts[feature * n_samples + sample];
            }
        }
        let cutoff = self.min_count / crate::deseq2_dispersions::median(&library_sizes) * 1e6;
        let n_groups = groups
            .iter()
            .copied()
            .max()
            .map_or(0, |largest| largest + 1);
        let mut sizes = vec![0_usize; n_groups];
        for group in groups {
            sizes[*group] += 1;
        }
        let smallest = sizes
            .iter()
            .copied()
            .filter(|size| *size > 0)
            .min()
            .unwrap_or(0) as f64;
        let min_sample_size = if smallest > self.large_n {
            self.large_n + (smallest - self.large_n) * self.min_proportion
        } else {
            smallest
        };
        (0..n_features)
            .map(|feature| {
                let row = &counts[feature * n_samples..(feature + 1) * n_samples];
                let expressed = row
                    .iter()
                    .zip(&library_sizes)
                    .filter(|(count, size)| *count / *size * 1e6 >= cutoff)
                    .count() as f64;
                let total: f64 = row.iter().sum();
                expressed >= min_sample_size - TOLERANCE
                    && total >= self.min_total_count - TOLERANCE
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn keeps_features_expressed_in_the_smallest_group() {
        // Four samples of library size 1000 (two groups of two): a cutoff of 10 counts.
        let counts = [
            10.0, 10.0, 0.0, 0.0, // expressed in 2 samples, total 20: kept
            10.0, 4.0, 0.0, 0.0, // expressed in 1 sample: dropped
            5.0, 5.0, 2.0, 2.0, // never reaches 10: dropped
            975.0, 981.0, 998.0, 998.0, // the rest of each library
        ];
        let keep = FilterByExpression::default().keep(&counts, 4, &[0, 0, 1, 1]);
        assert_eq!(keep, vec![true, false, false, true]);
    }

    #[test]
    fn large_groups_need_only_a_share_of_samples() {
        let rule = FilterByExpression::default();
        // 20 samples in one group: 10 + 10 * 0.7 = 17 samples needed.
        let mut counts = vec![0.0; 2 * 20];
        for sample in 0..20 {
            counts[sample] = if sample < 17 { 50.0 } else { 0.0 };
            counts[20 + sample] = 1000.0;
        }
        assert_eq!(rule.keep(&counts, 20, &[0; 20]), vec![true, true]);
        counts[16] = 0.0;
        assert_eq!(rule.keep(&counts, 20, &[0; 20]), vec![false, true]);
    }
}
