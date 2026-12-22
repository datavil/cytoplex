//! The DESeq2 fit of task 6.20 on a small samples x genes count matrix, step by step
//! as PyDESeq2 0.7's `DeseqDataSet.deseq2()` with its defaults.
//!
//! Does: median-of-ratios size factors (`fit_size_factors`, "ratio"); gene-wise
//! dispersions (rough and moments start, `mu` from the group means or an IRLS fit,
//! the Cox-Reid MLE); the parametric trend; the prior; MAP dispersions (gene-wise kept
//! for genes two prior SDs above the trend); the GLM's coefficients by IRLS; Cook's
//! distances; Cook's outliers replaced and refitted in samples with 7 or more
//! replicates (`refit`); and the genes whose p-value Cook's distances discard
//! (`cooks_outlier`). Genes are fitted independently (in parallel on the current rayon
//! pool, collected in gene order, so any thread count gives the same bits, R11).
//! Does not: build the design, filter genes or test (`deseq2.rs`, `filter_by_expression.rs`,
//! `deseq2_wald.rs`).

use rayon::prelude::*;

use crate::deseq2_dispersions::{
    DispersionBounds, Regularisation, alpha_mle, fit_trend, median, moments, prior, robust_moments,
    rough, trimmed_mean,
};
use crate::deseq2_glm::{Design, GlmFit, GlmOptions, irls, linear_mu};
use crate::distributions::f_quantile;

/// A count matrix, gene-major: `values[gene * n_samples + sample]`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Counts {
    pub n_samples: usize,
    pub values: Vec<f64>,
}

impl Counts {
    pub(crate) fn n_features(&self) -> usize {
        self.values.len().checked_div(self.n_samples).unwrap_or(0)
    }

    pub(crate) fn gene(&self, gene: usize) -> &[f64] {
        &self.values[gene * self.n_samples..(gene + 1) * self.n_samples]
    }
}

/// PyDESeq2's defaults (`min_mu`, `min_disp`, `max_disp` (raised to the sample count
/// by [`fit`]), `beta_tol`,
/// `min_replicates`, `refit_cooks`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct FitOptions {
    pub min_mu: f64,
    pub min_disp: f64,
    pub max_disp: f64,
    pub beta_tol: f64,
    pub min_replicates: usize,
    pub refit_cooks: bool,
}

impl Default for FitOptions {
    fn default() -> Self {
        Self {
            min_mu: 0.5,
            min_disp: 1e-8,
            max_disp: 10.0,
            beta_tol: 1e-8,
            min_replicates: 7,
            refit_cooks: true,
        }
    }
}

impl FitOptions {
    fn glm(self) -> GlmOptions {
        GlmOptions {
            min_mu: self.min_mu,
            beta_tol: self.beta_tol,
        }
    }

    fn bounds(self) -> DispersionBounds {
        DispersionBounds {
            min: self.min_disp,
            max: self.max_disp,
        }
    }

    fn clip(self, dispersion: f64) -> f64 {
        dispersion.clamp(self.min_disp, self.max_disp)
    }
}

/// Why a count matrix cannot be fitted.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum FitProblem {
    /// As many samples as coefficients: no replicate to estimate a dispersion.
    NoReplicates { samples: usize, coefficients: usize },
    /// Every gene has a zero count in some sample (no gene for the size factors).
    NoGeneWithoutZeros,
}

/// The fitted model, one entry per gene unless said.
#[derive(Debug, Clone)]
pub(crate) struct Fit {
    /// One per sample.
    pub size_factors: Vec<f64>,
    /// The mean of the normalised counts (DESeq2's base mean).
    pub normed_means: Vec<f64>,
    /// The coefficients, `NaN` for a gene with no count.
    pub coefficients: Vec<Vec<f64>>,
    /// The final dispersions, `NaN` for a gene with no count.
    pub dispersions: Vec<f64>,
    /// Genes whose counts became all zero once their outliers were replaced: their
    /// test is `stat = 0`, `p = 1`.
    pub new_all_zero: Vec<bool>,
    /// Genes whose p-value Cook's distances discard.
    pub cooks_outlier: Vec<bool>,
}

/// The gene-wise stage of one gene: its `mu` estimate and gene-wise dispersion.
struct Genewise {
    mu: Vec<f64>,
    dispersion: f64,
}

/// The shared inputs of the per-gene steps.
struct Model<'a> {
    design: &'a Design,
    size_factors: &'a [f64],
    options: FitOptions,
    /// The design has one distinct row per coefficient (`mu` from group means).
    linear_mu: bool,
}

impl Model<'_> {
    fn normed(&self, counts: &[f64]) -> Vec<f64> {
        counts
            .iter()
            .zip(self.size_factors)
            .map(|(count, size)| count / size)
            .collect()
    }

    /// PyDESeq2's `fit_genewise_dispersions` for one gene.
    fn genewise(&self, counts: &[f64], inverse_size_mean: f64) -> Genewise {
        let normed = self.normed(counts);
        let start = self
            .options
            .clip(rough(&normed, self.design).min(moments(&normed, inverse_size_mean)));
        let mu = if self.linear_mu {
            linear_mu(counts, self.size_factors, self.design, self.options.min_mu)
        } else {
            irls(
                counts,
                self.size_factors,
                self.design,
                start,
                self.options.glm(),
            )
            .mu
            .iter()
            .map(|mu| mu.max(self.options.min_mu))
            .collect()
        };
        let (dispersion, _) = alpha_mle(
            counts,
            self.design,
            &mu,
            start,
            self.options.bounds(),
            Regularisation {
                prior_variance: None,
            },
        );
        Genewise {
            mu,
            dispersion: self.options.clip(dispersion),
        }
    }

    /// The MAP dispersion (or the gene-wise one for an outlier gene) and the GLM fit.
    fn map_and_glm(
        &self,
        counts: &[f64],
        genewise: &Genewise,
        fitted: f64,
        prior: &Prior,
    ) -> (f64, GlmFit) {
        let (map, _) = alpha_mle(
            counts,
            self.design,
            &genewise.mu,
            fitted,
            self.options.bounds(),
            Regularisation {
                prior_variance: Some(prior.variance),
            },
        );
        let outlier =
            genewise.dispersion.ln() > fitted.ln() + 2.0 * prior.squared_log_residual.sqrt();
        let dispersion = if outlier {
            genewise.dispersion
        } else {
            self.options.clip(map)
        };
        let fit = irls(
            counts,
            self.size_factors,
            self.design,
            dispersion,
            self.options.glm(),
        );
        (dispersion, fit)
    }
}

struct Prior {
    squared_log_residual: f64,
    variance: f64,
}

/// Median-of-ratios size factors (PyDESeq2's `deseq2_norm`) over the genes with no
/// zero count.
fn size_factors(counts: &Counts) -> Result<Vec<f64>, FitProblem> {
    let n = counts.n_samples;
    let mut log_ratios: Vec<Vec<f64>> = vec![Vec::new(); n];
    for gene in 0..counts.n_features() {
        let row = counts.gene(gene);
        if row.iter().any(|count| *count <= 0.0) {
            continue;
        }
        let logs: Vec<f64> = row.iter().map(|count| count.ln()).collect();
        let log_mean = logs.iter().sum::<f64>() / n as f64;
        for (sample, log) in logs.iter().enumerate() {
            log_ratios[sample].push(log - log_mean);
        }
    }
    if log_ratios.first().is_none_or(Vec::is_empty) {
        return Err(FitProblem::NoGeneWithoutZeros);
    }
    Ok(log_ratios
        .iter()
        .map(|ratios| median(ratios).exp())
        .collect())
}

/// Fit `counts` (every gene) on `design`.
pub(crate) fn fit(
    counts: &Counts,
    design: &Design,
    options: FitOptions,
) -> Result<Fit, FitProblem> {
    let n = counts.n_samples;
    // PyDESeq2 enforces max(max_disp, n_samples) (`DeseqDataSet.max_disp`).
    let options = FitOptions {
        max_disp: options.max_disp.max(n as f64),
        ..options
    };
    let width = design.width();
    if n <= width {
        return Err(FitProblem::NoReplicates {
            samples: n,
            coefficients: width,
        });
    }
    let n_features = counts.n_features();
    let size_factors = size_factors(counts)?;
    let model = Model {
        design,
        size_factors: &size_factors,
        options,
        linear_mu: design.row_groups().1 == width,
    };
    let inverse_size_mean = size_factors.iter().map(|size| 1.0 / size).sum::<f64>() / n as f64;
    let mut normed_means: Vec<f64> = (0..n_features)
        .map(|gene| model.normed(counts.gene(gene)).iter().sum::<f64>() / n as f64)
        .collect();
    let non_zero: Vec<usize> = (0..n_features)
        .filter(|&gene| counts.gene(gene).iter().any(|count| *count != 0.0))
        .collect();
    let genewise: Vec<Genewise> = non_zero
        .par_iter()
        .map(|&gene| model.genewise(counts.gene(gene), inverse_size_mean))
        .collect();
    let genewise_dispersions: Vec<f64> = genewise.iter().map(|g| g.dispersion).collect();
    let means: Vec<f64> = non_zero.iter().map(|&gene| normed_means[gene]).collect();
    let trend = fit_trend(&genewise_dispersions, &means, options.min_disp);
    let fitted: Vec<f64> = means.iter().map(|mean| trend.at(*mean)).collect();
    let (squared_log_residual, variance) = prior(
        &genewise_dispersions,
        &fitted,
        options.min_disp,
        (n - width) as f64,
    );
    let prior = Prior {
        squared_log_residual,
        variance,
    };
    let fits: Vec<(f64, GlmFit)> = non_zero
        .par_iter()
        .zip(&genewise)
        .zip(&fitted)
        .map(|((&gene, genewise), &fitted)| {
            model.map_and_glm(counts.gene(gene), genewise, fitted, &prior)
        })
        .collect();
    let mut coefficients = vec![vec![f64::NAN; width]; n_features];
    let mut dispersions = vec![f64::NAN; n_features];
    for (&gene, (dispersion, fit)) in non_zero.iter().zip(&fits) {
        coefficients[gene].clone_from(&fit.beta);
        dispersions[gene] = *dispersion;
    }
    // Cook's distances (samples x genes), `NaN` for the genes with no count.
    let (row_groups, n_row_groups) = design.row_groups();
    let three_or_more = design.replicated(3);
    let robust_groups: Vec<Option<usize>> = row_groups
        .iter()
        .zip(&three_or_more)
        .map(|(group, kept)| kept.then_some(*group))
        .collect();
    let mut cooks = vec![f64::NAN; n_features * n];
    for (&gene, (_, fit)) in non_zero.iter().zip(&fits) {
        let normed = model.normed(counts.gene(gene));
        let robust = robust_moments(&normed, &robust_groups, n_row_groups);
        for sample in 0..n {
            let mu = fit.mu[sample];
            let residual = counts.gene(gene)[sample] - mu;
            let hat = fit.hat_diagonals[sample];
            cooks[gene * n + sample] = residual * residual / (mu * mu * robust + mu) / width as f64
                * (hat / ((1.0 - hat) * (1.0 - hat)));
        }
    }
    let cutoff = f_quantile(0.99, width as f64, (n - width) as f64);
    let mut new_all_zero = vec![false; n_features];
    let mut used_cooks = cooks.clone();
    let replaceable = design.replicated(options.min_replicates);
    if options.refit_cooks && replaceable.iter().any(|kept| *kept) {
        let replaced: Vec<usize> = non_zero
            .iter()
            .copied()
            .filter(|&gene| (0..n).any(|sample| cooks[gene * n + sample] > cutoff))
            .collect();
        let mut refitted = Vec::new();
        let mut replaced_counts = Vec::new();
        for &gene in &replaced {
            let row = counts.gene(gene);
            let normed = model.normed(row);
            let base = trimmed_mean(&normed, 0.2);
            let new_row: Vec<f64> = (0..n)
                .map(|sample| {
                    if replaceable[sample] && cooks[gene * n + sample] > cutoff {
                        (base * size_factors[sample]).trunc()
                    } else {
                        row[sample]
                    }
                })
                .collect();
            if new_row.iter().all(|count| *count == 0.0) {
                new_all_zero[gene] = true;
                normed_means[gene] = 0.0;
                coefficients[gene] = vec![0.0; width];
            } else {
                refitted.push(gene);
                replaced_counts.push(new_row);
            }
        }
        let refits: Vec<(f64, f64, GlmFit)> = replaced_counts
            .par_iter()
            .map(|row| {
                let genewise = model.genewise(row, inverse_size_mean);
                let mean = model.normed(row).iter().sum::<f64>() / n as f64;
                let (dispersion, fit) = model.map_and_glm(row, &genewise, trend.at(mean), &prior);
                (mean, dispersion, fit)
            })
            .collect();
        for (&gene, (mean, dispersion, fit)) in refitted.iter().zip(refits) {
            normed_means[gene] = mean;
            dispersions[gene] = dispersion;
            coefficients[gene] = fit.beta;
            for sample in 0..n {
                if replaceable[sample] {
                    used_cooks[gene * n + sample] = 0.0;
                }
            }
        }
    }
    let two_groups = width == 2 && n_row_groups == 2;
    let cooks_outlier: Vec<bool> = (0..n_features)
        .map(|gene| {
            let outlier = (0..n)
                .any(|sample| three_or_more[sample] && used_cooks[gene * n + sample] > cutoff);
            if !outlier || !two_groups {
                return outlier;
            }
            // The largest Cook's distance's sample (the first of ties).
            let mut largest = 0;
            for sample in 1..n {
                if cooks[gene * n + sample] > cooks[gene * n + largest] {
                    largest = sample;
                }
            }
            let row = counts.gene(gene);
            row.iter().filter(|count| **count > row[largest]).count() < 3
        })
        .collect();
    Ok(Fit {
        size_factors,
        normed_means,
        coefficients,
        dispersions,
        new_all_zero,
        cooks_outlier,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn size_factors_are_medians_of_ratios() {
        // Sample 2 is sample 1 doubled: size factors 1/sqrt(2) and sqrt(2).
        let counts = Counts {
            n_samples: 2,
            values: vec![10.0, 20.0, 5.0, 10.0, 0.0, 7.0],
        };
        let factors = size_factors(&counts).unwrap_or_default();
        assert!((factors[0] - 0.5_f64.sqrt()).abs() < 1e-15);
        assert!((factors[1] - 2.0_f64.sqrt()).abs() < 1e-15);
        let zeros = Counts {
            n_samples: 2,
            values: vec![0.0, 1.0],
        };
        assert_eq!(size_factors(&zeros), Err(FitProblem::NoGeneWithoutZeros));
    }
}
