//! Differential abundance (issue #93): whether the share of the cells that each group takes in
//! a sample differs between conditions, as `propeller` of the R package speckle (Phipson et al.
//! 2022).
//!
//! Does: count the cells of every group in every sample; transform the shares (logit, with half
//! a cell added to every count, or the arcsine of the square root); fit each group's values with
//! one linear model (intercept, each covariate's levels, the condition's levels) and test, with
//! limma's moderated variances (`moderated_variance.rs`), one condition against another (t) or
//! all conditions at once (F). The samples are the replicates, not the cells.
//! A cell without a group or without a sample is left out, as if filtered away.
//! Does not: read the columns (cytoplex-py does), take covariates that are numbers (each is a
//! factor), follow the variance's trend with the share (speckle's `trend`, off by default), or
//! test neighbourhoods of cells (Milo).

use std::collections::HashSet;
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::{Member, Output, Plan};
use polars::prelude::{Column, DataFrame, IntoColumn, NamedFrom, Series};

use crate::deseq2_glm::{Design, dot, inverse, solve};
use crate::distributions::{benjamini_hochberg, f_upper_tail, student_two_sided};
use crate::group_labels::{NO_GROUP, label_groups};
use crate::moderated_variance::{Moderated, moderate};

/// The columns of the frame that compares two conditions, in order: `group` a string, the
/// rest `Float64`.
pub const PROPELLER_COLUMNS: [&str; 8] = [
    "group",
    "overall_share",
    "test_share",
    "reference_share",
    "share_ratio",
    "statistic",
    "p_value",
    "adjusted_p_value",
];

/// The columns of the frame that compares all conditions at once.
pub const PROPELLER_ALL_COLUMNS: [&str; 5] = [
    "group",
    "overall_share",
    "statistic",
    "p_value",
    "adjusted_p_value",
];

const FUNCTION: &str = "differential_abundance";

/// How the shares are transformed before the fit.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ShareTransform {
    /// `ln(p / (1 - p))` of the shares with 0.5 added to every count (`"logit"`).
    Logit,
    /// `asin(sqrt(p))` (`"arcsine"`, speckle's `"asin"`).
    Arcsine,
}

/// The arguments of `Atlas.differential_abundance`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Propeller {
    /// The cell column holding the condition of each cell's sample.
    pub condition: String,
    /// The cell column whose values are the groups.
    pub groupby: String,
    /// The cell column naming each cell's sample.
    pub sample: String,
    /// The condition tested; `None` with `reference` compares all conditions.
    pub test: Option<String>,
    /// The condition it is compared with.
    pub reference: Option<String>,
    /// Cell columns of further categorical factors, one value per sample.
    pub covariates: Vec<String>,
    /// The transform of the shares.
    pub transform: ShareTransform,
    /// Whether groups with an outlying variance are moderated less.
    pub robust: bool,
}

/// The samples of a run: their counts and their level of each factor.
struct Samples {
    /// The groups with a cell counted, in order.
    groups: Vec<String>,
    /// Cells per group and sample, group-major.
    counts: Vec<f64>,
    /// Cells per sample.
    totals: Vec<f64>,
    /// The condition, then each covariate.
    factors: Vec<Factor>,
}

struct Factor {
    /// The levels some sample has, in order.
    levels: Vec<String>,
    /// Each sample's position among them.
    of_sample: Vec<usize>,
}

/// The test of one group.
struct Tested {
    statistic: f64,
    p_value: f64,
}

impl Propeller {
    /// The columns of the frame these arguments give.
    pub fn frame_columns(&self) -> &'static [&'static str] {
        if self.test.is_some() {
            &PROPELLER_COLUMNS
        } else {
            &PROPELLER_ALL_COLUMNS
        }
    }

    /// The cell columns read: the groups, the samples, the condition and the covariates.
    pub fn cell_columns(&self) -> Vec<&str> {
        [&self.groupby, &self.sample, &self.condition]
            .into_iter()
            .chain(&self.covariates)
            .map(String::as_str)
            .collect()
    }

    /// Check the arguments against each other and `plan` without reading data; the members
    /// the test reads.
    ///
    /// # Errors
    /// `CP-E215` for one of `test` and `reference` without the other, both the same, or a
    /// column named twice; `CP-E109` for a column that is not in the plan.
    pub fn check(&self, plan: &Arc<Plan>) -> Result<Vec<Member>, CytoplexError> {
        let missing = match (&self.test, &self.reference) {
            (Some(_), None) => Some("reference"),
            (None, Some(_)) => Some("test"),
            _ => None,
        };
        if let Some(parameter) = missing {
            return Err(invalid(
                parameter,
                "None",
                "test and reference go together",
                "a level of the condition column for both, or neither to compare all conditions",
            ));
        }
        if let (Some(test), Some(reference)) = (&self.test, &self.reference)
            && test == reference
        {
            return Err(invalid(
                "reference",
                &format!("'{reference}'"),
                "it is the level tested, so there is nothing to compare",
                "another level of the condition column",
            ));
        }
        let named = [
            ("condition", &self.condition),
            ("groupby", &self.groupby),
            ("sample", &self.sample),
        ];
        let mut seen = HashSet::new();
        for (parameter, name) in named
            .into_iter()
            .chain(self.covariates.iter().map(|name| ("covariates", name)))
        {
            if !seen.insert(name) {
                return Err(invalid(
                    parameter,
                    &format!("'{name}'"),
                    "the column is named twice",
                    "distinct cell columns for the condition, the groups, the samples and each \
                     covariate",
                ));
            }
        }
        let members: Vec<Member> = self
            .cell_columns()
            .into_iter()
            .map(|name| Member::CellColumn(name.to_owned()))
            .collect();
        Output::members(plan, members.clone())?;
        Ok(members)
    }

    fn refused(&self, problem: String, fix: &str) -> CytoplexError {
        CytoplexError::AbundanceSamples {
            condition: self.condition.clone(),
            problem,
            fix: fix.to_owned(),
        }
    }

    /// Count the cells of `columns` ([`Propeller::cell_columns`], in that order).
    fn samples(&self, columns: &[Column]) -> Result<Samples, CytoplexError> {
        let labels = columns
            .iter()
            .map(label_groups)
            .collect::<Result<Vec<_>, _>>()?;
        let [groups, samples, factors @ ..] = labels.as_slice() else {
            return Err(self.refused("no column was read".to_owned(), "report a bug"));
        };
        let ((groups, group_of), (samples, sample_of)) = (groups, samples);
        // Each sample's level of each factor, which every one of its cells must share.
        let mut levels: Vec<Vec<Option<u32>>> = vec![vec![None; samples.len()]; factors.len()];
        for ((levels, (names, level_of)), column) in
            levels.iter_mut().zip(factors).zip(&columns[2..])
        {
            for (&sample, &level) in sample_of.iter().zip(level_of) {
                if sample == NO_GROUP {
                    continue;
                }
                let sample = sample as usize;
                let first = *levels[sample].get_or_insert(level);
                if first != level {
                    let name = |level: u32| match names.get(level as usize) {
                        Some(name) => format!("'{name}'"),
                        None => "no value".to_owned(),
                    };
                    return Err(self.refused(
                        format!(
                            "sample '{}' has cells with {} and with {} in column '{}', and a \
                             sample is one replicate of one condition",
                            samples[sample],
                            name(first),
                            name(level),
                            column.name()
                        ),
                        "name the samples apart, for example by a column that joins the donor \
                         and the condition, or fill in the missing values",
                    ));
                }
            }
            if let Some(sample) = levels.iter().position(|level| *level == Some(NO_GROUP)) {
                return Err(self.refused(
                    format!(
                        "sample '{}' has no value in column '{}'",
                        samples[sample],
                        column.name()
                    ),
                    "drop the samples without one first \
                     (filter(cell_column(...).is_not_null()))",
                ));
            }
        }
        let n_samples = samples.len();
        let mut counts = vec![0.0; groups.len() * n_samples];
        let mut totals = vec![0.0; n_samples];
        for (&group, &sample) in group_of.iter().zip(sample_of) {
            if group != NO_GROUP && sample != NO_GROUP {
                counts[group as usize * n_samples + sample as usize] += 1.0;
                totals[sample as usize] += 1.0;
            }
        }
        if totals.iter().all(|total| *total <= 0.0) {
            return Err(self.refused(
                format!(
                    "no cell has a value in both '{}' and '{}'",
                    self.groupby, self.sample
                ),
                "pass columns with a label for the cells to count",
            ));
        }
        if let Some(sample) = totals.iter().position(|total| *total <= 0.0) {
            return Err(self.refused(
                format!(
                    "no cell of sample '{}' has a value in column '{}', so the sample has no \
                     shares",
                    samples[sample], self.groupby
                ),
                "label the cells of that sample, or drop it with a filter",
            ));
        }
        if totals.iter().all(|total| *total <= 1.0) {
            return Err(self.refused(
                format!(
                    "every sample of column '{}' has a single cell, and cells are not \
                     independent replicates",
                    self.sample
                ),
                "pass the column that names the donor, mouse or library each cell comes from",
            ));
        }
        // A group whose cells all lack a sample is none of the samples'.
        let counted: Vec<usize> = (0..groups.len())
            .filter(|group| {
                counts[group * n_samples..(group + 1) * n_samples]
                    .iter()
                    .any(|count| *count > 0.0)
            })
            .collect();
        Ok(Samples {
            groups: counted.iter().map(|&group| groups[group].clone()).collect(),
            counts: counted
                .iter()
                .flat_map(|group| &counts[group * n_samples..(group + 1) * n_samples])
                .copied()
                .collect(),
            totals,
            factors: factors
                .iter()
                .zip(&levels)
                .map(|((names, _), levels)| Factor::new(names, levels))
                .collect(),
        })
    }

    /// The position of the levels `test` and `reference` among the conditions, if given.
    fn compared(&self, condition: &Factor) -> Result<Option<(usize, usize)>, CytoplexError> {
        let position = |parameter: &str, level: &String| {
            condition
                .levels
                .iter()
                .position(|other| other == level)
                .ok_or_else(|| CytoplexError::InvalidChoice {
                    function: FUNCTION.to_owned(),
                    parameter: parameter.to_owned(),
                    value: format!("'{level}'"),
                    accepted: condition.levels.clone(),
                })
        };
        match (&self.test, &self.reference) {
            (Some(test), Some(reference)) => Ok(Some((
                position("test", test)?,
                position("reference", reference)?,
            ))),
            _ => Ok(None),
        }
    }

    /// The design (intercept, the covariates' levels but the first, the conditions but
    /// `baseline`) and, for each condition but `baseline`, its coefficient.
    fn design(
        &self,
        samples: &Samples,
        baseline: usize,
    ) -> Result<(Design, Vec<(usize, usize)>), CytoplexError> {
        let (condition, covariates) = (&samples.factors[0], &samples.factors[1..]);
        let mut terms: Vec<(&Factor, usize)> = covariates
            .iter()
            .flat_map(|factor| (1..factor.levels.len()).map(move |level| (factor, level)))
            .collect();
        let mut coefficients = Vec::new();
        for level in (0..condition.levels.len()).filter(|level| *level != baseline) {
            terms.push((condition, level));
            coefficients.push((level, terms.len()));
        }
        let (n_samples, width) = (samples.totals.len(), terms.len() + 1);
        if n_samples <= width {
            return Err(self.refused(
                format!(
                    "{n_samples} samples for {width} coefficients leave no replicate to \
                     estimate a variance"
                ),
                "add samples, or drop a covariate",
            ));
        }
        let rows: Vec<Vec<f64>> = (0..n_samples)
            .map(|sample| {
                std::iter::once(1.0)
                    .chain(terms.iter().map(|(factor, level)| {
                        f64::from(u8::from(factor.of_sample[sample] == *level))
                    }))
                    .collect()
            })
            .collect();
        let design = Design::new(&rows, width);
        if !design.full_rank() {
            return Err(self.refused(
                "the design (intercept, covariates, condition) does not have full rank: a \
                 covariate's levels coincide with others or with the condition's"
                    .to_owned(),
                "drop the covariate that repeats another factor",
            ));
        }
        Ok((design, coefficients))
    }

    /// Test the cells of `columns`, the values of [`Propeller::cell_columns`] in that order:
    /// one row per group with a cell counted, in the groups' order (an `Enum`'s categories,
    /// numbers by value, else as text), with [`Propeller::frame_columns`]. A statistic of 0
    /// over 0 is null.
    ///
    /// # Errors
    /// `CP-E136` for samples that cannot be compared: one with two conditions, without one or
    /// without a labelled cell, samples of a single cell each, fewer than two conditions, a condition with one sample, one
    /// group only, a design without full rank or replicates, or shares that do not vary;
    /// `CP-E214` for a `test` or `reference` that is no sample's condition; `CP-E113` for a
    /// column that cannot be read as text.
    pub fn run(&self, columns: &[Column]) -> Result<DataFrame, CytoplexError> {
        let samples = self.samples(columns)?;
        let condition = &samples.factors[0];
        let compared = self.compared(condition)?;
        if condition.levels.len() < 2 {
            return Err(self.refused(
                format!("every sample has the condition '{}'", condition.levels[0]),
                "keep the samples of two conditions or more",
            ));
        }
        for (level, name) in condition.levels.iter().enumerate() {
            if condition.of_sample.iter().filter(|l| **l == level).count() < 2 {
                return Err(self.refused(
                    format!(
                        "condition '{name}' has a single sample, which does not show how much \
                         samples of one condition differ"
                    ),
                    "add a sample of that condition, or drop the condition with a filter",
                ));
            }
        }
        if let [group] = samples.groups.as_slice() {
            return Err(self.refused(
                format!(
                    "every cell is in the group '{group}' of column '{}', so its share is \
                     always 1",
                    self.groupby
                ),
                "group the cells by a column with two values or more",
            ));
        }
        let (design, coefficients) =
            self.design(&samples, compared.map_or(0, |(_, reference)| reference))?;
        let tested: Vec<usize> = coefficients
            .iter()
            .filter(|(level, _)| compared.is_none_or(|(test, _)| test == *level))
            .map(|(_, coefficient)| *coefficient)
            .collect();
        let results = self.test(&samples, &design, &tested, compared.is_some())?;
        self.frame(&samples, compared, &results)
            .map_err(|error| CytoplexError::CorruptTable {
                path: FUNCTION.to_owned(),
                problem: error.to_string(),
            })
    }

    /// Fit every group and test that its coefficients `tested` are 0: the t statistic of the
    /// only one if `signed`, else their F statistic.
    fn test(
        &self,
        samples: &Samples,
        design: &Design,
        tested: &[usize],
        signed: bool,
    ) -> Result<Vec<Tested>, CytoplexError> {
        let (n_samples, width) = (design.n_samples(), design.width());
        let singular = || self.refused("the design is singular".to_owned(), "drop a covariate");
        let gram = design.weighted_gram(&vec![1.0; n_samples]);
        let unscaled = inverse(&gram, width).ok_or_else(singular)?;
        let unscaled = unscaled.as_slice();
        let covariance: Vec<f64> = tested
            .iter()
            .flat_map(|row| {
                tested
                    .iter()
                    .map(move |column| unscaled[row * width + column])
            })
            .collect();
        let df = (n_samples - width) as f64;
        let mut variances = Vec::with_capacity(samples.groups.len());
        let mut effects: Vec<Vec<f64>> = Vec::with_capacity(samples.groups.len());
        for group in 0..samples.groups.len() {
            let values = self.transformed(samples, group);
            let fitted = design.least_squares(&values).ok_or_else(singular)?;
            // Below this, a number is what rounding leaves of 0.
            let noise = 64.0
                * f64::EPSILON
                * values
                    .iter()
                    .fold(0.0_f64, |most, value| most.max(value.abs()));
            let clean = |value: f64| if value.abs() <= noise { 0.0 } else { value };
            variances.push(
                values
                    .iter()
                    .zip(design.times(&fitted))
                    .map(|(value, fit)| clean(value - fit).powi(2))
                    .sum::<f64>()
                    / df,
            );
            effects.push(tested.iter().map(|&index| clean(fitted[index])).collect());
        }
        let Moderated {
            variances,
            prior_df,
        } = moderate(&variances, df, self.robust).ok_or_else(|| {
            self.refused(
                "half of the groups or more have the same share in all samples of a condition, \
                 so there is no variance to test against"
                    .to_owned(),
                "check that the sample column names real samples, not copies of one",
            )
        })?;
        // limma: no more degrees of freedom than all groups have together.
        let pooled = df * variances.len() as f64;
        effects
            .iter()
            .zip(variances.iter().zip(&prior_df))
            .map(|(effect, (variance, prior_df))| {
                Ok(if let [effect] = effect.as_slice() {
                    let t = effect / (covariance[0] * variance).sqrt();
                    Tested {
                        statistic: if signed { t } else { t * t },
                        p_value: student_two_sided(t, (df + prior_df).min(pooled)),
                    }
                } else {
                    let size = effect.len();
                    let scaled = solve(&covariance, effect, size).ok_or_else(singular)?;
                    let f = dot(effect, &scaled) / size as f64 / variance;
                    Tested {
                        statistic: f,
                        p_value: f_upper_tail(f, size as f64, df + prior_df),
                    }
                })
            })
            .collect()
    }

    /// The transformed shares of `group`, one per sample.
    fn transformed(&self, samples: &Samples, group: usize) -> Vec<f64> {
        let n_groups = samples.groups.len() as f64;
        samples
            .of_group(group)
            .iter()
            .zip(&samples.totals)
            .map(|(count, total)| match self.transform {
                ShareTransform::Logit => {
                    ((count + 0.5) / (total - count + 0.5 * (n_groups - 1.0))).ln()
                }
                ShareTransform::Arcsine => (count / total).sqrt().asin(),
            })
            .collect()
    }

    fn frame(
        &self,
        samples: &Samples,
        compared: Option<(usize, usize)>,
        results: &[Tested],
    ) -> Result<DataFrame, polars::prelude::PolarsError> {
        let n_groups = samples.groups.len();
        let all: f64 = samples.totals.iter().sum();
        let overall = (0..n_groups)
            .map(|group| samples.of_group(group).iter().sum::<f64>() / all)
            .collect();
        let p_values: Vec<f64> = results.iter().map(|result| result.p_value).collect();
        let mut values: Vec<Vec<f64>> = vec![overall];
        if let Some((test, reference)) = compared {
            let shares = |level: usize| -> Vec<f64> {
                (0..n_groups)
                    .map(|group| samples.mean_share(group, level))
                    .collect()
            };
            let (test, reference) = (shares(test), shares(reference));
            let ratio = test.iter().zip(&reference).map(|(a, b)| a / b).collect();
            values.extend([test, reference, ratio]);
        }
        values.push(results.iter().map(|result| result.statistic).collect());
        // Without a p-value, no adjusted one: the correction counts the tests made.
        let made: Vec<f64> = p_values.iter().copied().filter(|p| !p.is_nan()).collect();
        let mut corrected = benjamini_hochberg(&made).into_iter();
        let adjusted = p_values
            .iter()
            .map(|p| {
                if p.is_nan() {
                    f64::NAN
                } else {
                    corrected.next().unwrap_or(f64::NAN)
                }
            })
            .collect();
        values.extend([p_values, adjusted]);
        let names = self.frame_columns();
        let mut columns = vec![Series::new(names[0].into(), &samples.groups).into_column()];
        columns.extend(names[1..].iter().zip(values).map(|(name, values)| {
            let values: Vec<Option<f64>> = values
                .into_iter()
                .map(|value| (!value.is_nan()).then_some(value))
                .collect();
            Series::new((*name).into(), values).into_column()
        }));
        DataFrame::new(n_groups, columns)
    }
}

impl Factor {
    /// The factor whose level each sample has among `names`; every sample has one.
    fn new(names: &[String], levels: &[Option<u32>]) -> Self {
        let chosen: Vec<usize> = levels
            .iter()
            .flatten()
            .map(|&level| level as usize)
            .collect();
        let used: Vec<usize> = (0..names.len())
            .filter(|level| chosen.contains(level))
            .collect();
        Self {
            levels: used.iter().map(|&level| names[level].clone()).collect(),
            of_sample: chosen
                .iter()
                .map(|level| used.partition_point(|other| other < level))
                .collect(),
        }
    }
}

impl Samples {
    /// The cells of `group` in each sample.
    fn of_group(&self, group: usize) -> &[f64] {
        let n_samples = self.totals.len();
        &self.counts[group * n_samples..(group + 1) * n_samples]
    }

    /// The mean of the shares of `group` in the samples of condition `level`.
    fn mean_share(&self, group: usize, level: usize) -> f64 {
        let shares: Vec<f64> = self
            .of_group(group)
            .iter()
            .zip(&self.totals)
            .zip(&self.factors[0].of_sample)
            .filter(|(_, of_sample)| **of_sample == level)
            .map(|((count, total), _)| count / total)
            .collect();
        shares.iter().sum::<f64>() / shares.len() as f64
    }
}

fn invalid(parameter: &str, value: &str, problem: &str, accepted: &str) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: FUNCTION.to_owned(),
        parameter: parameter.to_owned(),
        value: value.to_owned(),
        problem: problem.to_owned(),
        accepted: accepted.to_owned(),
    }
}
