//! Pseudobulk differential expression (task 6.20): DESeq2's negative-binomial Wald
//! test on an atlas whose cells are pseudobulk samples (an `aggregate` of counts).
//!
//! Does: [`deseq2`] streams the plan once, holding each sample's row of the layer
//! (sparse) and its condition and covariate labels; checks the counts are whole,
//! non-negative numbers; builds the design (intercept, each covariate's levels but its
//! first, the condition's levels but `reference`, levels in scanpy's category order);
//! keeps the features edgeR's `filterByExpr` keeps (grouped by condition), when asked; fits
//! them as PyDESeq2 0.7's `DeseqDataSet(...).deseq2()` (`deseq2_fit.rs`) and tests
//! `test` against `reference` as its `DeseqStats(...).summary()` (`deseq2_wald.rs`).
//! The result is one row per feature kept, in feature order: [`DESEQ2_COLUMNS`], a `NaN` of
//! PyDESeq2 as null. The fit holds the samples x kept features matrix in `f64`
//! (pseudobulk samples are few); features are fitted in parallel on the run's thread pool,
//! the same bits at any thread count (R11).
//! Does not: aggregate cells into samples (`Plan::aggregate`), shrink fold changes
//! (apeglm), or fit continuous covariates (every covariate is categorical).

use std::collections::HashSet;
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_exec::{CellValues, ExecuteOptions, Pipeline, scan_source};
use cytoplex_plan::{Member, OptimizeOptions, Output, PhysicalOptions, Plan, physical_plan};
use polars::prelude::{DataFrame, IntoColumn, NamedFrom, Series};

use crate::deseq2_fit::{Counts, FitOptions, FitProblem, fit};
use crate::deseq2_glm::Design;
use crate::deseq2_wald::wald;
use crate::filter_by_expression::FilterByExpression;
use crate::group_labels::GroupColumn;

/// The columns of [`deseq2`]'s frame, in order (PyDESeq2's `baseMean`,
/// `log2FoldChange`, `lfcSE`, `stat`, `pvalue`, `padj`).
pub const DESEQ2_COLUMNS: [&str; 7] = [
    "feature_id",
    "base_mean",
    "log2_fold_change",
    "log2_fold_change_se",
    "statistic",
    "p_value",
    "adjusted_p_value",
];

const FUNCTION: &str = "differential_expression";

/// The arguments of [`deseq2`].
#[derive(Debug, Clone, PartialEq)]
pub struct Deseq2 {
    /// The cell column holding each sample's condition.
    pub condition: String,
    /// The condition level tested.
    pub test: String,
    /// The condition level it is compared with (the log fold change's denominator).
    pub reference: String,
    /// Cell columns of further categorical factors in the design.
    pub covariates: Vec<String>,
    /// The layer of counts; `None` takes the plan's input layer
    /// ([`Plan::input_layer`]).
    pub layer: Option<String>,
    /// edgeR's `filterByExpr` before the fit, or none.
    pub filter_by_expression: Option<FilterByExpression>,
    /// The significance level independent filtering optimises.
    pub alpha: f64,
}

impl Deseq2 {
    /// Test `test` against `reference` in `condition`, with PyDESeq2's and edgeR's
    /// defaults otherwise.
    pub fn new(
        condition: impl Into<String>,
        test: impl Into<String>,
        reference: impl Into<String>,
    ) -> Self {
        Self {
            condition: condition.into(),
            test: test.into(),
            reference: reference.into(),
            covariates: Vec::new(),
            layer: None,
            filter_by_expression: Some(FilterByExpression::default()),
            alpha: 0.05,
        }
    }

    /// Check the arguments against each other and `plan` without reading data: the
    /// layer and every column must be in the plan's output.
    ///
    /// # Errors
    /// `CP-E215` for `test` equal to `reference`, a covariate repeated or equal to
    /// `condition`, `alpha` outside `(0, 1)`, a negative `filter_by_expression` setting or
    /// `min_proportion` outside `[0, 1]`; `CP-E109` and `CP-E211` for the layer and columns.
    pub fn check(&self, plan: &Arc<Plan>) -> Result<(), CytoplexError> {
        if self.test == self.reference {
            return Err(invalid(
                "reference",
                &format!("'{}'", self.reference),
                "it is the level tested, so there is nothing to compare",
                "another level of the condition column",
            ));
        }
        let mut seen = HashSet::new();
        for covariate in &self.covariates {
            if covariate == &self.condition || !seen.insert(covariate) {
                return Err(invalid(
                    "covariates",
                    &format!("'{covariate}'"),
                    "a covariate is repeated or is the condition column",
                    "distinct cell columns other than the condition",
                ));
            }
        }
        if !(self.alpha > 0.0 && self.alpha < 1.0) {
            return Err(invalid(
                "alpha",
                &self.alpha.to_string(),
                "a significance level is a probability strictly between 0 and 1",
                "a float in (0, 1), such as 0.05",
            ));
        }
        if let Some(rule) = &self.filter_by_expression {
            for (name, value) in [
                ("min_count", rule.min_count),
                ("min_total_count", rule.min_total_count),
                ("large_n", rule.large_n),
            ] {
                if !(value >= 0.0 && value.is_finite()) {
                    return Err(invalid(
                        name,
                        &value.to_string(),
                        "filter_by_expression's thresholds are non-negative",
                        "a non-negative number",
                    ));
                }
            }
            if !(0.0..=1.0).contains(&rule.min_proportion) {
                return Err(invalid(
                    "min_proportion",
                    &rule.min_proportion.to_string(),
                    "it is a proportion of samples",
                    "a float from 0 to 1",
                ));
            }
        }
        self.output(plan).map(|_| ())
    }

    fn output(&self, plan: &Arc<Plan>) -> Result<(String, Output), CytoplexError> {
        let layer = plan.input_layer(FUNCTION, self.layer.as_deref())?;
        let mut members = vec![
            Member::Layer(layer.clone()),
            Member::CellColumn(self.condition.clone()),
        ];
        members.extend(self.covariates.iter().cloned().map(Member::CellColumn));
        Ok((layer, Output::members(plan, members)?))
    }

    fn data_error(&self, problem: String, fix: &str) -> CytoplexError {
        CytoplexError::PseudobulkSamples {
            condition: self.condition.clone(),
            problem,
            fix: fix.to_owned(),
        }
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

/// What one pass over the plan holds: each sample's sparse row and labels.
struct Samples {
    feature_ids: Vec<String>,
    rows: Vec<Vec<(u32, f64)>>,
    /// One label column per factor (the condition, then each covariate), one label
    /// per sample, and each factor's levels in category order.
    labels: Vec<Vec<Option<String>>>,
    levels: Vec<Vec<String>>,
    thread_pool: Arc<rayon::ThreadPool>,
}

fn collect(
    plan: &Arc<Plan>,
    parameters: &Deseq2,
    physical: PhysicalOptions,
    execute: &ExecuteOptions,
) -> Result<Samples, CytoplexError> {
    let (layer, output) = parameters.output(plan)?;
    let physical = physical_plan(
        std::slice::from_ref(&output),
        OptimizeOptions::ALL,
        physical,
    );
    let store = plan.root().source().to_owned();
    let n_stored = plan.root().schema().n_cells;
    let mut columns: Vec<GroupColumn> = std::iter::once(&parameters.condition)
        .chain(&parameters.covariates)
        .map(|name| GroupColumn::new(name, &scan_source(plan.root()), n_stored))
        .collect();
    let corrupt = |problem: String| CytoplexError::CorruptTable {
        path: store.clone(),
        problem,
    };
    let mut stream = Pipeline::new(&physical, 0)?.run(execute.clone())?;
    let feature_ids: Vec<String> = match stream.features() {
        Some(features) => features
            .table()
            .column("feature_id")
            .and_then(|column| column.str().cloned())
            .map(|ids| {
                ids.iter()
                    .map(|id| id.unwrap_or_default().to_owned())
                    .collect()
            })
            .map_err(|error| corrupt(format!("features.parquet: {error}")))?,
        None => plan.features().to_vec(),
    };
    let thread_pool = Arc::clone(stream.thread_pool());
    let mut rows = Vec::new();
    let mut labels: Vec<Vec<Option<String>>> = vec![Vec::new(); columns.len()];
    while let Some(block) = stream.next() {
        let block = block?;
        for (column, out) in columns.iter_mut().zip(labels.iter_mut()) {
            out.extend(
                column
                    .labels(&block)?
                    .iter()
                    .map(|label| label.map(str::to_owned)),
            );
        }
        let Some(values) = block.layers.get(&layer) else {
            return Err(corrupt(format!(
                "the stream does not carry layer '{layer}'"
            )));
        };
        if values.n_features() != feature_ids.len() as u64 {
            return Err(corrupt(format!(
                "a block of layer '{layer}' has {} features, the stream's feature table {}",
                values.n_features(),
                feature_ids.len()
            )));
        }
        let indptr = values.indptr();
        let indices = values.indices();
        for row in 0..indptr.len().saturating_sub(1) {
            let range = usize::try_from(indptr[row]).unwrap_or(usize::MAX)
                ..usize::try_from(indptr[row + 1]).unwrap_or(usize::MAX);
            let entries: Vec<(u32, f64)> = match values.data() {
                CellValues::F32(data) => range
                    .map(|entry| (indices[entry], f64::from(data[entry])))
                    .collect(),
                CellValues::U32(data) => range
                    .map(|entry| (indices[entry], f64::from(data[entry])))
                    .collect(),
            };
            rows.push(entries);
        }
        stream.recycle(block);
    }
    let levels = columns
        .iter()
        .zip(&labels)
        .map(|(column, labels)| {
            let mut levels: Vec<String> = labels
                .iter()
                .flatten()
                .cloned()
                .collect::<HashSet<_>>()
                .into_iter()
                .collect();
            levels.sort_by(|left, right| column.compare(left, right));
            levels
        })
        .collect();
    Ok(Samples {
        feature_ids,
        rows,
        labels,
        levels,
        thread_pool,
    })
}

/// The pseudobulk test of `test` against `reference` (task 6.20): one row per feature
/// kept by `filter_by_expression` (every feature without it), in feature order, with the
/// columns [`DESEQ2_COLUMNS`] (`feature_id` a string, the rest `Float64`, null where
/// PyDESeq2 gives `NaN`: no count at all, a Cook's outlier's p-value, a feature independent
/// filtering drops).
///
/// # Errors
/// Before reading: as [`Deseq2::check`]. While running: any error of the run;
/// `CP-E214` for a `test` or `reference` no sample has; `CP-E129` for a sample with a
/// null label, a count that is negative or not whole, a design without full rank or
/// without a replicate, no feature kept, or every feature with a zero in some sample.
pub fn deseq2(
    plan: &Arc<Plan>,
    parameters: &Deseq2,
    physical: PhysicalOptions,
    execute: &ExecuteOptions,
) -> Result<DataFrame, CytoplexError> {
    parameters.check(plan)?;
    let samples = collect(plan, parameters, physical, execute)?;
    let n_samples = samples.rows.len();
    let factor_names: Vec<&String> = std::iter::once(&parameters.condition)
        .chain(&parameters.covariates)
        .collect();
    for (name, labels) in factor_names.iter().zip(&samples.labels) {
        if let Some(sample) = labels.iter().position(Option::is_none) {
            return Err(parameters.data_error(
                format!("sample {sample} has no value in column '{name}'"),
                "drop the samples with a null label first (filter(cell_column(...).is_not_null()))",
            ));
        }
    }
    let condition_levels = &samples.levels[0];
    for (parameter, level) in [
        ("test", &parameters.test),
        ("reference", &parameters.reference),
    ] {
        if !condition_levels.contains(level) {
            return Err(CytoplexError::InvalidChoice {
                function: FUNCTION.to_owned(),
                parameter: parameter.to_owned(),
                value: format!("'{level}'"),
                accepted: condition_levels.clone(),
            });
        }
    }
    // The design: intercept, covariates' levels but the first, condition's levels but
    // the reference.
    let mut columns: Vec<(usize, String)> = Vec::new();
    for (factor, levels) in samples.levels.iter().enumerate().skip(1) {
        columns.extend(levels.iter().skip(1).map(|level| (factor, level.clone())));
    }
    columns.extend(
        condition_levels
            .iter()
            .filter(|level| **level != parameters.reference)
            .map(|level| (0, level.clone())),
    );
    let width = columns.len() + 1;
    let rows: Vec<Vec<f64>> = (0..n_samples)
        .map(|sample| {
            std::iter::once(1.0)
                .chain(columns.iter().map(|(factor, level)| {
                    let label = samples.labels[*factor][sample].as_deref();
                    if label == Some(level.as_str()) {
                        1.0
                    } else {
                        0.0
                    }
                }))
                .collect()
        })
        .collect();
    let design = Design::new(&rows, width);
    if !design.full_rank() {
        return Err(parameters.data_error(
            "the design (intercept, covariates, condition) does not have full rank: a \
             covariate's levels coincide with others or with the condition's"
                .to_owned(),
            "drop the covariate that repeats another factor",
        ));
    }
    let mut contrast = vec![0.0; width];
    if let Some(position) = columns
        .iter()
        .position(|(factor, level)| *factor == 0 && *level == parameters.test)
    {
        contrast[position + 1] = 1.0;
    }
    // The counts, feature-major, checked whole and non-negative.
    let n_features = samples.feature_ids.len();
    let mut dense = vec![0.0; n_features * n_samples];
    for (sample, row) in samples.rows.iter().enumerate() {
        for &(feature, value) in row {
            if !(value >= 0.0 && value.fract() == 0.0 && value.is_finite()) {
                return Err(parameters.data_error(
                    format!(
                        "the counts must be whole non-negative numbers, and sample {sample} \
                         has {value} for feature '{}'",
                        samples.feature_ids[feature as usize]
                    ),
                    "test a layer of raw counts summed by aggregate(..., how='sum')",
                ));
            }
            dense[feature as usize * n_samples + sample] = value;
        }
    }
    let kept: Vec<usize> = match &parameters.filter_by_expression {
        Some(rule) => {
            let groups: Vec<usize> = samples.labels[0]
                .iter()
                .map(|label| {
                    condition_levels
                        .iter()
                        .position(|level| Some(level) == label.as_ref())
                        .unwrap_or(0)
                })
                .collect();
            rule.keep(&dense, n_samples, &groups)
                .iter()
                .enumerate()
                .filter_map(|(feature, keep)| keep.then_some(feature))
                .collect()
        }
        None => (0..n_features).collect(),
    };
    if kept.is_empty() {
        return Err(parameters.data_error(
            format!("filter_by_expression keeps none of the {n_features} features"),
            "aggregate more cells per sample, or lower min_count and min_total_count",
        ));
    }
    let counts = Counts {
        n_samples,
        values: kept
            .iter()
            .flat_map(|&feature| {
                dense[feature * n_samples..(feature + 1) * n_samples]
                    .iter()
                    .copied()
            })
            .collect(),
    };
    drop(dense);
    let options = FitOptions::default();
    let fitted = samples
        .thread_pool
        .install(|| fit(&counts, &design, options))
        .map_err(|problem| match problem {
            FitProblem::NoReplicates {
                samples,
                coefficients,
            } => parameters.data_error(
                format!(
                    "{samples} samples for {coefficients} coefficients leave no replicate \
                     to estimate a dispersion"
                ),
                "aggregate more samples per condition, or drop a covariate",
            ),
            FitProblem::NoFeatureWithoutZeros => parameters.data_error(
                "every feature has a zero count in some sample, so the median-of-ratios size \
                 factors have no feature to use"
                    .to_owned(),
                "keep only well-expressed features (filter_by_expression=True) or drop samples with \
                 few cells",
            ),
        })?;
    let tests = wald(
        &fitted,
        &design,
        &contrast,
        options.min_mu,
        parameters.alpha,
    );
    let optional = |value: f64| (!value.is_nan()).then_some(value);
    let feature_id: Vec<String> = kept
        .iter()
        .map(|&feature| samples.feature_ids[feature].clone())
        .collect();
    let column =
        |name: &str, values: Vec<Option<f64>>| Series::new(name.into(), values).into_column();
    let [feature_column, base, fold, se, statistic, p_value, adjusted] = DESEQ2_COLUMNS;
    DataFrame::new(
        kept.len(),
        vec![
            Series::new(feature_column.into(), feature_id).into_column(),
            column(base, tests.iter().map(|t| optional(t.base_mean)).collect()),
            column(
                fold,
                tests.iter().map(|t| optional(t.log2_fold_change)).collect(),
            ),
            column(
                se,
                tests.iter().map(|t| optional(t.standard_error)).collect(),
            ),
            column(
                statistic,
                tests.iter().map(|t| optional(t.statistic)).collect(),
            ),
            column(p_value, tests.iter().map(|t| optional(t.p_value)).collect()),
            column(
                adjusted,
                tests.iter().map(|t| optional(t.adjusted_p_value)).collect(),
            ),
        ],
    )
    .map_err(|error| CytoplexError::CorruptTable {
        path: FUNCTION.to_owned(),
        problem: error.to_string(),
    })
}
