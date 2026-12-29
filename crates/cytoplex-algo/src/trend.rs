//! The features that change along a numeric cell column, such as a pseudotime (issue #91).
//!
//! Does: fit each feature's values by least squares with a natural cubic spline of the column
//! (`natural_spline.rs`; R's `splines::ns`) and compare it with the model without the column
//! by an F-test, as R's `anova(lm(y ~ covariates), lm(y ~ covariates + ns(x, df)))`; and give
//! the correlation of the feature with the column, whose sign says whether it rises or falls.
//! In two steps, so that the plan's layer is streamed once: [`TrendDesign`] from the cell
//! columns, then [`ExpressionTrend::run`] over the layer. The spline's functions are made
//! orthonormal and orthogonal to the covariates first, so a feature needs only its products
//! with them, its sum in each combination of the covariates and its sum of squares.
//! A cell whose value is null, `NaN` or infinite, or that lacks a covariate, is left out.
//! Does not: read the cell columns (cytoplex-py does), model counts, account for the pseudotime
//! being computed from the same features, or for cells of one sample being alike.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_exec::{CellBlock, CellValues, ExecuteOptions, Pipeline, check_finite};
use cytoplex_plan::{Member, Output, Plan};
use polars::prelude::{Column, DataFrame, DataType, IntoColumn, NamedFrom, Series};
use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use crate::distributions::{benjamini_hochberg, f_upper_tail};
use crate::group_labels::{NO_GROUP, corrupt, label_groups};
use crate::natural_spline::NaturalSpline;

/// The columns of the frame, in order: `feature_id` a string, the rest `Float64`.
pub const TREND_COLUMNS: [&str; 5] = [
    "feature_id",
    "correlation",
    "statistic",
    "p_value",
    "adjusted_p_value",
];

const FUNCTION: &str = "differential_expression_along";

/// Most combinations of the covariates' values: the sums of every feature are kept for each.
const MAX_COMBINATIONS: usize = 1_000;

/// What is left of a function of the design, relative to its size, below which it is a
/// combination of those before it (the tolerance of R's `lm`).
const RANK_TOLERANCE: f64 = 1e-7;

/// The dtypes of a column that is a number.
const NUMERIC: [&str; 10] = [
    "Int8", "Int16", "Int32", "Int64", "UInt8", "UInt16", "UInt32", "UInt64", "Float32", "Float64",
];

/// The arguments of `Atlas.differential_expression_along`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExpressionTrend {
    /// The numeric cell column.
    pub column: String,
    /// The layer tested; `None` as in [`Plan::input_layer`].
    pub layer: Option<String>,
    /// The functions of the spline beside the constant.
    pub degrees_of_freedom: usize,
    /// Cell columns of categorical factors that both models have.
    pub covariates: Vec<String>,
}

/// The two models over the cells, ready for the features.
#[derive(Debug)]
pub struct TrendDesign {
    /// Each cell's combination of the covariates; [`NO_GROUP`] for a cell left out.
    combination_of: Vec<u32>,
    /// The orthonormal functions of the model without the column, by combination.
    null: Vec<Vec<f64>>,
    n_combinations: usize,
    /// The orthonormal functions the spline adds, `[cell * n_spline + function]`.
    spline: Vec<f64>,
    n_spline: usize,
    n_used: usize,
}

/// [`TrendDesign::memory`] of `n_spline` functions and `n_combinations` of the covariates.
fn memory(n_cells: u64, n_features: u64, n_spline: u64, n_combinations: u64) -> u64 {
    // The functions twice (made, then laid out by cell) and, once per cell, the values, the
    // scaled ones, those sorted, the cells used and their combinations.
    let per_cell = n_spline.saturating_mul(16).saturating_add(40);
    // The sums, the feature's ID and its row of the frame.
    let per_feature = n_spline
        .saturating_add(n_combinations)
        .saturating_mul(8)
        .saturating_add(168);
    n_cells
        .saturating_mul(per_cell)
        .saturating_add(n_features.saturating_mul(per_feature))
}

/// The test of one feature; `NaN` where it is not defined.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Tested {
    correlation: f64,
    statistic: f64,
    p_value: f64,
}

impl ExpressionTrend {
    /// The cell columns read: the numeric one, then the covariates.
    pub fn cell_columns(&self) -> Vec<&str> {
        std::iter::once(&self.column)
            .chain(&self.covariates)
            .map(String::as_str)
            .collect()
    }

    /// Check the arguments against `plan` without reading data; the members that make the
    /// design, and the layer.
    ///
    /// # Errors
    /// `CP-E215` for no degree of freedom, a column that is not a number, a covariate that is
    /// not a category, or a column named twice; `CP-E109` for a member that is not in the
    /// plan; `CP-E211` without a layer and a default layer.
    pub fn check(&self, plan: &Arc<Plan>) -> Result<(Vec<Member>, Member), CytoplexError> {
        if self.degrees_of_freedom == 0 {
            return Err(invalid(
                "degrees_of_freedom",
                "0",
                "a curve needs at least one",
                "an int of 1 (a straight line) or more, such as 5",
            ));
        }
        let mut seen = HashSet::from([&self.column]);
        if let Some(repeated) = self.covariates.iter().find(|name| !seen.insert(name)) {
            return Err(invalid(
                "covariates",
                &format!("'{repeated}'"),
                "a covariate is repeated or is the column tested",
                "distinct cell columns other than the one tested",
            ));
        }
        let members: Vec<Member> = self
            .cell_columns()
            .into_iter()
            .map(|name| Member::CellColumn(name.to_owned()))
            .collect();
        Output::members(plan, members.clone())?;
        let dtype = |name: &str| {
            plan.schema()
                .cells
                .columns
                .iter()
                .find(|column| column.name == name)
                .map(|column| column.dtype.name())
                .unwrap_or_default()
        };
        let own = dtype(&self.column);
        if !NUMERIC.contains(&own) {
            return Err(invalid(
                "column",
                &format!("'{}'", self.column),
                &format!("its values are {own}, not numbers"),
                "a numeric cell column, such as 'dpt_pseudotime' (rank_genes_groups compares \
                 groups)",
            ));
        }
        if let Some(name) = self
            .covariates
            .iter()
            .find(|name| dtype(name).starts_with("Float"))
        {
            return Err(invalid(
                "covariates",
                &format!("'{name}'"),
                "its values are measurements, and a covariate is a factor with few levels",
                "categorical cell columns, such as a batch or a donor",
            ));
        }
        let layer = plan.input_layer(FUNCTION, self.layer.as_deref())?;
        let layer = Member::Layer(layer);
        Output::members(plan, [layer.clone()])?;
        Ok((members, layer))
    }

    /// [`TrendDesign::memory`] for at most `n_cells` and `n_features` without covariates,
    /// before the columns are read.
    pub fn least_memory(&self, n_cells: u64, n_features: u64) -> u64 {
        memory(n_cells, n_features, self.degrees_of_freedom as u64, 1)
    }

    fn refused(&self, problem: String, fix: &str) -> CytoplexError {
        CytoplexError::TrendCells {
            column: self.column.clone(),
            problem,
            fix: fix.to_owned(),
        }
    }

    /// The design over the cells of `columns`, the values of
    /// [`ExpressionTrend::cell_columns`] in that order.
    ///
    /// # Errors
    /// `CP-E137` for cells the models cannot be fitted to: no cell with a finite value, too
    /// few distinct values or cells, a column that the covariates determine, or covariates
    /// with too many combinations; `CP-E113` for a column that cannot be read.
    pub fn design(&self, columns: &[Column]) -> Result<TrendDesign, CytoplexError> {
        let Some((values, covariates)) = columns.split_first() else {
            return Err(self.refused("no column was read".to_owned(), "report a bug"));
        };
        let values = numbers(values)?;
        let labels = covariates
            .iter()
            .map(label_groups)
            .collect::<Result<Vec<_>, _>>()?;
        let used: Vec<usize> = (0..values.len())
            .filter(|&cell| {
                values[cell].is_finite() && labels.iter().all(|(_, of)| of[cell] != NO_GROUP)
            })
            .collect();
        let scaled = self.scaled(&values, &used, covariates.is_empty())?;
        let (combinations, of_used) = self.combinations(&labels, &used)?;
        let n_combinations = combinations.len();
        let mut sizes = vec![0.0; n_combinations];
        for &combination in &of_used {
            sizes[combination as usize] += 1.0;
        }
        let null = null_model(&labels, &combinations, &sizes);
        let width = self.degrees_of_freedom;
        if used.len() <= null.len() + width {
            return Err(self.refused(
                format!(
                    "{} cells with a value are too few for the {} coefficients of the model",
                    used.len(),
                    null.len() + width
                ),
                "keep more cells, or pass a smaller degrees_of_freedom",
            ));
        }
        let mut sorted = scaled.clone();
        sorted.sort_by(f64::total_cmp);
        let curve = NaturalSpline::new(&sorted, width);
        let mut functions = vec![vec![0.0; used.len()]; width];
        let mut row = vec![0.0; width];
        for (cell, &x) in scaled.iter().enumerate() {
            curve.evaluate(x, &mut row);
            for (function, value) in functions.iter_mut().zip(&row) {
                function[cell] = *value;
            }
        }
        let mut kept: Vec<Vec<f64>> = Vec::with_capacity(width);
        for (index, mut function) in functions.into_iter().enumerate() {
            // Around its mean, so that the constant's share does not count as its size.
            let mean = function.iter().sum::<f64>() / function.len() as f64;
            function.iter_mut().for_each(|value| *value -= mean);
            let size = norm(&function);
            // Twice: the second time removes what rounding left of the first.
            for _ in 0..2 {
                remove_null(&mut function, &null, &of_used, n_combinations);
                for other in &kept {
                    let share: f64 = other.iter().zip(&function).map(|(a, b)| a * b).sum();
                    for (value, other) in function.iter_mut().zip(other) {
                        *value -= share * other;
                    }
                }
            }
            let left = norm(&function);
            if left > RANK_TOLERANCE * size {
                function.iter_mut().for_each(|value| *value /= left);
                kept.push(function);
            } else if index == 0 {
                return Err(self.refused(
                    "the covariates determine its value, so nothing is left to test".to_owned(),
                    "drop the covariate that goes with the column",
                ));
            }
        }
        let n_spline = kept.len();
        let mut combination_of = vec![NO_GROUP; values.len()];
        let mut spline = vec![0.0; values.len() * n_spline];
        for (position, (&cell, &combination)) in used.iter().zip(&of_used).enumerate() {
            combination_of[cell] = combination;
            for (function, column) in kept.iter().enumerate() {
                spline[cell * n_spline + function] = column[position];
            }
        }
        Ok(TrendDesign {
            combination_of,
            null,
            n_combinations,
            spline,
            n_spline,
            n_used: used.len(),
        })
    }

    /// The values of the cells `used`, scaled to 0 to 1.
    fn scaled(
        &self,
        values: &[f64],
        used: &[usize],
        no_covariates: bool,
    ) -> Result<Vec<f64>, CytoplexError> {
        if used.is_empty() {
            let (problem, fix) = if no_covariates {
                (
                    "no cell has a finite value",
                    "pass a column with a number for the cells to test",
                )
            } else {
                (
                    "no cell has a finite value and a value of every covariate",
                    "pass columns with a value for the cells to test",
                )
            };
            return Err(self.refused(problem.to_owned(), fix));
        }
        let (low, high) = used
            .iter()
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(low, high), &cell| {
                (low.min(values[cell]), high.max(values[cell]))
            });
        if low >= high {
            return Err(self.refused(
                format!("every cell has the same value, {low}"),
                "pass a column that varies over the cells",
            ));
        }
        // Halved, as the difference of two huge numbers may be infinite.
        let range = high / 2.0 - low / 2.0;
        let scaled: Vec<f64> = used
            .iter()
            .map(|&cell| ((values[cell] / 2.0 - low / 2.0) / range).clamp(0.0, 1.0))
            .collect();
        let needed = self.degrees_of_freedom.saturating_add(1);
        let mut distinct = HashSet::new();
        for value in &scaled {
            distinct.insert((value + 0.0).to_bits());
            if distinct.len() >= needed {
                return Ok(scaled);
            }
        }
        Err(self.refused(
            format!(
                "it has {} distinct values, and a spline with {} degrees of freedom needs {needed}",
                distinct.len(),
                self.degrees_of_freedom
            ),
            &format!(
                "pass degrees_of_freedom={} or less, or compare the values as groups with \
                 rank_genes_groups",
                distinct.len() - 1
            ),
        ))
    }

    /// The distinct combinations of the covariates' levels among the cells `used`, in the
    /// order first seen, and each of these cells' combination.
    fn combinations(
        &self,
        labels: &[(Vec<String>, Vec<u32>)],
        used: &[usize],
    ) -> Result<(Vec<Vec<u32>>, Vec<u32>), CytoplexError> {
        let mut known: HashMap<Vec<u32>, u32> = HashMap::new();
        let mut combinations = Vec::new();
        let mut of_used = Vec::with_capacity(used.len());
        let mut levels = Vec::with_capacity(labels.len());
        for &cell in used {
            levels.clear();
            levels.extend(labels.iter().map(|(_, of)| of[cell]));
            let combination = if let Some(&combination) = known.get(&levels) {
                combination
            } else {
                if combinations.len() == MAX_COMBINATIONS {
                    return Err(self.refused(
                        format!(
                            "the covariates have more than {MAX_COMBINATIONS} combinations of \
                             values"
                        ),
                        "pass covariates with fewer values, such as a batch or a donor",
                    ));
                }
                let combination = combinations.len() as u32;
                known.insert(levels.clone(), combination);
                combinations.push(levels.clone());
                combination
            };
            of_used.push(combination);
        }
        Ok((combinations, of_used))
    }

    /// Stream `pipeline`, whose output is `layer` of the plan whose cells `design` describes,
    /// and test every feature: one row per feature, in feature order, with [`TREND_COLUMNS`].
    /// `plan_features` are the plan's ([`Plan::features`]). The result does not depend on the
    /// threads or the size of the blocks (R11): each feature's sums run over the cells in
    /// order.
    ///
    /// A feature that does not vary, or not within the covariates, has nulls and is not
    /// counted in the adjustment.
    ///
    /// # Errors
    /// Those of the run; `CP-E215` for a value that is not finite.
    pub fn run(
        &self,
        design: &TrendDesign,
        pipeline: &Pipeline,
        layer: &str,
        plan_features: &[String],
        options: ExecuteOptions,
    ) -> Result<DataFrame, CytoplexError> {
        let stream_error = |problem: String| CytoplexError::CorruptTable {
            path: FUNCTION.to_owned(),
            problem,
        };
        let mut stream = pipeline.run(options)?;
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
                .map_err(|error| stream_error(error.to_string()))?,
            // No feature steps: the plan's features are exactly the stream's.
            None => plan_features.to_vec(),
        };
        let thread_pool = Arc::clone(stream.thread_pool());
        let mut sums = FeatureSums::new(design, feature_ids.len());
        let mut first_cell = 0;
        while let Some(block) = stream.next() {
            let block = block?;
            let Some(values) = block.layers.get(layer) else {
                return Err(stream_error(format!(
                    "the stream does not carry layer '{layer}'"
                )));
            };
            if values.n_features() != feature_ids.len() as u64 {
                return Err(stream_error(format!(
                    "a block of layer '{layer}' has {} features, the stream's feature table {}",
                    values.n_features(),
                    feature_ids.len()
                )));
            }
            let end = first_cell + block.cells.len();
            if end > design.combination_of.len() {
                break;
            }
            check_finite(FUNCTION, layer, values)?;
            thread_pool.install(|| sums.add(design, first_cell, values));
            first_cell = end;
            stream.recycle(block);
        }
        if first_cell != design.combination_of.len() {
            return Err(stream_error(format!(
                "layer '{layer}' does not have the {} cells of column '{}'",
                design.combination_of.len(),
                self.column
            )));
        }
        let tests = sums.tests(design);
        frame(&feature_ids, &tests).map_err(|error| stream_error(error.to_string()))
    }
}

impl TrendDesign {
    /// The bytes that making this design took and those of the sums of `n_features`: what the
    /// run over the layer has beside it.
    pub fn memory(&self, n_features: u64) -> u64 {
        memory(
            self.combination_of.len() as u64,
            n_features,
            self.n_spline as u64,
            self.n_combinations as u64,
        )
    }

    /// The numbers kept per feature: the sum of squares, the products with the spline's
    /// functions, the sum in each combination.
    fn stride(&self) -> usize {
        1 + self.n_spline + self.n_combinations
    }

    /// The test of a feature from its sums ([`TrendDesign::stride`] numbers).
    fn test(&self, sums: &[f64]) -> Tested {
        let untested = Tested {
            correlation: f64::NAN,
            statistic: f64::NAN,
            p_value: f64::NAN,
        };
        let squares = sums[0];
        let (spline, by_combination) = sums[1..].split_at(self.n_spline);
        // Below this, a sum of squares is what rounding leaves of 0.
        let noise = f64::EPSILON * (self.n_used as f64 + 64.0) * squares;
        let explained: f64 = self
            .null
            .iter()
            .map(|function| dot(function, by_combination).powi(2))
            .sum();
        let total = squares - explained;
        if total.is_nan() || total <= noise {
            return untested;
        }
        let by_spline: f64 = spline.iter().map(|product| product * product).sum();
        let residual = total - by_spline;
        let df_spline = self.n_spline as f64;
        let df_residual = (self.n_used - self.null.len() - self.n_spline) as f64;
        let statistic = if residual <= noise {
            f64::INFINITY
        } else {
            (by_spline / df_spline) / (residual / df_residual)
        };
        Tested {
            // The first function is the column itself, without what the covariates explain.
            correlation: (spline[0] / total.sqrt()).clamp(-1.0, 1.0),
            statistic,
            p_value: f_upper_tail(statistic, df_spline, df_residual),
        }
    }
}

/// The sums of every feature, [`TrendDesign::stride`] numbers each.
struct FeatureSums {
    stride: usize,
    n_features: usize,
    values: Vec<f64>,
}

impl FeatureSums {
    fn new(design: &TrendDesign, n_features: usize) -> Self {
        Self {
            stride: design.stride(),
            n_features,
            values: vec![0.0; design.stride() * n_features],
        }
    }

    /// Add the rows of `block`, the cells from `first_cell` on. Ranges of features are added
    /// in parallel, each over the rows in order: the same bits on any number of threads.
    fn add(&mut self, design: &TrendDesign, first_cell: usize, block: &CellBlock) {
        // A few ranges per thread, as some hold more entries than others.
        let ranges = 4 * rayon::current_num_threads();
        let range = self.n_features.div_ceil(ranges).max(64);
        self.values
            .par_chunks_mut(range * self.stride)
            .enumerate()
            .for_each(|(index, sums)| {
                let features = index * range..(index + 1) * range;
                match block.data() {
                    CellValues::F32(data) => {
                        add_range(design, first_cell, block, data, features, sums);
                    }
                    CellValues::U32(data) => {
                        add_range(design, first_cell, block, data, features, sums);
                    }
                }
            });
    }

    fn tests(&self, design: &TrendDesign) -> Vec<Tested> {
        self.values
            .chunks_exact(self.stride)
            .map(|sums| design.test(sums))
            .collect()
    }
}

/// Add the entries of `features` in every row of `block` to their `sums`.
fn add_range<T: Copy + Into<f64>>(
    design: &TrendDesign,
    first_cell: usize,
    block: &CellBlock,
    data: &[T],
    features: std::ops::Range<usize>,
    sums: &mut [f64],
) {
    let (stride, n_spline) = (design.stride(), design.n_spline);
    for (row, bounds) in block.indptr().windows(2).enumerate() {
        let cell = first_cell + row;
        let combination = design.combination_of[cell];
        if combination == NO_GROUP {
            continue;
        }
        let by_combination = 1 + n_spline + combination as usize;
        let spline = &design.spline[cell * n_spline..(cell + 1) * n_spline];
        let (start, end) = (bounds[0] as usize, bounds[1] as usize);
        let indices = &block.indices()[start..end];
        // A row's features are in increasing order (format.md section 4.3).
        let from = indices.partition_point(|feature| (*feature as usize) < features.start);
        for (feature, value) in indices[from..].iter().zip(&data[start + from..end]) {
            let feature = *feature as usize;
            if feature >= features.end {
                break;
            }
            let value: f64 = (*value).into();
            let own = &mut sums[(feature - features.start) * stride..][..stride];
            own[0] += value * value;
            for (sum, function) in own[1..=n_spline].iter_mut().zip(spline) {
                *sum += value * function;
            }
            own[by_combination] += value;
        }
    }
}

/// Orthonormal functions over the cells that span the constant and the levels of every
/// covariate, by combination; `sizes` are the cells of each. Levels that repeat others are
/// left out.
fn null_model(
    labels: &[(Vec<String>, Vec<u32>)],
    combinations: &[Vec<u32>],
    sizes: &[f64],
) -> Vec<Vec<f64>> {
    let mut functions = vec![vec![1.0; combinations.len()]];
    for (covariate, (names, _)) in labels.iter().enumerate() {
        // Without the first level some cell has, which the constant and the others give.
        let levels: Vec<u32> = (0..names.len() as u32)
            .filter(|level| combinations.iter().any(|of| of[covariate] == *level))
            .collect();
        for level in levels.iter().skip(1) {
            functions.push(
                combinations
                    .iter()
                    .map(|of| f64::from(u8::from(of[covariate] == *level)))
                    .collect(),
            );
        }
    }
    let product = |left: &[f64], right: &[f64]| -> f64 {
        left.iter()
            .zip(right)
            .zip(sizes)
            .map(|((a, b), size)| a * b * size)
            .sum()
    };
    let mut kept: Vec<Vec<f64>> = Vec::with_capacity(functions.len());
    for mut function in functions {
        let size = product(&function, &function).sqrt();
        for _ in 0..2 {
            for other in &kept {
                let share = product(other, &function);
                for (value, other) in function.iter_mut().zip(other) {
                    *value -= share * other;
                }
            }
        }
        let left = product(&function, &function).sqrt();
        if left > RANK_TOLERANCE * size {
            function.iter_mut().for_each(|value| *value /= left);
            kept.push(function);
        }
    }
    kept
}

/// Take from `function`, one value per cell, its share of the model without the column.
fn remove_null(function: &mut [f64], null: &[Vec<f64>], of_cell: &[u32], n_combinations: usize) {
    let mut sums = vec![0.0; n_combinations];
    for (value, combination) in function.iter().zip(of_cell) {
        sums[*combination as usize] += value;
    }
    let mut fitted = vec![0.0; n_combinations];
    for other in null {
        let share = dot(other, &sums);
        for (fit, value) in fitted.iter_mut().zip(other) {
            *fit += share * value;
        }
    }
    for (value, combination) in function.iter_mut().zip(of_cell) {
        *value -= fitted[*combination as usize];
    }
}

fn dot(left: &[f64], right: &[f64]) -> f64 {
    left.iter().zip(right).map(|(a, b)| a * b).sum()
}

fn norm(values: &[f64]) -> f64 {
    dot(values, values).sqrt()
}

/// The values of `column` as `f64`, `NaN` for a null.
fn numbers(column: &Column) -> Result<Vec<f64>, CytoplexError> {
    let values = column
        .as_materialized_series()
        .cast(&DataType::Float64)
        .map_err(|error| corrupt(column, &error.to_string()))?;
    Ok(values
        .f64()
        .map_err(|error| corrupt(column, &error.to_string()))?
        .iter()
        .map(|value| value.unwrap_or(f64::NAN))
        .collect())
}

fn frame(
    feature_ids: &[String],
    tests: &[Tested],
) -> Result<DataFrame, polars::prelude::PolarsError> {
    // Without a p-value, no adjusted one: the correction counts the tests made.
    let made: Vec<f64> = tests
        .iter()
        .map(|test| test.p_value)
        .filter(|p| !p.is_nan())
        .collect();
    let mut corrected = benjamini_hochberg(&made).into_iter();
    let adjusted: Vec<Option<f64>> = tests
        .iter()
        .map(|test| (!test.p_value.is_nan()).then(|| corrected.next().unwrap_or(f64::NAN)))
        .collect();
    let column = |value: fn(&Tested) -> f64| -> Vec<Option<f64>> {
        tests
            .iter()
            .map(|test| Some(value(test)).filter(|value| !value.is_nan()))
            .collect()
    };
    let values = [
        column(|test| test.correlation),
        column(|test| test.statistic),
        column(|test| test.p_value),
        adjusted,
    ];
    let mut columns = vec![Series::new(TREND_COLUMNS[0].into(), feature_ids).into_column()];
    columns.extend(
        TREND_COLUMNS[1..]
            .iter()
            .zip(values)
            .map(|(name, values)| Series::new((*name).into(), values).into_column()),
    );
    DataFrame::new(feature_ids.len(), columns)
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
