//! `regress_out` in the executor (issue #87): its statistics pass and its apply pass.
//!
//! Does: fit each feature by least squares on numeric cell columns and an intercept from
//! one streamed pass of sums (the columns' products with each other and with the features;
//! only the layer's entries are visited), or take each category's mean of a column of
//! categories; then write each block's residuals to a `float32` layer that stores what is
//! not 0, as a centred `scale` does. The columns are counted from the first cell's values
//! and solved on their correlations, so their units and offsets cost no digits. A column
//! that the others (or the intercept) explain but for 1e-10 of its variance is left out. All sums are `f64`, one leaf per store cell block, so the bits
//! do not depend on the threads (R11).
//! A residual within rounding of the feature's largest value is written as 0, so a feature the
//! columns explain completely is empty and not noise that `scale` would blow up.
//! Does not: hold more than a row of dense values beside the layer it writes, or fit cells
//! with a missing or infinite value (`CP-E215`).

use std::collections::BTreeMap;
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::Regressors;
use cytoplex_store::{CellBlock, CellData, CellValues, ValueDtype};
use polars::prelude::{DataFrame, DataType, IdxCa, IdxSize, Series};

use crate::cell_block_pool::CellBlockPool;
use crate::kernels::KernelValue;
use crate::pipeline_block::PipelineBlock;

/// The share of a column's variance that the columns before it must leave unexplained for
/// it to join the fit.
const COLLINEAR: f64 = 1e-10;

/// The share of a feature's largest value below which a residual is rounding: of a `float32`
/// value (half a unit in the last place, 6e-8, and some room), or of the sums, for counts.
const ROUNDING_F32: f64 = 7.5e-8;
const ROUNDING_U32: f64 = 1e-12;

/// The regressed columns and the stored cell table to read them from: it has those no step
/// computes, and `cell_id`, for the error of a cell without a value.
#[derive(Debug, Clone)]
pub(crate) struct RegressorColumns {
    pub(crate) regressors: Regressors,
    pub(crate) table: Arc<DataFrame>,
    pub(crate) store: String,
}

/// The regressed columns' values in the rows of a block.
enum Rows {
    /// Each row's numbers one after the other, a number per column.
    Numbers(Vec<f64>),
    /// Each row's category.
    Categories(Vec<String>),
}

impl RegressorColumns {
    /// Column `name` in the rows of `block`: a column a step computed, or else the stored
    /// one.
    fn series(&self, name: &str, block: &PipelineBlock) -> Result<Series, CytoplexError> {
        if let Ok(column) = block.columns.column(name) {
            return Ok(column.as_materialized_series().clone());
        }
        let cells = (block.cells.iter())
            .map(|cell| IdxSize::try_from(*cell))
            .collect::<Result<Vec<_>, _>>()
            .map_err(|_| self.corrupt("a cell position is beyond Polars' index".to_owned()))?;
        (self.table.column(name))
            .and_then(|column| {
                let cells = IdxCa::from_vec("cells".into(), cells);
                column.as_materialized_series().take(&cells)
            })
            .map_err(|error| self.corrupt(error.to_string()))
    }

    fn corrupt(&self, problem: String) -> CytoplexError {
        CytoplexError::CorruptTable {
            path: format!("{}/cells.parquet", self.store),
            problem,
        }
    }

    /// The refusal of the value of `row` in column `name`.
    fn refuse(&self, name: &str, block: &PipelineBlock, row: usize, what: &str) -> CytoplexError {
        let cell = (self.table.column("cell_id").ok())
            .and_then(|ids| ids.str().ok())
            .and_then(|ids| ids.get(usize::try_from(*block.cells.get(row)?).ok()?))
            .map_or_else(|| format!("at row {row}"), |id| format!("'{id}'"));
        CytoplexError::InvalidArgument {
            function: "regress_out".to_owned(),
            parameter: "keys".to_owned(),
            value: format!("'{name}'"),
            problem: format!("cell {cell} has {what}"),
            accepted: "cell columns with a value in every cell; drop the other cells first \
                       with filter"
                .to_owned(),
        }
    }

    /// The columns' values in the rows of `block`.
    fn rows(&self, block: &PipelineBlock) -> Result<Rows, CytoplexError> {
        let keys = &self.regressors.keys;
        let n_rows = block.cells.len();
        if self.regressors.categorical {
            let name = keys.first().map_or("", String::as_str);
            let text = (self.series(name, block)?.cast(&DataType::String))
                .map_err(|error| self.corrupt(error.to_string()))?;
            let text = (text.str()).map_err(|error| self.corrupt(error.to_string()))?;
            let labels = (text.iter().enumerate())
                .map(|(row, label)| {
                    label
                        .map(str::to_owned)
                        .ok_or_else(|| self.refuse(name, block, row, "no category (null)"))
                })
                .collect::<Result<Vec<_>, _>>()?;
            self.check_rows(name, labels.len(), n_rows)?;
            return Ok(Rows::Categories(labels));
        }
        let mut numbers = vec![0.0; n_rows * keys.len()];
        for (key, name) in keys.iter().enumerate() {
            let column = (self.series(name, block)?.cast(&DataType::Float64))
                .map_err(|error| self.corrupt(error.to_string()))?;
            let column = (column.f64()).map_err(|error| self.corrupt(error.to_string()))?;
            self.check_rows(name, column.len(), n_rows)?;
            for (row, value) in column.iter().enumerate() {
                numbers[row * keys.len() + key] = match value {
                    Some(value) if value.is_finite() => value,
                    Some(value) => {
                        return Err(self.refuse(name, block, row, &format!("the value {value}")));
                    }
                    None => return Err(self.refuse(name, block, row, "no value (null)")),
                };
            }
        }
        Ok(Rows::Numbers(numbers))
    }

    fn check_rows(&self, name: &str, got: usize, rows: usize) -> Result<(), CytoplexError> {
        if got == rows {
            return Ok(());
        }
        Err(self.corrupt(format!(
            "column '{name}' has {got} values for a block of {rows} cells"
        )))
    }
}

/// The sums of one leaf's cells, or of all of them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum RegressionSums {
    Numbers(NumberSums),
    /// Each category's cells and the sum of each feature over them.
    Categories(BTreeMap<String, (u64, Vec<f64>)>),
}

/// The sums a least squares fit is solved from. The columns are counted from `origin`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NumberSums {
    n_cells: u64,
    /// The columns' values in the first cell.
    origin: Vec<f64>,
    /// Each column.
    columns: Vec<f64>,
    /// Each column times each other (`keys x keys`).
    squares: Vec<f64>,
    /// Each feature.
    features: Vec<f64>,
    /// Each feature times each column (`features x keys`).
    products: Vec<f64>,
    /// The rounding of each feature's largest value.
    rounding: Vec<f64>,
}

impl NumberSums {
    fn new(n_keys: usize, n_features: usize) -> Self {
        Self {
            n_cells: 0,
            origin: vec![0.0; n_keys],
            columns: vec![0.0; n_keys],
            squares: vec![0.0; n_keys * n_keys],
            features: vec![0.0; n_features],
            products: vec![0.0; n_features * n_keys],
            rounding: vec![0.0; n_features],
        }
    }

    /// Add a cell with these columns and entries, each rounded to `precision` of itself.
    fn add<T: KernelValue>(
        &mut self,
        numbers: &[f64],
        indices: &[u32],
        values: &[T],
        precision: f64,
    ) {
        if self.n_cells == 0 {
            self.origin.copy_from_slice(numbers);
        }
        self.n_cells += 1;
        let keys = numbers.len();
        let offsets: Vec<f64> = (numbers.iter().zip(&self.origin))
            .map(|(number, origin)| number - origin)
            .collect();
        for (key, offset) in offsets.iter().enumerate() {
            self.columns[key] += offset;
            for (square, other) in self.squares[key * keys..].iter_mut().zip(&offsets) {
                *square += offset * other;
            }
        }
        for (&feature, value) in indices.iter().zip(values) {
            let (feature, value) = (feature as usize, value.to_f64());
            self.features[feature] += value;
            self.rounding[feature] = self.rounding[feature].max(value.abs() * precision);
            for (product, offset) in self.products[feature * keys..].iter_mut().zip(&offsets) {
                *product += offset * value;
            }
        }
    }

    /// `self` (the cells before) and `right` (the cells after), counted from the origin of
    /// `self`.
    fn combine(&mut self, right: &Self) {
        if right.n_cells == 0 {
            return;
        }
        if self.n_cells == 0 {
            self.clone_from(right);
            return;
        }
        let keys = self.origin.len();
        let cells = right.n_cells as f64;
        let moved: Vec<f64> = (right.origin.iter().zip(&self.origin))
            .map(|(right, left)| right - left)
            .collect();
        for key in 0..keys {
            for other in 0..keys {
                self.squares[key * keys + other] += right.squares[key * keys + other]
                    + moved[key] * right.columns[other]
                    + moved[other] * right.columns[key]
                    + cells * moved[key] * moved[other];
            }
        }
        for ((column, right), moved) in (self.columns.iter_mut()).zip(&right.columns).zip(&moved) {
            *column += right + cells * moved;
        }
        for (feature, sum) in right.features.iter().enumerate() {
            self.features[feature] += sum;
            self.rounding[feature] = self.rounding[feature].max(right.rounding[feature]);
            for (key, moved) in moved.iter().enumerate() {
                let at = feature * keys + key;
                self.products[at] += right.products[at] + moved * sum;
            }
        }
        self.n_cells += right.n_cells;
    }

    /// The least squares fit of every feature.
    fn fit(&self) -> LinearFit {
        let keys = self.origin.len();
        let n_features = self.features.len();
        let cells = self.n_cells.max(1) as f64;
        let means: Vec<f64> = self.columns.iter().map(|sum| sum / cells).collect();
        // Each column's deviation, 0 for a column that holds one value.
        let deviations: Vec<f64> = (0..keys)
            .map(|key| {
                let square = self.squares[key * keys + key];
                let centred = square - self.columns[key] * means[key];
                if centred > COLLINEAR * square {
                    centred.sqrt()
                } else {
                    0.0
                }
            })
            .collect();
        let correlation = |row: usize, column: usize| {
            (self.squares[row * keys + column] - self.columns[row] * means[column])
                / (deviations[row] * deviations[column])
        };
        let varying: Vec<usize> = (0..keys).filter(|&key| deviations[key] > 0.0).collect();
        let (kept, factor) = pivoted_cholesky(&varying, correlation);
        let mut fit = LinearFit {
            origin: self.origin.clone(),
            intercepts: vec![0.0; n_features],
            coefficients: vec![vec![0.0; n_features]; keys],
            rounding: self.rounding.clone(),
        };
        let mut solution = vec![0.0; kept.len()];
        for feature in 0..n_features {
            let sum = self.features[feature];
            let mut intercept = sum / cells;
            for (value, &key) in solution.iter_mut().zip(&kept) {
                *value = (self.products[feature * keys + key] - sum * means[key]) / deviations[key];
            }
            solve(&factor, &mut solution);
            for (value, &key) in solution.iter().zip(&kept) {
                let coefficient = value / deviations[key];
                fit.coefficients[key][feature] = coefficient;
                intercept -= coefficient * means[key];
            }
            fit.intercepts[feature] = intercept;
        }
        fit
    }
}

/// The Cholesky factor (its rows, lower triangle) of the correlations of `columns`, the one
/// the others explain least first, and the columns it is over: without those that are
/// combinations of the ones before.
fn pivoted_cholesky(
    columns: &[usize],
    correlation: impl Fn(usize, usize) -> f64,
) -> (Vec<usize>, Vec<Vec<f64>>) {
    let mut kept: Vec<usize> = Vec::new();
    let mut factor: Vec<Vec<f64>> = Vec::new();
    // Each column not kept yet, what is left of its variance, and its row of the factor.
    let mut left: Vec<(usize, f64, Vec<f64>)> = (columns.iter())
        .map(|&column| (column, 1.0, Vec::new()))
        .collect();
    while !left.is_empty() {
        // The first of the largest, so that the order of the keys decides a tie.
        let mut best = 0;
        for at in 1..left.len() {
            if left[at].1 > left[best].1 {
                best = at;
            }
        }
        let (column, variance, mut row) = left.remove(best);
        if variance <= COLLINEAR {
            break;
        }
        let pivot = variance.sqrt();
        for (other, variance, other_row) in &mut left {
            let explained: f64 = row.iter().zip(other_row.iter()).map(|(a, b)| a * b).sum();
            let value = (correlation(*other, column) - explained) / pivot;
            other_row.push(value);
            *variance -= value * value;
        }
        row.push(pivot);
        kept.push(column);
        factor.push(row);
    }
    (kept, factor)
}

/// Solve `factor x factor^T x = right` in place.
fn solve(factor: &[Vec<f64>], right: &mut [f64]) {
    for row in 0..factor.len() {
        let known: f64 = (0..row).map(|at| factor[row][at] * right[at]).sum();
        right[row] = (right[row] - known) / factor[row][row];
    }
    for row in (0..factor.len()).rev() {
        let known: f64 = (row + 1..factor.len())
            .map(|at| factor[at][row] * right[at])
            .sum();
        right[row] = (right[row] - known) / factor[row][row];
    }
}

/// The accumulator of the statistics pass.
#[derive(Debug, Clone)]
pub(crate) struct RegressionAccumulator {
    columns: RegressorColumns,
    n_features: usize,
    sums: RegressionSums,
}

impl RegressionAccumulator {
    pub(crate) fn new(columns: RegressorColumns, n_features: usize) -> Self {
        let sums = RegressionSums::new(&columns.regressors, n_features);
        Self {
            columns,
            n_features,
            sums,
        }
    }

    /// Empty sums.
    pub(crate) fn leaf(&self) -> RegressionSums {
        RegressionSums::new(&self.columns.regressors, self.n_features)
    }

    /// Add the rows of `layer`, the input layer of `block`.
    ///
    /// # Errors
    /// `CP-E215` for a cell without a value; `CP-E113` for a column that cannot be read;
    /// `CP-E117` if the block's features are not the accumulator's (a cytoplex bug).
    pub(crate) fn fold(
        &self,
        sums: &mut RegressionSums,
        layer: &CellBlock,
        block: &PipelineBlock,
    ) -> Result<(), CytoplexError> {
        check_features("statistics", self.n_features, layer)?;
        let rows = self.columns.rows(block)?;
        match layer.data() {
            CellValues::F32(values) => sums.add(&rows, layer, values, self.n_features),
            CellValues::U32(values) => sums.add(&rows, layer, values, self.n_features),
        }
        Ok(())
    }

    /// Keep the sums of the pass (`None` for a stream without cells).
    pub(crate) fn end_pass(&mut self, reduced: Option<RegressionSums>) {
        self.sums = reduced.unwrap_or_else(|| self.leaf());
    }

    /// The model and the apply pass that takes it from layer `layer` into `into`.
    pub(crate) fn finish(self, layer: &str, into: &str) -> (RegressionStatistics, RegressOutMap) {
        let model = Arc::new(match &self.sums {
            RegressionSums::Numbers(sums) => Model::Linear(sums.fit()),
            RegressionSums::Categories(categories) => Model::Means(
                (categories.iter())
                    .map(|(category, (cells, sums))| {
                        let means = sums.iter().map(|sum| sum / *cells as f64).collect();
                        (category.clone(), means)
                    })
                    .collect(),
            ),
        });
        let map = RegressOutMap {
            layer: layer.to_owned(),
            into: into.to_owned(),
            columns: self.columns,
            n_features: self.n_features,
            model: Arc::clone(&model),
        };
        (RegressionStatistics { model }, map)
    }
}

impl RegressionSums {
    fn new(regressors: &Regressors, n_features: usize) -> Self {
        if regressors.categorical {
            Self::Categories(BTreeMap::new())
        } else {
            Self::Numbers(NumberSums::new(regressors.keys.len(), n_features))
        }
    }

    fn add<T: KernelValue>(
        &mut self,
        rows: &Rows,
        layer: &CellBlock,
        values: &[T],
        n_features: usize,
    ) {
        let entries = |row: usize| layer.indptr()[row] as usize..layer.indptr()[row + 1] as usize;
        let n_rows = layer.indptr().len().saturating_sub(1);
        let precision = match layer.data() {
            CellValues::F32(_) => ROUNDING_F32,
            CellValues::U32(_) => ROUNDING_U32,
        };
        match (self, rows) {
            (Self::Numbers(sums), Rows::Numbers(numbers)) => {
                let keys = sums.origin.len();
                for (row, numbers) in numbers.chunks_exact(keys).enumerate().take(n_rows) {
                    let entries = entries(row);
                    let indices = &layer.indices()[entries.clone()];
                    sums.add(numbers, indices, &values[entries], precision);
                }
            }
            (Self::Categories(categories), Rows::Categories(labels)) => {
                for (row, label) in labels.iter().enumerate().take(n_rows) {
                    if !categories.contains_key(label) {
                        categories.insert(label.clone(), (0, vec![0.0; n_features]));
                    }
                    let Some((cells, sums)) = categories.get_mut(label) else {
                        unreachable!("inserted above")
                    };
                    *cells += 1;
                    let entries = entries(row);
                    let indices = &layer.indices()[entries.clone()];
                    for (&feature, value) in indices.iter().zip(&values[entries]) {
                        sums[feature as usize] += value.to_f64();
                    }
                }
            }
            _ => unreachable!("sums and rows come from the same regressors"),
        }
    }

    /// `self` (the cells before) and `right` (the cells after) as one.
    pub(crate) fn combine(&mut self, right: Self) {
        match (self, right) {
            (Self::Numbers(left), Self::Numbers(right)) => left.combine(&right),
            (Self::Categories(left), Self::Categories(right)) => {
                for (category, (cells, sums)) in right {
                    match left.get_mut(&category) {
                        Some((left_cells, left_sums)) => {
                            *left_cells += cells;
                            for (left, right) in left_sums.iter_mut().zip(&sums) {
                                *left += right;
                            }
                        }
                        None => {
                            left.insert(category, (cells, sums));
                        }
                    }
                }
            }
            _ => unreachable!("one pass's sums come from RegressionAccumulator::leaf"),
        }
    }
}

/// What the columns explain of each feature.
#[derive(Debug, Clone, PartialEq)]
enum Model {
    Linear(LinearFit),
    /// Each category's mean of each feature.
    Means(BTreeMap<String, Vec<f64>>),
}

/// A feature is explained as its intercept and each column, counted from `origin`, times
/// the feature's coefficient for it.
#[derive(Debug, Clone, PartialEq)]
struct LinearFit {
    origin: Vec<f64>,
    intercepts: Vec<f64>,
    /// Each column's coefficient for each feature.
    coefficients: Vec<Vec<f64>>,
    /// The size of each feature's residuals that is rounding.
    rounding: Vec<f64>,
}

/// What `regress_out`'s statistics pass found.
#[derive(Debug, Clone, PartialEq)]
pub struct RegressionStatistics {
    model: Arc<Model>,
}

impl RegressionStatistics {
    /// Each key's coefficient for each feature, or each category's mean of each feature (by
    /// category).
    pub fn coefficients(&self) -> Vec<&[f64]> {
        match self.model.as_ref() {
            Model::Linear(fit) => fit.coefficients.iter().map(Vec::as_slice).collect(),
            Model::Means(means) => means.values().map(Vec::as_slice).collect(),
        }
    }
}

/// The apply pass of `regress_out`: writes layer `into` from layer `layer`.
#[derive(Debug, Clone)]
pub(crate) struct RegressOutMap {
    layer: String,
    into: String,
    columns: RegressorColumns,
    n_features: usize,
    model: Arc<Model>,
}

impl RegressOutMap {
    /// The layer it reads (task 5.16).
    pub(crate) fn input_layer(&self) -> &str {
        &self.layer
    }

    /// Write the residuals into `block` (replacing a layer of the same name).
    ///
    /// # Errors
    /// Those of [`RegressionAccumulator::fold`]; `CP-E109` if the input layer is not in the
    /// block (never for a plan built by cytoplex).
    pub(crate) fn apply(
        &self,
        mut block: PipelineBlock,
        pool: &CellBlockPool,
        store: &str,
    ) -> Result<PipelineBlock, CytoplexError> {
        let input =
            (block.layers.get(&self.layer)).ok_or_else(|| CytoplexError::MissingMember {
                kind: "layer".to_owned(),
                name: self.layer.clone(),
                store: store.to_owned(),
                suggestions: Box::default(),
            })?;
        check_features("apply", self.n_features, input)?;
        let rows = self.columns.rows(&block)?;
        let output = match input.data() {
            CellValues::F32(values) => self.residuals(input, values, &rows, pool)?,
            CellValues::U32(values) => self.residuals(input, values, &rows, pool)?,
        };
        if let Some(replaced) = block.layers.insert(self.into.clone(), output) {
            pool.recycle(replaced);
        }
        Ok(block)
    }

    fn residuals<T: KernelValue>(
        &self,
        input: &CellBlock,
        values: &[T],
        rows: &Rows,
        pool: &CellBlockPool,
    ) -> Result<CellBlock, CytoplexError> {
        let n_rows = input.indptr().len().saturating_sub(1);
        let mut parts = pool.take(ValueDtype::F32);
        let CellData::F32(data) = &mut parts.data else {
            unreachable!("the pool gives the dtype asked for")
        };
        parts.indptr.push(0);
        parts.indices.reserve(n_rows * self.n_features);
        data.reserve(n_rows * self.n_features);
        let mut residuals = vec![0.0; self.n_features];
        for row in 0..n_rows {
            self.minus_explained(rows, row, &mut residuals)?;
            let entries = input.indptr()[row] as usize..input.indptr()[row + 1] as usize;
            for (&feature, value) in input.indices()[entries.clone()]
                .iter()
                .zip(&values[entries])
            {
                residuals[feature as usize] += value.to_f64();
            }
            if let Model::Linear(fit) = self.model.as_ref() {
                for (residual, rounding) in residuals.iter_mut().zip(&fit.rounding) {
                    if residual.abs() <= *rounding {
                        *residual = 0.0;
                    }
                }
            }
            for (feature, residual) in residuals.iter().enumerate() {
                let residual = *residual as f32;
                if residual != 0.0 {
                    parts.indices.push(feature as u32);
                    data.push(residual);
                }
            }
            parts.indptr.push(parts.indices.len() as u64);
        }
        CellBlock::from_parts(parts, input.n_features())
    }

    /// Write what the columns explain of row `row`, negated, to `out`.
    fn minus_explained(
        &self,
        rows: &Rows,
        row: usize,
        out: &mut [f64],
    ) -> Result<(), CytoplexError> {
        match (self.model.as_ref(), rows) {
            (Model::Linear(fit), Rows::Numbers(numbers)) => {
                for (out, intercept) in out.iter_mut().zip(&fit.intercepts) {
                    *out = -intercept;
                }
                let keys = fit.origin.len();
                for (key, coefficients) in fit.coefficients.iter().enumerate() {
                    let offset = numbers[row * keys + key] - fit.origin[key];
                    for (out, coefficient) in out.iter_mut().zip(coefficients) {
                        *out -= offset * coefficient;
                    }
                }
            }
            (Model::Means(means), Rows::Categories(labels)) => {
                let means = means.get(&labels[row]).ok_or_else(|| {
                    // Every cell of the apply pass was in the statistics pass.
                    CytoplexError::InvalidCellBlock {
                        context: "regress_out apply pass".to_owned(),
                        problem: format!("no mean for the category '{}'", labels[row]),
                    }
                })?;
                for (out, mean) in out.iter_mut().zip(means) {
                    *out = -mean;
                }
            }
            _ => unreachable!("the model and the rows come from the same regressors"),
        }
        Ok(())
    }
}

/// `CP-E117` for a block of other features than the `expected` ones.
fn check_features(pass: &str, expected: usize, layer: &CellBlock) -> Result<(), CytoplexError> {
    if layer.n_features() as usize == expected {
        return Ok(());
    }
    Err(CytoplexError::InvalidCellBlock {
        context: format!("regress_out {pass} pass"),
        problem: format!(
            "statistics of {expected} features, a block of {} features",
            layer.n_features()
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Cells of one value each for three features (0 is not stored).
    const CELLS: [[f64; 3]; 6] = [
        [1.0, 0.0, 5.0],
        [3.0, 2.0, 5.0],
        [0.0, 1.0, 5.0],
        [4.0, 0.0, 5.0],
        [2.0, 7.0, 5.0],
        [6.0, 1.0, 5.0],
    ];

    fn sums(numbers: &[Vec<f64>], cells: std::ops::Range<usize>) -> NumberSums {
        let mut sums = NumberSums::new(numbers[0].len(), 3);
        for cell in cells {
            sums.add(
                &numbers[cell],
                &[0, 1, 2],
                &CELLS[cell].map(|value| value as f32),
                ROUNDING_F32,
            );
        }
        sums
    }

    /// The residuals of every cell, feature by feature.
    fn residuals(fit: &LinearFit, numbers: &[Vec<f64>]) -> Vec<[f64; 3]> {
        (CELLS.iter().zip(numbers))
            .map(|(values, numbers)| {
                std::array::from_fn(|feature| {
                    let explained: f64 = (0..numbers.len())
                        .map(|key| {
                            (numbers[key] - fit.origin[key]) * fit.coefficients[key][feature]
                        })
                        .sum();
                    values[feature] - fit.intercepts[feature] - explained
                })
            })
            .collect()
    }

    /// Residuals of a least squares fit are orthogonal to the intercept and every column.
    fn check_orthogonal(numbers: &[Vec<f64>], fit: &LinearFit, tolerance: f64) {
        let residuals = residuals(fit, numbers);
        for feature in 0..3 {
            let sum: f64 = residuals.iter().map(|row| row[feature]).sum();
            assert!(sum.abs() < tolerance, "sum {sum}");
            for key in 0..numbers[0].len() {
                let mean = numbers.iter().map(|row| row[key]).sum::<f64>() / 6.0;
                let product: f64 = (residuals.iter().zip(numbers))
                    .map(|(row, numbers)| row[feature] * (numbers[key] - mean))
                    .sum();
                assert!(product.abs() < tolerance, "key {key}: {product}");
            }
        }
    }

    #[test]
    fn the_fit_is_least_squares_whatever_the_leaves_and_offsets() {
        let plain: Vec<Vec<f64>> = [
            [1.0, 9.0],
            [2.0, 3.0],
            [4.0, 4.0],
            [7.0, 1.0],
            [5.0, 8.0],
            [3.0, 2.0],
        ]
        .map(|row| row.to_vec())
        .to_vec();
        let whole = sums(&plain, 0..6).fit();
        check_orthogonal(&plain, &whole, 1e-12);
        let mut parts = sums(&plain, 0..2);
        parts.combine(&sums(&plain, 2..2));
        parts.combine(&sums(&plain, 2..6));
        check_orthogonal(&plain, &parts.fit(), 1e-12);
        // Values like timestamps: 1e9 and a spread of 1.
        let far: Vec<Vec<f64>> = (plain.iter())
            .map(|row| vec![row[0] + 1e9, row[1] * 1e-6])
            .collect();
        let mut parts = sums(&far, 0..3);
        parts.combine(&sums(&far, 3..6));
        for (far, plain) in (residuals(&parts.fit(), &far).iter()).zip(residuals(&whole, &plain)) {
            for (far, plain) in far.iter().zip(plain) {
                assert!((far - plain).abs() < 1e-9, "{far} {plain}");
            }
        }
    }

    #[test]
    fn columns_that_add_nothing_are_left_out() {
        let one: Vec<Vec<f64>> = [1.0, 2.0, 4.0, 7.0, 5.0, 3.0].map(|x| vec![x]).to_vec();
        // Twice the first column plus 3, and a column of one value.
        let more: Vec<Vec<f64>> = (one.iter())
            .map(|row| vec![row[0], 2.0 * row[0] + 3.0, 8.0])
            .collect();
        let fit = sums(&more, 0..6).fit();
        let expected = residuals(&sums(&one, 0..6).fit(), &one);
        for (got, expected) in residuals(&fit, &more).iter().zip(expected) {
            for (got, expected) in got.iter().zip(expected) {
                assert!((got - expected).abs() < 1e-12, "{got} {expected}");
            }
        }
        assert!(fit.coefficients[2].iter().all(|value| *value == 0.0));
    }
}
