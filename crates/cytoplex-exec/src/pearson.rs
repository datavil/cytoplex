//! Analytic Pearson residuals in the executor (issue #40, plan 6.23): the null model, and
//! `normalize_pearson_residuals`' statistics pass and apply pass.
//!
//! Does: take the residual of a count as scanpy's `experimental.pp` does, step by step in
//! `f64`: `mu = feature total x cell total / total`, `(count - mu) / sqrt(mu + mu x mu /
//! theta)`, clipped to `[-clip, clip]` ([`NullModel`], shared with the flavour
//! `pearson_residuals` of `highly_variable_genes`, `hvg_pass.rs`). A row at a time: its
//! zeros have residuals too. The step sums each feature's counts in one pass, then writes
//! the residuals of the rows of a block to a `float32` layer that stores what is not 0, as a
//! centred `scale` does.
//! A feature or a cell without counts expects 0 and holds 0: its residuals are 0 (scanpy
//! divides 0 by 0, deviations.md).
//! Does not: hold more than a row of dense values beside the layer it writes.

use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::PearsonResiduals;
use cytoplex_store::{CellBlock, CellData, CellValues, ValueDtype};

use crate::cell_block_pool::CellBlockPool;
use crate::kernels::KernelValue;
use crate::pipeline_block::PipelineBlock;

/// Whether `value` is a count: a non-negative integer.
pub(crate) fn is_count(value: f64) -> bool {
    value >= 0.0 && value.fract() == 0.0
}

/// The refusal of a layer that holds `value`, which is not a count; `what` names the
/// flavour or the method that models counts.
pub(crate) fn not_counts(function: &str, what: &str, layer: &str, value: f64) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: function.to_owned(),
        parameter: "layer".to_owned(),
        value: format!("'{layer}'"),
        problem: format!(
            "{what} models raw counts (non-negative integers), but the layer holds {value}"
        ),
        accepted: "a layer of raw counts (the 'counts' layer before normalize_total and \
                   log1p); scanpy only warns here"
            .to_owned(),
    }
}

/// What a count is expected to be: the totals of a group of cells and the parameters.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct NullModel {
    /// Each feature's counts over the group's cells.
    feature_totals: Arc<Vec<f64>>,
    /// Every count of the group.
    total: f64,
    theta: f64,
    clip: f64,
}

impl NullModel {
    /// The model of a group of cells with these totals; `clip` is resolved.
    pub(crate) fn new(feature_totals: Vec<f64>, theta: f64, clip: f64) -> Self {
        Self {
            total: feature_totals.iter().sum(),
            feature_totals: Arc::new(feature_totals),
            theta,
            clip,
        }
    }

    /// The residuals of a cell with these counts, written over them (`row`: a value per
    /// feature, its zeros included; `cell_total` their sum).
    pub(crate) fn residuals(&self, cell_total: f64, row: &mut [f64]) {
        for (value, feature_total) in row.iter_mut().zip(self.feature_totals.iter()) {
            let mu = feature_total * cell_total / self.total;
            let residual = (*value - mu) / (mu + mu * mu / self.theta).sqrt();
            // No branch: the loop runs on vectors.
            let clipped = residual.max(-self.clip).min(self.clip);
            *value = if mu > 0.0 { clipped } else { 0.0 };
        }
    }
}

/// Call `each` with the residuals of every row that `model_of` gives a model, in order.
pub(crate) fn for_each_row<'a, T: KernelValue>(
    indptr: &[u64],
    indices: &[u32],
    values: &[T],
    n_features: usize,
    model_of: impl Fn(usize) -> Option<&'a NullModel>,
    mut each: impl FnMut(usize, &[f64]),
) {
    let mut scratch = vec![0.0; n_features];
    for row in 0..indptr.len().saturating_sub(1) {
        let Some(model) = model_of(row) else { continue };
        let entries = indptr[row] as usize..indptr[row + 1] as usize;
        scratch.fill(0.0);
        let mut cell_total = 0.0;
        for (&feature, value) in indices[entries.clone()].iter().zip(&values[entries]) {
            let value = value.to_f64();
            scratch[feature as usize] = value;
            cell_total += value;
        }
        model.residuals(cell_total, &mut scratch);
        each(row, &scratch);
    }
}

/// The first pass of `normalize_pearson_residuals`: each feature's counts, over a leaf's
/// cells or all of them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct CountTotals {
    n_cells: u64,
    sums: Vec<f64>,
    /// The first value that is not a count.
    non_count: Option<f64>,
}

impl CountTotals {
    pub(crate) fn new(n_features: usize) -> Self {
        Self {
            n_cells: 0,
            sums: vec![0.0; n_features],
            non_count: None,
        }
    }

    pub(crate) fn n_features(&self) -> usize {
        self.sums.len()
    }

    /// `self` (the cells before) and `right` (the cells after) as one.
    pub(crate) fn combine(&mut self, right: &Self) {
        self.n_cells += right.n_cells;
        for (sum, right) in self.sums.iter_mut().zip(&right.sums) {
            *sum += right;
        }
        self.non_count = self.non_count.or(right.non_count);
    }

    /// Add the rows of `layer`.
    ///
    /// # Errors
    /// `CP-E117` if the block's features are not the totals' (a cytoplex bug).
    pub(crate) fn fold(&mut self, layer: &CellBlock) -> Result<(), CytoplexError> {
        check_features("statistics", self.sums.len(), layer)?;
        self.n_cells += layer.indptr().len().saturating_sub(1) as u64;
        match layer.data() {
            CellValues::F32(values) => self.add(layer.indices(), values),
            CellValues::U32(values) => self.add(layer.indices(), values),
        }
        Ok(())
    }

    fn add<T: KernelValue>(&mut self, indices: &[u32], values: &[T]) {
        for (&feature, value) in indices.iter().zip(values) {
            let value = value.to_f64();
            if self.non_count.is_none() && !is_count(value) {
                self.non_count = Some(value);
            }
            self.sums[feature as usize] += value;
        }
    }

    /// The refusal if `layer` held a value that is not a count.
    ///
    /// # Errors
    /// `CP-E215`.
    pub(crate) fn check_counts(&self, layer: &str) -> Result<(), CytoplexError> {
        match self.non_count {
            Some(value) => Err(not_counts(
                "normalize_pearson_residuals",
                "the null model of Pearson residuals",
                layer,
                value,
            )),
            None => Ok(()),
        }
    }

    /// The null model of all the cells.
    pub(crate) fn model(self, residuals: PearsonResiduals) -> NullModel {
        let clip = residuals
            .clip
            .unwrap_or_else(|| (self.n_cells as f64).sqrt());
        NullModel::new(self.sums, residuals.theta, clip)
    }
}

/// What `normalize_pearson_residuals`' statistics pass found.
#[derive(Debug, Clone, PartialEq)]
pub struct PearsonStatistics {
    pub(crate) model: NullModel,
}

impl PearsonStatistics {
    /// Each feature's total count over the cells.
    pub fn feature_totals(&self) -> &[f64] {
        &self.model.feature_totals
    }

    /// The bound of the residuals: `clip`, or the square root of the number of cells.
    pub fn clip(&self) -> f64 {
        self.model.clip
    }
}

/// The apply pass of `normalize_pearson_residuals`: writes layer `into` from layer `layer`.
#[derive(Debug, Clone)]
pub(crate) struct PearsonMap {
    layer: String,
    into: String,
    model: NullModel,
}

impl PearsonMap {
    pub(crate) fn new(layer: String, into: String, model: NullModel) -> Self {
        Self { layer, into, model }
    }

    /// The layer it reads (task 5.16).
    pub(crate) fn input_layer(&self) -> &str {
        &self.layer
    }

    /// Write the residuals into `block` (replacing a layer of the same name).
    ///
    /// # Errors
    /// `CP-E109` if the input layer is not in the block (never for a plan built by
    /// cytoplex); `CP-E117` if the block's features are not the statistics' (a cytoplex
    /// bug).
    pub(crate) fn apply(
        &self,
        mut block: PipelineBlock,
        pool: &CellBlockPool,
        store: &str,
    ) -> Result<PipelineBlock, CytoplexError> {
        let input = block
            .layers
            .get(&self.layer)
            .ok_or_else(|| CytoplexError::MissingMember {
                kind: "layer".to_owned(),
                name: self.layer.clone(),
                store: store.to_owned(),
                suggestions: Box::default(),
            })?;
        check_features("apply", self.model.feature_totals.len(), input)?;
        let output = match input.data() {
            CellValues::F32(values) => self.residual_block(input, values, pool)?,
            CellValues::U32(values) => self.residual_block(input, values, pool)?,
        };
        if let Some(replaced) = block.layers.insert(self.into.clone(), output) {
            pool.recycle(replaced);
        }
        Ok(block)
    }

    fn residual_block<T: KernelValue>(
        &self,
        input: &CellBlock,
        values: &[T],
        pool: &CellBlockPool,
    ) -> Result<CellBlock, CytoplexError> {
        let n_features = self.model.feature_totals.len();
        let rows = input.indptr().len().saturating_sub(1);
        let mut parts = pool.take(ValueDtype::F32);
        let CellData::F32(data) = &mut parts.data else {
            unreachable!("the pool gives the dtype asked for")
        };
        let (indptr, indices) = (&mut parts.indptr, &mut parts.indices);
        indptr.push(0);
        indices.reserve(rows * n_features);
        data.reserve(rows * n_features);
        for_each_row(
            input.indptr(),
            input.indices(),
            values,
            n_features,
            |_| Some(&self.model),
            |_, residuals| {
                for (feature, &residual) in residuals.iter().enumerate() {
                    let residual = residual as f32;
                    if residual != 0.0 {
                        indices.push(feature as u32);
                        data.push(residual);
                    }
                }
                indptr.push(indices.len() as u64);
            },
        );
        CellBlock::from_parts(parts, input.n_features())
    }
}

/// `CP-E117` for a block of other features than the `expected` ones.
fn check_features(pass: &str, expected: usize, layer: &CellBlock) -> Result<(), CytoplexError> {
    if layer.n_features() as usize == expected {
        return Ok(());
    }
    Err(CytoplexError::InvalidCellBlock {
        context: format!("normalize_pearson_residuals {pass} pass"),
        problem: format!(
            "statistics of {expected} features, a block of {} features",
            layer.n_features()
        ),
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use polars::prelude::DataFrame;

    use super::*;

    /// Cells [1, 0, 0] [3, 2, 0] [0, 0, 0] [0, 4, 0]: feature 2 and cell 2 hold no count.
    fn counts() -> CellBlock {
        CellBlock::from_u32(vec![0, 1, 3, 3, 4], vec![0, 0, 1, 1], vec![1, 3, 2, 4], 3).unwrap()
    }

    fn run(theta: f64, clip: Option<f64>) -> CellBlock {
        let block = counts();
        let mut totals = CountTotals::new(3);
        totals.fold(&block).unwrap();
        totals.check_counts("counts").unwrap();
        let model = totals.model(PearsonResiduals { theta, clip });
        let map = PearsonMap::new("counts".to_owned(), "residuals".to_owned(), model);
        let pipeline_block = PipelineBlock {
            cell_block: 0,
            cells: (0..4).collect(),
            layers: BTreeMap::from([("counts".to_owned(), block)]),
            columns: DataFrame::empty_with_height(4),
        };
        let pool = CellBlockPool::new(4);
        let mut out = map.apply(pipeline_block, &pool, "store").unwrap();
        out.layers.remove("residuals").unwrap()
    }

    #[test]
    fn residuals_are_scanpys_and_a_row_or_column_of_zeros_has_none() {
        let out = run(100.0, None);
        let residual = |count: f64, feature: f64, cell: f64| {
            let mu = feature * cell / 10.0;
            ((count - mu) / (mu + mu * mu / 100.0).sqrt()).clamp(-2.0, 2.0) as f32
        };
        // Feature totals 4 and 6, cell totals 1, 5, 0 and 4: features 0 and 1 of three cells.
        assert_eq!(out.indptr(), [0, 2, 4, 4, 6]);
        assert_eq!(out.indices(), [0, 1, 0, 1, 0, 1]);
        let CellValues::F32(values) = out.data() else {
            panic!("residuals are float32")
        };
        assert_eq!(
            values,
            [
                residual(1.0, 4.0, 1.0),
                residual(0.0, 6.0, 1.0),
                residual(3.0, 4.0, 5.0),
                residual(2.0, 6.0, 5.0),
                residual(0.0, 4.0, 4.0),
                residual(4.0, 6.0, 4.0),
            ]
        );
    }

    #[test]
    fn clip_and_an_infinite_theta() {
        let clipped = run(100.0, Some(0.25));
        let CellValues::F32(values) = clipped.data() else {
            panic!("residuals are float32")
        };
        assert!(values.iter().all(|value| value.abs() <= 0.25));
        assert_eq!(run(100.0, Some(0.0)).indices().len(), 0);
        // f64::MAX stands for infinity (cytoplex-plan's `PearsonResiduals`).
        assert_eq!(run(f64::MAX, None), run(f64::INFINITY, None));
    }

    #[test]
    fn other_values_than_counts_are_refused() {
        for value in [1.5_f32, -1.0, f32::NAN] {
            let block = CellBlock::from_f32(vec![0, 1], vec![0], vec![value], 1).unwrap();
            let mut totals = CountTotals::new(1);
            totals.fold(&block).unwrap();
            let error = totals.check_counts("counts").unwrap_err();
            assert_eq!(error.code(), "CP-E215");
        }
    }

    #[test]
    fn a_block_of_other_features_is_a_bug_reported() {
        let error = CountTotals::new(2).fold(&counts()).unwrap_err();
        assert_eq!(error.code(), "CP-E117");
    }
}
