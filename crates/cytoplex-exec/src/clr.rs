//! The centred log-ratio in the executor (issue #60): `normalize_clr`'s statistics pass
//! and apply pass.
//!
//! Does: write `log1p(x / g)` for a count `x`, in `f64`, rounded once to a `float32` layer,
//! with `g = exp(sum(log1p(x)) / n)` the geometric mean of one cell over its `n` features or
//! of one feature over the `n` cells, zeros counted in `n`. This is Seurat's `CLR`
//! (`NormalizeData`) and the default flavour of muon's `prot.pp.clr`. A mean per feature
//! takes one pass over the cells; one per cell is found while the row is written. A stored 0
//! stays 0, also in a cell or a feature without counts, whose `g` is 1.
//! Does not: accept a negative or non-finite value, whose logarithm has no meaning here, or
//! centre the logarithms at 0, which would make every zero a negative value of its own.

use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_store::{AlignedBuffer, CellBlock, CellData, CellValues, ValueDtype};

use crate::cell_block_pool::CellBlockPool;
use crate::kernels::KernelValue;
use crate::pipeline_block::PipelineBlock;

/// The statistics pass of a mean per feature: each feature's sum of `log1p`, over a leaf's
/// cells or all of them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct LogSums {
    n_cells: u64,
    sums: Vec<f64>,
    /// The first value that is negative or not finite.
    refused: Option<f64>,
}

impl LogSums {
    pub(crate) fn new(n_features: usize) -> Self {
        Self {
            n_cells: 0,
            sums: vec![0.0; n_features],
            refused: None,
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
        self.refused = self.refused.or(right.refused);
    }

    /// Add the rows of `layer`.
    ///
    /// # Errors
    /// `CP-E117` if the block's features are not the sums' (a cytoplex bug).
    pub(crate) fn fold(&mut self, layer: &CellBlock) -> Result<(), CytoplexError> {
        check_features("statistics", self.sums.len(), layer)?;
        self.n_cells += layer.n_rows() as u64;
        match layer.data() {
            CellValues::F32(values) => self.add(layer.indices(), values),
            CellValues::U32(values) => self.add(layer.indices(), values),
        }
        Ok(())
    }

    fn add<T: KernelValue>(&mut self, indices: &[u32], values: &[T]) {
        for (&feature, value) in indices.iter().zip(values) {
            match logarithm(value.to_f64()) {
                Ok(logarithm) => self.sums[feature as usize] += logarithm,
                Err(value) => self.refused = self.refused.or(Some(value)),
            }
        }
    }

    /// The refusal if `layer` held a value without a logarithm.
    ///
    /// # Errors
    /// `CP-E215`.
    pub(crate) fn check_values(&self, layer: &str) -> Result<(), CytoplexError> {
        self.refused
            .map_or(Ok(()), |value| Err(not_a_count(layer, value)))
    }

    /// Each feature's geometric mean; 1 for one without counts, or without cells.
    pub(crate) fn geometric_means(&self) -> Vec<f64> {
        (self.sums.iter())
            .map(|&sum| geometric_mean(sum, self.n_cells))
            .collect()
    }
}

/// `log1p(value)`, or `value` if it is negative or not finite.
fn logarithm(value: f64) -> Result<f64, f64> {
    if value >= 0.0 && value.is_finite() {
        Ok(value.ln_1p())
    } else {
        Err(value)
    }
}

/// `exp(sum / n)`: at least 1, as no logarithm is negative.
fn geometric_mean(sum: f64, n: u64) -> f64 {
    if n == 0 { 1.0 } else { (sum / n as f64).exp() }
}

fn not_a_count(layer: &str, value: f64) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: "normalize_clr".to_owned(),
        parameter: "layer".to_owned(),
        value: format!("'{layer}'"),
        problem: format!("the centred log-ratio is taken of counts, but the layer holds {value}"),
        accepted: "a layer of finite values of at least 0, such as 'counts'".to_owned(),
    }
}

/// What `normalize_clr`'s statistics pass found.
#[derive(Debug, Clone, PartialEq)]
pub struct ClrStatistics {
    geometric_means: Option<Arc<Vec<f64>>>,
}

impl ClrStatistics {
    /// Each feature's geometric mean; `None` with a mean per cell, which takes no pass.
    pub fn geometric_means(&self) -> Option<&[f64]> {
        self.geometric_means.as_ref().map(|means| means.as_slice())
    }
}

/// The apply pass: writes layer `into` from layer `layer`.
#[derive(Debug, Clone)]
pub(crate) struct ClrMap {
    layer: String,
    into: String,
    /// Each feature's geometric mean; `None` to take each cell's.
    of_features: Option<Arc<Vec<f64>>>,
}

impl ClrMap {
    /// The map with the means of `sums`, or with a mean per cell for `None`.
    pub(crate) fn new(
        layer: String,
        into: String,
        sums: Option<&LogSums>,
    ) -> (Self, ClrStatistics) {
        let of_features = sums.map(|sums| Arc::new(sums.geometric_means()));
        let statistics = ClrStatistics {
            geometric_means: of_features.clone(),
        };
        let map = Self {
            layer,
            into,
            of_features,
        };
        (map, statistics)
    }

    /// The layer it reads (task 5.16).
    pub(crate) fn input_layer(&self) -> &str {
        &self.layer
    }

    /// Write the normalized values into `block` (replacing a layer of the same name).
    ///
    /// # Errors
    /// `CP-E215` for a value without a logarithm; `CP-E109` if the input layer is not in the
    /// block, `CP-E117` if the block's features are not the statistics' (never for a plan
    /// built by cytoplex).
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
        if let Some(means) = &self.of_features {
            check_features("apply", means.len(), input)?;
        }
        let mut parts = pool.take(ValueDtype::F32);
        parts.indptr.extend_from_slice(input.indptr());
        parts.indices.extend_from_slice(input.indices());
        if let CellData::F32(data) = &mut parts.data {
            data.reserve(input.indices().len());
            match input.data() {
                CellValues::F32(values) => self.normalize(input, values, data)?,
                CellValues::U32(values) => self.normalize(input, values, data)?,
            }
        }
        let output = CellBlock::from_parts_like(parts, input)?;
        if let Some(replaced) = block.layers.insert(self.into.clone(), output) {
            pool.recycle(replaced);
        }
        Ok(block)
    }

    /// Append each entry's normalized value to `data`, in order.
    fn normalize<T: KernelValue>(
        &self,
        input: &CellBlock,
        values: &[T],
        data: &mut AlignedBuffer<f32>,
    ) -> Result<(), CytoplexError> {
        if let Some(means) = &self.of_features {
            // The statistics pass has checked the values.
            for (&feature, value) in input.indices().iter().zip(values) {
                data.push((value.to_f64() / means[feature as usize]).ln_1p() as f32);
            }
            return Ok(());
        }
        let n_features = input.n_features();
        for row in input.indptr().windows(2) {
            let values = &values[row[0] as usize..row[1] as usize];
            let mut sum = 0.0;
            for value in values {
                sum +=
                    logarithm(value.to_f64()).map_err(|value| not_a_count(&self.layer, value))?;
            }
            let mean = geometric_mean(sum, n_features);
            for value in values {
                data.push((value.to_f64() / mean).ln_1p() as f32);
            }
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
        context: format!("normalize_clr {pass} pass"),
        problem: format!(
            "statistics of {expected} features, a block of {} features",
            layer.n_features()
        ),
    })
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use cytoplex_plan::ClrPer;
    use polars::prelude::DataFrame;

    use super::*;

    /// Cells [1, 0, 0] [3, 2, 0] [0, 0, 0] [0, 4, 0]; feature 2 and cell 2 hold only a
    /// stored 0.
    fn counts() -> CellBlock {
        CellBlock::from_u32(
            vec![0, 1, 3, 4, 5],
            vec![0, 0, 1, 2, 1],
            vec![1, 3, 2, 0, 4],
            3,
        )
        .unwrap()
    }

    /// The statistics pass over `leaves`, one after the other.
    fn sums(leaves: &[CellBlock]) -> LogSums {
        let mut sums = LogSums::new(leaves[0].n_features() as usize);
        for block in leaves {
            let mut leaf = LogSums::new(sums.n_features());
            leaf.fold(block).unwrap();
            sums.combine(&leaf);
        }
        sums
    }

    fn run(per: ClrPer, layer: CellBlock) -> Result<CellBlock, CytoplexError> {
        let sums = match per {
            ClrPer::Cell => None,
            ClrPer::Feature => {
                let sums = sums(std::slice::from_ref(&layer));
                sums.check_values("counts")?;
                Some(sums)
            }
        };
        let (map, statistics) = ClrMap::new("counts".to_owned(), "clr".to_owned(), sums.as_ref());
        assert_eq!(statistics.geometric_means().is_some(), sums.is_some());
        let n_cells = layer.n_rows();
        let block = PipelineBlock {
            cell_block: 0,
            cells: (0..n_cells as u64).collect(),
            layers: BTreeMap::from([("counts".to_owned(), layer)]),
            columns: DataFrame::empty_with_height(n_cells),
        };
        let mut out = map.apply(block, &CellBlockPool::new(4), "store")?;
        Ok(out.layers.remove("clr").unwrap())
    }

    #[test]
    fn values_follow_the_definition_and_stored_zeros_stay_zero() {
        // 1 + x of the counts multiplied, then the root: over 3 features or 4 cells.
        let cell = [2.0_f64, 12.0, 12.0, 1.0, 5.0].map(|product| product.powf(1.0 / 3.0));
        let feature = [8.0_f64, 8.0, 15.0, 1.0, 15.0].map(|product| product.powf(0.25));
        for (per, means) in [(ClrPer::Cell, cell), (ClrPer::Feature, feature)] {
            let layer = run(per, counts()).unwrap();
            assert_eq!(layer.indptr(), counts().indptr());
            assert_eq!(layer.indices(), counts().indices());
            let CellValues::F32(values) = layer.data() else {
                panic!("the centred log-ratio is float32")
            };
            let expected = [1.0, 3.0, 2.0, 0.0, 4.0].into_iter().zip(means);
            for (value, (count, mean)) in values.iter().zip(expected) {
                let expected = (1.0 + count / mean).ln();
                assert!((f64::from(*value) - expected).abs() < 1e-7, "{per}");
            }
            assert_eq!(values[3].to_bits(), 0.0_f32.to_bits());
        }
    }

    #[test]
    fn the_cells_before_and_after_add_up() {
        let block = |counts: Vec<u32>| {
            let n = counts.len();
            CellBlock::from_u32((0..=n as u64).collect(), vec![0; n], counts, 1).unwrap()
        };
        let whole = sums(&[block(vec![1, 3, 0, 7])]);
        assert_eq!(sums(&[block(vec![1, 3]), block(vec![0, 7])]), whole);
        assert!((whole.geometric_means()[0] - 64.0_f64.powf(0.25)).abs() < 1e-12);
        assert_eq!(LogSums::new(2).geometric_means(), [1.0, 1.0]);
    }

    #[test]
    fn a_value_without_a_logarithm_is_refused() {
        for value in [-1.0_f32, -0.5, f32::NAN, f32::INFINITY] {
            for per in [ClrPer::Cell, ClrPer::Feature] {
                let layer = CellBlock::from_f32(vec![0, 1], vec![0], vec![value], 1).unwrap();
                assert_eq!(run(per, layer).unwrap_err().code(), "CP-E215", "{per}");
            }
        }
    }

    #[test]
    fn a_block_of_other_features_is_a_bug_reported() {
        let error = LogSums::new(2).fold(&counts()).unwrap_err();
        assert_eq!(error.code(), "CP-E117");
    }
}
