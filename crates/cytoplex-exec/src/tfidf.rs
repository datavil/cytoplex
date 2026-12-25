//! TF-IDF in the executor (issue #46): `tfidf`'s statistics pass and apply pass.
//!
//! Does: weigh a count as muon's `atac.pp.tfidf` does, in `f64`, rounded once to a
//! `float32` layer: `tf = count / cell total x scale_factor`, `idf = cells / feature total`
//! (the total of the counts, as muon and Signac, not the number of cells with one), each
//! through `log1p` if asked, and their product. One pass sums each feature's counts, then
//! the rows of a block are mapped entry by entry, so the layer is as sparse as its input.
//! A stored 0 stays 0, also in a cell or a feature whose total is 0.
//! Does not: accept a negative or non-finite value, whose logarithms have no meaning here.

use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::Tfidf;
use cytoplex_store::{CellBlock, CellData, CellValues, ValueDtype};

use crate::cell_block_pool::CellBlockPool;
use crate::kernels::KernelValue;
use crate::pipeline_block::PipelineBlock;

/// The statistics pass: each feature's total, over a leaf's cells or all of them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FeatureTotals {
    n_cells: u64,
    sums: Vec<f64>,
    /// The first value that is negative or not finite.
    refused: Option<f64>,
}

impl FeatureTotals {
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
    /// `CP-E117` if the block's features are not the totals' (a cytoplex bug).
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
            let value = value.to_f64();
            if self.refused.is_none() && !(value >= 0.0 && value.is_finite()) {
                self.refused = Some(value);
            }
            self.sums[feature as usize] += value;
        }
    }

    /// The refusal if `layer` held a value that cannot be weighed.
    ///
    /// # Errors
    /// `CP-E215`.
    pub(crate) fn check_values(&self, layer: &str) -> Result<(), CytoplexError> {
        let Some(value) = self.refused else {
            return Ok(());
        };
        Err(CytoplexError::InvalidArgument {
            function: "tfidf".to_owned(),
            parameter: "layer".to_owned(),
            value: format!("'{layer}'"),
            problem: format!(
                "TF-IDF weighs counts of fragments or reads, but the layer holds {value}"
            ),
            accepted: "a layer of finite values of at least 0, such as 'counts'".to_owned(),
        })
    }

    /// Each feature's inverse document frequency; 0 for a feature without counts, which
    /// has nothing to weigh.
    pub(crate) fn idf(&self, log_idf: bool) -> Vec<f64> {
        self.sums
            .iter()
            .map(|&sum| {
                let idf = self.n_cells as f64 / sum;
                match (sum > 0.0, log_idf) {
                    (false, _) => 0.0,
                    (true, true) => idf.ln_1p(),
                    (true, false) => idf,
                }
            })
            .collect()
    }
}

/// What `tfidf`'s statistics pass found: each feature's inverse document frequency.
#[derive(Debug, Clone, PartialEq)]
pub struct TfidfStatistics {
    pub(crate) idf: Arc<Vec<f64>>,
}

impl TfidfStatistics {
    /// Each feature's weight (its `log1p` with `log_idf`); 0 without counts.
    pub fn idf(&self) -> &[f64] {
        &self.idf
    }
}

/// The apply pass: writes layer `into` from layer `layer`.
#[derive(Debug, Clone)]
pub(crate) struct TfidfMap {
    layer: String,
    into: String,
    weights: Tfidf,
    idf: Arc<Vec<f64>>,
}

impl TfidfMap {
    pub(crate) fn new(layer: String, into: String, weights: Tfidf, idf: Arc<Vec<f64>>) -> Self {
        Self {
            layer,
            into,
            weights,
            idf,
        }
    }

    /// The layer it reads (task 5.16).
    pub(crate) fn input_layer(&self) -> &str {
        &self.layer
    }

    /// Write the weighed values into `block` (replacing a layer of the same name).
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
        check_features("apply", self.idf.len(), input)?;
        let mut parts = pool.take(ValueDtype::F32);
        parts.indptr.extend_from_slice(input.indptr());
        parts.indices.extend_from_slice(input.indices());
        if let CellData::F32(data) = &mut parts.data {
            data.reserve(input.indices().len());
            match input.data() {
                CellValues::F32(values) => {
                    self.weigh(input, values, |row| data.extend_from_slice(row));
                }
                CellValues::U32(values) => {
                    self.weigh(input, values, |row| data.extend_from_slice(row));
                }
            }
        }
        let output = CellBlock::from_parts_like(parts, input)?;
        if let Some(replaced) = block.layers.insert(self.into.clone(), output) {
            pool.recycle(replaced);
        }
        Ok(block)
    }

    /// Call `write` with each row's weighed values, in order.
    fn weigh<T: KernelValue>(
        &self,
        input: &CellBlock,
        values: &[T],
        mut write: impl FnMut(&[f32]),
    ) {
        let Tfidf {
            scale_factor,
            log_tf,
            log_tfidf,
            ..
        } = self.weights;
        let mut weighed = Vec::new();
        for row in input.indptr().windows(2) {
            let entries = row[0] as usize..row[1] as usize;
            let values = &values[entries.clone()];
            let total: f64 = values.iter().map(|value| value.to_f64()).sum();
            weighed.clear();
            weighed.extend(
                input.indices()[entries]
                    .iter()
                    .zip(values)
                    .map(|(&feature, value)| {
                        let value = value.to_f64();
                        if value == 0.0 {
                            return 0.0;
                        }
                        let tf = value / total * scale_factor;
                        let tf = if log_tf { tf.ln_1p() } else { tf };
                        let product = tf * self.idf[feature as usize];
                        (if log_tfidf { product.ln_1p() } else { product }) as f32
                    }),
            );
            write(&weighed);
        }
    }
}

/// `CP-E117` for a block of other features than the `expected` ones.
fn check_features(pass: &str, expected: usize, layer: &CellBlock) -> Result<(), CytoplexError> {
    if layer.n_features() as usize == expected {
        return Ok(());
    }
    Err(CytoplexError::InvalidCellBlock {
        context: format!("tfidf {pass} pass"),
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

    fn run(weights: Tfidf) -> Vec<f32> {
        let block = counts();
        let mut totals = FeatureTotals::new(3);
        totals.fold(&block).unwrap();
        totals.check_values("counts").unwrap();
        let idf = Arc::new(totals.idf(weights.log_idf));
        let map = TfidfMap::new("counts".to_owned(), "tfidf".to_owned(), weights, idf);
        let pipeline_block = PipelineBlock {
            cell_block: 0,
            cells: (0..4).collect(),
            layers: BTreeMap::from([("counts".to_owned(), block)]),
            columns: DataFrame::empty_with_height(4),
        };
        let out = map
            .apply(pipeline_block, &CellBlockPool::new(4), "store")
            .unwrap();
        let layer = &out.layers["tfidf"];
        assert_eq!(layer.indptr(), counts().indptr());
        assert_eq!(layer.indices(), counts().indices());
        match layer.data() {
            CellValues::F32(values) => values.to_vec(),
            CellValues::U32(_) => panic!("TF-IDF is float32"),
        }
    }

    #[test]
    fn weights_follow_the_definition_and_stored_zeros_stay_zero() {
        // Feature totals 4 and 6 over 4 cells, cell totals 1, 5, 0 and 4.
        let fractions = [(1.0, 1.0), (0.6, 1.0), (0.4, 4.0 / 6.0), (1.0, 4.0 / 6.0)];
        let expected = |weigh: &dyn Fn(f64, f64) -> f64| -> Vec<f32> {
            let mut values: Vec<f32> = fractions
                .iter()
                .map(|&(tf, idf)| weigh(tf, idf) as f32)
                .collect();
            values.insert(3, 0.0);
            values
        };
        assert_eq!(
            run(Tfidf::default()),
            expected(&|tf, idf: f64| (tf * 1e4).ln_1p() * idf.ln_1p())
        );
        let plain = Tfidf {
            scale_factor: 1.0,
            log_tf: false,
            log_idf: false,
            log_tfidf: false,
        };
        assert_eq!(run(plain), expected(&|tf, idf| tf * idf));
        let log_tfidf = Tfidf {
            log_tfidf: true,
            ..plain
        };
        assert_eq!(run(log_tfidf), expected(&|tf, idf| (tf * idf).ln_1p()));
    }

    #[test]
    fn a_value_that_cannot_be_weighed_is_refused() {
        for value in [-1.0_f32, f32::NAN, f32::INFINITY] {
            let block = CellBlock::from_f32(vec![0, 1], vec![0], vec![value], 1).unwrap();
            let mut totals = FeatureTotals::new(1);
            totals.fold(&block).unwrap();
            assert_eq!(totals.check_values("counts").unwrap_err().code(), "CP-E215");
        }
    }

    #[test]
    fn a_block_of_other_features_is_a_bug_reported() {
        let error = FeatureTotals::new(2).fold(&counts()).unwrap_err();
        assert_eq!(error.code(), "CP-E117");
    }
}
