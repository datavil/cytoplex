//! The background of dsb (issue #61): each protein's mean and standard deviation of
//! `ln(count + 10)` over the empty droplets.
//!
//! Does: add up the droplets one after another in stream order, so the result has the same
//! bits however the stream was cut (R11). A droplet without a count of a protein adds
//! nothing: the sums are of `ln(count + 10) - ln(10)`, which is 0 for it.
//! Does not: choose the droplets (the plan it reads does).

use cytoplex_error::CytoplexError;
use cytoplex_plan::DSB_PSEUDOCOUNT;
use cytoplex_store::{CellBlock, CellValues};

use crate::kernels::KernelValue;

/// The sums over the droplets seen so far.
#[derive(Debug, Clone, PartialEq)]
pub struct DsbBackground {
    n_droplets: u64,
    sums: Vec<f64>,
    squares: Vec<f64>,
    /// The values stored for each feature, and the least and largest of them.
    stored: Vec<u64>,
    least: Vec<f64>,
    largest: Vec<f64>,
}

impl DsbBackground {
    /// Sums over no droplet.
    pub fn new(n_features: usize) -> Self {
        Self {
            n_droplets: 0,
            sums: vec![0.0; n_features],
            squares: vec![0.0; n_features],
            stored: vec![0; n_features],
            least: vec![f64::INFINITY; n_features],
            largest: vec![f64::NEG_INFINITY; n_features],
        }
    }

    /// Add the rows of `layer`, named `name`, after those added before.
    ///
    /// # Errors
    /// `CP-E215` for a value that is negative or not finite; `CP-E117` for a block of other
    /// features (a cytoplex bug).
    pub fn fold(&mut self, name: &str, layer: &CellBlock) -> Result<(), CytoplexError> {
        if layer.n_features() as usize != self.sums.len() {
            return Err(CytoplexError::InvalidCellBlock {
                context: "dsb_background".to_owned(),
                problem: format!(
                    "sums of {} features, a block of {} features",
                    self.sums.len(),
                    layer.n_features()
                ),
            });
        }
        self.n_droplets += layer.n_rows() as u64;
        match layer.data() {
            CellValues::F32(values) => self.add(name, layer.indices(), values),
            CellValues::U32(values) => self.add(name, layer.indices(), values),
        }
    }

    fn add<T: KernelValue>(
        &mut self,
        name: &str,
        indices: &[u32],
        values: &[T],
    ) -> Result<(), CytoplexError> {
        for (&feature, value) in indices.iter().zip(values) {
            let (feature, value) = (feature as usize, value.to_f64());
            if !(value >= 0.0 && value.is_finite()) {
                return Err(not_a_count("Atlas.dsb_background", name, value));
            }
            let above = libm::log1p(value / DSB_PSEUDOCOUNT);
            self.sums[feature] += above;
            self.squares[feature] += above * above;
            self.stored[feature] += 1;
            self.least[feature] = self.least[feature].min(value);
            self.largest[feature] = self.largest[feature].max(value);
        }
        Ok(())
    }

    /// The droplets added.
    pub fn n_droplets(&self) -> u64 {
        self.n_droplets
    }

    /// Each feature's mean (NaN without droplets).
    pub fn means(&self) -> Vec<f64> {
        let n = self.n_droplets as f64;
        let base = libm::log(DSB_PSEUDOCOUNT);
        self.sums.iter().map(|sum| base + sum / n).collect()
    }

    /// Each feature's standard deviation, over `n - 1` (NaN with fewer than 2 droplets);
    /// exactly 0 for one with the same count in every droplet.
    pub fn stds(&self) -> Vec<f64> {
        let n = self.n_droplets as f64;
        (0..self.sums.len())
            .map(|feature| {
                let least = if self.stored[feature] < self.n_droplets {
                    0.0
                } else {
                    self.least[feature]
                };
                if self.n_droplets >= 2 && self.largest[feature] <= least {
                    return 0.0;
                }
                let sum = self.sums[feature];
                ((self.squares[feature] - sum * sum / n).max(0.0) / (n - 1.0)).sqrt()
            })
            .collect()
    }
}

/// `CP-E215` for a value dsb takes no logarithm of.
pub(crate) fn not_a_count(function: &str, layer: &str, value: f64) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: function.to_owned(),
        parameter: "layer".to_owned(),
        value: format!("'{layer}'"),
        problem: format!("dsb is computed from counts, but the layer holds {value}"),
        accepted: "a layer of finite values of at least 0, such as 'counts'".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(rows: &[[u32; 3]]) -> CellBlock {
        let (mut indptr, mut indices, mut data) = (vec![0], Vec::new(), Vec::new());
        for row in rows {
            for (feature, &value) in row.iter().enumerate() {
                if value > 0 {
                    indices.push(feature as u32);
                    data.push(value);
                }
            }
            indptr.push(indices.len() as u64);
        }
        CellBlock::from_u32(indptr, indices, data, 3).unwrap()
    }

    #[test]
    fn mean_and_std_count_the_zeros() {
        // Feature 0 varies, feature 1 is 4 everywhere, feature 2 has no count.
        let rows = [[1, 4, 0], [0, 4, 0], [7, 4, 0], [2, 4, 0]];
        let mut whole = DsbBackground::new(3);
        whole.fold("counts", &block(&rows)).unwrap();
        let mut parts = DsbBackground::new(3);
        parts.fold("counts", &block(&rows[..1])).unwrap();
        parts.fold("counts", &block(&rows[1..])).unwrap();
        assert_eq!(whole, parts);
        assert_eq!(whole.n_droplets(), 4);
        let logs = rows.map(|row| (f64::from(row[0]) + 10.0).ln());
        let mean = logs.iter().sum::<f64>() / 4.0;
        let variance = logs.iter().map(|log| (log - mean).powi(2)).sum::<f64>() / 3.0;
        let (means, stds) = (whole.means(), whole.stds());
        assert!((means[0] - mean).abs() < 1e-14);
        assert!((stds[0] - variance.sqrt()).abs() < 1e-14);
        assert!((means[1] - 14.0_f64.ln()).abs() < 1e-14);
        assert!((means[2] - 10.0_f64.ln()).abs() < 1e-14);
        assert_eq!(stds[1..], [0.0, 0.0]);
        assert!(DsbBackground::new(1).means()[0].is_nan());
    }

    #[test]
    fn a_value_that_is_no_count_is_refused() {
        for value in [-1.0_f32, f32::NAN, f32::INFINITY] {
            let layer = CellBlock::from_f32(vec![0, 1], vec![0], vec![value], 1).unwrap();
            let error = DsbBackground::new(1).fold("counts", &layer).unwrap_err();
            assert_eq!(error.code(), "CP-E215");
        }
        let error = DsbBackground::new(2).fold("counts", &block(&[[1, 1, 1]]));
        assert_eq!(error.unwrap_err().code(), "CP-E117");
    }
}
