//! The counts of the ambient profile (issue #39): each feature's sum over the empty droplets.
//!
//! Does: add up the droplets one after another in stream order, so the result has the same
//! bits however the stream was cut (R11); refuse a value that is no count (issue #95), which a
//! sum over the droplets may hide.
//! Does not: choose the droplets (the plan it reads does).

use cytoplex_error::CytoplexError;
use cytoplex_store::{CellBlock, CellValues};

use crate::kernels::KernelValue;

/// The sums over the droplets seen so far.
#[derive(Debug, Clone, PartialEq)]
pub struct AmbientCounts {
    sums: Vec<f64>,
}

impl AmbientCounts {
    /// Sums over no droplet.
    pub fn new(n_features: usize) -> Self {
        Self {
            sums: vec![0.0; n_features],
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
                context: "ambient_profile".to_owned(),
                problem: format!(
                    "sums of {} features, a block of {} features",
                    self.sums.len(),
                    layer.n_features()
                ),
            });
        }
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
            let value = value.to_f64();
            if !(value >= 0.0 && value.is_finite()) {
                return Err(CytoplexError::InvalidArgument {
                    function: "Atlas.ambient_profile".to_owned(),
                    parameter: "layer".to_owned(),
                    value: format!("'{name}'"),
                    problem: format!("the profile is made of counts, but the layer holds {value}"),
                    accepted: "a layer of finite values of at least 0, such as 'counts'".to_owned(),
                });
            }
            self.sums[feature as usize] += value;
        }
        Ok(())
    }

    /// Each feature's sum.
    pub fn into_sums(self) -> Vec<f64> {
        self.sums
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn block(values: [f32; 3]) -> CellBlock {
        CellBlock::from_f32(vec![0, 2, 3], vec![0, 1, 1], values.to_vec(), 2).unwrap()
    }

    #[test]
    fn the_sums_go_on_over_blocks() {
        let mut counts = AmbientCounts::new(2);
        counts.fold("counts", &block([1.0, 2.0, 3.0])).unwrap();
        counts.fold("counts", &block([4.0, 0.5, 0.0])).unwrap();
        assert_eq!(counts.into_sums(), [5.0, 5.5]);
    }

    #[test]
    fn a_value_that_is_no_count_is_refused_though_the_sum_hides_it() {
        for value in [-1.0, f32::NAN, f32::INFINITY] {
            let error = AmbientCounts::new(2)
                .fold("counts", &block([1.0, value, 3.0]))
                .unwrap_err();
            assert_eq!(error.code(), "CP-E215");
        }
        let error = AmbientCounts::new(3)
            .fold("counts", &block([1.0, 2.0, 3.0]))
            .unwrap_err();
        assert_eq!(error.code(), "CP-E117");
    }
}
