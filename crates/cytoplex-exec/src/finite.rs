//! The check that a layer holds finite values (issue #95).
//!
//! Does: find the first `NaN` or infinite value of a block, and refuse it with the name of the
//! step and the layer. A result computed with such a value looks like any other, so every step
//! that would carry it on refuses it instead.
//! Does not: check steps with a rule of their own, such as those that need counts.

use cytoplex_error::CytoplexError;
use cytoplex_store::{CellBlock, CellValues};

/// The first value of `block` that is `NaN` or infinite.
pub(crate) fn first_not_finite(block: &CellBlock) -> Option<f32> {
    let CellValues::F32(values) = block.data() else {
        return None;
    };
    // Without a branch per value, so that the compiler checks many at once.
    let chunk = values.chunks(1024).find(|chunk| {
        !chunk
            .iter()
            .fold(true, |all, value| all & value.is_finite())
    })?;
    chunk.iter().copied().find(|value| !value.is_finite())
}

/// Check that `block`, which `function` reads as `layer`, holds finite values.
///
/// # Errors
/// `CP-E215` naming the first value that is `NaN` or infinite.
pub fn check_finite(function: &str, layer: &str, block: &CellBlock) -> Result<(), CytoplexError> {
    match first_not_finite(block) {
        None => Ok(()),
        Some(value) => Err(refused(
            function,
            layer,
            &format!("it holds the value {value}"),
        )),
    }
}

/// `CP-E215` for `layer`, which `function` cannot read because of `problem`.
pub(crate) fn refused(function: &str, layer: &str, problem: &str) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: function.to_owned(),
        parameter: "layer".to_owned(),
        value: format!("'{layer}'"),
        problem: problem.to_owned(),
        accepted: "a layer of finite values".to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_value_that_is_not_finite_is_found_wherever_it_is() {
        let block = |values: Vec<f32>| {
            let n = values.len();
            CellBlock::from_f32(vec![0, n as u64], (0..n as u32).collect(), values, n as u64)
                .unwrap()
        };
        let finite = vec![f32::MAX; 3000];
        assert_eq!(first_not_finite(&block(finite.clone())), None);
        for at in [0, 1023, 1024, 2999] {
            let mut values = finite.clone();
            values[at] = f32::NEG_INFINITY;
            assert_eq!(first_not_finite(&block(values)), Some(f32::NEG_INFINITY));
        }
        let error = check_finite("scale", "counts", &block(vec![1.0, f32::NAN])).unwrap_err();
        assert_eq!(error.code(), "CP-E215");
        assert!(error.to_string().contains("it holds the value NaN"));
    }
}
