//! A `float32` cell column a step computed for the cells reaching it (`dpt`'s
//! pseudotime, issue #41), added to every block.
//!
//! Does: hold each cell's value by store table position and add the column to each
//! block's computed columns, replacing one of that name.
//! Does not: compute the values, or hold labels (`cluster_labels.rs`).

use std::sync::Arc;

use cytoplex_error::CytoplexError;
use polars::prelude::{DataFrame, NamedFrom, Series};

use crate::pipeline_block::PipelineBlock;

/// The values of one computed cell column.
#[derive(Debug, Clone)]
pub(crate) struct CellValueColumn {
    name: String,
    /// (store table position, value), by position.
    values: Arc<Vec<(u64, f32)>>,
}

impl CellValueColumn {
    /// The column `name` with `values[i]` for the cell at table position `cells[i]`.
    pub(crate) fn new(name: &str, cells: &[u64], values: &[f32]) -> Self {
        let mut by_cell: Vec<(u64, f32)> =
            cells.iter().copied().zip(values.iter().copied()).collect();
        by_cell.sort_unstable_by_key(|&(cell, _)| cell);
        Self {
            name: name.to_owned(),
            values: Arc::new(by_cell),
        }
    }

    /// `block` with its cells' values as the column.
    ///
    /// # Errors
    /// `CP-E215` if a cell of the block did not reach the step (the plan order makes that
    /// impossible, so this is a bug).
    pub(crate) fn apply(&self, mut block: PipelineBlock) -> Result<PipelineBlock, CytoplexError> {
        let values = block
            .cells
            .iter()
            .map(|cell| {
                self.values
                    .binary_search_by_key(cell, |&(position, _)| position)
                    .map(|index| self.values[index].1)
                    .map_err(|_| {
                        self.internal(&format!(
                            "the cell at table position {cell} did not reach the step"
                        ))
                    })
            })
            .collect::<Result<Vec<f32>, CytoplexError>>()?;
        let rows = block.cells.len();
        let mut computed =
            std::mem::replace(&mut block.columns, DataFrame::empty_with_height(rows));
        computed
            .with_column(Series::new(self.name.as_str().into(), values).into())
            .map_err(|error| self.internal(&error.to_string()))?;
        block.columns = computed;
        Ok(block)
    }

    fn internal(&self, problem: &str) -> CytoplexError {
        CytoplexError::InvalidArgument {
            function: "Pipeline::run".to_owned(),
            parameter: "plan".to_owned(),
            value: self.name.clone(),
            problem: format!("the cell column '{}': {problem}", self.name),
            accepted: "a plan built by cytoplex".to_owned(),
        }
    }
}
