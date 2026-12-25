//! The cell column a clustering writes (task 6.8), added to every block.
//!
//! Does: hold each clustered cell's label (by store table position) and add the
//! column `into` to each block's computed columns (replacing one of that name), as a
//! Polars `Enum` with the categories `"0"`, `"1"`, ... in number order: scanpy's
//! categorical labels (`natsorted`), every cluster a category even where a later
//! filter leaves it no cell. A restricted clustering (issue #84) gives its own categories
//! and may leave a cell without a label. The plan declares an `Enum` without a category count
//! (known only once the clustering ran); a sink writes it as this `Enum`.
//! Does not: cluster (see `leiden.rs`).

use std::sync::Arc;

use cytoplex_error::CytoplexError;
use polars::prelude::{DataFrame, DataType, FrozenCategories, NamedFrom, Series};

use crate::pipeline_block::PipelineBlock;

/// The labels of one clustering, added to each block.
#[derive(Debug, Clone)]
pub(crate) struct ClusterLabels {
    name: String,
    /// (store table position, label), by position.
    labels: Arc<Vec<(u64, Option<u32>)>>,
    categories: Arc<Vec<String>>,
    dtype: DataType,
}

impl ClusterLabels {
    /// The column `name` of `labels[i]` for the cell at table position `cells[i]`,
    /// with `n_clusters` categories.
    pub(crate) fn new(
        name: &str,
        cells: &[u64],
        labels: &[u32],
        n_clusters: u32,
    ) -> Result<Self, CytoplexError> {
        let categories = (0..n_clusters).map(|label| label.to_string()).collect();
        Self::with_categories(name, cells, labels.iter().copied().map(Some), categories)
    }

    /// The column `name` of `categories[labels[i]]` (null for `None`) for the cell at table
    /// position `cells[i]`.
    pub(crate) fn with_categories(
        name: &str,
        cells: &[u64],
        labels: impl Iterator<Item = Option<u32>>,
        categories: Vec<String>,
    ) -> Result<Self, CytoplexError> {
        let mut by_cell: Vec<(u64, Option<u32>)> = cells.iter().copied().zip(labels).collect();
        by_cell.sort_unstable_by_key(|&(cell, _)| cell);
        let frozen = FrozenCategories::new(categories.iter().map(String::as_str))
            .map_err(|error| internal(name, &error.to_string()))?;
        Ok(Self {
            name: name.to_owned(),
            labels: Arc::new(by_cell),
            categories: Arc::new(categories),
            dtype: DataType::from_frozen_categories(frozen),
        })
    }

    /// `block` with the labels of its cells as column `name`.
    ///
    /// # Errors
    /// `CP-E215` if a cell of the block was not clustered (the pipeline refuses plans
    /// where that could happen, so this is a bug).
    pub(crate) fn apply(&self, mut block: PipelineBlock) -> Result<PipelineBlock, CytoplexError> {
        let values = block
            .cells
            .iter()
            .map(|cell| {
                self.labels
                    .binary_search_by_key(cell, |&(position, _)| position)
                    .map(|index| {
                        (self.labels[index].1).map(|label| self.categories[label as usize].as_str())
                    })
                    .map_err(|_| {
                        internal(
                            &self.name,
                            &format!("the cell at table position {cell} was not clustered"),
                        )
                    })
            })
            .collect::<Result<Vec<Option<&str>>, CytoplexError>>()?;
        let column = Series::new(self.name.as_str().into(), values)
            .strict_cast(&self.dtype)
            .map_err(|error| internal(&self.name, &error.to_string()))?;
        let rows = block.cells.len();
        let mut computed =
            std::mem::replace(&mut block.columns, DataFrame::empty_with_height(rows));
        computed
            .with_column(column.into())
            .map_err(|error| internal(&self.name, &error.to_string()))?;
        block.columns = computed;
        Ok(block)
    }
}

fn internal(name: &str, problem: &str) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: "Pipeline::run".to_owned(),
        parameter: "plan".to_owned(),
        value: name.to_owned(),
        problem: format!("the cluster labels '{name}': {problem}"),
        accepted: "a plan built by cytoplex".to_owned(),
    }
}
