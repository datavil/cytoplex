//! The group label of each cell of a stream's blocks (task 6.10's `groupby`).
//!
//! Does: give each row of a [`PipelineBlock`] its `groupby` value as text, from the
//! block's computed columns (`with_cells`) or else the stored cell table's column (read
//! once, only that column, at the rows' table positions); a null value is `None` (no group). Labels get small
//! codes in the order first seen ([`LabelCodes`]). Labels sort as scanpy orders its
//! categories ([`GroupColumn::compare`]): an `Enum` column in its category order, a
//! numeric one by value, any other as text.
//! Does not: pick groups (`rank_genes.rs`).

use std::cmp::Ordering;
use std::collections::HashMap;

use cytoplex_error::CytoplexError;
use cytoplex_exec::PipelineBlock;
use cytoplex_store::{AtlasSource, TableAxis};
use polars::prelude::{Column, DataType, IdxCa, IdxSize, StringChunked};

/// The `groupby` cell column of one run and, once needed, its stored values.
#[derive(Debug)]
pub(crate) struct GroupColumn {
    name: String,
    source: AtlasSource,
    /// The store's cell count (`schema.json`), the stored column's length.
    n_stored_cells: u64,
    stored: Option<Column>,
    order: LabelOrder,
}

/// How the labels of a column sort (scanpy's category order).
#[derive(Debug, Default)]
pub(crate) enum LabelOrder {
    /// As text (strings: pandas sorts new categories).
    #[default]
    Text,
    /// By numeric value (integers and floats become sorted numeric categories).
    Numeric,
    /// By position in the `Enum`'s categories (a categorical keeps its order).
    Categories(HashMap<String, usize>),
}

impl LabelOrder {
    /// The order of the labels of a column of `dtype`.
    pub(crate) fn of(dtype: &DataType) -> Self {
        match dtype {
            DataType::Enum(categories, _) => Self::Categories(
                categories
                    .categories()
                    .values_iter()
                    .enumerate()
                    .map(|(position, label)| (label.to_owned(), position))
                    .collect(),
            ),
            dtype if dtype.is_primitive_numeric() => Self::Numeric,
            _ => Self::Text,
        }
    }

    /// The order of two labels.
    pub(crate) fn compare(&self, left: &str, right: &str) -> Ordering {
        match self {
            Self::Text => left.cmp(right),
            Self::Numeric => {
                let value = |label: &str| label.parse::<f64>().unwrap_or(f64::NAN);
                value(left)
                    .total_cmp(&value(right))
                    .then_with(|| left.cmp(right))
            }
            Self::Categories(positions) => {
                let position = |label: &str| positions.get(label).copied().unwrap_or(usize::MAX);
                position(left)
                    .cmp(&position(right))
                    .then_with(|| left.cmp(right))
            }
        }
    }
}

impl GroupColumn {
    /// The column `name` of the cells of the scanned atlas `source`, which holds
    /// `n_stored_cells` cells.
    pub(crate) fn new(name: &str, source: &AtlasSource, n_stored_cells: u64) -> Self {
        Self {
            name: name.to_owned(),
            source: source.clone(),
            n_stored_cells,
            stored: None,
            order: LabelOrder::Text,
        }
    }

    /// The order of two labels of this column (as seen in the last block read).
    pub(crate) fn compare(&self, left: &str, right: &str) -> Ordering {
        self.order.compare(left, right)
    }

    fn corrupt(&self, problem: String) -> CytoplexError {
        CytoplexError::CorruptTable {
            path: format!("{}/cells.parquet", self.source.path().display()),
            problem,
        }
    }

    /// The label of each row of `block` (null for no value), as one text column (no
    /// `String` per cell, task 12.9).
    ///
    /// # Errors
    /// As [`AtlasSource::table_column`]; `CP-E113` if the column cannot be read or cast to text.
    pub(crate) fn labels(&mut self, block: &PipelineBlock) -> Result<StringChunked, CytoplexError> {
        let series = if let Ok(column) = block.columns.column(&self.name) {
            column.as_materialized_series().clone()
        } else {
            if self.stored.is_none() {
                self.stored = Some(self.source.table_column(
                    TableAxis::Cells,
                    &self.name,
                    self.n_stored_cells,
                )?);
            }
            let positions = block
                .cells
                .iter()
                .map(|cell| IdxSize::try_from(*cell))
                .collect::<Result<Vec<_>, _>>()
                .map_err(|_| self.corrupt("a cell position is beyond Polars' index".to_owned()))?;
            let positions = IdxCa::from_vec("cells".into(), positions);
            let column = self.stored.as_ref().map_or_else(
                || Err(self.corrupt("the cell column was not read".to_owned())),
                Ok,
            )?;
            column
                .as_materialized_series()
                .take(&positions)
                .map_err(|error| self.corrupt(error.to_string()))?
        };
        self.order = LabelOrder::of(series.dtype());
        let text = series
            .cast(&DataType::String)
            .map_err(|error| self.corrupt(error.to_string()))?;
        let labels = text
            .str()
            .map_err(|error| self.corrupt(error.to_string()))?
            .clone();
        if labels.len() != block.cells.len() {
            return Err(self.corrupt(format!(
                "column '{}' has {} values for a block of {} cells",
                self.name,
                labels.len(),
                block.cells.len()
            )));
        }
        Ok(labels)
    }
}

/// Codes for labels in the order first seen; `None` (no group) has no code.
#[derive(Debug, Default)]
pub(crate) struct LabelCodes {
    codes: HashMap<String, u32>,
    labels: Vec<String>,
}

impl LabelCodes {
    /// The code of `label`, new if not seen before.
    pub(crate) fn code(&mut self, label: &str) -> u32 {
        if let Some(code) = self.codes.get(label) {
            return *code;
        }
        let code = u32::try_from(self.labels.len()).unwrap_or(u32::MAX);
        self.codes.insert(label.to_owned(), code);
        self.labels.push(label.to_owned());
        code
    }

    /// Every label seen, by code.
    pub(crate) fn labels(&self) -> &[String] {
        &self.labels
    }
}
