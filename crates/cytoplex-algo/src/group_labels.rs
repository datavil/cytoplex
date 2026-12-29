//! The group label of each cell of a stream's blocks (task 6.10's `groupby`).
//!
//! Does: give each row of a [`PipelineBlock`] its `groupby` value as text, from the
//! block's computed columns (`with_cells`) or else the stored cell table's column (read
//! once, only that column, at the rows' table positions); a null value is `None` (no group). Labels get small
//! codes in the order first seen ([`LabelCodes`]). Labels sort as scanpy orders its
//! categories ([`GroupColumn::compare`]): an `Enum` column in its category order, a
//! numeric one by value, any other as text. [`label_groups`] does the same for a column read
//! as a whole.
//! Does not: pick groups (`rank_genes.rs`).

use std::cmp::Ordering;
use std::collections::HashMap;

use cytoplex_error::CytoplexError;
use cytoplex_exec::PipelineBlock;
use cytoplex_store::{AtlasSource, TableAxis};
use polars::prelude::{Column, DataType, IdxCa, IdxSize, StringChunked};

/// The position of a cell without a label among the groups of [`label_groups`].
pub(crate) const NO_GROUP: u32 = u32::MAX;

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

/// The labels of a whole cell column in order (an `Enum`'s categories, numbers by value, else
/// as text), those no cell has left out, and each cell's position among them: [`NO_GROUP`]
/// for a null or `NaN`.
///
/// # Errors
/// `CP-E113` if the labels cannot be read as text.
pub(crate) fn label_groups(labels: &Column) -> Result<(Vec<String>, Vec<u32>), CytoplexError> {
    let series = labels.as_materialized_series();
    let order = LabelOrder::of(series.dtype());
    let missing = match series.dtype() {
        DataType::Float32 | DataType::Float64 => Some(
            series
                .is_nan()
                .map_err(|error| corrupt(labels, &error.to_string()))?,
        ),
        _ => None,
    };
    let text = series
        .cast(&DataType::String)
        .map_err(|error| corrupt(labels, &error.to_string()))?;
    let text: &StringChunked = text
        .str()
        .map_err(|error| corrupt(labels, &error.to_string()))?;
    let mut codes = LabelCodes::default();
    let mut groups: Vec<u32> = text
        .iter()
        .map(|label| label.map_or(NO_GROUP, |label| codes.code(label)))
        .collect();
    if let Some(missing) = missing {
        for (group, missing) in groups.iter_mut().zip(missing.iter()) {
            if missing == Some(true) {
                *group = NO_GROUP;
            }
        }
    }
    // A code no cell kept (NaN's) is no group.
    let mut kept = vec![false; codes.labels().len()];
    for &group in groups.iter().filter(|&&group| group != NO_GROUP) {
        kept[group as usize] = true;
    }
    let mut sorted: Vec<u32> = (0..codes.labels().len() as u32)
        .filter(|&code| kept[code as usize])
        .collect();
    let names = codes.labels();
    sorted.sort_by(|&a, &b| order.compare(&names[a as usize], &names[b as usize]));
    let mut position = vec![NO_GROUP; names.len()];
    for (rank, &code) in sorted.iter().enumerate() {
        position[code as usize] = rank as u32;
    }
    for group in &mut groups {
        if *group != NO_GROUP {
            *group = position[*group as usize];
        }
    }
    let names = sorted
        .iter()
        .map(|&code| names[code as usize].clone())
        .collect();
    Ok((names, groups))
}

/// A cell column that cannot be read.
pub(crate) fn corrupt(labels: &Column, problem: &str) -> CytoplexError {
    CytoplexError::CorruptTable {
        path: "cells.parquet".to_owned(),
        problem: format!("column '{}': {problem}", labels.name()),
    }
}
