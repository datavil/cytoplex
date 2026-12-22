//! The feature column an import takes the symbols from (issue 32).
//!
//! Does: add a copy of a text column of the feature table as its `symbol` column, where
//! `by='symbol'` looks features up (CELLxGENE files keep symbols in `feature_name`).
//! Does not: rename or drop the column, replace a `symbol` column the input has, or
//! guess which column holds symbols.

use cytoplex_core::SYMBOL_COLUMN;
use cytoplex_error::CytoplexError;
use polars::prelude::{DataFrame, DataType};

use crate::table_axis::TableAxis;

/// Add the column `from` of the feature table `features` as its last column, `symbol`.
/// Nothing changes for `None`, or when `from` is `symbol` itself and exists.
///
/// # Errors
/// `CP-E112` if `features` has no column `from`, the column is not text, or `features` has
/// another `symbol` column.
pub(crate) fn add_symbols(
    features: &mut DataFrame,
    from: Option<&str>,
) -> Result<(), CytoplexError> {
    let Some(from) = from else { return Ok(()) };
    let invalid = |problem: String, accepted: &str| CytoplexError::InvalidTableColumn {
        axis: TableAxis::Features.as_str().to_owned(),
        column: from.to_owned(),
        problem,
        accepted: accepted.to_owned(),
    };
    let Ok(column) = features.column(from) else {
        let names: Vec<String> = features
            .columns()
            .iter()
            .take(20)
            .map(|column| format!("'{}'", column.name()))
            .collect();
        return Err(invalid(
            format!(
                "does not exist, so it cannot be the symbols; the first columns are {}",
                names.join(", ")
            ),
            "name a text column of the feature table as symbol=",
        ));
    };
    if !matches!(column.dtype(), DataType::String | DataType::Enum(..)) {
        return Err(invalid(
            format!("has dtype {}, and gene symbols are text", column.dtype()),
            "name a text column of the feature table as symbol=",
        ));
    }
    if from == SYMBOL_COLUMN {
        return Ok(());
    }
    if features.column(SYMBOL_COLUMN).is_ok() {
        return Err(invalid(
            format!(
                "cannot be the symbols: the feature table already has a '{SYMBOL_COLUMN}' column"
            ),
            "leave symbol= out to use that column, or rename it in the input",
        ));
    }
    let mut symbols = column.clone();
    symbols.rename(SYMBOL_COLUMN.into());
    features.with_column(symbols).map(|_| ()).map_err(|error| {
        invalid(
            error.to_string(),
            "a feature table with one value per feature",
        )
    })
}
