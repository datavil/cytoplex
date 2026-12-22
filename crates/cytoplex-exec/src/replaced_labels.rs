//! The categories of a replaced categorical column (issue 81).
//!
//! Does: give the text `column.replace(mapping)` evaluates to its categories, those of the
//! column in their order, each under its new name, a name that comes twice kept where it
//! comes first. The categories are the column's, not the values of the rows at hand, so
//! every block of cells gets the same list.
//! Does not: touch a replaced text column that is no `Enum` (a copy of the IDs): it has no
//! category order, and stays text as the copy does. Its categories are the names sorted
//! as text when it is stored; those of a copy stored first are in the order of the IDs. The
//! values are the same: only the order differs, and a block does not hold all the IDs.

use std::collections::HashSet;

use cytoplex_core::{ExprNode, Source, replaced_label};
use polars::prelude::{DataFrame, DataType, FrozenCategories, PolarsResult, Series};

/// `values`, the result of `node` over `table`, as an `Enum` if `node` replaces the labels
/// of an `Enum` column; else unchanged.
///
/// # Errors
/// Polars' own, if a value is none of the categories (a bug).
pub(crate) fn with_categories(
    node: &ExprNode,
    values: Series,
    table: &DataFrame,
) -> PolarsResult<Series> {
    if !matches!(node, ExprNode::Replace { .. }) {
        return Ok(values);
    }
    let Some(categories) = categories(node, table) else {
        return Ok(values);
    };
    let categories = FrozenCategories::new(categories.iter().map(String::as_str))?;
    values.strict_cast(&DataType::from_frozen_categories(categories))
}

/// The categories of `node`: an `Enum` column of `table`, or one replaced any number of
/// times. `None` for anything else.
fn categories(node: &ExprNode, table: &DataFrame) -> Option<Vec<String>> {
    // The replacements around the column, the last one first.
    let mut mappings = Vec::new();
    let mut node = node;
    let name = loop {
        match node {
            ExprNode::Replace { input, mapping } => {
                mappings.push(mapping);
                node = input;
            }
            ExprNode::Source(Source::Column { name }) => break name,
            _ => return None,
        }
    };
    let DataType::Enum(stored, _) = table.column(name).ok()?.dtype() else {
        return None;
    };
    let mut seen = HashSet::new();
    Some(
        stored
            .categories()
            .values_iter()
            .map(|label| {
                let renamed = mappings
                    .iter()
                    .rev()
                    .fold(label, |label, mapping| replaced_label(mapping, label));
                renamed.to_owned()
            })
            .filter(|label| seen.insert(label.clone()))
            .collect(),
    )
}
