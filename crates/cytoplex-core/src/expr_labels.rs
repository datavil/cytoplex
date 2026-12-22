//! `is_in` and `replace` (issue 81): operations of an expression with a list of values or a
//! table of names.
//!
//! Does: build both with their operands checked ([`Expr::is_in`], [`Expr::replace`]), and
//! lower them to Polars. Text is matched as text, so a categorical column and a label it
//! does not have behave as with `==`; numbers and booleans are compared by Polars' own `==`,
//! so `is_in` keeps exactly the rows `==` joined by `|` keeps. Null stays null.
//! Does not: give a replaced categorical column its categories. The lowered result is
//! text; the executor knows the categories of the column and orders the new ones.
//!
//! Both lower to one function over the whole column, not to a Polars operation per value:
//! a list of thousands of IDs is one hash lookup per row, and nested expressions do not
//! repeat their input.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use polars::prelude::{
    Column, DataFrame, DataType, Expr as PolarsExpr, Field, IntoColumn, IntoLazy, NamedFrom,
    PlSmallStr, PolarsResult, Series, col, lit,
};

use crate::expr::{Expr, ExprNode, ExprSide, Literal, Operand, describe_kind, operand_error};
use crate::expr_dtype::ExprDtype;

impl<A: ExprSide> Expr<A> {
    /// `self.is_in(values)`: a boolean expression, true where the value equals one of
    /// `values`, as `==` compares them; null where the value is missing.
    ///
    /// # Errors
    /// `CP-E205` for a value of another kind than this expression (or than the first value,
    /// while this expression's kind is unknown); `CP-E207` if the result would be deeper
    /// than [`crate::MAX_EXPR_DEPTH`].
    pub fn is_in(&self, values: impl Into<Arc<[Literal]>>) -> Result<Self, CytoplexError> {
        let values: Arc<[Literal]> = values.into();
        let mut kind = self.dtype();
        for value in values.iter() {
            if !kind.matches(value.dtype()) {
                let like = if self.dtype() == ExprDtype::Unknown {
                    "the first value"
                } else {
                    "the values of the expression"
                };
                return Err(operand_error(
                    "is_in",
                    format!("{}, like {like}", describe_kind(kind, "value")),
                    &Operand::<A>::Literal(value.clone()),
                ));
            }
            if kind == ExprDtype::Unknown {
                kind = value.dtype();
            }
        }
        let depth = Self::deeper("is_in", self.depth())?;
        Ok(Self::with_depth(
            ExprNode::IsIn {
                input: Arc::clone(self.node()),
                values,
            },
            ExprDtype::Boolean,
            depth,
        ))
    }

    /// `self.replace(mapping)`: this text with every value that is an old name (first of a
    /// pair) replaced by its new one; other values stay, null included.
    ///
    /// # Errors
    /// `CP-E205` if this expression is not a string (or unknown); `CP-E207` if the result
    /// would be deeper than [`crate::MAX_EXPR_DEPTH`].
    pub fn replace(
        &self,
        mapping: impl Into<Arc<[(String, String)]>>,
    ) -> Result<Self, CytoplexError> {
        if !self.dtype().is_one_of(&[ExprDtype::String]) {
            return Err(operand_error(
                "replace",
                "a string expression".to_owned(),
                &Operand::Expr(self.clone()),
            ));
        }
        let depth = Self::deeper("replace", self.depth())?;
        Ok(Self::with_depth(
            ExprNode::Replace {
                input: Arc::clone(self.node()),
                mapping: mapping.into(),
            },
            ExprDtype::String,
            depth,
        ))
    }
}

/// The new name of `label` under `mapping`: `label` itself if it is not an old name.
pub fn replaced_label<'a>(mapping: &'a [(String, String)], label: &'a str) -> &'a str {
    mapping
        .iter()
        .find(|(old, _)| old == label)
        .map_or(label, |(_, new)| new)
}

/// `input.is_in(values)` in Polars.
pub(crate) fn lower_is_in(input: PolarsExpr, values: &Arc<[Literal]>) -> PolarsExpr {
    let values = Arc::clone(values);
    let is_text = values
        .iter()
        .all(|value| matches!(value, Literal::String(_)));
    let boolean = |_: &_, field: &Field| Ok(Field::new(field.name().clone(), DataType::Boolean));
    if is_text {
        let labels: HashSet<String> = values
            .iter()
            .filter_map(|value| match value {
                Literal::String(label) => Some(label.clone()),
                _ => None,
            })
            .collect();
        return input.cast(DataType::String).map(
            move |column| {
                let text = column.str()?;
                let found: Vec<Option<bool>> = text
                    .iter()
                    .map(|value| value.map(|value| labels.contains(value)))
                    .collect();
                Ok(Series::new(column.name().clone(), found).into_column())
            },
            boolean,
        );
    }
    input.map(move |column| equals_any(column, &values), boolean)
}

/// Whether each value of `column` equals one of the numbers or booleans `values`, by
/// Polars' `==`.
fn equals_any(column: Column, values: &[Literal]) -> PolarsResult<Column> {
    let name = column.name().clone();
    let value = PlSmallStr::from_static("value");
    let mut tests: Vec<PolarsExpr> = values
        .iter()
        .map(|literal| {
            col(value.clone()).eq(match literal {
                Literal::Boolean(value) => lit(*value),
                Literal::Int(value) => lit(*value),
                Literal::Float(value) => lit(*value),
                Literal::String(value) => lit(value.as_str()),
            })
        })
        .collect();
    // Joined in pairs, so thousands of values make a shallow tree.
    while tests.len() > 1 {
        tests = tests
            .chunks(2)
            .map(|pair| match pair {
                [left, right] => left.clone().or(right.clone()),
                _ => pair[0].clone(),
            })
            .collect();
    }
    let frame = DataFrame::new_infer_height(vec![column.with_name(value)])?;
    let result = frame.lazy().select(tests).collect()?;
    Ok(result.columns()[0].clone().with_name(name))
}

/// `input.replace(mapping)` in Polars: text.
pub(crate) fn lower_replace(input: PolarsExpr, mapping: &[(String, String)]) -> PolarsExpr {
    // The first of two entries for one name counts, as in `replaced_label`.
    let mut names: HashMap<String, String> = HashMap::with_capacity(mapping.len());
    for (old, new) in mapping {
        names.entry(old.clone()).or_insert_with(|| new.clone());
    }
    input.cast(DataType::String).map(
        move |column| {
            let text = column.str()?;
            let replaced: Vec<Option<&str>> = text
                .iter()
                .map(|value| value.map(|value| names.get(value).map_or(value, String::as_str)))
                .collect();
            Ok(Series::new(column.name().clone(), replaced).into_column())
        },
        |_, field| Ok(Field::new(field.name().clone(), DataType::String)),
    )
}
