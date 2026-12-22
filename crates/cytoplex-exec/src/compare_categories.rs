//! Comparisons of categorical (`Enum`) columns whose categories differ from what they
//! are compared with: what Polars refuses to evaluate.
//!
//! Does: in an expression about to run over a table, compare two `Enum` columns with
//! different category lists by label under `==` and `!=` (both read as text, a missing
//! value stays null, R9), and refuse an ordering (`<`, `<=`, `>`, `>=`) that has no
//! answer with `CP-E205` naming the column: an ordered column against a label it does
//! not have, or against an ordered column with other categories.
//! Does not: change any other comparison (equal category lists, `==` and `!=` with a
//! label the column does not have: no row equals it), or refuse the ordering of an
//! unordered column (the resolver did, when the plan was built). The categories live in
//! the table, not in `schema.json` (format.md §5.4), so this runs with the plan.

use std::sync::Arc;

use cytoplex_core::{BinaryOp, Expr, ExprAxis, ExprNode, Literal, Operand, Source};
use cytoplex_error::CytoplexError;
use polars::prelude::{DataFrame, DataType, Expr as PolarsExpr, Operator};

/// A message lists at most this many categories of a column.
const LISTED_CATEGORIES: usize = 5;

/// `lowered`, the Polars form of `node` (an expression of axis `A`), ready to run over
/// `table`, which holds the table columns `node` reads.
///
/// # Errors
/// `CP-E205` for an ordering of an `Enum` column against a label it does not have (a
/// literal, or a value of a `String` column) or against an `Enum` column with other
/// categories.
pub(crate) fn compare_categories<A: ExprAxis>(
    node: &ExprNode,
    lowered: PolarsExpr,
    table: &DataFrame,
) -> Result<PolarsExpr, CytoplexError> {
    let mut by_label = false;
    let mut stack = vec![node];
    while let Some(node) = stack.pop() {
        match node {
            ExprNode::Source(_) | ExprNode::Literal(_) => {}
            ExprNode::Binary { op, left, right } => {
                match op {
                    BinaryOp::Eq | BinaryOp::NotEq => {
                        by_label |= match (column_name(left), column_name(right)) {
                            (Some(left), Some(right)) => categories_differ(table, left, right),
                            _ => false,
                        };
                    }
                    BinaryOp::Lt | BinaryOp::LtEq | BinaryOp::Gt | BinaryOp::GtEq => {
                        check_ordering::<A>(*op, left, right, table)?;
                    }
                    _ => {}
                }
                stack.push(right);
                stack.push(left);
            }
            ExprNode::Not(input)
            | ExprNode::Str { input, .. }
            | ExprNode::Null { input, .. }
            | ExprNode::Log1p(input)
            | ExprNode::IsIn { input, .. }
            | ExprNode::Replace { input, .. } => stack.push(input),
        }
    }
    if !by_label {
        return Ok(lowered);
    }
    Ok(lowered.map_expr(|expr| match expr {
        PolarsExpr::BinaryExpr {
            left,
            op: op @ (Operator::Eq | Operator::NotEq),
            right,
        } => {
            let differ = matches!(
                (&*left, &*right),
                (PolarsExpr::Column(left), PolarsExpr::Column(right))
                    if categories_differ(table, left, right)
            );
            let (left, right) = if differ {
                let text = |side: &PolarsExpr| Arc::new(side.clone().cast(DataType::String));
                (text(&left), text(&right))
            } else {
                (left, right)
            };
            PolarsExpr::BinaryExpr { left, op, right }
        }
        other => other,
    }))
}

/// The name of the table column `node` reads, if it is a plain column read.
fn column_name(node: &ExprNode) -> Option<&str> {
    match node {
        ExprNode::Source(Source::Column { name }) => Some(name),
        _ => None,
    }
}

/// The dtype of column `name` of `table`.
fn dtype<'a>(table: &'a DataFrame, name: &str) -> Option<&'a DataType> {
    table.column(name).ok().map(|column| column.dtype())
}

/// Whether `left` and `right` are both `Enum` columns of `table`, with different
/// category lists (other categories, or the same in another order).
fn categories_differ(table: &DataFrame, left: &str, right: &str) -> bool {
    matches!(
        (dtype(table, left), dtype(table, right)),
        (Some(left @ DataType::Enum(..)), Some(right @ DataType::Enum(..))) if left != right
    )
}

/// Refuse `left op right` (an ordering) if one side is an `Enum` column and the other
/// has a label outside its categories, or a category order of its own.
fn check_ordering<A: ExprAxis>(
    op: BinaryOp,
    left: &ExprNode,
    right: &ExprNode,
    table: &DataFrame,
) -> Result<(), CytoplexError> {
    let (Some(left_operand), Some(right_operand)) = (operand::<A>(left), operand::<A>(right))
    else {
        return Ok(());
    };
    for (side, other) in [(left, right), (right, left)] {
        let Some(name) = column_name(side) else {
            continue;
        };
        let Some(DataType::Enum(categories, _)) = dtype(table, name) else {
            continue;
        };
        let has = |label: &str| categories.mapping().get_cat(label).is_some();
        let column = Expr::<A>::column(name);
        let refused = |accepted: String, got: String| -> Result<(), CytoplexError> {
            Err(CytoplexError::ExpressionOperand {
                operation: op.symbol().to_owned(),
                accepted,
                got,
                operand: Expr::<A>::binary(left_operand.clone(), op, right_operand.clone())?
                    .to_string(),
            })
        };
        let unknown_label = |label: &str| {
            let mut listed: Vec<String> = categories
                .categories()
                .values_iter()
                .take(LISTED_CATEGORIES)
                .map(|category| format!("'{category}'"))
                .collect();
            if categories.categories().len() > LISTED_CATEGORIES {
                listed.push("...".to_owned());
            }
            refused(
                format!("a category of {column} ({})", listed.join(", ")),
                format!("the unknown label '{label}'"),
            )
        };
        match other {
            ExprNode::Literal(Literal::String(label)) if !has(label) => {
                return unknown_label(label);
            }
            ExprNode::Source(Source::Column { name: other }) => {
                if categories_differ(table, name, other) {
                    return refused(
                        "two categorical columns with the same categories in the same order"
                            .to_owned(),
                        format!(
                            "{column} and {} with different categories",
                            Expr::<A>::column(other.as_str())
                        ),
                    );
                }
                // A `String` column (the IDs): each of its values must be a category.
                let labels = table
                    .column(other)
                    .ok()
                    .and_then(|column| column.str().ok());
                if let Some(label) = labels
                    .into_iter()
                    .flat_map(|labels| labels.iter().flatten())
                    .find(|label| !has(label))
                {
                    return unknown_label(label);
                }
            }
            _ => {}
        }
    }
    Ok(())
}

/// `node`, one side of an ordering, as an operand of a new expression for a message.
/// `None` unless it is a column or a literal: nothing else is text, so nothing else
/// meets an `Enum` column.
fn operand<A: ExprAxis>(node: &ExprNode) -> Option<Operand<A>> {
    match node {
        ExprNode::Source(Source::Column { name }) => Some(Expr::column(name.as_str()).into()),
        ExprNode::Literal(literal) => Some(literal.clone().into()),
        _ => None,
    }
}
