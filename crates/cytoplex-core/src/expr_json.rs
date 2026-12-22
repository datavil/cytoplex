//! The JSON form of an expression, for the plan JSON (task 4.3).
//!
//! Does: write an expression as a flat list of entries, leaves and operations, each
//! operation naming its operands by their position in the list, the root last
//! ([`ExprJson`]); and build an expression back from such a list through the same
//! checked constructors Python and Rust code use, so a list read from text is checked
//! like a hand-built expression (operand kinds `CP-E205`, depth `CP-E207`, feature
//! names `CP-E208`), and structural problems (an operand not written before its
//! operation, a source on the wrong axis) are `CP-E217`.
//! Does not: resolve names. An expression built back is unresolved: column reads have
//! dtype `Unknown` until a plan resolves them again (the plan JSON replays each step,
//! which resolves its expressions, so a resolved expression comes back equal).
//!
//! Why a flat list and not nested objects: an expression may be 1000 levels deep
//! ([`crate::MAX_EXPR_DEPTH`]), deeper than `serde_json` reads by default and than a
//! recursive reader should risk on a small thread stack; and a subtree shared through
//! `Arc` by several operations (`a & a`) is written once. Sharing does not survive
//! resolution (the resolver rebuilds a tree, task 3.5), so plan expressions are written
//! expanded; and a short text sharing entries could expand into a huge tree when a plan
//! resolves it, so [`ExprJson::to_expr`] refuses one that expands beyond
//! [`MAX_EXPANDED_NODES`].

use std::collections::HashMap;
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use serde::de::{self, Unexpected};
use serde::{Deserialize, Deserializer, Serialize, Serializer};

use crate::col_name::ColName;
use crate::expr::{
    BinaryOp, CellAxis, CellExpr, Expr, ExprAxis, ExprNode, FeatureAxis, Literal, NullTest,
    Operand, StrFunction,
};
use crate::expr_dtype::ExprDtype;
use crate::expr_source::Source;
use crate::feature_qc_metric::FeatureQcMetric;
use crate::outlier::OutlierSide;
use crate::qc_metric::QcMetric;
use crate::schema::Axis;

/// The most nodes an expression read from JSON may have once every shared entry is
/// counted at each use (`CP-E217` beyond). Far beyond any written expression.
pub const MAX_EXPANDED_NODES: u64 = 1_000_000;

/// An expression as JSON: its entries, each operation after its operands, the root
/// last. Serializes as a JSON array.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct ExprJson(Vec<ExprEntry>);

/// One entry of an [`ExprJson`]: a leaf, a literal, or an operation on earlier entries
/// (named by their 0-based position). Tagged by `op`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "op", rename_all = "snake_case", deny_unknown_fields)]
pub enum ExprEntry {
    /// `cell_column(name)` / `feature_column(name)`.
    Column {
        /// The column name.
        name: String,
    },
    /// `cell_column(name).recompute()` / `feature_column(name).recompute()`.
    Recompute {
        /// The column name.
        name: String,
    },
    /// `gene_expression(feature_id, layer=layer)` (cell axis only).
    GeneExpression {
        /// The layer; `null` is the plan's default layer (resolved plans name it).
        layer: Option<String>,
        /// The feature ID.
        feature_id: String,
    },
    /// `gene_expression(symbol, by='symbol', layer=layer)`, unresolved (cell axis only).
    GeneSymbol {
        /// The layer; `null` is the plan's default layer.
        layer: Option<String>,
        /// The gene symbol.
        symbol: String,
    },
    /// `cell_profile(cell_id, layer=layer)` (feature axis only).
    CellProfile {
        /// The layer; `null` is the plan's default layer (resolved plans name it).
        layer: Option<String>,
        /// The cell ID.
        cell_id: String,
    },
    /// `cell_embedding(name, component)` / `feature_embedding(name, component)`.
    Embedding {
        /// The embedding name.
        name: String,
        /// The component, 0-based.
        component: u64,
    },
    /// `feature(name)`, unresolved (cell axis only).
    Feature {
        /// The name as written (`CD3E`, `log1p:CD3E`).
        name: String,
    },
    /// `total_counts(layer=layer)`, `features_detected(...)`,
    /// `total_counts_in(features, ...)`,
    /// `percent_counts_in(features, ...)` (cell axis only, task 6.1) or
    /// `percent_counts_in_top_features(n, ...)` (task 6.22).
    Qc {
        /// The metric's constructor name.
        metric: QcMetricName,
        /// The layer; `null` is the plan's default layer (resolved plans name it).
        layer: Option<String>,
        /// The feature set, a feature expression (`null` for a metric without one).
        features: Option<ExprJson>,
        /// `percent_counts_in_top_features`' number of features (absent for the others).
        #[serde(default, skip_serializing_if = "Option::is_none")]
        n: Option<u64>,
    },
    /// `is_outlier(input, n_mads, by=by, side=side, constant=constant)` (cell axis
    /// only, task 6.22).
    IsOutlier {
        /// The numeric cell expression judged.
        input: ExprJson,
        /// How many MADs from the median.
        #[serde(with = "float_text")]
        n_mads: f64,
        /// The cell column of the groups; `null` for one group of every cell.
        by: Option<String>,
        /// `both`, `lower` or `higher`.
        side: OutlierSide,
        /// The MAD's constant.
        #[serde(with = "float_text")]
        constant: f64,
    },
    /// `cells_detected(layer=layer)`, `feature_total_counts(...)`,
    /// `feature_mean_counts(...)` or `percent_dropout(...)` (feature axis only, task 6.13).
    FeatureQc {
        /// The metric, as its constructor's name.
        metric: FeatureQcMetric,
        /// The layer; `null` is the plan's default layer (resolved plans name it).
        layer: Option<String>,
    },
    /// A boolean literal.
    Boolean {
        /// The value.
        value: bool,
    },
    /// An integer literal.
    Int {
        /// The value.
        value: i64,
    },
    /// A float literal. Non-finite values are written `"NaN"`, `"inf"` and `"-inf"`
    /// (JSON numbers cannot hold them).
    Float {
        /// The value.
        #[serde(with = "float_text")]
        value: f64,
    },
    /// A string literal.
    String {
        /// The value.
        value: String,
    },
    /// `left <operator> right`.
    Binary {
        /// The Python operator (`==`, `+`, `&`, ...).
        operator: Operator,
        /// The entry of the left operand.
        left: usize,
        /// The entry of the right operand.
        right: usize,
    },
    /// `~input`.
    Not {
        /// The entry of the operand.
        input: usize,
    },
    /// `input.str.starts_with(prefix)`.
    StartsWith {
        /// The prefix.
        prefix: String,
        /// The entry of the operand.
        input: usize,
    },
    /// `input.str.ends_with(suffix)`.
    EndsWith {
        /// The suffix.
        suffix: String,
        /// The entry of the operand.
        input: usize,
    },
    /// `input.is_null()`.
    IsNull {
        /// The entry of the operand.
        input: usize,
    },
    /// `input.is_not_null()`.
    IsNotNull {
        /// The entry of the operand.
        input: usize,
    },
    /// `input.log1p()` (task 6.13).
    Log1p {
        /// The entry of the operand.
        input: usize,
    },
}

/// The constructor of a QC metric (task 6.1), as written in an [`ExprEntry::Qc`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
#[allow(missing_docs)]
pub enum QcMetricName {
    TotalCounts,
    FeaturesDetected,
    TotalCountsIn,
    PercentCountsIn,
    PercentCountsInTopFeatures,
}

/// A binary operator, written as its Python symbol.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[allow(missing_docs)]
pub enum Operator {
    #[serde(rename = "==")]
    Eq,
    #[serde(rename = "!=")]
    NotEq,
    #[serde(rename = "<")]
    Lt,
    #[serde(rename = "<=")]
    LtEq,
    #[serde(rename = ">")]
    Gt,
    #[serde(rename = ">=")]
    GtEq,
    #[serde(rename = "+")]
    Add,
    #[serde(rename = "-")]
    Sub,
    #[serde(rename = "*")]
    Mul,
    #[serde(rename = "/")]
    Div,
    #[serde(rename = "&")]
    And,
    #[serde(rename = "|")]
    Or,
}

impl From<BinaryOp> for Operator {
    fn from(op: BinaryOp) -> Self {
        match op {
            BinaryOp::Eq => Self::Eq,
            BinaryOp::NotEq => Self::NotEq,
            BinaryOp::Lt => Self::Lt,
            BinaryOp::LtEq => Self::LtEq,
            BinaryOp::Gt => Self::Gt,
            BinaryOp::GtEq => Self::GtEq,
            BinaryOp::Add => Self::Add,
            BinaryOp::Sub => Self::Sub,
            BinaryOp::Mul => Self::Mul,
            BinaryOp::Div => Self::Div,
            BinaryOp::And => Self::And,
            BinaryOp::Or => Self::Or,
        }
    }
}

impl From<Operator> for BinaryOp {
    fn from(op: Operator) -> Self {
        match op {
            Operator::Eq => Self::Eq,
            Operator::NotEq => Self::NotEq,
            Operator::Lt => Self::Lt,
            Operator::LtEq => Self::LtEq,
            Operator::Gt => Self::Gt,
            Operator::GtEq => Self::GtEq,
            Operator::Add => Self::Add,
            Operator::Sub => Self::Sub,
            Operator::Mul => Self::Mul,
            Operator::Div => Self::Div,
            Operator::And => Self::And,
            Operator::Or => Self::Or,
        }
    }
}

impl ExprJson {
    /// The entries of `expr`, each node once (a subtree shared through `Arc` is one
    /// entry), operands before their operation, the root last. Walks the tree with a
    /// loop, not recursion.
    pub fn from_expr<A: ExprAxis>(expr: &Expr<A>) -> Self {
        let mut entries = Vec::new();
        let mut written: HashMap<*const ExprNode, usize> = HashMap::new();
        let mut stack: Vec<(&Arc<ExprNode>, bool)> = vec![(expr.node(), false)];
        while let Some((node, operands_written)) = stack.pop() {
            let key = Arc::as_ptr(node);
            if written.contains_key(&key) {
                continue;
            }
            if !operands_written {
                stack.push((node, true));
                // Pushed in reverse, so the left operand gets the lower position.
                for operand in operands(node).into_iter().rev() {
                    stack.push((operand, false));
                }
                continue;
            }
            let position = |operand: &Arc<ExprNode>| written[&Arc::as_ptr(operand)];
            let entry = entry_of(node, position);
            written.insert(key, entries.len());
            entries.push(entry);
        }
        Self(entries)
    }

    /// The entries, operands before their operation, the root last.
    pub fn entries(&self) -> &[ExprEntry] {
        &self.0
    }

    /// The expression these entries write, on axis `A`, built with the checked
    /// constructors. Unresolved: resolve it against a plan. `context` says where the
    /// expression sits, for `CP-E217` messages (`node 2 (filter_cells), predicate`).
    ///
    /// # Errors
    /// `CP-E217` for no entries, an operand not written before its operation, a source
    /// of the other axis, or more than [`MAX_EXPANDED_NODES`] nodes once expanded; `CP-E205`, `CP-E207` or `CP-E208` as the constructors
    /// raise them.
    pub fn to_expr<A: ExprAxis>(&self, context: &str) -> Result<Expr<A>, CytoplexError> {
        let mut built: Vec<Expr<A>> = Vec::with_capacity(self.0.len());
        // Nodes of each entry's tree, a shared operand counted at each use.
        let mut expanded: Vec<u64> = Vec::with_capacity(self.0.len());
        for (position, entry) in self.0.iter().enumerate() {
            let expr = build_entry(entry, &built, context, position)?;
            let size = operand_positions(entry)
                .into_iter()
                .fold(nested_size(entry).saturating_add(1), |size, operand| {
                    size.saturating_add(expanded[operand])
                });
            if size > MAX_EXPANDED_NODES {
                return Err(CytoplexError::InvalidPlanJson {
                    location: format!("{context} entry {position}"),
                    problem: format!(
                        "it expands to {size} nodes once shared entries are counted at each use, more than the {MAX_EXPANDED_NODES} an expression may have"
                    ),
                });
            }
            built.push(expr);
            expanded.push(size);
        }
        built.pop().ok_or_else(|| CytoplexError::InvalidPlanJson {
            location: context.to_owned(),
            problem: "the expression has no entries".to_owned(),
        })
    }
}

/// The nodes of the expression nested in `entry` once expanded (a QC leaf's feature
/// set, task 6.1), so it counts against the outer expression's budget too.
fn nested_size(entry: &ExprEntry) -> u64 {
    let features = match entry {
        ExprEntry::Qc {
            features: Some(features),
            ..
        } => features,
        ExprEntry::IsOutlier { input, .. } => input,
        _ => return 0,
    };
    let mut expanded: Vec<u64> = Vec::with_capacity(features.0.len());
    for entry in &features.0 {
        let size = operand_positions(entry)
            .into_iter()
            .fold(nested_size(entry).saturating_add(1), |size, operand| {
                size.saturating_add(expanded.get(operand).copied().unwrap_or(0))
            });
        expanded.push(size);
    }
    expanded.last().copied().unwrap_or(0)
}

/// The positions of the operands of `entry` (all written before it: `build_entry`
/// checked).
fn operand_positions(entry: &ExprEntry) -> Vec<usize> {
    match entry {
        ExprEntry::Binary { left, right, .. } => vec![*left, *right],
        ExprEntry::Not { input }
        | ExprEntry::StartsWith { input, .. }
        | ExprEntry::EndsWith { input, .. }
        | ExprEntry::IsNull { input }
        | ExprEntry::IsNotNull { input }
        | ExprEntry::Log1p { input } => vec![*input],
        _ => Vec::new(),
    }
}

/// The operands of `node`, in order.
fn operands(node: &Arc<ExprNode>) -> Vec<&Arc<ExprNode>> {
    match node.as_ref() {
        ExprNode::Source(_) | ExprNode::Literal(_) => Vec::new(),
        ExprNode::Binary { left, right, .. } => vec![left, right],
        ExprNode::Not(input)
        | ExprNode::Str { input, .. }
        | ExprNode::Null { input, .. }
        | ExprNode::Log1p(input) => {
            vec![input]
        }
    }
}

/// The entry of `node`, its operands at `position(operand)`.
fn entry_of(node: &ExprNode, position: impl Fn(&Arc<ExprNode>) -> usize) -> ExprEntry {
    match node {
        ExprNode::Source(source) => match source {
            Source::Column { name } => ExprEntry::Column { name: name.clone() },
            Source::Recompute { name } => ExprEntry::Recompute { name: name.clone() },
            Source::Expression { layer, feature_id } => ExprEntry::GeneExpression {
                layer: layer.clone(),
                feature_id: feature_id.clone(),
            },
            Source::GeneSymbol { layer, symbol } => ExprEntry::GeneSymbol {
                layer: layer.clone(),
                symbol: symbol.clone(),
            },
            Source::Profile { layer, cell_id } => ExprEntry::CellProfile {
                layer: layer.clone(),
                cell_id: cell_id.clone(),
            },
            Source::Embedding { name, component } => ExprEntry::Embedding {
                name: name.clone(),
                component: *component,
            },
            Source::Feature { name } => ExprEntry::Feature {
                name: name.to_string(),
            },
            Source::Qc { layer, metric } => ExprEntry::Qc {
                metric: match metric {
                    QcMetric::TotalCounts => QcMetricName::TotalCounts,
                    QcMetric::FeaturesDetected => QcMetricName::FeaturesDetected,
                    QcMetric::TotalCountsIn { .. } => QcMetricName::TotalCountsIn,
                    QcMetric::PercentCountsIn { .. } => QcMetricName::PercentCountsIn,
                    QcMetric::PercentCountsInTopFeatures { .. } => {
                        QcMetricName::PercentCountsInTopFeatures
                    }
                },
                layer: layer.clone(),
                features: metric.features().map(ExprJson::from_expr),
                n: match metric {
                    QcMetric::PercentCountsInTopFeatures { n } => Some(*n),
                    _ => None,
                },
            },
            Source::Outlier(outlier) => ExprEntry::IsOutlier {
                input: ExprJson::from_expr(&outlier.input),
                n_mads: outlier.n_mads,
                by: outlier.by.clone(),
                side: outlier.side,
                constant: outlier.constant,
            },
            Source::FeatureQc { layer, metric } => ExprEntry::FeatureQc {
                metric: *metric,
                layer: layer.clone(),
            },
        },
        ExprNode::Literal(literal) => match literal {
            Literal::Boolean(value) => ExprEntry::Boolean { value: *value },
            Literal::Int(value) => ExprEntry::Int { value: *value },
            Literal::Float(value) => ExprEntry::Float { value: *value },
            Literal::String(value) => ExprEntry::String {
                value: value.clone(),
            },
        },
        ExprNode::Binary { op, left, right } => ExprEntry::Binary {
            operator: (*op).into(),
            left: position(left),
            right: position(right),
        },
        ExprNode::Not(input) => ExprEntry::Not {
            input: position(input),
        },
        ExprNode::Str { function, input } => match function {
            StrFunction::StartsWith(prefix) => ExprEntry::StartsWith {
                prefix: prefix.clone(),
                input: position(input),
            },
            StrFunction::EndsWith(suffix) => ExprEntry::EndsWith {
                suffix: suffix.clone(),
                input: position(input),
            },
        },
        ExprNode::Null { test, input } => match test {
            NullTest::IsNull => ExprEntry::IsNull {
                input: position(input),
            },
            NullTest::IsNotNull => ExprEntry::IsNotNull {
                input: position(input),
            },
        },
        ExprNode::Log1p(input) => ExprEntry::Log1p {
            input: position(input),
        },
    }
}

/// The expression of `entry`, the `position`-th, given the ones `built` before it.
fn build_entry<A: ExprAxis>(
    entry: &ExprEntry,
    built: &[Expr<A>],
    context: &str,
    position: usize,
) -> Result<Expr<A>, CytoplexError> {
    let invalid = |problem: String| CytoplexError::InvalidPlanJson {
        location: format!("{context} entry {position}"),
        problem,
    };
    let operand = |index: usize| -> Result<Expr<A>, CytoplexError> {
        built.get(index).cloned().ok_or_else(|| {
            invalid(format!(
                "it reads entry {index}, which is not written before it"
            ))
        })
    };
    let only_on = |axis: Axis, what: &str| -> Result<(), CytoplexError> {
        if A::AXIS == axis {
            return Ok(());
        }
        let (this, other) = match A::AXIS {
            Axis::Cells => ("cell", "feature"),
            Axis::Features => ("feature", "cell"),
        };
        Err(invalid(format!(
            "'{what}' makes a {other} expression, and this is a {this} expression"
        )))
    };
    let source =
        |source: Source, dtype: ExprDtype| Ok(Expr::from_node(ExprNode::Source(source), dtype));
    let literal = |literal: Literal| {
        let dtype = literal.dtype();
        Ok(Expr::from_node(ExprNode::Literal(literal), dtype))
    };
    match entry {
        ExprEntry::Column { name } => Ok(Expr::column(name.clone())),
        ExprEntry::Recompute { name } => Expr::column(name.clone()).recompute(),
        ExprEntry::GeneExpression { layer, feature_id } => {
            only_on(Axis::Cells, "gene_expression")?;
            source(
                Source::Expression {
                    layer: layer.clone(),
                    feature_id: feature_id.clone(),
                },
                ExprDtype::Numeric,
            )
        }
        ExprEntry::GeneSymbol { layer, symbol } => {
            only_on(Axis::Cells, "gene_symbol")?;
            source(
                Source::GeneSymbol {
                    layer: layer.clone(),
                    symbol: symbol.clone(),
                },
                ExprDtype::Numeric,
            )
        }
        ExprEntry::CellProfile { layer, cell_id } => {
            only_on(Axis::Features, "cell_profile")?;
            source(
                Source::Profile {
                    layer: layer.clone(),
                    cell_id: cell_id.clone(),
                },
                ExprDtype::Numeric,
            )
        }
        ExprEntry::Embedding { name, component } => Ok(Expr::embedding(name.clone(), *component)),
        ExprEntry::Feature { name } => {
            only_on(Axis::Cells, "feature")?;
            source(
                Source::Feature {
                    name: ColName::parse(name)?,
                },
                ExprDtype::Unknown,
            )
        }
        ExprEntry::Qc {
            metric,
            layer,
            features,
            n,
        } => {
            only_on(Axis::Cells, "qc")?;
            let features = features
                .as_ref()
                .map(|features| {
                    features
                        .to_expr::<FeatureAxis>(&format!("{context} entry {position}, features"))
                })
                .transpose()?;
            let needs_n = *metric == QcMetricName::PercentCountsInTopFeatures;
            if needs_n != n.is_some() {
                return Err(invalid(if needs_n {
                    "'n' is missing, and percent_counts_in_top_features needs it".to_owned()
                } else {
                    "'n' is set, and only percent_counts_in_top_features takes it".to_owned()
                }));
            }
            let metric = match (metric, features) {
                (QcMetricName::PercentCountsInTopFeatures, None) => {
                    QcMetric::PercentCountsInTopFeatures {
                        n: n.unwrap_or_default(),
                    }
                }
                (QcMetricName::TotalCounts, None) => QcMetric::TotalCounts,
                (QcMetricName::FeaturesDetected, None) => QcMetric::FeaturesDetected,
                (QcMetricName::TotalCountsIn, Some(features)) => {
                    QcMetric::TotalCountsIn { features }
                }
                (QcMetricName::PercentCountsIn, Some(features)) => {
                    QcMetric::PercentCountsIn { features }
                }
                (
                    QcMetricName::TotalCounts
                    | QcMetricName::FeaturesDetected
                    | QcMetricName::PercentCountsInTopFeatures,
                    Some(_),
                ) => {
                    return Err(invalid(
                        "'features' is set, and only total_counts_in and percent_counts_in take a feature set"
                            .to_owned(),
                    ));
                }
                (QcMetricName::TotalCountsIn | QcMetricName::PercentCountsIn, None) => {
                    return Err(invalid(
                        "'features' is null, and total_counts_in and percent_counts_in need a feature set"
                            .to_owned(),
                    ));
                }
            };
            let expr = CellExpr::qc(layer.clone(), metric)?;
            // Built on the cell axis (checked above); `A` is that axis.
            Ok(Expr::with_depth(
                expr.node().as_ref().clone(),
                expr.dtype(),
                expr.depth(),
            ))
        }
        ExprEntry::IsOutlier {
            input,
            n_mads,
            by,
            side,
            constant,
        } => {
            only_on(Axis::Cells, "is_outlier")?;
            let input = input.to_expr::<CellAxis>(&format!("{context} entry {position}, input"))?;
            let expr = CellExpr::is_outlier(&input, *n_mads, by.clone(), *side, *constant)?;
            // Built on the cell axis (checked above); `A` is that axis.
            Ok(Expr::with_depth(
                expr.node().as_ref().clone(),
                expr.dtype(),
                expr.depth(),
            ))
        }
        ExprEntry::FeatureQc { metric, layer } => {
            only_on(Axis::Features, "feature_qc")?;
            source(
                Source::FeatureQc {
                    layer: layer.clone(),
                    metric: *metric,
                },
                ExprDtype::Numeric,
            )
        }
        ExprEntry::Boolean { value } => literal(Literal::Boolean(*value)),
        ExprEntry::Int { value } => literal(Literal::Int(*value)),
        ExprEntry::Float { value } => literal(Literal::Float(*value)),
        ExprEntry::String { value } => literal(Literal::String(value.clone())),
        ExprEntry::Binary {
            operator,
            left,
            right,
        } => Expr::binary(
            as_operand(operand(*left)?),
            (*operator).into(),
            as_operand(operand(*right)?),
        ),
        ExprEntry::Not { input } => operand(*input)?.not(),
        ExprEntry::StartsWith { prefix, input } => {
            operand(*input)?.str(StrFunction::StartsWith(prefix.clone()))
        }
        ExprEntry::EndsWith { suffix, input } => {
            operand(*input)?.str(StrFunction::EndsWith(suffix.clone()))
        }
        ExprEntry::IsNull { input } => operand(*input)?.null_test(NullTest::IsNull),
        ExprEntry::IsNotNull { input } => operand(*input)?.null_test(NullTest::IsNotNull),
        ExprEntry::Log1p { input } => operand(*input)?.log1p(),
    }
}

/// A literal stays a literal operand (so errors blame it as the constructors do).
fn as_operand<A: ExprAxis>(expr: Expr<A>) -> Operand<A> {
    match expr.node().as_ref() {
        ExprNode::Literal(literal) => Operand::Literal(literal.clone()),
        _ => Operand::Expr(expr),
    }
}

/// A float as a JSON number, or as `"NaN"`, `"inf"` or `"-inf"` when not finite.
mod float_text {
    use super::{Deserialize, Deserializer, Serializer, Unexpected, de};

    pub(super) fn serialize<S: Serializer>(value: &f64, serializer: S) -> Result<S::Ok, S::Error> {
        if value.is_finite() {
            serializer.serialize_f64(*value)
        } else if value.is_nan() {
            serializer.serialize_str("NaN")
        } else if *value > 0.0 {
            serializer.serialize_str("inf")
        } else {
            serializer.serialize_str("-inf")
        }
    }

    #[derive(Deserialize)]
    #[serde(untagged)]
    enum Raw {
        Number(f64),
        Text(String),
    }

    pub(super) fn deserialize<'de, D: Deserializer<'de>>(deserializer: D) -> Result<f64, D::Error> {
        match Raw::deserialize(deserializer)? {
            Raw::Number(value) => Ok(value),
            Raw::Text(text) => match text.as_str() {
                "NaN" => Ok(f64::NAN),
                "inf" => Ok(f64::INFINITY),
                "-inf" => Ok(f64::NEG_INFINITY),
                _ => Err(de::Error::invalid_value(
                    Unexpected::Str(&text),
                    &"a number, \"NaN\", \"inf\" or \"-inf\"",
                )),
            },
        }
    }
}
