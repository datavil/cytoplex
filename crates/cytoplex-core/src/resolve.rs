//! The feature resolver (task 3.5): turns the names in an expression into full,
//! checked names against one plan's schema, once, when the plan is built (R6).
//!
//! Does: resolve `col(...)` names, on the axis the expression runs over, to a table column,
//! a feature or a cell of a layer or an embedding component, by kind against the schema,
//! with no priority order: a name that matches two of them is `CP-E201`
//! (docs/col_names.md has the grammar); find the axis of an expression of `col(...)` names
//! only ([`Resolver::infer_axis`]), refusing a name that means something on both
//! (`CP-E222`);
//! write the default layer into every feature and cell read that left it out (so the
//! stored expression names its layer in full), and for a feature named without a layer,
//! when there is no default layer, the layer the latest `normalize_total`, `log1p` or
//! `scale` wrote; match a short name that is no cell column or feature ID to the
//! one feature with that symbol; check every column, feature, layer and
//! embedding name, and a cell ID for being non-empty; set each
//! column's dtype kind from the schema and check the operations on it again
//! (`CP-E205`), including ordering, which an unordered categorical column does not
//! have (pandas raises the same); refuse a feature read of a feature removed earlier in the
//! plan (`CP-E203`, task 3.7, R9); refuse a stored derived cell column (one whose
//! schema records lineage) read after a step that changed the feature axis (`CP-E301`,
//! task 3.8), and likewise a stored derived feature column after a step that changed the
//! cell axis, or any stored derived column after a step that wrote its lineage layer
//! again (task 4.1), unless the read is `.recompute()`d, which needs that lineage
//! (`CP-E302`). It also turns a feature named by symbol (`by='symbol'`, task 3.9) into
//! its feature ID: a symbol must match exactly one feature not removed upstream (`CP-E204`
//! lists the IDs otherwise).
//! Every unknown column, feature, symbol, layer, embedding or `col(...)` name gets
//! up to three close matches of its kind (task 8.2, [`crate::suggest`]).
//! Does not: check that a cell ID exists (the plan holds no cell IDs).

use std::collections::BTreeMap;
use std::sync::Arc;

use cytoplex_error::{CytoplexError, quoted_list};

use crate::col_name::ColName;
use crate::expr::{ColExpr, Expr, ExprAxis, ExprNode, Operand, source_code};
use crate::expr_dtype::ExprDtype;
use crate::expr_source::Source;
use crate::feature_ids::FeatureIds;
use crate::outlier::check_input as check_outlier_input;
use crate::qc_metric::feature_set_error;
use crate::removed_features::RemovedFeatures;
use crate::schema::{AtlasSchema, Axis, EmbeddingSchema, TableSchema};
use crate::schema_column::{ColumnDtype, ColumnSchema};
use crate::suggest::{MAX_SUGGESTIONS, closest, suggest};
use crate::{BinaryOp, CellAxis, FeatureAxis};

/// The feature table column that holds gene symbols (format.md §5.2, task 3.9).
pub const SYMBOL_COLUMN: &str = "symbol";

/// The prefix of a cell table column in a full feature name: `meta:cluster`.
pub const META_PREFIX: &str = "meta";

/// Added to a gene symbol suggested where a feature ID or a feature name was expected.
const SYMBOL_LABEL: &str = " (gene symbol)";

/// Resolves expressions against one plan: its schema, its store's feature IDs, the features
/// removed upstream and its default layer. Holds borrowed state only and changes
/// nothing.
#[derive(Debug, Clone, Copy)]
pub struct Resolver<'a> {
    schema: &'a AtlasSchema,
    feature_ids: &'a FeatureIds,
    removed_features: Option<&'a RemovedFeatures>,
    feature_axis_changed_by: Option<&'a str>,
    cell_axis_changed_by: Option<&'a str>,
    rewritten_layers: Option<&'a BTreeMap<String, String>>,
    default_layer: Option<&'a str>,
    /// The layer a feature read without one uses when there is no default layer: the one
    /// the latest `normalize_total`, `log1p` or `scale` wrote (`Plan::chain_layer`),
    /// or the one the scanned store records.
    chain_layer: Option<&'a str>,
    store: &'a str,
    /// The store with the modalities `schema` lists: `store`, or the one it came from.
    multimodal_store: &'a str,
}

/// One thing a `col(...)` name can mean on the axis it is used on.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Candidate {
    /// A column of the axis's table.
    Column { name: String, dtype: ExprDtype },
    /// A feature of a layer (cell axis).
    Feature { layer: String, feature_id: String },
    /// A cell of a layer (feature axis). The plan holds no cell IDs, so whether the cell
    /// exists is checked when the plan runs.
    Cell { layer: String, cell_id: String },
    /// A component of an embedding of the axis.
    Embedding { name: String, component: u64 },
}

impl Candidate {
    /// The full name, as docs/col_names.md writes it.
    fn full_name(&self) -> String {
        match self {
            Self::Column { name, .. } => format!("{META_PREFIX}:{name}"),
            Self::Feature { layer, feature_id } => format!("{layer}:{feature_id}"),
            Self::Cell { layer, cell_id } => format!("{layer}:{cell_id}"),
            Self::Embedding { name, component } => format!("{name}:{component}"),
        }
    }

    /// The kind, added to the full name where two candidates are written alike.
    fn kind(&self) -> &'static str {
        match self {
            Self::Column { .. } => "column",
            Self::Feature { .. } => "feature",
            Self::Cell { .. } => "cell",
            Self::Embedding { .. } => "embedding component",
        }
    }

    /// The source this candidate reads, and its dtype kind.
    fn into_source(self) -> (Source, ExprDtype) {
        match self {
            Self::Column { name, dtype } => (Source::Column { name }, dtype),
            Self::Feature { layer, feature_id } => (
                Source::FeatureValues {
                    layer: Some(layer),
                    feature_id,
                },
                ExprDtype::Numeric,
            ),
            Self::Cell { layer, cell_id } => (
                Source::CellValues {
                    layer: Some(layer),
                    cell_id,
                },
                ExprDtype::Numeric,
            ),
            Self::Embedding { name, component } => {
                (Source::Embedding { name, component }, ExprDtype::Numeric)
            }
        }
    }
}

/// What one `col(...)` name means on one axis, for [`Resolver::infer_axis`].
enum Meaning {
    /// Something: the code that reads it there.
    Something(String),
    /// Nothing, with the `CP-E210` that says why.
    Nothing(CytoplexError),
    /// On the feature axis, a cell of a layer, if there is a cell with this ID: the plan
    /// cannot tell.
    MaybeCell,
}

/// `cell` or `feature`.
fn axis_word(axis: Axis) -> &'static str {
    match axis {
        Axis::Cells => "cell",
        Axis::Features => "feature",
    }
}

/// What the error about a name found on neither axis says of cell IDs.
const CELL_ID_NEEDS_AXIS: &str = "if it is a cell ID, pass axis='features'";

/// The `CP-E210` error for a name that means nothing on either axis: why on the cells
/// (`cell`), then on the features (`feature`), with the close matches of both.
fn nothing_on_either_axis(cell: CytoplexError, feature: Meaning) -> CytoplexError {
    let CytoplexError::UnknownName {
        kind,
        name,
        expression,
        problem,
        suggestions,
    } = cell
    else {
        return cell;
    };
    let (feature_problem, feature_suggestions) = match feature {
        Meaning::Nothing(CytoplexError::UnknownName {
            problem,
            suggestions,
            ..
        }) => (problem, suggestions.to_vec()),
        _ => (CELL_ID_NEEDS_AXIS.to_owned(), Vec::new()),
    };
    // Alternating, so that neither axis hides the other: a message shows only the first few.
    let mut merged: Vec<String> = Vec::new();
    let mut feature_suggestions = feature_suggestions.into_iter();
    let mut cell_suggestions = suggestions.iter().cloned();
    loop {
        let (cell, feature) = (cell_suggestions.next(), feature_suggestions.next());
        if cell.is_none() && feature.is_none() {
            break;
        }
        for suggestion in cell.into_iter().chain(feature) {
            if !merged.contains(&suggestion) {
                merged.push(suggestion);
            }
        }
    }
    merged.truncate(MAX_SUGGESTIONS);
    CytoplexError::UnknownName {
        kind,
        name,
        expression,
        problem: if feature_problem == problem {
            problem
        } else {
            format!("{problem}; {feature_problem}")
        },
        suggestions: merged.into(),
    }
}

/// `component` as an embedding component in a full name: decimal digits without a
/// sign or leading zeros (`0`, `12`), or `None`.
fn parse_component(component: &str) -> Option<u64> {
    let canonical = !component.is_empty()
        && component.bytes().all(|byte| byte.is_ascii_digit())
        && (component == "0" || !component.starts_with('0'));
    if canonical {
        component.parse().ok()
    } else {
        None
    }
}

/// `has 50 components, 0 to 49`.
fn component_range(embedding: &EmbeddingSchema) -> String {
    match embedding.width {
        0 => "has no components".to_owned(),
        1 => "has 1 component, 0".to_owned(),
        width => format!("has {width} components, 0 to {}", width - 1),
    }
}

impl<'a> Resolver<'a> {
    /// A resolver for a plan over the store at `store` with schema `schema`, whose
    /// features are `feature_ids`, and whose default layer is `default_layer`. The caller
    /// guarantees the default layer is a layer of `schema`.
    pub fn new(
        schema: &'a AtlasSchema,
        feature_ids: &'a FeatureIds,
        default_layer: Option<&'a str>,
        store: &'a str,
    ) -> Self {
        Self {
            schema,
            feature_ids,
            removed_features: None,
            feature_axis_changed_by: None,
            cell_axis_changed_by: None,
            rewritten_layers: None,
            default_layer,
            chain_layer: None,
            store,
            multimodal_store: store,
        }
    }

    /// This resolver, naming `store` in errors as the store that has the modalities of the
    /// schema (after a `collect()` the store read is a temporary one).
    pub fn with_multimodal_store(self, store: &'a str) -> Self {
        Self {
            multimodal_store: store,
            ..self
        }
    }

    /// `CP-E131` if the schema is the joint level of a store with modalities, which has no
    /// features and no layers: what needs one is told where they are.
    fn check_one_matrix(&self) -> Result<(), CytoplexError> {
        self.schema.check_one_matrix(self.multimodal_store)
    }

    /// `problem` of a column that is not there, and for a store with modalities that each has
    /// tables of its own.
    fn or_in_a_modality(&self, problem: &str) -> String {
        if self.schema.modalities.is_empty() {
            return problem.to_owned();
        }
        format!(
            "{problem}; the store's modalities ({}) have tables, features and layers of their \
             own, see Atlas.modality",
            quoted_list(&self.schema.modality_names())
        )
    }

    /// This resolver, reading a feature named without a layer (`col('CD3E')`) from
    /// `chain_layer` when there is no default layer. The caller
    /// guarantees it is a layer of the schema.
    pub fn with_chain_layer(self, chain_layer: Option<&'a str>) -> Self {
        Self {
            chain_layer,
            ..self
        }
    }

    /// The layer a feature read without one uses: the default layer, else the chain layer.
    fn feature_layer(&self) -> Option<&'a str> {
        self.default_layer.or(self.chain_layer)
    }

    /// This resolver, refusing reads of the features in `removed_features` (`CP-E203`). The
    /// features stay in `feature_ids`: a removed feature is a known name that can no longer
    /// be read, not an unknown one (`CP-E210`).
    pub fn with_removed_features(self, removed_features: &'a RemovedFeatures) -> Self {
        Self {
            removed_features: Some(removed_features),
            ..self
        }
    }

    /// This resolver, refusing reads of stored derived cell columns (columns whose
    /// schema records lineage) as stale (`CP-E301`): `changed_by` (a plan node, as
    /// messages name it: `filter_features`) changed the feature axis after they were
    /// computed. Every stored column was computed before the plan, so any such node makes
    /// them stale, whichever features it keeps. A `.recompute()`d read is not refused.
    pub fn with_feature_axis_changed_by(self, changed_by: &'a str) -> Self {
        Self {
            feature_axis_changed_by: Some(changed_by),
            ..self
        }
    }

    /// This resolver, refusing reads of stored derived feature columns (per-feature
    /// statistics over cells, such as `n_cells` or HVG flags, whose schema records
    /// lineage) as stale (`CP-E301`): `changed_by` (`filter_cells`) changed the cell
    /// axis after they were computed. The mirror of
    /// [`Resolver::with_feature_axis_changed_by`] (task 4.1).
    pub fn with_cell_axis_changed_by(self, changed_by: &'a str) -> Self {
        Self {
            cell_axis_changed_by: Some(changed_by),
            ..self
        }
    }

    /// This resolver, refusing reads of stored derived columns of either table whose
    /// lineage names a layer in `rewritten_layers` as stale (`CP-E301`): the plan node
    /// mapped to it (`log1p`, as messages name it) wrote that layer again after they
    /// were computed (task 4.1).
    pub fn with_rewritten_layers(self, rewritten_layers: &'a BTreeMap<String, String>) -> Self {
        Self {
            rewritten_layers: Some(rewritten_layers),
            ..self
        }
    }

    /// `CP-E301` if `column`, read on axis `axis`, is a stored derived column (its
    /// schema records lineage) and, upstream, the other axis changed or the layer it
    /// was computed from was written again.
    fn check_not_stale(&self, axis: Axis, column: &ColumnSchema) -> Result<(), CytoplexError> {
        let Some(lineage) = &column.lineage else {
            return Ok(());
        };
        let other_axis_changed_by = match axis {
            Axis::Cells => self.feature_axis_changed_by,
            Axis::Features => self.cell_axis_changed_by,
        };
        let layer_rewritten_by = self
            .rewritten_layers
            .and_then(|layers| layers.get(&lineage.layer))
            .map(String::as_str);
        match other_axis_changed_by.or(layer_rewritten_by) {
            Some(changed_by) => Err(CytoplexError::StaleColumn {
                column: column.name.clone(),
                changed_by: changed_by.to_owned(),
            }),
            None => Ok(()),
        }
    }

    /// `CP-E203` if `feature_id` was removed earlier in the plan.
    fn check_not_removed(&self, feature_id: &str) -> Result<(), CytoplexError> {
        match self
            .removed_features
            .and_then(|removed| removed.removed_by(feature_id))
        {
            Some(removed_by) => Err(CytoplexError::RemovedFeature {
                feature: feature_id.to_owned(),
                removed_by: removed_by.to_owned(),
            }),
            None => Ok(()),
        }
    }

    /// `expr` with every name resolved and checked: `col(...)` replaced by the column,
    /// feature, cell or embedding component it names, every feature and cell read given
    /// its layer, every column given its dtype kind. A new expression; `expr` is
    /// unchanged. Resolving a resolved expression gives it back unchanged.
    ///
    /// # Errors
    /// - `CP-E201` if a `col(...)` name matches more than one thing on this axis.
    /// - `CP-E210` if a column, feature, `col(...)` name or embedding component
    ///   matches nothing, or a cell ID is empty.
    /// - `CP-E211` if a feature or cell is read from the default layer and there is none.
    /// - `CP-E109` if a layer or embedding named in full is not in the store.
    /// - `CP-E205` if a resolved column's kind does not fit an operation on it.
    /// - `CP-E203` if a feature read (a `col(...)` name of a feature) names a feature removed earlier in the plan.
    /// - `CP-E301` if a cell column read (`cell_column`, or a `col(...)` name that
    ///   resolves to one) names a stored derived column after the feature axis changed.
    /// - `CP-E302` if a `.recompute()`d column records no lineage.
    pub fn resolve<A: ExprAxis>(&self, expr: &Expr<A>) -> Result<Expr<A>, CytoplexError> {
        self.node(expr.node())
    }

    /// The resolved expression of `node`, rebuilt bottom-up so each operation checks
    /// its operands' resolved kinds.
    #[recursive::recursive]
    fn node<A: ExprAxis>(&self, node: &ExprNode) -> Result<Expr<A>, CytoplexError> {
        match node {
            ExprNode::Source(source) => self.source(source),
            ExprNode::Literal(literal) => Ok(Expr::from_node(
                ExprNode::Literal(literal.clone()),
                literal.dtype(),
            )),
            ExprNode::Binary { op, left, right } => {
                let left = self.operand(left)?;
                let right = self.operand(right)?;
                let ordering = matches!(
                    op,
                    BinaryOp::Lt | BinaryOp::LtEq | BinaryOp::Gt | BinaryOp::GtEq
                );
                let unordered = [&left, &right]
                    .into_iter()
                    .find_map(|operand| match operand {
                        Operand::Expr(expr) if ordering => {
                            Some((self.unordered(expr)?, expr.to_string()))
                        }
                        _ => None,
                    });
                let expr = Expr::binary(left, *op, right)?;
                match unordered {
                    Some((got, operand)) => Err(CytoplexError::ExpressionOperand {
                        operation: op.symbol().to_owned(),
                        accepted: "numeric operands, string operands or an ordered \
                                   categorical column"
                            .to_owned(),
                        got: got.to_owned(),
                        operand,
                    }),
                    None => Ok(expr),
                }
            }
            ExprNode::Not(input) => self.node::<A>(input)?.not(),
            ExprNode::Str { function, input } => self.node::<A>(input)?.str(function.clone()),
            ExprNode::Null { test, input } => self.node::<A>(input)?.null_test(*test),
            ExprNode::Log1p(input) => self.node::<A>(input)?.log1p(),
            ExprNode::IsIn { input, values } => self.node::<A>(input)?.is_in(Arc::clone(values)),
            ExprNode::Replace { input, mapping } => {
                self.node::<A>(input)?.replace(Arc::clone(mapping))
            }
        }
    }

    /// A child of a binary operation as an operand: literals stay literals.
    fn operand<A: ExprAxis>(&self, node: &ExprNode) -> Result<Operand<A>, CytoplexError> {
        match node {
            ExprNode::Literal(literal) => Ok(Operand::Literal(literal.clone())),
            _ => self.node(node).map(Operand::Expr),
        }
    }

    /// What `expr` is, if it is a resolved column that a store holds as an unordered
    /// `Enum`, so `collect()` does not change which orderings are refused (issue 4).
    /// `String` is the dtype of the ID column only (format.md §5.3): a step's copy of
    /// the IDs is declared `String` too and written as an `Enum`.
    /// Replaced labels are stored as an unordered `Enum` as well.
    fn unordered<A: ExprAxis>(&self, expr: &Expr<A>) -> Option<&'static str> {
        if matches!(expr.node().as_ref(), ExprNode::Replace { .. }) {
            return Some("an unordered categorical column");
        }
        let ExprNode::Source(Source::Column { name } | Source::Recompute { name }) =
            expr.node().as_ref()
        else {
            return None;
        };
        let id_column = match A::AXIS {
            Axis::Cells => "cell_id",
            Axis::Features => "feature_id",
        };
        match self.column(A::AXIS, name)?.dtype {
            ColumnDtype::Enum { ordered: false, .. } => Some("an unordered categorical column"),
            ColumnDtype::String if name != id_column => {
                Some("a text column, which is stored as an unordered categorical column")
            }
            _ => None,
        }
    }

    fn table(&self, axis: Axis) -> &'a TableSchema {
        match axis {
            Axis::Cells => &self.schema.cells,
            Axis::Features => &self.schema.features,
        }
    }

    fn column(&self, axis: Axis, name: &str) -> Option<&'a ColumnSchema> {
        self.table(axis)
            .columns
            .iter()
            .find(|column| column.name == name)
    }

    /// The ID of the one feature whose symbol is `symbol`, for a method that takes features
    /// by symbol. `expression` is the call, for messages.
    ///
    /// # Errors
    /// `CP-E204` listing the IDs if several features not removed upstream carry the symbol;
    /// `CP-E210` if none of the store does or it has no text `symbol` column; `CP-E203` if
    /// every feature that carries it was removed.
    pub fn feature_id_of_symbol(
        &self,
        symbol: &str,
        expression: &str,
    ) -> Result<String, CytoplexError> {
        self.check_one_matrix()?;
        let unknown = |kind: String, name: &str, problem: String, suggestions: Vec<String>| {
            CytoplexError::UnknownName {
                kind,
                name: name.to_owned(),
                expression: expression.to_owned(),
                problem,
                suggestions: suggestions.into(),
            }
        };
        let feature_id = self.gene_by_symbol(symbol, &unknown)?;
        self.check_not_removed(&feature_id)?;
        Ok(feature_id)
    }

    /// The ID of the one feature whose symbol is `symbol` (task 3.9): `CP-E204` listing
    /// the IDs when several features carry it, `CP-E210` (built by `unknown`) when none
    /// does or the store has no usable `symbol` column.
    fn gene_by_symbol(
        &self,
        symbol: &str,
        unknown: &impl Fn(String, &str, String, Vec<String>) -> CytoplexError,
    ) -> Result<String, CytoplexError> {
        if !self.feature_ids.has_symbols() {
            let problem = match self.column(Axis::Features, SYMBOL_COLUMN) {
                Some(column) => format!(
                    "the feature table's '{SYMBOL_COLUMN}' column is {}, not a string (Enum) column, so features cannot be looked up by symbol",
                    column.dtype.name()
                ),
                None => format!(
                    "the feature table has no '{SYMBOL_COLUMN}' column, so features cannot be looked up by symbol; select the feature by ID with by='id'"
                ),
            };
            return Err(unknown(
                "gene symbol".to_owned(),
                symbol,
                problem,
                Vec::new(),
            ));
        }
        let carriers = self.feature_ids.with_symbol(symbol);
        // Features removed upstream are not candidates (task 4.1): after
        // `select_features`, a symbol shared with a removed feature names the kept one, as
        // anndata's `var_names` hold only the kept features. If every carrier was removed,
        // the first one is returned so the caller raises `CP-E203` for it.
        let kept: Vec<&str> = carriers
            .iter()
            .copied()
            .filter(|feature_id| {
                self.removed_features
                    .is_none_or(|removed| removed.removed_by(feature_id).is_none())
            })
            .collect();
        match (kept.as_slice(), carriers.first()) {
            ([], None) => Err(unknown(
                "gene symbol".to_owned(),
                symbol,
                format!("no feature of the store has this {SYMBOL_COLUMN}"),
                self.symbol_suggestions(symbol),
            )),
            ([], Some(removed)) => Ok((*removed).to_owned()),
            ([feature_id], _) => Ok((*feature_id).to_owned()),
            (feature_ids, _) => Err(CytoplexError::AmbiguousSymbol {
                symbol: symbol.to_owned(),
                feature_ids: feature_ids.iter().map(|&id| id.to_owned()).collect(),
            }),
        }
    }

    fn has_layer(&self, name: &str) -> bool {
        self.schema.layers.iter().any(|layer| layer.name == name)
    }

    fn layer_names(&self) -> Vec<String> {
        self.schema
            .layers
            .iter()
            .map(|layer| layer.name.clone())
            .collect()
    }

    fn embedding(&self, name: &str) -> Option<&'a EmbeddingSchema> {
        self.schema
            .embeddings
            .iter()
            .find(|embedding| embedding.name == name)
    }

    /// The layer to read: `layer` if given (checked), else `fallback` (the default layer,
    /// or for a feature read [`Self::feature_layer`]).
    fn layer_or(
        &self,
        layer: Option<&str>,
        fallback: Option<&str>,
        expression: &str,
    ) -> Result<String, CytoplexError> {
        self.check_one_matrix()?;
        match layer {
            Some(layer) if self.has_layer(layer) => Ok(layer.to_owned()),
            Some(layer) => Err(CytoplexError::MissingMember {
                kind: "layer".to_owned(),
                name: layer.to_owned(),
                store: self.store.to_owned(),
                suggestions: suggest(
                    layer,
                    self.schema.layers.iter().map(|layer| layer.name.as_str()),
                )
                .into(),
            }),
            None => fallback
                .map(str::to_owned)
                .ok_or_else(|| CytoplexError::NoDefaultLayer {
                    expression: expression.to_owned(),
                    layers: self.layer_names(),
                }),
        }
    }

    /// The layer to read: `layer` if given (checked), else the default layer.
    fn layer(&self, layer: Option<&str>, expression: &str) -> Result<String, CytoplexError> {
        self.layer_or(layer, self.default_layer, expression)
    }

    /// The resolved leaf reading `source` on axis `A`.
    fn source<A: ExprAxis>(&self, source: &Source) -> Result<Expr<A>, CytoplexError> {
        let code = || source_code::<A>(source);
        let unknown = |kind: String, name: &str, problem: String, suggestions: Vec<String>| {
            CytoplexError::UnknownName {
                kind,
                name: name.to_owned(),
                expression: code(),
                problem,
                suggestions: suggestions.into(),
            }
        };
        let (resolved, dtype) = match source {
            Source::Column { name } => {
                let word = axis_word(A::AXIS);
                let column = self.column(A::AXIS, name).ok_or_else(|| {
                    unknown(
                        format!("{word} column"),
                        name,
                        self.or_in_a_modality(&format!(
                            "the {word} table has no column with this name"
                        )),
                        self.column_suggestions(A::AXIS, name),
                    )
                })?;
                self.check_not_stale(A::AXIS, column)?;
                (source.clone(), ExprDtype::of_column(column.dtype))
            }
            Source::Recompute { name } => {
                let word = axis_word(A::AXIS);
                let column = self.column(A::AXIS, name).ok_or_else(|| {
                    unknown(
                        format!("{word} column"),
                        name,
                        self.or_in_a_modality(&format!(
                            "the {word} table has no column with this name"
                        )),
                        self.column_suggestions(A::AXIS, name),
                    )
                })?;
                if column.lineage.is_none() {
                    return Err(CytoplexError::NoLineage {
                        expression: code(),
                        kind: format!("{word} column"),
                        column: name.clone(),
                    });
                }
                (source.clone(), ExprDtype::of_column(column.dtype))
            }
            Source::FeatureValues { layer, feature_id } => {
                self.check_one_matrix()?;
                if !self.feature_ids.contains(feature_id) {
                    return Err(unknown(
                        "feature".to_owned(),
                        feature_id,
                        "no feature of the store has this feature_id".to_owned(),
                        self.feature_suggestions(feature_id),
                    ));
                }
                self.check_not_removed(feature_id)?;
                let layer = self.layer_or(layer.as_deref(), self.feature_layer(), &code())?;
                (
                    Source::FeatureValues {
                        layer: Some(layer),
                        feature_id: feature_id.clone(),
                    },
                    ExprDtype::Numeric,
                )
            }
            Source::CellValues { layer, cell_id } => {
                if cell_id.is_empty() {
                    return Err(unknown(
                        "cell".to_owned(),
                        cell_id,
                        "cell IDs are never empty".to_owned(),
                        Vec::new(),
                    ));
                }
                let layer = self.layer(layer.as_deref(), &code())?;
                (
                    Source::CellValues {
                        layer: Some(layer),
                        cell_id: cell_id.clone(),
                    },
                    ExprDtype::Numeric,
                )
            }
            Source::Embedding { name, component } => {
                let embedding =
                    self.embedding(name)
                        .ok_or_else(|| CytoplexError::MissingMember {
                            kind: "embedding".to_owned(),
                            name: name.clone(),
                            store: self.store.to_owned(),
                            suggestions: suggest(
                                name,
                                self.schema
                                    .embeddings
                                    .iter()
                                    .map(|embedding| embedding.name.as_str()),
                            )
                            .into(),
                        })?;
                if embedding.axis != A::AXIS {
                    let other = match embedding.axis {
                        Axis::Cells => "cell_embedding",
                        Axis::Features => "feature_embedding",
                    };
                    return Err(unknown(
                        format!("{} embedding", axis_word(A::AXIS)),
                        name,
                        format!(
                            "'{name}' is a {} embedding; read it with {other}('{name}', {component})",
                            axis_word(embedding.axis)
                        ),
                        Vec::new(),
                    ));
                }
                if *component >= embedding.width {
                    return Err(unknown(
                        "embedding component".to_owned(),
                        &component.to_string(),
                        format!("'{name}' {}", component_range(embedding)),
                        Vec::new(),
                    ));
                }
                (source.clone(), ExprDtype::Numeric)
            }
            Source::Qc { layer, metric } => {
                if A::AXIS != CellAxis::AXIS {
                    return Err(unknown(
                        "QC metric".to_owned(),
                        metric.function(),
                        "QC metrics are cell expressions".to_owned(),
                        Vec::new(),
                    ));
                }
                let layer = self.layer(layer.as_deref(), &code())?;
                let metric = match metric.features() {
                    None => metric.clone(),
                    Some(features) => {
                        let features = self.resolve::<FeatureAxis>(features)?;
                        if features.dtype() != ExprDtype::Boolean || !features.is_metadata_only() {
                            return Err(feature_set_error(metric, &features));
                        }
                        metric.with_features(features)
                    }
                };
                (
                    Source::Qc {
                        layer: Some(layer),
                        metric,
                    },
                    ExprDtype::Numeric,
                )
            }
            Source::FeatureQc { layer, metric } => {
                if A::AXIS != FeatureAxis::AXIS {
                    return Err(unknown(
                        "QC metric".to_owned(),
                        metric.function(),
                        "per-feature QC metrics are feature expressions".to_owned(),
                        Vec::new(),
                    ));
                }
                let layer = self.layer(layer.as_deref(), &code())?;
                (
                    Source::FeatureQc {
                        layer: Some(layer),
                        metric: *metric,
                    },
                    ExprDtype::Numeric,
                )
            }
            Source::Outlier(outlier) => {
                if A::AXIS != CellAxis::AXIS {
                    return Err(unknown(
                        "function".to_owned(),
                        "is_outlier",
                        "is_outlier flags cells, so it is a cell expression".to_owned(),
                        Vec::new(),
                    ));
                }
                let input = self.resolve::<CellAxis>(&outlier.input)?;
                check_outlier_input(&input)?;
                if let Some(by) = &outlier.by {
                    // A cell column that exists here (R6), with its typo suggestions.
                    self.source::<CellAxis>(&Source::Column { name: by.clone() })?;
                }
                (
                    Source::Outlier(Box::new(outlier.with_input(input))),
                    ExprDtype::Boolean,
                )
            }
            Source::Col {
                name,
                layer,
                by_symbol,
            } => match (layer.as_deref(), name) {
                (layer, ColName::Short { name }) if *by_symbol || layer.is_some() => {
                    self.values::<A>(name, layer, *by_symbol, &unknown, &code())?
                }
                _ => self.col::<A>(name, &code())?,
            },
        };
        Ok(Expr::from_node(ExprNode::Source(resolved), dtype))
    }

    /// The matrix values a `col(name, layer=layer)` or `col(name, by='symbol')` names: a
    /// feature by ID, else by symbol, on the cell axis; a cell on the feature axis.
    fn values<A: ExprAxis>(
        &self,
        name: &str,
        layer: Option<&str>,
        by_symbol: bool,
        unknown: &impl Fn(String, &str, String, Vec<String>) -> CytoplexError,
        expression: &str,
    ) -> Result<(Source, ExprDtype), CytoplexError> {
        let layer = layer
            .map(|layer| self.layer(Some(layer), expression))
            .transpose()?;
        let candidate = match A::AXIS {
            Axis::Cells => {
                let feature_id = if by_symbol {
                    self.gene_by_symbol(name, unknown)?
                } else if self.feature_ids.contains(name) {
                    name.to_owned()
                } else {
                    self.gene_of_symbol(name)?.ok_or_else(|| {
                        unknown(
                            "feature".to_owned(),
                            name,
                            "no feature of the store has this feature_id or symbol".to_owned(),
                            self.feature_suggestions(name),
                        )
                    })?
                };
                self.check_not_removed(&feature_id)?;
                Candidate::Feature {
                    layer: match layer {
                        Some(layer) => layer,
                        None => self.layer_or(None, self.feature_layer(), expression)?,
                    },
                    feature_id,
                }
            }
            Axis::Features if by_symbol => {
                return Err(unknown(
                    "cell".to_owned(),
                    name,
                    "by='symbol' names a feature, whose values run over the cells; on the \
                     features a name is a feature column, a cell ID or an embedding component"
                        .to_owned(),
                    Vec::new(),
                ));
            }
            Axis::Features => Candidate::Cell {
                layer: self.layer(layer.as_deref(), expression)?,
                cell_id: name.to_owned(),
            },
        };
        Ok(candidate.into_source())
    }

    /// The source a `col(name)` name resolves to on axis `A`, and its dtype kind.
    fn col<A: ExprAxis>(
        &self,
        name: &ColName,
        expression: &str,
    ) -> Result<(Source, ExprDtype), CytoplexError> {
        let axis = A::AXIS;
        let mut candidates = Vec::new();
        // A short feature name without a layer to read could be read from every layer.
        let mut needs_default_layer = false;
        match name {
            ColName::Short { name } => {
                self.push_column(axis, &mut candidates, name);
                // A feature ID, else, when nothing else has the name, a gene symbol.
                let feature_id = if axis == Axis::Features {
                    None
                } else if self.feature_ids.contains(name) {
                    Some(name.clone())
                } else if candidates.is_empty() {
                    self.gene_of_symbol(name)?
                } else {
                    None
                };
                if let Some(feature_id) = feature_id {
                    match self.feature_layer() {
                        Some(layer) => candidates.push(Candidate::Feature {
                            layer: layer.to_owned(),
                            feature_id,
                        }),
                        None => {
                            needs_default_layer = true;
                            candidates.extend(self.schema.layers.iter().map(|layer| {
                                Candidate::Feature {
                                    layer: layer.name.clone(),
                                    feature_id: feature_id.clone(),
                                }
                            }));
                        }
                    }
                } else if axis == Axis::Features
                    && candidates.is_empty()
                    && let Some(layer) = self.feature_layer()
                {
                    // No feature column: a cell ID, looked up when the plan runs. Without a
                    // layer to read it is `CP-E210` below, which says a cell needs one.
                    candidates.push(Candidate::Cell {
                        layer: layer.to_owned(),
                        cell_id: name.clone(),
                    });
                }
            }
            ColName::Full { prefix, name } => {
                if prefix == META_PREFIX {
                    self.push_column(axis, &mut candidates, name);
                }
                if self.has_layer(prefix) {
                    match axis {
                        Axis::Cells if self.feature_ids.contains(name) => {
                            candidates.push(Candidate::Feature {
                                layer: prefix.clone(),
                                feature_id: name.clone(),
                            });
                        }
                        Axis::Cells => {}
                        Axis::Features => candidates.push(Candidate::Cell {
                            layer: prefix.clone(),
                            cell_id: name.clone(),
                        }),
                    }
                }
                if let Some(embedding) = self.axis_embedding(axis, prefix)
                    && let Some(component) = parse_component(name)
                    && component < embedding.width
                {
                    candidates.push(Candidate::Embedding {
                        name: prefix.clone(),
                        component,
                    });
                }
            }
        }
        let has_column = candidates
            .iter()
            .any(|candidate| matches!(candidate, Candidate::Column { .. }));
        if needs_default_layer && !has_column {
            return Err(CytoplexError::NoDefaultLayer {
                expression: expression.to_owned(),
                layers: self.layer_names(),
            });
        }
        match candidates.len() {
            0 => Err(CytoplexError::UnknownName {
                kind: "name".to_owned(),
                name: name.to_string(),
                expression: expression.to_owned(),
                problem: self.no_col_problem(axis, name),
                suggestions: self.col_suggestions(axis, name).into(),
            }),
            1 => {
                let candidate = candidates.remove(0);
                match &candidate {
                    Candidate::Feature { feature_id, .. } => self.check_not_removed(feature_id)?,
                    Candidate::Column { name, .. } => {
                        if let Some(column) = self.column(axis, name) {
                            self.check_not_stale(axis, column)?;
                        }
                    }
                    Candidate::Cell { .. } | Candidate::Embedding { .. } => {}
                }
                Ok(candidate.into_source())
            }
            _ => Err(CytoplexError::AmbiguousName {
                name: name.to_string(),
                candidates: Self::candidate_names(axis, &candidates),
            }),
        }
    }

    /// The axis an expression of `col(...)` names only runs over: the one on which its
    /// names mean something. `operation` is the method the expression is given to, for
    /// messages.
    ///
    /// The plan holds no cell IDs, so a name that could only be a cell's
    /// (`col(cell_id, layer=...)`) is not guessed: it needs the axis.
    ///
    /// # Errors
    /// - `CP-E222` if a name means something on both axes.
    /// - `CP-E202` if one name means something on the cells only and another on the
    ///   features only.
    /// - `CP-E210` if a name means nothing on either.
    /// - `CP-E109` if a layer named with `layer=` is not in the store.
    pub fn infer_axis(&self, operation: &str, expr: &ColExpr) -> Result<Axis, CytoplexError> {
        let mut cells: Option<String> = None;
        let mut features: Option<String> = None;
        let mut stack = vec![expr.node().as_ref()];
        while let Some(node) = stack.pop() {
            let source = match node {
                ExprNode::Source(source) => source,
                ExprNode::Literal(_) => continue,
                ExprNode::Binary { left, right, .. } => {
                    // The left operand is looked at first.
                    stack.extend([right.as_ref(), left.as_ref()]);
                    continue;
                }
                ExprNode::Not(input)
                | ExprNode::Str { input, .. }
                | ExprNode::Null { input, .. }
                | ExprNode::Log1p(input)
                | ExprNode::IsIn { input, .. }
                | ExprNode::Replace { input, .. } => {
                    stack.push(input);
                    continue;
                }
            };
            let name = match source {
                Source::Col { name, .. } => name.to_string(),
                _ => String::new(),
            };
            match (
                self.meaning::<CellAxis>(source)?,
                self.meaning::<FeatureAxis>(source)?,
            ) {
                (Meaning::Something(cell_match), Meaning::Something(feature_match)) => {
                    return Err(CytoplexError::NameOnBothAxes {
                        name,
                        operation: operation.to_owned(),
                        cell_match,
                        feature_match,
                    });
                }
                (Meaning::Something(code), _) => {
                    cells.get_or_insert(code);
                }
                (_, Meaning::Something(code)) => {
                    features.get_or_insert(code);
                }
                (Meaning::Nothing(cell), _)
                    if matches!(
                        source,
                        Source::Col {
                            by_symbol: true,
                            ..
                        }
                    ) =>
                {
                    // A symbol is a feature's: the other axis has nothing to add.
                    return Err(cell);
                }
                (Meaning::Nothing(cell), Meaning::MaybeCell)
                    if matches!(
                        source,
                        Source::Col {
                            name: ColName::Short { .. },
                            layer: None,
                            ..
                        }
                    ) =>
                {
                    // Most likely a column's name with a typo: say so on both axes.
                    let Source::Col { name, .. } = source else {
                        return Err(cell);
                    };
                    let problem = self.no_col_problem(Axis::Features, name);
                    return Err(nothing_on_either_axis(
                        cell,
                        Meaning::Nothing(CytoplexError::UnknownName {
                            kind: String::new(),
                            name: String::new(),
                            expression: String::new(),
                            problem: format!("{problem}; {CELL_ID_NEEDS_AXIS}"),
                            suggestions: self.col_suggestions(Axis::Features, name).into(),
                        }),
                    ));
                }
                (Meaning::Nothing(cell), feature) => {
                    return Err(nothing_on_either_axis(cell, feature));
                }
                // The cell axis never answers "maybe a cell".
                (Meaning::MaybeCell, _) => {}
            }
        }
        match (cells, features) {
            (Some(cell_expression), Some(feature_expression)) => Err(CytoplexError::MixedAxes {
                operation: operation.to_owned(),
                cell_expression,
                feature_expression,
            }),
            (None, Some(_)) => Ok(Axis::Features),
            _ => Ok(Axis::Cells),
        }
    }

    /// What the leaf `source` means on axis `A`. A name that is found there but cannot be
    /// read (removed, stale, ambiguous, no default layer) means something too.
    fn meaning<A: ExprAxis>(&self, source: &Source) -> Result<Meaning, CytoplexError> {
        match self.source::<A>(source) {
            Ok(expr) => Ok(match expr.node().as_ref() {
                ExprNode::Source(Source::CellValues { .. }) => Meaning::MaybeCell,
                _ => Meaning::Something(expr.to_string()),
            }),
            Err(error @ CytoplexError::UnknownName { .. }) => Ok(Meaning::Nothing(error)),
            // The layer of `layer=`: missing whatever the axis.
            Err(
                error @ (CytoplexError::MissingMember { .. }
                | CytoplexError::MultimodalStore { .. }),
            ) => Err(error),
            Err(_) => Ok(Meaning::Something(format!(
                "{} on the {}",
                source_code::<A>(source),
                match A::AXIS {
                    Axis::Cells => "cells",
                    Axis::Features => "features",
                }
            ))),
        }
    }

    /// The feature a short name names by symbol: `None` when no feature kept has
    /// it or the store has no usable `symbol` column, `CP-E204` listing the IDs when
    /// several do.
    fn gene_of_symbol(&self, symbol: &str) -> Result<Option<String>, CytoplexError> {
        if !self.feature_ids.has_symbols() {
            return Ok(None);
        }
        let kept: Vec<&str> = (self.feature_ids.with_symbol(symbol).into_iter())
            .filter(|feature_id| {
                self.removed_features
                    .is_none_or(|removed| removed.removed_by(feature_id).is_none())
            })
            .collect();
        match kept.as_slice() {
            [] => Ok(None),
            [feature_id] => Ok(Some((*feature_id).to_owned())),
            feature_ids => Err(CytoplexError::AmbiguousSymbol {
                symbol: symbol.to_owned(),
                feature_ids: feature_ids.iter().map(|&id| id.to_owned()).collect(),
            }),
        }
    }

    fn push_column(&self, axis: Axis, candidates: &mut Vec<Candidate>, name: &str) {
        if let Some(column) = self.column(axis, name) {
            candidates.push(Candidate::Column {
                name: name.to_owned(),
                dtype: ExprDtype::of_column(column.dtype),
            });
        }
    }

    fn axis_embedding(&self, axis: Axis, name: &str) -> Option<&'a EmbeddingSchema> {
        self.embedding(name)
            .filter(|embedding| embedding.axis == axis)
    }

    /// The full names of `candidates`; a name two candidates share gets its kind.
    fn candidate_names(axis: Axis, candidates: &[Candidate]) -> Vec<String> {
        let names: Vec<String> = candidates.iter().map(Candidate::full_name).collect();
        names
            .iter()
            .zip(candidates)
            .map(|(name, candidate)| {
                if names.iter().filter(|other| *other == name).count() > 1 {
                    match candidate {
                        Candidate::Column { .. } => {
                            format!("{name} ({} {})", axis_word(axis), candidate.kind())
                        }
                        _ => format!("{name} ({})", candidate.kind()),
                    }
                } else {
                    name.clone()
                }
            })
            .collect()
    }

    /// The feature IDs of the store not removed upstream, in table order, with their
    /// symbols (`None` without a usable `symbol` column).
    fn kept_features(&self) -> impl Iterator<Item = (&'a str, Option<&'a str>)> {
        let symbols = self.feature_ids.symbols();
        let removed = self.removed_features;
        self.feature_ids
            .ordered()
            .iter()
            .enumerate()
            .map(move |(index, feature_id)| {
                let symbol = symbols.as_ref().and_then(|symbols| symbols[index]);
                (feature_id.as_str(), symbol)
            })
            .filter(move |(feature_id, _)| {
                removed.is_none_or(|removed| removed.removed_by(feature_id).is_none())
            })
    }

    /// Close matches for an unknown column of the `axis` table (task 8.2).
    fn column_suggestions(&self, axis: Axis, name: &str) -> Vec<String> {
        suggest(
            name,
            self.table(axis)
                .columns
                .iter()
                .map(|column| column.name.as_str()),
        )
    }

    /// Close matches for an unknown feature ID (task 8.2): the IDs of the features not
    /// removed upstream, then their symbols (`CD3E (gene symbol)`) where a symbol is
    /// not also an ID; up to three, best first.
    pub fn feature_suggestions(&self, feature_id: &str) -> Vec<String> {
        closest(feature_id, self.feature_candidates(""))
    }

    /// The candidates of [`Self::feature_suggestions`], each label after `prefix`.
    fn feature_candidates(&self, prefix: &str) -> Vec<(&'a str, String)> {
        let ids = self
            .kept_features()
            .map(|(feature_id, _)| (feature_id, format!("{prefix}{feature_id}")));
        let symbols = self.kept_features().filter_map(|(_, symbol)| {
            symbol
                .filter(|symbol| !self.feature_ids.contains(symbol))
                .map(|symbol| (symbol, format!("{symbol}{SYMBOL_LABEL}")))
        });
        ids.chain(symbols).collect()
    }

    /// Close matches for an unknown symbol: the symbols of the features kept.
    fn symbol_suggestions(&self, symbol: &str) -> Vec<String> {
        suggest(
            symbol,
            self.kept_features().filter_map(|(_, symbol)| symbol),
        )
    }

    /// Close matches for a `col(...)` name that matches nothing on `axis`, written the way
    /// it was: a short name gets columns and, on the cells, feature IDs and gene symbols; a full name
    /// gets the names under its prefix, or, when the prefix is not `meta`, a layer or
    /// an embedding of the axis, the same name under the closest prefixes.
    fn col_suggestions(&self, axis: Axis, name: &ColName) -> Vec<String> {
        match name {
            ColName::Short { name } => {
                let columns = self
                    .table(axis)
                    .columns
                    .iter()
                    .map(|column| (column.name.as_str(), column.name.clone()));
                let features = match axis {
                    Axis::Cells => self.feature_candidates(""),
                    Axis::Features => Vec::new(),
                };
                closest(name, columns.chain(features))
            }
            ColName::Full { prefix, name } => {
                let mut candidates: Vec<(&str, String)> = Vec::new();
                if prefix == META_PREFIX {
                    candidates.extend(self.table(axis).columns.iter().map(|column| {
                        (
                            column.name.as_str(),
                            format!("{META_PREFIX}:{}", column.name),
                        )
                    }));
                }
                if axis == Axis::Cells && self.has_layer(prefix) {
                    candidates.extend(
                        self.kept_features()
                            .map(|(feature_id, _)| (feature_id, format!("{prefix}:{feature_id}"))),
                    );
                }
                if !candidates.is_empty() || self.axis_embedding(axis, prefix).is_some() {
                    return closest(name, candidates);
                }
                let prefixes = std::iter::once(META_PREFIX)
                    .chain(self.schema.layers.iter().map(|layer| layer.name.as_str()))
                    .chain(
                        self.schema
                            .embeddings
                            .iter()
                            .filter(|embedding| embedding.axis == axis)
                            .map(|embedding| embedding.name.as_str()),
                    );
                closest(
                    prefix,
                    prefixes.map(|candidate| (candidate, format!("{candidate}:{name}"))),
                )
            }
        }
    }

    /// Why a `col(...)` name matches nothing on `axis`.
    fn no_col_problem(&self, axis: Axis, name: &ColName) -> String {
        match name {
            ColName::Short { name } => {
                if self.axis_embedding(axis, name).is_some() {
                    format!("'{name}' is an embedding; name one component, such as '{name}:0'")
                } else {
                    match axis {
                        Axis::Cells => {
                            return self.or_in_a_modality(
                                "it is not a column of the cell table, a feature ID or a gene \
                                 symbol",
                            );
                        }
                        Axis::Features if self.feature_layer().is_none() => {
                            "it is not a column of the feature table (for a cell ID, pass \
                             layer=: the plan has no default layer)"
                        }
                        Axis::Features => "it is not a column of the feature table",
                    }
                    .to_owned()
                }
            }
            ColName::Full { prefix, name } => {
                let mut reasons = Vec::new();
                if prefix == META_PREFIX {
                    reasons.push(format!(
                        "the {} table has no column '{name}'",
                        axis_word(axis)
                    ));
                }
                if self.has_layer(prefix) {
                    reasons.push(format!("layer '{prefix}' has no feature '{name}'"));
                }
                if let Some(embedding) = self.axis_embedding(axis, prefix) {
                    reasons.push(match parse_component(name) {
                        Some(_) => format!("embedding '{prefix}' {}", component_range(embedding)),
                        None => format!(
                            "'{name}' is not a component of embedding '{prefix}' \
                             (components are written 0, 1, 2, ...)"
                        ),
                    });
                }
                if reasons.is_empty() {
                    reasons.push(self.or_in_a_modality(&format!(
                        "'{prefix}' is not '{META_PREFIX}', a layer or a {} embedding",
                        axis_word(axis)
                    )));
                }
                reasons.join("; ")
            }
        }
    }
}
