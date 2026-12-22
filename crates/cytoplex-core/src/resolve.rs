//! The feature resolver (task 3.5): turns the names in an expression into full,
//! checked names against one plan's schema, once, when the plan is built (R6).
//!
//! Does: resolve `feature(...)` names to a table column, a gene of a layer or an
//! embedding component, by kind against the schema, with no priority order: a name
//! that matches two features is `CP-E201` (docs/feature_names.md has the grammar);
//! write the default layer into every gene and cell read that left it out (so the
//! stored expression names its layer in full), and for a gene named without a layer,
//! when there is no default layer, the layer the latest `normalize_total`, `log1p` or
//! `scale` wrote; match a short `feature` name that is no cell column or gene ID to the
//! one gene with that symbol; check every column, gene, layer and
//! embedding name, and the cell ID of `cell_profile` for being non-empty; set each
//! column's dtype kind from the schema and check the operations on it again
//! (`CP-E205`), including ordering, which an unordered categorical column does not
//! have (pandas raises the same); refuse a gene read of a gene removed earlier in the
//! plan (`CP-E203`, task 3.7, R9); refuse a stored derived cell column (one whose
//! schema records lineage) read after a step that changed the gene axis (`CP-E301`,
//! task 3.8), and likewise a stored derived gene column after a step that changed the
//! cell axis, or any stored derived column after a step that wrote its lineage layer
//! again (task 4.1), unless the read is `.recompute()`d, which needs that lineage
//! (`CP-E302`). It also turns a gene named by symbol (`by='symbol'`, task 3.9) into
//! its gene ID: a symbol must match exactly one gene not removed upstream (`CP-E204`
//! lists the IDs otherwise).
//! Every unknown column, gene, symbol, layer, embedding or `feature(...)` name gets
//! up to three close matches of its kind (task 8.2, [`crate::suggest`]).
//! Does not: check that a cell ID exists (the plan holds no cell IDs).

use std::collections::BTreeMap;

use cytoplex_error::CytoplexError;

use crate::expr::{Expr, ExprAxis, ExprNode, Operand, source_code};
use crate::expr_dtype::ExprDtype;
use crate::expr_source::Source;
use crate::feature_name::FeatureName;
use crate::gene_ids::GeneIds;
use crate::outlier::check_input as check_outlier_input;
use crate::qc_metric::gene_set_error;
use crate::removed_genes::RemovedGenes;
use crate::schema::{AtlasSchema, Axis, EmbeddingSchema, TableSchema};
use crate::schema_column::{ColumnDtype, ColumnSchema};
use crate::suggest::{closest, suggest};
use crate::{BinaryOp, CellAxis, GeneAxis};

/// The gene table column that holds gene symbols (format.md §5.2, task 3.9).
pub const SYMBOL_COLUMN: &str = "symbol";

/// The prefix of a cell table column in a full feature name: `meta:cluster`.
pub const META_PREFIX: &str = "meta";

/// Added to a gene symbol suggested where a gene ID or a feature name was expected.
const SYMBOL_LABEL: &str = " (gene symbol)";

/// Resolves expressions against one plan: its schema, its store's gene IDs, the genes
/// removed upstream and its default layer. Holds borrowed state only and changes
/// nothing.
#[derive(Debug, Clone, Copy)]
pub struct Resolver<'a> {
    schema: &'a AtlasSchema,
    gene_ids: &'a GeneIds,
    removed_genes: Option<&'a RemovedGenes>,
    gene_axis_changed_by: Option<&'a str>,
    cell_axis_changed_by: Option<&'a str>,
    rewritten_layers: Option<&'a BTreeMap<String, String>>,
    default_layer: Option<&'a str>,
    /// The layer a gene read without one uses when there is no default layer: the one the
    /// latest `normalize_total`, `log1p` or `scale` wrote (`Plan::chain_layer`).
    chain_layer: Option<&'a str>,
    store: &'a str,
}

/// One feature a `feature(...)` name can mean.
#[derive(Debug, Clone, PartialEq, Eq)]
enum Candidate {
    /// A column of the cell table.
    Column { name: String, dtype: ExprDtype },
    /// A gene of a layer.
    Gene { layer: String, feature_id: String },
    /// A component of a cell embedding.
    Embedding { name: String, component: u64 },
}

impl Candidate {
    /// The full name, as docs/feature_names.md writes it.
    fn full_name(&self) -> String {
        match self {
            Self::Column { name, .. } => format!("{META_PREFIX}:{name}"),
            Self::Gene { layer, feature_id } => format!("{layer}:{feature_id}"),
            Self::Embedding { name, component } => format!("{name}:{component}"),
        }
    }

    /// The kind, added to the full name where two candidates are written alike.
    fn kind(&self) -> &'static str {
        match self {
            Self::Column { .. } => "cell column",
            Self::Gene { .. } => "gene",
            Self::Embedding { .. } => "embedding component",
        }
    }

    /// The source this candidate reads, and its dtype kind.
    fn into_source(self) -> (Source, ExprDtype) {
        match self {
            Self::Column { name, dtype } => (Source::Column { name }, dtype),
            Self::Gene { layer, feature_id } => (
                Source::Expression {
                    layer: Some(layer),
                    feature_id,
                },
                ExprDtype::Numeric,
            ),
            Self::Embedding { name, component } => {
                (Source::Embedding { name, component }, ExprDtype::Numeric)
            }
        }
    }
}

/// `cell` or `gene`.
fn axis_word(axis: Axis) -> &'static str {
    match axis {
        Axis::Cells => "cell",
        Axis::Genes => "gene",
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
    /// genes are `gene_ids`, and whose default layer is `default_layer`. The caller
    /// guarantees the default layer is a layer of `schema`.
    pub fn new(
        schema: &'a AtlasSchema,
        gene_ids: &'a GeneIds,
        default_layer: Option<&'a str>,
        store: &'a str,
    ) -> Self {
        Self {
            schema,
            gene_ids,
            removed_genes: None,
            gene_axis_changed_by: None,
            cell_axis_changed_by: None,
            rewritten_layers: None,
            default_layer,
            chain_layer: None,
            store,
        }
    }

    /// This resolver, reading a gene named without a layer (`gene_expression`, a short
    /// `feature` name) from `chain_layer` when there is no default layer. The caller
    /// guarantees it is a layer of the schema.
    pub fn with_chain_layer(self, chain_layer: Option<&'a str>) -> Self {
        Self {
            chain_layer,
            ..self
        }
    }

    /// The layer a gene read without one uses: the default layer, else the chain layer.
    fn gene_layer(&self) -> Option<&'a str> {
        self.default_layer.or(self.chain_layer)
    }

    /// This resolver, refusing reads of the genes in `removed_genes` (`CP-E203`). The
    /// genes stay in `gene_ids`: a removed gene is a known name that can no longer be
    /// read, not an unknown one (`CP-E210`).
    pub fn with_removed_genes(self, removed_genes: &'a RemovedGenes) -> Self {
        Self {
            removed_genes: Some(removed_genes),
            ..self
        }
    }

    /// This resolver, refusing reads of stored derived cell columns (columns whose
    /// schema records lineage) as stale (`CP-E301`): `changed_by` (a plan node, as
    /// messages name it: `filter_genes`) changed the gene axis after they were computed.
    /// Every stored column was computed before the plan, so any such node makes them
    /// stale, whichever genes it keeps. A `.recompute()`d read is not refused.
    pub fn with_gene_axis_changed_by(self, changed_by: &'a str) -> Self {
        Self {
            gene_axis_changed_by: Some(changed_by),
            ..self
        }
    }

    /// This resolver, refusing reads of stored derived gene columns (per-gene
    /// statistics over cells, such as `n_cells` or HVG flags, whose schema records
    /// lineage) as stale (`CP-E301`): `changed_by` (`filter_cells`) changed the cell
    /// axis after they were computed. The mirror of
    /// [`Resolver::with_gene_axis_changed_by`] (task 4.1).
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
            Axis::Cells => self.gene_axis_changed_by,
            Axis::Genes => self.cell_axis_changed_by,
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
            .removed_genes
            .and_then(|removed| removed.removed_by(feature_id))
        {
            Some(removed_by) => Err(CytoplexError::RemovedGene {
                gene: feature_id.to_owned(),
                removed_by: removed_by.to_owned(),
            }),
            None => Ok(()),
        }
    }

    /// `expr` with every name resolved and checked: `feature(...)` replaced by the
    /// column, gene or embedding component it names, every gene and cell read given
    /// its layer, every column given its dtype kind. A new expression; `expr` is
    /// unchanged. Resolving a resolved expression gives it back unchanged.
    ///
    /// # Errors
    /// - `CP-E201` if a `feature(...)` name matches more than one feature.
    /// - `CP-E210` if a column, gene, `feature(...)` name or embedding component
    ///   matches nothing, or a cell ID is empty.
    /// - `CP-E211` if a gene or cell is read from the default layer and there is none.
    /// - `CP-E109` if a layer or embedding named in full is not in the store.
    /// - `CP-E205` if a resolved column's kind does not fit an operation on it.
    /// - `CP-E203` if a gene read (`gene_expression`, or a `feature(...)` name that
    ///   resolves to one gene) names a gene removed earlier in the plan.
    /// - `CP-E301` if a cell column read (`cell_column`, or a `feature(...)` name that
    ///   resolves to one) names a stored derived column after the gene axis changed.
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
    fn unordered<A: ExprAxis>(&self, expr: &Expr<A>) -> Option<&'static str> {
        let ExprNode::Source(Source::Column { name } | Source::Recompute { name }) =
            expr.node().as_ref()
        else {
            return None;
        };
        let id_column = match A::AXIS {
            Axis::Cells => "cell_id",
            Axis::Genes => "feature_id",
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
            Axis::Genes => &self.schema.genes,
        }
    }

    fn column(&self, axis: Axis, name: &str) -> Option<&'a ColumnSchema> {
        self.table(axis)
            .columns
            .iter()
            .find(|column| column.name == name)
    }

    /// The ID of the one gene whose symbol is `symbol` (task 3.9): `CP-E204` listing
    /// the IDs when several genes carry it, `CP-E210` (built by `unknown`) when none
    /// does or the store has no usable `symbol` column.
    fn gene_by_symbol(
        &self,
        symbol: &str,
        unknown: &impl Fn(String, &str, String, Vec<String>) -> CytoplexError,
    ) -> Result<String, CytoplexError> {
        if !self.gene_ids.has_symbols() {
            let problem = match self.column(Axis::Genes, SYMBOL_COLUMN) {
                Some(column) => format!(
                    "the gene table's '{SYMBOL_COLUMN}' column is {}, not a string (Enum) column, so genes cannot be looked up by symbol",
                    column.dtype.name()
                ),
                None => format!(
                    "the gene table has no '{SYMBOL_COLUMN}' column, so genes cannot be looked up by symbol; select the gene by ID with by='id'"
                ),
            };
            return Err(unknown(
                "gene symbol".to_owned(),
                symbol,
                problem,
                Vec::new(),
            ));
        }
        let carriers = self.gene_ids.with_symbol(symbol);
        // Genes removed upstream are not candidates (task 4.1): after
        // `select_genes`, a symbol shared with a removed gene names the kept one, as
        // anndata's `var_names` hold only the kept genes. If every carrier was removed,
        // the first one is returned so the caller raises `CP-E203` for it.
        let kept: Vec<&str> = carriers
            .iter()
            .copied()
            .filter(|feature_id| {
                self.removed_genes
                    .is_none_or(|removed| removed.removed_by(feature_id).is_none())
            })
            .collect();
        match (kept.as_slice(), carriers.first()) {
            ([], None) => Err(unknown(
                "gene symbol".to_owned(),
                symbol,
                format!("no gene of the store has this {SYMBOL_COLUMN}"),
                self.symbol_suggestions(symbol),
            )),
            ([], Some(removed)) => Ok((*removed).to_owned()),
            ([feature_id], _) => Ok((*feature_id).to_owned()),
            (gene_ids, _) => Err(CytoplexError::AmbiguousSymbol {
                symbol: symbol.to_owned(),
                gene_ids: gene_ids.iter().map(|&id| id.to_owned()).collect(),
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
    /// or for a gene read [`Self::gene_layer`]).
    fn layer_or(
        &self,
        layer: Option<&str>,
        fallback: Option<&str>,
        expression: &str,
    ) -> Result<String, CytoplexError> {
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
                        format!("the {word} table has no column with this name"),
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
                        format!("the {word} table has no column with this name"),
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
            Source::Expression { layer, feature_id } => {
                if !self.gene_ids.contains(feature_id) {
                    return Err(unknown(
                        "gene".to_owned(),
                        feature_id,
                        "no gene of the store has this feature_id".to_owned(),
                        self.gene_suggestions(feature_id),
                    ));
                }
                self.check_not_removed(feature_id)?;
                let layer = self.layer_or(layer.as_deref(), self.gene_layer(), &code())?;
                (
                    Source::Expression {
                        layer: Some(layer),
                        feature_id: feature_id.clone(),
                    },
                    ExprDtype::Numeric,
                )
            }
            Source::GeneSymbol { layer, symbol } => {
                let feature_id = self.gene_by_symbol(symbol, &unknown)?;
                self.check_not_removed(&feature_id)?;
                let layer = self.layer_or(layer.as_deref(), self.gene_layer(), &code())?;
                (
                    Source::Expression {
                        layer: Some(layer),
                        feature_id,
                    },
                    ExprDtype::Numeric,
                )
            }
            Source::Profile { layer, cell_id } => {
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
                    Source::Profile {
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
                        Axis::Genes => "gene_embedding",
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
                let metric = match metric.genes() {
                    None => metric.clone(),
                    Some(genes) => {
                        let genes = self.resolve::<GeneAxis>(genes)?;
                        if genes.dtype() != ExprDtype::Boolean || !genes.is_metadata_only() {
                            return Err(gene_set_error(metric, &genes));
                        }
                        metric.with_genes(genes)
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
            Source::GeneQc { layer, metric } => {
                if A::AXIS != GeneAxis::AXIS {
                    return Err(unknown(
                        "QC metric".to_owned(),
                        metric.function(),
                        "per-gene QC metrics are gene expressions".to_owned(),
                        Vec::new(),
                    ));
                }
                let layer = self.layer(layer.as_deref(), &code())?;
                (
                    Source::GeneQc {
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
            Source::Feature { name } => self.feature::<A>(name, &code())?,
        };
        Ok(Expr::from_node(ExprNode::Source(resolved), dtype))
    }

    /// The source a `feature(...)` name resolves to, and its dtype kind.
    fn feature<A: ExprAxis>(
        &self,
        name: &FeatureName,
        expression: &str,
    ) -> Result<(Source, ExprDtype), CytoplexError> {
        let unknown = |problem: String, suggestions: Vec<String>| CytoplexError::UnknownName {
            kind: "feature".to_owned(),
            name: name.to_string(),
            expression: expression.to_owned(),
            problem,
            suggestions: suggestions.into(),
        };
        if A::AXIS != CellAxis::AXIS {
            return Err(unknown(
                "feature(...) names cell features only".to_owned(),
                Vec::new(),
            ));
        }
        let mut candidates = Vec::new();
        // A short gene name without a default layer could be read from every layer.
        let mut needs_default_layer = false;
        match name {
            FeatureName::Short { name } => {
                self.push_column(&mut candidates, name);
                // A gene ID, else, when nothing else has the name, a gene symbol.
                let feature_id = if self.gene_ids.contains(name) {
                    Some(name.clone())
                } else if candidates.is_empty() {
                    self.gene_of_symbol(name)?
                } else {
                    None
                };
                if let Some(feature_id) = feature_id {
                    match self.gene_layer() {
                        Some(layer) => candidates.push(Candidate::Gene {
                            layer: layer.to_owned(),
                            feature_id,
                        }),
                        None => {
                            needs_default_layer = true;
                            candidates.extend(self.schema.layers.iter().map(|layer| {
                                Candidate::Gene {
                                    layer: layer.name.clone(),
                                    feature_id: feature_id.clone(),
                                }
                            }));
                        }
                    }
                }
            }
            FeatureName::Full { prefix, name } => {
                if prefix == META_PREFIX {
                    self.push_column(&mut candidates, name);
                }
                if self.has_layer(prefix) && self.gene_ids.contains(name) {
                    candidates.push(Candidate::Gene {
                        layer: prefix.clone(),
                        feature_id: name.clone(),
                    });
                }
                if let Some(embedding) = self.cell_embedding(prefix)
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
            0 => Err(unknown(
                self.no_feature_problem(name),
                self.feature_suggestions(name),
            )),
            1 => {
                let candidate = candidates.remove(0);
                match &candidate {
                    Candidate::Gene { feature_id, .. } => self.check_not_removed(feature_id)?,
                    Candidate::Column { name, .. } => {
                        if let Some(column) = self.column(Axis::Cells, name) {
                            self.check_not_stale(Axis::Cells, column)?;
                        }
                    }
                    Candidate::Embedding { .. } => {}
                }
                Ok(candidate.into_source())
            }
            _ => Err(CytoplexError::AmbiguousName {
                name: name.to_string(),
                candidates: Self::candidate_names(&candidates),
            }),
        }
    }

    /// The gene a short `feature` name names by symbol: `None` when no gene kept has it or
    /// the store has no usable `symbol` column, `CP-E204` listing the IDs when several do.
    fn gene_of_symbol(&self, symbol: &str) -> Result<Option<String>, CytoplexError> {
        if !self.gene_ids.has_symbols() {
            return Ok(None);
        }
        let kept: Vec<&str> = (self.gene_ids.with_symbol(symbol).into_iter())
            .filter(|feature_id| {
                self.removed_genes
                    .is_none_or(|removed| removed.removed_by(feature_id).is_none())
            })
            .collect();
        match kept.as_slice() {
            [] => Ok(None),
            [feature_id] => Ok(Some((*feature_id).to_owned())),
            gene_ids => Err(CytoplexError::AmbiguousSymbol {
                symbol: symbol.to_owned(),
                gene_ids: gene_ids.iter().map(|&id| id.to_owned()).collect(),
            }),
        }
    }

    fn push_column(&self, candidates: &mut Vec<Candidate>, name: &str) {
        if let Some(column) = self.column(Axis::Cells, name) {
            candidates.push(Candidate::Column {
                name: name.to_owned(),
                dtype: ExprDtype::of_column(column.dtype),
            });
        }
    }

    fn cell_embedding(&self, name: &str) -> Option<&'a EmbeddingSchema> {
        self.embedding(name)
            .filter(|embedding| embedding.axis == Axis::Cells)
    }

    /// The full names of `candidates`; a name two candidates share gets its kind.
    fn candidate_names(candidates: &[Candidate]) -> Vec<String> {
        let names: Vec<String> = candidates.iter().map(Candidate::full_name).collect();
        names
            .iter()
            .zip(candidates)
            .map(|(name, candidate)| {
                if names.iter().filter(|other| *other == name).count() > 1 {
                    format!("{name} ({})", candidate.kind())
                } else {
                    name.clone()
                }
            })
            .collect()
    }

    /// The gene IDs of the store not removed upstream, in table order, with their
    /// symbols (`None` without a usable `symbol` column).
    fn kept_genes(&self) -> impl Iterator<Item = (&'a str, Option<&'a str>)> {
        let symbols = self.gene_ids.symbols();
        let removed = self.removed_genes;
        self.gene_ids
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

    /// Close matches for an unknown gene ID (task 8.2): the IDs of the genes not
    /// removed upstream, then their symbols (`CD3E (gene symbol)`) where a symbol is
    /// not also an ID; up to three, best first.
    pub fn gene_suggestions(&self, feature_id: &str) -> Vec<String> {
        closest(feature_id, self.gene_candidates(""))
    }

    /// The candidates of [`Self::gene_suggestions`], each label after `prefix`.
    fn gene_candidates(&self, prefix: &str) -> Vec<(&'a str, String)> {
        let ids = self
            .kept_genes()
            .map(|(feature_id, _)| (feature_id, format!("{prefix}{feature_id}")));
        let symbols = self.kept_genes().filter_map(|(_, symbol)| {
            symbol
                .filter(|symbol| !self.gene_ids.contains(symbol))
                .map(|symbol| (symbol, format!("{symbol}{SYMBOL_LABEL}")))
        });
        ids.chain(symbols).collect()
    }

    /// Close matches for an unknown symbol: the symbols of the genes kept.
    fn symbol_suggestions(&self, symbol: &str) -> Vec<String> {
        suggest(symbol, self.kept_genes().filter_map(|(_, symbol)| symbol))
    }

    /// Close matches for a `feature(...)` name that matches nothing, written the way
    /// it was: a short name gets cell columns, gene IDs and gene symbols; a full name
    /// gets the names under its prefix, or, when the prefix is not `meta`, a layer or
    /// a cell embedding, the same name under the closest prefixes.
    fn feature_suggestions(&self, name: &FeatureName) -> Vec<String> {
        match name {
            FeatureName::Short { name } => {
                let columns = self
                    .schema
                    .cells
                    .columns
                    .iter()
                    .map(|column| (column.name.as_str(), column.name.clone()));
                closest(name, columns.chain(self.gene_candidates("")))
            }
            FeatureName::Full { prefix, name } => {
                let mut candidates: Vec<(&str, String)> = Vec::new();
                if prefix == META_PREFIX {
                    candidates.extend(self.schema.cells.columns.iter().map(|column| {
                        (
                            column.name.as_str(),
                            format!("{META_PREFIX}:{}", column.name),
                        )
                    }));
                }
                if self.has_layer(prefix) {
                    candidates.extend(
                        self.kept_genes()
                            .map(|(feature_id, _)| (feature_id, format!("{prefix}:{feature_id}"))),
                    );
                }
                if !candidates.is_empty() || self.cell_embedding(prefix).is_some() {
                    return closest(name, candidates);
                }
                let prefixes = std::iter::once(META_PREFIX)
                    .chain(self.schema.layers.iter().map(|layer| layer.name.as_str()))
                    .chain(
                        self.schema
                            .embeddings
                            .iter()
                            .filter(|embedding| embedding.axis == Axis::Cells)
                            .map(|embedding| embedding.name.as_str()),
                    );
                closest(
                    prefix,
                    prefixes.map(|candidate| (candidate, format!("{candidate}:{name}"))),
                )
            }
        }
    }

    /// Why a `feature(...)` name matches nothing.
    fn no_feature_problem(&self, name: &FeatureName) -> String {
        match name {
            FeatureName::Short { name } => {
                if self.cell_embedding(name).is_some() {
                    format!("'{name}' is an embedding; name one component, such as '{name}:0'")
                } else {
                    "it is not a column of the cell table, a gene ID or a gene symbol".to_owned()
                }
            }
            FeatureName::Full { prefix, name } => {
                let mut reasons = Vec::new();
                if prefix == META_PREFIX {
                    reasons.push(format!("the cell table has no column '{name}'"));
                }
                if self.has_layer(prefix) {
                    reasons.push(format!("layer '{prefix}' has no gene '{name}'"));
                }
                if let Some(embedding) = self.cell_embedding(prefix) {
                    reasons.push(match parse_component(name) {
                        Some(_) => format!("embedding '{prefix}' {}", component_range(embedding)),
                        None => format!(
                            "'{name}' is not a component of embedding '{prefix}' \
                             (components are written 0, 1, 2, ...)"
                        ),
                    });
                }
                if reasons.is_empty() {
                    reasons.push(format!(
                        "'{prefix}' is not '{META_PREFIX}', a layer or a cell embedding"
                    ));
                }
                reasons.join("; ")
            }
        }
    }
}
