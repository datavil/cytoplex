//! What each plan node reads and writes, by member: what the optimizer (task 4.4) must
//! know to move a node or leave it out.
//!
//! Does: name the members of an atlas ([`Member`]: a layer, a cell or feature column, an
//! embedding, a graph), list every member of a schema, and say which members a logical
//! node reads (its input layer, the leaves of its expressions, the lineage layer of a
//! recomputed column) and which it writes (`into`, the HVG columns, the PCA loadings,
//! the graph pair). A sink writes out what its output reads (every member for
//! [`crate::Output::all`], a handle terminal's own for [`crate::Output::members`], task
//! 5.19), so the sink node itself reads nothing more.
//! Does not: say anything about axes (a filter or a selection reads no member but
//! changes every member's rows; the rules ask [`crate::LogicalNode::changes_axis`]),
//! or check that a member exists (the builders did, R6).

use std::collections::{BTreeSet, HashSet};
use std::fmt;

use cytoplex_core::{AtlasSchema, Axis, Expr, ExprAxis, ExprNode, Source};
use serde::{Deserialize, Serialize};

use crate::cross_cell::{CrossCellOp, hvg_columns, loadings_name};
use crate::filter::Predicate;
use crate::metacells::centroids_name;
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;
use crate::velocity::velocity_columns;
use crate::with_columns::Columns;

const CELL_ID: &str = "cell_id";
const FEATURE_ID: &str = "feature_id";

/// One member of an atlas, by name: what a terminal reads and a node reads or writes.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "kind", content = "name")]
pub enum Member {
    /// A layer.
    Layer(String),
    /// A column of the cell table.
    CellColumn(String),
    /// A column of the feature table.
    FeatureColumn(String),
    /// An embedding (one group for both axes, format.md §2.1).
    Embedding(String),
    /// A graph.
    Graph(String),
}

impl Member {
    /// The column `name` of the table of `axis`.
    pub fn column(axis: Axis, name: impl Into<String>) -> Self {
        match axis {
            Axis::Cells => Self::CellColumn(name.into()),
            Axis::Features => Self::FeatureColumn(name.into()),
        }
    }
}

/// `layer:counts`, `cells:batch`, `features:highly_variable`, `embedding:X_pca`,
/// `graph:connectivities`.
impl fmt::Display for Member {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (kind, name) = match self {
            Self::Layer(name) => ("layer", name),
            Self::CellColumn(name) => ("cells", name),
            Self::FeatureColumn(name) => ("features", name),
            Self::Embedding(name) => ("embedding", name),
            Self::Graph(name) => ("graph", name),
        };
        write!(formatter, "{kind}:{name}")
    }
}

/// A set of members, in a fixed order.
pub type Members = BTreeSet<Member>;

/// Every member of `schema`: its layers, the columns of both tables (not the ID
/// columns, which always come along), its embeddings and graphs.
pub fn all_members(schema: &AtlasSchema) -> Members {
    let layers = schema
        .layers
        .iter()
        .map(|layer| Member::Layer(layer.name.clone()));
    let cells = schema
        .cells
        .columns
        .iter()
        .filter(|column| column.name != CELL_ID)
        .map(|column| Member::CellColumn(column.name.clone()));
    let features = schema
        .features
        .columns
        .iter()
        .filter(|column| column.name != FEATURE_ID)
        .map(|column| Member::FeatureColumn(column.name.clone()));
    let embeddings = schema
        .embeddings
        .iter()
        .map(|embedding| Member::Embedding(embedding.name.clone()));
    let graphs = schema
        .graphs
        .iter()
        .map(|graph| Member::Graph(graph.name.clone()));
    layers
        .chain(cells)
        .chain(features)
        .chain(embeddings)
        .chain(graphs)
        .collect()
}

/// Whether `member` is one of `schema`.
pub(crate) fn has_member(schema: &AtlasSchema, member: &Member) -> bool {
    match member {
        Member::Layer(name) => schema.layers.iter().any(|layer| layer.name == *name),
        Member::CellColumn(name) => schema
            .cells
            .columns
            .iter()
            .any(|column| column.name == *name),
        Member::FeatureColumn(name) => schema
            .features
            .columns
            .iter()
            .any(|column| column.name == *name),
        Member::Embedding(name) => schema
            .embeddings
            .iter()
            .any(|embedding| embedding.name == *name),
        Member::Graph(name) => schema.graphs.iter().any(|graph| graph.name == *name),
    }
}

/// The members a node reads from its input. A scan reads none (it is the input).
pub(crate) fn node_reads(plan: &Plan) -> Members {
    let mut reads = Members::new();
    let Some(input) = plan.input() else {
        return reads;
    };
    let input = input.output_schema();
    match plan {
        // A sink writes what its output reads (task 5.19), nothing of its own.
        Plan::Scan(_)
        | Plan::WithDefaultLayer(_)
        | Plan::OnDevice(_)
        | Plan::SelectFeatures(_)
        | Plan::TakeCells(_)
        | Plan::Sink(_) => {}
        Plan::SampleCells(node) => {
            if let Some(by) = node.params().by() {
                reads.insert(Member::CellColumn(by.to_owned()));
            }
        }
        Plan::Filter(node) => match node.params().predicate() {
            Predicate::Cells(predicate) => expr_reads(predicate, input, &mut reads),
            Predicate::Features(predicate) => expr_reads(predicate, input, &mut reads),
        },
        Plan::MapElementwise(node) => {
            reads.insert(Member::Layer(node.params().layer().to_owned()));
        }
        Plan::CrossCell(node) => match node.params().op() {
            CrossCellOp::Scale { layer, .. }
            | CrossCellOp::Tfidf { layer, .. }
            | CrossCellOp::NormalizeClr { layer, .. }
            | CrossCellOp::NormalizeDsb { layer, .. }
            | CrossCellOp::DownsampleCounts { layer, .. }
            | CrossCellOp::Lsi { layer, .. }
            | CrossCellOp::NormalizePearsonResiduals { layer, .. }
            | CrossCellOp::ScoreGenes { layer, .. }
            | CrossCellOp::ScoreGeneSets { layer, .. } => {
                reads.insert(Member::Layer(layer.clone()));
            }
            CrossCellOp::AnnotateCellTypes { layer, params } => {
                reads.insert(Member::Layer(layer.clone()));
                if let Some(clusters) = &params.clusters {
                    reads.insert(Member::CellColumn(clusters.clone()));
                }
            }
            CrossCellOp::Pca {
                layer, features, ..
            } => {
                reads.insert(Member::Layer(layer.clone()));
                if let Some(features) = features {
                    expr_reads(features, input, &mut reads);
                }
            }
            CrossCellOp::RegressOut {
                layer, regressors, ..
            } => {
                reads.insert(Member::Layer(layer.clone()));
                for key in &regressors.keys {
                    reads.insert(Member::CellColumn(key.clone()));
                }
            }
            CrossCellOp::HighlyVariableGenes {
                layer, batch_key, ..
            } => {
                reads.insert(Member::Layer(layer.clone()));
                if let Some(batch_key) = batch_key {
                    reads.insert(Member::CellColumn(batch_key.clone()));
                }
            }
            CrossCellOp::TransferLabels { layer, .. } => {
                reads.insert(Member::Layer(layer.clone()));
            }
            CrossCellOp::VelocityMoments { params } => {
                reads.insert(Member::Layer(params.spliced.clone()));
                reads.insert(Member::Layer(params.unspliced.clone()));
                reads.insert(Member::Graph(params.graph.clone()));
            }
            CrossCellOp::Velocity { params } => {
                reads.insert(Member::Layer(params.spliced.clone()));
                reads.insert(Member::Layer(params.unspliced.clone()));
                if let Some(features) = &params.features {
                    expr_reads(features, input, &mut reads);
                }
            }
            CrossCellOp::RemoveAmbient { layer, params, .. } => {
                reads.insert(Member::Layer(layer.clone()));
                reads.insert(Member::CellColumn(params.clusters.clone()));
            }
            CrossCellOp::Scrublet { layer, params } => {
                reads.insert(Member::Layer(layer.clone()));
                if let Some(batch_key) = &params.batch_key {
                    reads.insert(Member::CellColumn(batch_key.clone()));
                }
            }
        },
        Plan::WithColumns(node) => match node.params().columns() {
            Columns::Cells(columns) => {
                for (_, expr) in columns {
                    expr_reads(expr, input, &mut reads);
                }
            }
            Columns::Features(columns) => {
                for (_, expr) in columns {
                    expr_reads(expr, input, &mut reads);
                }
            }
        },
        Plan::Neighbors(node) => {
            reads.insert(Member::Embedding(node.params().embedding.clone()));
        }
        Plan::WeightedNeighbors(node) => {
            for modality in &node.params().modalities {
                reads.insert(Member::Embedding(modality.embedding.clone()));
            }
        }
        Plan::Cluster(node) => {
            reads.insert(Member::Graph(node.params().graph.clone()));
            if let Some(restrict_to) = &node.params().restrict_to {
                reads.insert(Member::CellColumn(restrict_to.column.clone()));
            }
        }
        Plan::Umap(node) => {
            reads.insert(Member::Graph(node.params().graph.clone()));
        }
        Plan::Diffmap(node) => {
            reads.insert(Member::Graph(node.params().graph.clone()));
        }
        Plan::Dpt(node) => {
            reads.insert(Member::Graph(node.params().graph.clone()));
            reads.insert(Member::Embedding(node.params().embedding.clone()));
        }
        Plan::WithEmbedding(_) | Plan::JoinTable(_) => {}
        Plan::Metacells(node) => {
            reads.insert(Member::Embedding(node.params().embedding.clone()));
        }
        Plan::Tsne(node) => {
            reads.insert(Member::Embedding(node.params().embedding.clone()));
        }
        Plan::HarmonyIntegrate(node) => {
            reads.insert(Member::Embedding(node.params().embedding.clone()));
            reads.insert(Member::CellColumn(node.params().key.clone()));
        }
    }
    reads
}

/// The members a node writes (adds or replaces). A scan writes every member of its
/// store.
pub(crate) fn node_writes(plan: &Plan) -> Members {
    let mut writes = Members::new();
    match plan {
        Plan::Scan(node) => writes = all_members(node.params().schema()),
        Plan::WithDefaultLayer(_)
        | Plan::OnDevice(_)
        | Plan::Filter(_)
        | Plan::SelectFeatures(_)
        | Plan::TakeCells(_)
        | Plan::SampleCells(_)
        | Plan::Sink(_) => {}
        Plan::MapElementwise(node) => {
            writes.insert(Member::Layer(node.params().output_layer().to_owned()));
        }
        Plan::CrossCell(node) => match node.params().op() {
            CrossCellOp::Scale { into, .. }
            | CrossCellOp::Tfidf { into, .. }
            | CrossCellOp::NormalizeClr { into, .. }
            | CrossCellOp::NormalizeDsb { into, .. }
            | CrossCellOp::DownsampleCounts { into, .. }
            | CrossCellOp::NormalizePearsonResiduals { into, .. }
            | CrossCellOp::RegressOut { into, .. } => {
                writes.insert(Member::Layer(into.clone()));
            }
            CrossCellOp::HighlyVariableGenes {
                flavor, batch_key, ..
            } => {
                for column in hvg_columns(*flavor, batch_key.is_some()) {
                    writes.insert(Member::FeatureColumn(column.name));
                }
            }
            CrossCellOp::Pca { into, .. } | CrossCellOp::Lsi { into, .. } => {
                writes.insert(Member::Embedding(into.clone()));
                writes.insert(Member::Embedding(loadings_name(into)));
            }
            CrossCellOp::Scrublet { params, .. } => {
                for column in params.columns() {
                    writes.insert(Member::CellColumn(column.name));
                }
            }
            CrossCellOp::AnnotateCellTypes { params, .. } => {
                for column in params.columns() {
                    writes.insert(Member::CellColumn(column.name));
                }
            }
            CrossCellOp::TransferLabels { params, .. } => {
                for column in params.columns() {
                    writes.insert(Member::CellColumn(column.name));
                }
                writes.insert(Member::Embedding(params.embedding_into.clone()));
            }
            CrossCellOp::VelocityMoments { params } => {
                let layers = params.layers_into().into_iter();
                writes.extend(layers.map(|name| Member::Layer(name.to_owned())));
            }
            CrossCellOp::Velocity { params } => {
                writes.insert(Member::Layer(params.into.clone()));
                writes.extend(velocity_columns(&params.into).map(Member::FeatureColumn));
            }
            CrossCellOp::RemoveAmbient { into, params, .. } => {
                writes.insert(Member::Layer(into.clone()));
                writes.insert(Member::CellColumn(params.contamination_into.clone()));
            }
            CrossCellOp::ScoreGenes { params, .. } => {
                for column in params.columns() {
                    writes.insert(Member::CellColumn(column.name));
                }
            }
            CrossCellOp::ScoreGeneSets { params, .. } => {
                for column in params.columns() {
                    writes.insert(Member::CellColumn(column.name));
                }
            }
        },
        Plan::WithColumns(node) => match node.params().columns() {
            Columns::Cells(columns) => {
                writes.extend(
                    columns
                        .iter()
                        .map(|(name, _)| Member::CellColumn(name.clone())),
                );
            }
            Columns::Features(columns) => {
                writes.extend(
                    columns
                        .iter()
                        .map(|(name, _)| Member::FeatureColumn(name.clone())),
                );
            }
        },
        Plan::Neighbors(node) => {
            let (distances, connectivities) = node.params().graph_names();
            writes.insert(Member::Graph(distances));
            writes.insert(Member::Graph(connectivities));
        }
        Plan::WeightedNeighbors(node) => {
            let params = node.params();
            writes.extend(params.graph_names().map(Member::Graph));
            writes.extend(params.weight_names().into_iter().map(Member::CellColumn));
        }
        Plan::Cluster(node) => {
            writes.insert(Member::CellColumn(node.params().into.clone()));
        }
        Plan::Umap(node) => {
            writes.insert(Member::Embedding(node.params().into.clone()));
        }
        Plan::Diffmap(node) => {
            writes.insert(Member::Embedding(node.params().into.clone()));
        }
        Plan::Dpt(node) => {
            writes.insert(Member::CellColumn(node.params().into.clone()));
        }
        Plan::JoinTable(node) => {
            let join = node.params();
            writes.extend(
                join.columns()
                    .iter()
                    .map(|column| Member::column(join.axis(), column.name.clone())),
            );
        }
        Plan::WithEmbedding(node) => {
            writes.insert(Member::Embedding(node.params().name().to_owned()));
        }
        Plan::Metacells(node) => {
            let into = &node.params().into;
            writes.insert(Member::CellColumn(into.clone()));
            writes.insert(Member::Embedding(centroids_name(into)));
        }
        Plan::Tsne(node) => {
            writes.insert(Member::Embedding(node.params().into.clone()));
        }
        Plan::HarmonyIntegrate(node) => {
            writes.insert(Member::Embedding(node.params().into.clone()));
        }
    }
    writes
}

/// Whether a filter's predicate depends on the features present: it reads one feature's
/// values (an error once a filter on data removed that feature, `CP-E203`) or recomputes
/// a derived column (`.recompute()`, a sum over the features present).
pub(crate) fn reads_features(plan: &Plan) -> bool {
    let Plan::Filter(node) = plan else {
        return false;
    };
    let root = match node.params().predicate() {
        Predicate::Cells(predicate) => predicate.node(),
        Predicate::Features(predicate) => predicate.node(),
    };
    let mut found = false;
    for_each_leaf(root, &mut |source| {
        found |= matches!(
            source,
            Source::Recompute { .. }
                | Source::FeatureValues { .. }
                | Source::Qc { .. }
                | Source::Outlier(_)
        );
    });
    found
}

/// The members the resolved expression `expr` reads, added to `reads`. A recomputed
/// column reads the column (for its lineage) and the layer it is computed from.
fn expr_reads<A: ExprAxis>(expr: &Expr<A>, input: &PlanSchema, reads: &mut Members) {
    for_each_leaf(expr.node(), &mut |source| match source {
        Source::Column { name } => {
            reads.insert(Member::column(A::AXIS, name.clone()));
        }
        Source::FeatureValues {
            layer: Some(layer), ..
        }
        | Source::CellValues {
            layer: Some(layer), ..
        }
        | Source::FeatureQc {
            layer: Some(layer), ..
        } => {
            reads.insert(Member::Layer(layer.clone()));
        }
        Source::Embedding { name, .. } => {
            reads.insert(Member::Embedding(name.clone()));
        }
        // A QC metric reads its layer and, for a feature set, the feature columns of its
        // predicate (task 6.1).
        Source::Qc { layer, metric } => {
            if let Some(layer) = layer {
                reads.insert(Member::Layer(layer.clone()));
            }
            if let Some(features) = metric.features() {
                expr_reads(features, input, reads);
            }
        }
        // An outlier flag reads its group column; its input's leaves are visited too.
        Source::Outlier(outlier) => {
            if let Some(by) = &outlier.by {
                reads.insert(Member::column(Axis::Cells, by.clone()));
            }
        }
        Source::Recompute { name } => {
            reads.insert(Member::column(A::AXIS, name.clone()));
            if let Some(lineage) = input
                .column(A::AXIS, name)
                .and_then(|column| column.lineage.as_ref())
            {
                reads.insert(Member::Layer(lineage.layer.clone()));
            }
        }
        // A resolved expression names its layer and holds no symbol or feature leaf
        // (R6); nothing else to read.
        Source::FeatureValues { layer: None, .. }
        | Source::CellValues { layer: None, .. }
        | Source::FeatureQc { layer: None, .. }
        | Source::Col { .. } => {}
    });
}

/// Calls `visit` on each leaf of the tree under `root`, with a loop (trees are up to
/// 1000 levels deep) that visits a shared subtree once. An outlier leaf (task 6.22) is
/// visited, then the leaves of the expression it judges.
pub(crate) fn for_each_leaf(root: &ExprNode, visit: &mut dyn FnMut(&Source)) {
    let mut seen: HashSet<*const ExprNode> = HashSet::new();
    let mut stack = vec![root];
    while let Some(node) = stack.pop() {
        if !seen.insert(std::ptr::from_ref(node)) {
            continue;
        }
        match node {
            ExprNode::Source(source) => {
                visit(source);
                if let Source::Outlier(outlier) = source {
                    stack.push(outlier.input.node());
                }
            }
            ExprNode::Literal(_) => {}
            ExprNode::Binary { left, right, .. } => {
                stack.push(left);
                stack.push(right);
            }
            ExprNode::Not(input)
            | ExprNode::Str { input, .. }
            | ExprNode::Null { input, .. }
            | ExprNode::Log1p(input)
            | ExprNode::IsIn { input, .. }
            | ExprNode::Replace { input, .. } => {
                stack.push(input);
            }
        }
    }
}
