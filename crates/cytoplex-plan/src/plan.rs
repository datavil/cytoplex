//! The logical plan: an immutable chain of nodes, each holding its input by `Arc`.
//!
//! Does: list the logical nodes (task 4.1: one variant each, one file each), build
//! plans by wrapping an existing `Arc<Plan>` in a new node (the input is shared, never
//! copied or changed: R2), walk a plan from a node to its scan, and answer what a
//! node's output schema, default layer and removed features are from the state cached
//! when it was built (so these answers do not walk the chain).
//! Does not: serialize (`plan_json.rs`, 4.3), optimize (`optimize.rs`, 4.4) or execute
//! plans. Build-time validation (4.2) happens in each step's builder as the plan grows:
//! names resolved, kinds checked, arguments and new names checked (`names.rs`), so a
//! built plan is valid.
//!
//! The shape follows Polars' `DslPlan`: one enum variant per node, each node owning its
//! input as `Arc<Plan>`, so building `b` from `a` costs one allocation and leaves `a`
//! untouched and still usable. Like Polars' `IR::schema()`, each node's output schema
//! is computed from its input's and its parameters ([`Transform::output_schema`]), once.
//! Equality, `Debug`, `Display` and `Drop` walk the chain with a loop, not recursion,
//! so a long chain cannot overflow the stack.
//!
//! Adding a node: a file with its parameters, their [`LogicalNode`] and [`Transform`]
//! impls and its builder (`impl Plan`), then one variant here and one arm in each of
//! `parts`, `input_mut` and `same_node`, its `Step` in `plan_json.rs` (written from
//! the parameters, read back through the builder) and its method in
//! `plan_json.schema.json` (8.4; the plan JSON corpus test fails until both match), and
//! what it reads and writes in
//! `members.rs` (the optimizer's rules move and leave out nodes by it, 4.4).

use std::fmt;
use std::sync::Arc;

use cytoplex_core::{Axis, ColExpr, Expr, ExprAxis, LayerSchema, RemovedFeatures, Resolver};
use cytoplex_error::CytoplexError;

use crate::cluster::Cluster;
use crate::cross_cell::CrossCell;
use crate::diffmap::Diffmap;
use crate::dpt::Dpt;
use crate::filter::Filter;
use crate::harmony::HarmonyIntegrate;
use crate::join_table::JoinTable;
use crate::map_elementwise::MapElementwise;
use crate::metacells::Metacells;
use crate::neighbors::Neighbors;
use crate::node::{CellScope, Input, LogicalNode, Node, NodeId, NodeState, Transform};
use crate::on_device::OnDevice;
use crate::plan_schema::PlanSchema;
use crate::sample::SampleCells;
use crate::scan::Scan;
use crate::select_features::SelectFeatures;
use crate::sink::Sink;
use crate::take_cells::TakeCells;
use crate::tsne::Tsne;
use crate::umap::Umap;
use crate::weighted_neighbors::WeightedNeighbors;
use crate::with_columns::WithColumns;
use crate::with_default_layer::WithDefaultLayer;
use crate::with_embedding::WithEmbedding;

/// A logical plan node and, through its input, the plan below it.
///
/// Plans are immutable: methods that extend a plan take `&Arc<Plan>` and return a new
/// `Arc<Plan>` whose input is the old one.
#[derive(Clone)]
pub enum Plan {
    /// Read a store (the root of every plan).
    Scan(Node<Scan>),
    /// Set the default layer of everything downstream.
    WithDefaultLayer(Node<WithDefaultLayer>),
    /// Set the device of the whole plan (`on`).
    OnDevice(Node<OnDevice>),
    /// Keep the cells or the features where a predicate is true.
    Filter(Node<Filter>),
    /// Keep the features named by ID.
    SelectFeatures(Node<SelectFeatures>),
    /// Keep the cells named by ID.
    TakeCells(Node<TakeCells>),
    /// Keep cells drawn at random (`sample`, issue #86).
    SampleCells(Node<SampleCells>),
    /// Map a layer value by value (`normalize_total`, `log1p`).
    MapElementwise(Node<MapElementwise>),
    /// A step over all cells (`scale`, `highly_variable_genes`, `pca`).
    CrossCell(Node<CrossCell>),
    /// Add or replace table columns from expressions.
    WithColumns(Node<WithColumns>),
    /// Add or replace table columns given by value, matched by ID (`join_cells`,
    /// `join_features`, issue #21).
    JoinTable(Node<JoinTable>),
    /// Build the neighbour graphs of an embedding.
    Neighbors(Node<Neighbors>),
    /// Build one neighbour graph of two modalities (issue #62).
    WeightedNeighbors(Node<WeightedNeighbors>),
    /// Cluster cells on a graph.
    Cluster(Node<Cluster>),
    /// Lay out a cell graph (UMAP).
    Umap(Node<Umap>),
    /// Lay out a cell embedding in two or three dimensions with t-SNE (issue #43).
    Tsne(Node<Tsne>),
    /// Compute the diffusion map of a cell graph (issue #41).
    Diffmap(Node<Diffmap>),
    /// Order cells by diffusion pseudotime from a root cell (issue #41).
    Dpt(Node<Dpt>),
    /// Add a cell embedding given by value (`with_embedding`, task 6.11).
    WithEmbedding(Node<WithEmbedding>),
    /// Group cells into metacells by e-means (task 6.16, opt-in).
    Metacells(Node<Metacells>),
    /// Correct a cell embedding for batch effects with Harmony (task 6.21).
    HarmonyIntegrate(Node<HarmonyIntegrate>),
    /// Write the plan (the last node).
    Sink(Node<Sink>),
}

impl Plan {
    /// A plan that scans the store at `source`, whose schema is `schema` and whose
    /// features are `feature_ids`.
    pub fn scan(
        source: impl Into<String>,
        schema: cytoplex_core::AtlasSchema,
        feature_ids: cytoplex_core::FeatureIds,
    ) -> Arc<Self> {
        Self::scan_h5ad(source, schema, feature_ids, None)
    }

    /// [`Plan::scan`] of the `.h5ad` file at `source`, read as `h5ad` says (task 2.10);
    /// `None` for a store.
    pub fn scan_h5ad(
        source: impl Into<String>,
        schema: cytoplex_core::AtlasSchema,
        feature_ids: cytoplex_core::FeatureIds,
        h5ad: Option<cytoplex_core::H5adScan>,
    ) -> Arc<Self> {
        Self::of_scan(Scan::new(source, schema, feature_ids).with_h5ad(h5ad))
    }

    /// [`Plan::scan`] of the version `stamp` of the store at `source`: a run on another is
    /// refused (issue 77).
    pub fn scan_version(
        source: impl Into<String>,
        schema: cytoplex_core::AtlasSchema,
        feature_ids: cytoplex_core::FeatureIds,
        stamp: cytoplex_core::FileStamp,
    ) -> Arc<Self> {
        Self::of_scan(Scan::new(source, schema, feature_ids).with_version(stamp))
    }

    fn of_scan(scan: Scan) -> Arc<Self> {
        let state = NodeState::root(
            scan.shared_source(),
            scan.output_schema(),
            Arc::clone(scan.feature_ids()),
        );
        Arc::new(Self::Scan(Node::new(Input::none(), scan, state)))
    }

    /// This node's declarations and cached state.
    fn parts(&self) -> (&dyn LogicalNode, &NodeState, &Input) {
        fn of<P: LogicalNode>(node: &Node<P>) -> (&dyn LogicalNode, &NodeState, &Input) {
            (node.params(), &node.state, &node.input)
        }
        match self {
            Self::Scan(node) => of(node),
            Self::WithDefaultLayer(node) => of(node),
            Self::OnDevice(node) => of(node),
            Self::Filter(node) => of(node),
            Self::SelectFeatures(node) => of(node),
            Self::TakeCells(node) => of(node),
            Self::SampleCells(node) => of(node),
            Self::MapElementwise(node) => of(node),
            Self::CrossCell(node) => of(node),
            Self::WithColumns(node) => of(node),
            Self::JoinTable(node) => of(node),
            Self::Neighbors(node) => of(node),
            Self::WeightedNeighbors(node) => of(node),
            Self::Cluster(node) => of(node),
            Self::Umap(node) => of(node),
            Self::Tsne(node) => of(node),
            Self::Diffmap(node) => of(node),
            Self::Dpt(node) => of(node),
            Self::WithEmbedding(node) => of(node),
            Self::Metacells(node) => of(node),
            Self::HarmonyIntegrate(node) => of(node),
            Self::Sink(node) => of(node),
        }
    }

    fn input_mut(&mut self) -> &mut Input {
        match self {
            Self::Scan(node) => &mut node.input,
            Self::WithDefaultLayer(node) => &mut node.input,
            Self::OnDevice(node) => &mut node.input,
            Self::Filter(node) => &mut node.input,
            Self::SelectFeatures(node) => &mut node.input,
            Self::TakeCells(node) => &mut node.input,
            Self::SampleCells(node) => &mut node.input,
            Self::MapElementwise(node) => &mut node.input,
            Self::CrossCell(node) => &mut node.input,
            Self::WithColumns(node) => &mut node.input,
            Self::JoinTable(node) => &mut node.input,
            Self::Neighbors(node) => &mut node.input,
            Self::WeightedNeighbors(node) => &mut node.input,
            Self::Cluster(node) => &mut node.input,
            Self::Umap(node) => &mut node.input,
            Self::Tsne(node) => &mut node.input,
            Self::Diffmap(node) => &mut node.input,
            Self::Dpt(node) => &mut node.input,
            Self::WithEmbedding(node) => &mut node.input,
            Self::Metacells(node) => &mut node.input,
            Self::HarmonyIntegrate(node) => &mut node.input,
            Self::Sink(node) => &mut node.input,
        }
    }

    /// Whether the two nodes have equal parameters, ignoring their inputs.
    pub(crate) fn same_node(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Scan(left), Self::Scan(right)) => left.params() == right.params(),
            (Self::WithDefaultLayer(left), Self::WithDefaultLayer(right)) => {
                left.params() == right.params()
            }
            (Self::OnDevice(left), Self::OnDevice(right)) => left.params() == right.params(),
            (Self::Filter(left), Self::Filter(right)) => left.params() == right.params(),
            (Self::SelectFeatures(left), Self::SelectFeatures(right)) => {
                left.params() == right.params()
            }
            (Self::TakeCells(left), Self::TakeCells(right)) => left.params() == right.params(),
            (Self::SampleCells(left), Self::SampleCells(right)) => left.params() == right.params(),
            (Self::MapElementwise(left), Self::MapElementwise(right)) => {
                left.params() == right.params()
            }
            (Self::CrossCell(left), Self::CrossCell(right)) => left.params() == right.params(),
            (Self::WithColumns(left), Self::WithColumns(right)) => left.params() == right.params(),
            (Self::JoinTable(left), Self::JoinTable(right)) => left.params() == right.params(),
            (Self::Neighbors(left), Self::Neighbors(right)) => left.params() == right.params(),
            (Self::WeightedNeighbors(left), Self::WeightedNeighbors(right)) => {
                left.params() == right.params()
            }
            (Self::Cluster(left), Self::Cluster(right)) => left.params() == right.params(),
            (Self::Umap(left), Self::Umap(right)) => left.params() == right.params(),
            (Self::Tsne(left), Self::Tsne(right)) => left.params() == right.params(),
            (Self::Diffmap(left), Self::Diffmap(right)) => left.params() == right.params(),
            (Self::Dpt(left), Self::Dpt(right)) => left.params() == right.params(),
            (Self::WithEmbedding(left), Self::WithEmbedding(right)) => {
                left.params() == right.params()
            }
            (Self::Metacells(left), Self::Metacells(right)) => left.params() == right.params(),
            (Self::HarmonyIntegrate(left), Self::HarmonyIntegrate(right)) => {
                left.params() == right.params()
            }
            (Self::Sink(left), Self::Sink(right)) => left.params() == right.params(),
            _ => false,
        }
    }

    pub(crate) fn state(&self) -> &NodeState {
        self.parts().1
    }

    /// The node's declarations: name, axis changed, per-cell or cross-cell.
    pub fn node(&self) -> &dyn LogicalNode {
        self.parts().0
    }

    /// The node's stable ID: its position from the scan (0).
    pub fn id(&self) -> NodeId {
        self.state().id
    }

    /// The node's name, as `explain` shows it.
    pub fn name(&self) -> &'static str {
        self.node().name()
    }

    /// The axis this node changes, if any.
    pub fn changes_axis(&self) -> Option<Axis> {
        self.node().changes_axis()
    }

    /// Whether this node works per cell or across cells.
    pub fn cell_scope(&self) -> CellScope {
        self.node().cell_scope()
    }

    /// The node's input, or `None` for a scan.
    pub fn input(&self) -> Option<&Arc<Self>> {
        self.parts().2.get()
    }

    /// This node, then its input, and so on down to the scan.
    pub fn nodes(&self) -> PlanNodes<'_> {
        PlanNodes { next: Some(self) }
    }

    /// The plan's output schema: members, columns and sizes (cached, no walk).
    pub fn output_schema(&self) -> &PlanSchema {
        &self.state().schema
    }

    /// The plan's members and columns. Its `n_cells`, `n_features` and `nnz` are upper
    /// bounds; [`Plan::output_schema`] says which are exact.
    pub fn schema(&self) -> &cytoplex_core::AtlasSchema {
        self.output_schema().atlas()
    }

    /// The features that may remain, in order: the store's, or a selection's
    /// ([`Plan::select_features`]). Exactly these when the feature count is known; after a
    /// filter on data, an upper bound.
    pub fn features(&self) -> &[String] {
        self.state().features()
    }

    /// The default layer set nearest to this node ([`Plan::chosen_layer`]), else the one the
    /// scanned store records, as long as no step wrote a layer after the scan.
    pub fn default_layer(&self) -> Option<&str> {
        self.chosen_layer()
            .or(self.state().recorded_layer.as_deref())
    }

    /// The default layer the nearest [`Plan::with_default_layer`] (or aggregate) set, or
    /// `None` if no node sets one. Only this one is read by a QC metric without `layer=`:
    /// sums over a layer the plan merely ended at are refused (`CP-E211`).
    pub fn chosen_layer(&self) -> Option<&str> {
        self.state().default_layer.as_deref()
    }

    /// The layer a feature named without one is read from: [`Plan::chosen_layer`], else
    /// [`Plan::chain_layer`], else the one the scanned store records. What a store of this plan's output records as its default
    /// layer and an `.h5ad` holds as `X` (issue 80).
    pub fn layer_in_use(&self) -> Option<&str> {
        self.chosen_layer().or(self.unchosen_layer())
    }

    /// The layer names read when no step sets a default one: [`Plan::chain_layer`], else the
    /// one the scanned store records (issue 80).
    fn unchosen_layer(&self) -> Option<&str> {
        self.chain_layer()
            .or(self.state().recorded_layer.as_deref())
    }

    /// The scan at the root of the plan (walks the chain).
    pub fn root(&self) -> &Scan {
        let mut node = self;
        loop {
            if let Self::Scan(scan) = node {
                return scan.params();
            }
            match node.input() {
                Some(input) => node = input,
                // Only a plan being dropped has no input; it is never reachable.
                None => unreachable!("plan node without input"),
            }
        }
    }

    /// The first node from the scan that changes the feature axis, as messages name it
    /// (`filter_features`, `select_features`), or `None` if no node does. Stored derived
    /// cell columns read after it are stale (`CP-E301`, task 3.8).
    pub fn feature_axis_changed_by(&self) -> Option<&'static str> {
        self.state().feature_axis_changed_by
    }

    /// The first node from the scan that changes the cell axis (`filter_cells`,
    /// `take_cells`), or `None`. Stored derived feature columns read after it are stale.
    pub fn cell_axis_changed_by(&self) -> Option<&'static str> {
        self.state().cell_axis_changed_by
    }

    /// The features removed by nodes of this plan, each with the first node that removed
    /// it, as known when the plan is built (R9): those a [`Plan::select_features`] left
    /// out. A filter on data removes features known only when the plan runs.
    pub fn removed_features(&self) -> &RemovedFeatures {
        &self.state().removed_features
    }

    /// `expr` with every name resolved against this plan (R6): its schema, its store's
    /// feature IDs as read when the plan was built, and its default layer. The result
    /// names everything in full (`col('CD3E')` becomes
    /// `col('CD3E', layer='log1p')`), so it means the same thing whatever is
    /// added to the store or the plan later. See [`Resolver::resolve`].
    ///
    /// A feature removed upstream ([`Plan::removed_features`]) is refused with `CP-E203`. A
    /// stored derived column (lineage in `schema.json`) is refused with `CP-E301`,
    /// unless it is `.recompute()`d, when read after a node that changed the other
    /// axis ([`Plan::feature_axis_changed_by`], [`Plan::cell_axis_changed_by`]) or wrote
    /// its lineage layer again.
    ///
    /// # Errors
    /// `CP-E201`, `CP-E203`, `CP-E204`, `CP-E205`, `CP-E210`, `CP-E211`, `CP-E109`,
    /// `CP-E301` or `CP-E302`, as [`Resolver::resolve`] lists them.
    pub fn resolve<A: ExprAxis>(&self, expr: &Expr<A>) -> Result<Expr<A>, CytoplexError> {
        self.resolver().resolve(expr)
    }

    /// The axis `expr`, an expression of `col(...)` names only, runs over in this plan: the
    /// one on which its names mean something. `operation` is the method it is given to, for
    /// messages. See [`Resolver::infer_axis`].
    ///
    /// # Errors
    /// `CP-E222`, `CP-E202`, `CP-E210` or `CP-E109`, as [`Resolver::infer_axis`] lists them.
    pub fn infer_axis(&self, operation: &str, expr: &ColExpr) -> Result<Axis, CytoplexError> {
        self.resolver().infer_axis(operation, expr)
    }

    /// The resolver of this plan's names (see [`Plan::resolve`]).
    pub(crate) fn resolver(&self) -> Resolver<'_> {
        let state = self.state();
        let mut resolver = Resolver::new(
            state.schema.atlas(),
            &state.feature_ids,
            state.default_layer.as_deref(),
            &state.source,
        )
        .with_multimodal_store(self.multimodal_store())
        .with_removed_features(&state.removed_features)
        .with_rewritten_layers(&state.rewritten_layers)
        .with_chain_layer(self.unchosen_layer());
        if let Some(changed_by) = state.feature_axis_changed_by {
            resolver = resolver.with_feature_axis_changed_by(changed_by);
        }
        if let Some(changed_by) = state.cell_axis_changed_by {
            resolver = resolver.with_cell_axis_changed_by(changed_by);
        }
        resolver
    }

    /// The new plan of node `params` over this one, wrapped by `wrap` (the variant).
    /// The caller has checked the parameters.
    pub(crate) fn extend<P: Transform>(
        self: &Arc<Self>,
        params: P,
        wrap: fn(Node<P>) -> Self,
    ) -> Arc<Self> {
        let state = NodeState::child(self.state(), &params);
        Arc::new(wrap(Node::new(Input::new(Arc::clone(self)), params, state)))
    }

    /// `CP-E216` if this plan ends in a sink, so `method` cannot extend it.
    pub(crate) fn check_open(&self, method: &str) -> Result<(), CytoplexError> {
        match self {
            Self::Sink(sink) => Err(CytoplexError::PlanEnded {
                method: method.to_owned(),
                sink: sink.params().method().to_owned(),
            }),
            _ => Ok(()),
        }
    }

    /// `CP-E109` for a member of kind `kind` named `name` that the plan does not have,
    /// with the plan's members of that kind closest to `name` (task 8.2).
    pub(crate) fn missing_member(&self, kind: &str, name: &str) -> CytoplexError {
        let schema = self.schema();
        let on_axis = |member_axis: Axis| match kind.split_once(' ') {
            Some(("cell", _)) => member_axis == Axis::Cells,
            Some(("feature", _)) => member_axis == Axis::Features,
            _ => true,
        };
        let names: Vec<&str> = match kind {
            "layer" => schema
                .layers
                .iter()
                .map(|member| member.name.as_str())
                .collect(),
            "embedding" | "cell embedding" | "feature embedding" => (schema.embeddings.iter())
                .filter(|member| on_axis(member.axis))
                .map(|member| member.name.as_str())
                .collect(),
            "graph" | "cell graph" | "feature graph" => (schema.graphs.iter())
                .filter(|member| on_axis(member.axis))
                .map(|member| member.name.as_str())
                .collect(),
            "cell column" => schema
                .cells
                .columns
                .iter()
                .map(|column| column.name.as_str())
                .collect(),
            "feature column" => schema
                .features
                .columns
                .iter()
                .map(|column| column.name.as_str())
                .collect(),
            _ => Vec::new(),
        };
        CytoplexError::MissingMember {
            kind: kind.to_owned(),
            name: name.to_owned(),
            store: self.state().source.to_string(),
            suggestions: cytoplex_core::suggest(name, names).into(),
        }
    }

    /// The layer `name` of the plan, or `CP-E109`; `CP-E131` for the joint level of a store
    /// with modalities.
    pub(crate) fn layer_named(&self, name: &str) -> Result<&LayerSchema, CytoplexError> {
        self.check_one_matrix()?;
        self.output_schema()
            .layer(name)
            .ok_or_else(|| self.missing_member("layer", name))
    }

    /// The layer a matrix step `method` reads: `layer`, checked (`CP-E109`), or, for
    /// `None`, [`Plan::chain_layer`] (the layer the latest step wrote, or the default
    /// layer) written in full (R6, task 7.10; `CP-E211` without one).
    ///
    /// # Errors
    /// `CP-E109` for a `layer` not in the plan; `CP-E211` for `None` when no step
    /// wrote a layer and the plan has no default layer; `CP-E131` for the joint level of a
    /// store with modalities.
    pub fn input_layer(&self, method: &str, layer: Option<&str>) -> Result<String, CytoplexError> {
        self.check_one_matrix()?;
        match layer {
            Some(layer) => Ok(self.layer_named(layer)?.name.clone()),
            None => {
                self.chain_layer()
                    .map(str::to_owned)
                    .ok_or_else(|| CytoplexError::NoDefaultLayer {
                        expression: format!("{method}(layer=None)"),
                        layers: self
                            .schema()
                            .layers
                            .iter()
                            .map(|layer| layer.name.clone())
                            .collect(),
                    })
            }
        }
    }

    /// `CP-E215` for argument `parameter` of `method`.
    pub(crate) fn invalid_argument(
        method: &str,
        parameter: &str,
        value: &str,
        problem: &str,
        accepted: &str,
    ) -> CytoplexError {
        CytoplexError::InvalidArgument {
            function: method.to_owned(),
            parameter: parameter.to_owned(),
            value: value.to_owned(),
            problem: problem.to_owned(),
            accepted: accepted.to_owned(),
        }
    }

    /// `CP-E215` unless `value` is positive and finite.
    pub(crate) fn check_positive(
        method: &str,
        parameter: &str,
        value: f64,
    ) -> Result<(), CytoplexError> {
        if value.is_finite() && value > 0.0 {
            return Ok(());
        }
        Err(Self::invalid_argument(
            method,
            parameter,
            &value.to_string(),
            "it is not a positive finite number",
            "a positive finite float",
        ))
    }

    /// `CP-E215` if the name `value` of `parameter` is empty.
    pub(crate) fn check_name(
        method: &str,
        parameter: &str,
        value: &str,
    ) -> Result<(), CytoplexError> {
        if !value.is_empty() {
            return Ok(());
        }
        Err(Self::invalid_argument(
            method,
            parameter,
            "''",
            "names are never empty",
            "a non-empty name",
        ))
    }
}

/// Plans are equal when their chains have equal nodes, in the same order.
impl PartialEq for Plan {
    fn eq(&self, other: &Self) -> bool {
        let mut left = self.nodes();
        let mut right = other.nodes();
        loop {
            match (left.next(), right.next()) {
                (None, None) => return true,
                (Some(left_node), Some(right_node)) => {
                    if std::ptr::eq(left_node, right_node) {
                        return true;
                    }
                    if !left_node.same_node(right_node) {
                        return false;
                    }
                }
                _ => return false,
            }
        }
    }
}

/// One line per node, from this node down to the scan: its name and parameters.
impl fmt::Display for Plan {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (position, node) in self.staged_nodes().enumerate() {
            if position > 0 {
                formatter.write_str("\n")?;
            }
            let node = node.node();
            write!(formatter, "{} ", node.name())?;
            node.describe(formatter)?;
        }
        Ok(())
    }
}

impl fmt::Debug for Plan {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(formatter, "Plan(\n{self}\n)")
    }
}

/// Drop the chain with a loop: a recursive drop of a long chain overflows the stack.
impl Drop for Plan {
    fn drop(&mut self) {
        let mut next = self.input_mut().take();
        while let Some(input) = next {
            // Shared inputs stay alive for their other owners; stop there. `into_inner`
            // (not `try_unwrap`) hands the node to exactly one of two threads dropping a
            // shared tail at once, so neither falls back to a recursive drop.
            next = Arc::into_inner(input).and_then(|mut plan| plan.input_mut().take());
        }
    }
}

/// Iterator over a plan's nodes, from a node down to its scan.
#[derive(Debug, Clone)]
pub struct PlanNodes<'a> {
    next: Option<&'a Plan>,
}

impl<'a> Iterator for PlanNodes<'a> {
    type Item = &'a Plan;

    fn next(&mut self) -> Option<&'a Plan> {
        let node = self.next?;
        self.next = node.input().map(|input| &**input);
        Some(node)
    }
}
