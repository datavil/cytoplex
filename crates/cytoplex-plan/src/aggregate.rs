//! The `aggregate` step (task 6.19): a new plan whose cells are the groups of a cell
//! column (a `metacells` label, a cluster, a sample), or of the combinations of several
//! (sample x cell type, task 6.20).
//!
//! Does: check the step's arguments ([`Plan::aggregate_by`]: the columns `by`, each a
//! `String`, `Enum` or integer cell column; the layer; `how`, `sum` or `mean`) and build the plan
//! of the aggregated atlas without reading anything: a root ([`Scan`] with an
//! [`Aggregate`] origin, `AGGREGATE` in `explain`) whose schema is the one the
//! aggregation will write. Its cell table holds `cell_id` (the group name), the columns
//! `by` and `n_cells` (the cells summed into the group, [`GROUP_SIZE_COLUMN`]); its one
//! layer, named as the layer summed, holds the sums (`sum`: the layer's dtype; `mean`:
//! `float32`); when `by` is one column and the plan has the cell embedding
//! `<by>_centroids` (what `metacells(into=by)` writes), it is carried over, one row per
//! group. The gene axis and table stay, without the statistics over the cells the groups
//! replace: the stored derived gene columns (those with lineage), as a sink drops the
//! columns whose inputs changed, and the columns a `highly_variable_genes` step of the
//! plan computed (issue #16). The cell count is an upper bound: the input's cells, or fewer when a
//! column of `by` is the label of a `metacells` step below (`n_metacells` labels). Nodes built on it
//! resolve names against that schema (R6) and keep the genes removed below (R9).
//! [`Plan::rebase`] replays the steps above the aggregate onto the store the
//! aggregation wrote, so the run never meets the virtual root; it keeps the node IDs and
//! the plan JSON of the plan as built, which is what a sink records.
//! Does not: run anything. The aggregation itself (the groups in category order, nulls
//! left out, sums in `f64` in cell order per store cell block) is cytoplex-exec's
//! `aggregate_store`, and staging it before a run (the input written to a temporary
//! store, aggregated, the steps above rebased) is the Python binding's.

use std::collections::HashSet;
use std::fmt;
use std::sync::Arc;

use cytoplex_core::{
    AtlasSchema, Axis, CellExpr, ColumnDtype, ColumnSchema, EmbeddingSchema, ExprNode, LayerDtype,
    LayerSchema, Source, TableSchema,
};
use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::cross_cell::{CrossCellOp, hvg_columns};
use crate::estimate::CostEstimate;
use crate::estimate_aggregate::AGGREGATE_BLOCKS_IN_FLIGHT;
use crate::members::{Member, node_writes};
use crate::metacells::centroids_name;
use crate::node::{Input, Node, NodeState};
use crate::optimize::{OptimizeOptions, Output, optimize};
use crate::physical_plan::{PhysicalOptions, PhysicalPlan};
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;
use crate::scan::Scan;
use crate::sink::Sink;

/// The cell column of an aggregated atlas that counts the cells of each group.
pub const GROUP_SIZE_COLUMN: &str = "n_cells";

/// The cell ID column of every store (format.md §5.2).
const CELL_ID: &str = "cell_id";

/// How the values of a group's cells are combined.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AggregateHow {
    /// The sum over the group's cells (scanpy's `func="sum"`), in the layer's dtype.
    Sum,
    /// The sum divided by the group's cells (`func="mean"`), as `float32`.
    Mean,
}

impl AggregateHow {
    /// Every accepted name, for messages.
    pub const NAMES: &'static str = "'sum' or 'mean'";

    /// The name as written to `how=`.
    pub fn name(self) -> &'static str {
        match self {
            Self::Sum => "sum",
            Self::Mean => "mean",
        }
    }

    /// The `how` named `text`, or `CP-E215`.
    ///
    /// # Errors
    /// `CP-E215` for any name but `sum` and `mean`.
    pub fn parse(text: &str) -> Result<Self, CytoplexError> {
        match text {
            "sum" => Ok(Self::Sum),
            "mean" => Ok(Self::Mean),
            _ => Err(Plan::invalid_argument(
                "aggregate",
                "how",
                &format!("'{text}'"),
                "it is not a way aggregate combines a group's cells",
                Self::NAMES,
            )),
        }
    }

    /// The dtype of the aggregated layer, given the layer's.
    pub fn output_dtype(self, layer: LayerDtype) -> LayerDtype {
        match self {
            Self::Sum => layer,
            Self::Mean => LayerDtype::Float32,
        }
    }
}

/// The step an aggregated atlas comes from: the plan whose cells it groups and how.
#[derive(Debug, Clone, PartialEq)]
pub struct Aggregate {
    input: Arc<Plan>,
    by: Vec<String>,
    layer: String,
    how: AggregateHow,
    centroids: Option<String>,
}

impl Aggregate {
    /// The plan whose cells are grouped.
    pub fn input(&self) -> &Arc<Plan> {
        &self.input
    }

    /// The cell columns whose values (or combinations of values) are the groups,
    /// resolved in full (R6), at least one.
    pub fn by(&self) -> &[String] {
        &self.by
    }

    /// The columns `by` for messages: the one name, or the names joined by `", "`.
    pub fn by_name(&self) -> String {
        self.by.join(", ")
    }

    /// The layer combined.
    pub fn layer(&self) -> &str {
        &self.layer
    }

    /// How the group's cells are combined.
    pub fn how(&self) -> AggregateHow {
        self.how
    }

    /// The cell embedding carried over, one row per group (`<by>_centroids`), if the
    /// input has it.
    pub fn centroids(&self) -> Option<&str> {
        self.centroids.as_deref()
    }

    /// What the aggregation reads of its input: the layer, the columns `by`, the
    /// centroids and the gene table columns the aggregated atlas keeps
    /// ([`kept_gene_columns`]).
    pub fn reads(&self) -> Vec<Member> {
        let mut reads = vec![Member::Layer(self.layer.clone())];
        reads.extend(self.by.iter().cloned().map(Member::CellColumn));
        reads.extend(self.centroids.iter().cloned().map(Member::Embedding));
        reads.extend(
            kept_gene_columns(&self.input).map(|column| Member::GeneColumn(column.name.clone())),
        );
        reads
    }

    /// The `explain` parameters: `"by" "layer" how=... (<= n cells x m genes)`.
    pub(crate) fn describe(
        &self,
        formatter: &mut fmt::Formatter<'_>,
        schema: &AtlasSchema,
    ) -> fmt::Result {
        match self.by.as_slice() {
            [one] => write!(formatter, "by={one:?}")?,
            several => write!(formatter, "by={several:?}")?,
        }
        write!(formatter, " {:?} how={}", self.layer, self.how.name())?;
        if let Some(centroids) = &self.centroids {
            write!(formatter, " keeps {centroids:?}")?;
        }
        write!(
            formatter,
            " (<= {} cells x {} genes)",
            schema.n_cells, schema.n_genes
        )
    }
}

impl Plan {
    /// A new plan whose cells are the groups of the cell column `by`: each group's
    /// cells of `layer` (or the chain's layer) combined by `how`, with the cell table
    /// `cell_id` (the group name), `by` and `n_cells`, and the cell embedding
    /// `<by>_centroids` carried over when this plan has it. Nothing is read; the
    /// groups are found when the plan runs.
    ///
    /// # Errors
    /// `CP-E216` if this plan ends in a sink; `CP-E109` and `CP-E211` for the layer as
    /// [`Plan::scale`]; any error of [`Plan::resolve`] for `by` (`CP-E210` with close
    /// matches for an unknown column, `CP-E301` for a stale one); `CP-E215` for a `by`
    /// that is not a `String`, `Enum` or integer column, or is named `n_cells`.
    pub fn aggregate(
        self: &Arc<Self>,
        by: &str,
        layer: Option<&str>,
        how: AggregateHow,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.aggregate_by(&[by], layer, how)
    }

    /// [`Plan::aggregate`] over the combinations of several cell columns (task 6.20),
    /// as scanpy's `sc.get.aggregate(adata, by=[...])`: a group per combination some
    /// cell has, named by its values joined with `_`, the cell table holding each
    /// column of `by`. One column is [`Plan::aggregate`]; the centroids are carried
    /// over only then.
    ///
    /// # Errors
    /// As [`Plan::aggregate`] for each column; `CP-E215` for an empty or repeated `by`.
    pub fn aggregate_by(
        self: &Arc<Self>,
        by: &[&str],
        layer: Option<&str>,
        how: AggregateHow,
    ) -> Result<Arc<Self>, CytoplexError> {
        const METHOD: &str = "aggregate";
        self.check_open(METHOD)?;
        let layer = self.input_layer(METHOD, layer)?;
        if by.is_empty() {
            return Err(Self::invalid_argument(
                METHOD,
                "by",
                "[]",
                "there is no column to group by",
                "a cell column, or a list of distinct cell columns",
            ));
        }
        let mut columns: Vec<String> = Vec::with_capacity(by.len());
        for name in by {
            let column = self.aggregate_column(name)?;
            if columns.contains(&column) {
                return Err(Self::invalid_argument(
                    METHOD,
                    "by",
                    &format!("'{column}'"),
                    "a column is listed twice",
                    "a list of distinct cell columns",
                ));
            }
            columns.push(column);
        }
        let schema = self.output_schema();
        let centroids = match columns.as_slice() {
            [one] => schema
                .embedding(&centroids_name(one))
                .filter(|embedding| embedding.axis == Axis::Cells)
                .cloned(),
            _ => None,
        };
        let atlas = aggregated_schema(self, &columns, &layer, how, centroids.as_ref());
        let mut output =
            PlanSchema::of_store(atlas.clone()).with_axis_changed(Axis::Cells, None, atlas.n_cells);
        if schema.n_genes().is_none() {
            output = output.with_axis_changed(Axis::Genes, None, atlas.n_genes);
        }
        let origin = Aggregate {
            input: Arc::clone(self),
            by: columns,
            layer,
            how,
            centroids: centroids.map(|embedding| embedding.name),
        };
        let state = NodeState::aggregated(self.state(), output, &origin);
        let scan = Scan::of_aggregate(
            self.state().source.to_string(),
            atlas,
            cytoplex_core::GeneIds::clone(&self.state().gene_ids),
            origin,
        );
        Ok(Arc::new(Self::Scan(Node::new(Input::none(), scan, state))))
    }

    /// One column of `aggregate`'s `by`, resolved in full and checked.
    fn aggregate_column(self: &Arc<Self>, by: &str) -> Result<String, CytoplexError> {
        const METHOD: &str = "aggregate";
        let resolved = self.resolve(&CellExpr::column(by))?;
        let by = match resolved.node().as_ref() {
            ExprNode::Source(Source::Column { name }) => name.clone(),
            _ => by.to_owned(),
        };
        let schema = self.output_schema();
        let Some(column) = schema.column(Axis::Cells, &by) else {
            return Err(self.missing_member("cell column", &by));
        };
        if !groups_by(&column.dtype) {
            return Err(Self::invalid_argument(
                METHOD,
                "by",
                &format!("'{by}'"),
                &format!(
                    "it is a {} column, and groups are the values of a string, \
                     categorical or integer column",
                    column.dtype.name()
                ),
                "a String, Enum or integer cell column (cast another with with_cells first)",
            ));
        }
        if by == GROUP_SIZE_COLUMN {
            return Err(Self::invalid_argument(
                METHOD,
                "by",
                &format!("'{by}'"),
                &format!("the aggregated atlas writes its group sizes to '{GROUP_SIZE_COLUMN}'"),
                &format!(
                    "another cell column (rename this one with with_cells first, \
                     such as with_cells(group=cell_column('{by}')))"
                ),
            ));
        }
        Ok(by)
    }

    /// This plan's steps above its root replayed onto `store`, the scan of the store the
    /// root's aggregation (task 6.19) or `collect()` (issue #26) wrote: the scan takes the
    /// root's place, with its ID and default layer, then gets every step above
    /// the root, from the bottom up, through its builder (every check runs again on the
    /// real store). The result runs on `store`, and every node has the ID it has in this
    /// plan, whose JSON it also gives ([`Plan::to_json`]): what a sink records about a
    /// run (the plan, its seeds, devices and timings, a column's lineage) is about the
    /// plan the user built, not the temporary store. A plan whose root is a store's scan
    /// is returned as it is.
    ///
    /// # Errors
    /// Any error a step's builder raises on the written store, such as `CP-E203` for a
    /// gene a data-dependent filter below the aggregate removed.
    pub fn rebase(self: &Arc<Self>, store: &Arc<Self>) -> Result<Arc<Self>, CytoplexError> {
        if self.root().is_stored() {
            return Ok(Arc::clone(self));
        }
        let mut above: Vec<&Arc<Self>> =
            std::iter::successors(Some(self), |node| node.input()).collect();
        // Every plan ends in its root: neither is ever missing.
        let (Some(root), Some(written)) = (above.pop(), store.nodes().last()) else {
            return Ok(Arc::clone(self));
        };
        // A sink records the store a replayed collect really wrote, should the plan below
        // it have been edited since the record was made.
        let stands_for = match self.root().collected() {
            Some(input) => input.collect_root_of(store.root())?,
            None => Arc::clone(root),
        };
        let mut plan = Arc::new(Self::Scan(Node::new(
            Input::none(),
            store.root().clone().standing_for(stands_for),
            NodeState::standing_for(written.state(), root.state()),
        )));
        for node in above.into_iter().rev() {
            plan = crate::plan_json::replay_node(node, &plan)?;
        }
        Ok(plan)
    }

    /// What running this plan would cost (task 6.19), from its schema alone: for a
    /// plan over a store, [`Plan::physical`]'s estimate; for an aggregated atlas, the
    /// run of the aggregate's input (staged the same way, reading what the aggregation
    /// reads), the aggregation ([`Aggregate::estimate`]), then this plan over the
    /// aggregated store, the groups at their upper bound. For a replayed `collect()`, the
    /// run that writes its store, then this plan over it.
    pub fn staged_estimate(self: &Arc<Self>, options: PhysicalOptions) -> CostEstimate {
        let later = self.physical(options).estimate();
        let Some(input) = self.staging_input() else {
            return later;
        };
        let Some(origin) = self.root().aggregated() else {
            let path = "collect.cpx".to_owned();
            // A plan under a COLLECT root never ends in a sink.
            let written = input.sink(Sink::Zarr { path }).unwrap_or(input);
            return written.staged_estimate(options).then(later);
        };
        let first = match Output::members(&input, origin.reads()) {
            Ok(output) if input.root().is_stored() => {
                PhysicalPlan::new(optimize(&[output], OptimizeOptions::ALL), options).estimate()
            }
            // A staged input, or (never for a plan built by `aggregate`) reads it
            // lacks: the whole input, staged.
            _ => input.staged_estimate(options),
        };
        let aggregation = origin.estimate(
            input.schema(),
            self.root().schema().n_cells,
            options.densest_block_percent,
            AGGREGATE_BLOCKS_IN_FLIGHT,
        );
        first.then(aggregation).then(later)
    }

    /// The most groups an aggregated root can have, when the plan knows better than one
    /// per cell of the input: from the categories of the columns it groups by, or a
    /// `metacells`' number. `None` when only a run tells (an integer column, labels a run
    /// computes) and for a plan over a store.
    pub fn known_groups(&self) -> Option<u64> {
        let origin = self.root().aggregated()?;
        let groups = self.root().schema().n_cells;
        (groups < origin.input().schema().n_cells).then_some(groups)
    }

    /// The node below this one, across an aggregate or a replayed `collect()`: its input,
    /// or for such a root the plan it groups or collects. `None` only for a store's scan.
    pub fn staged_input(&self) -> Option<&Arc<Self>> {
        match self {
            Self::Scan(scan) => scan.params().origin_input(),
            _ => self.input(),
        }
    }

    /// Every node from this one down to the store's scan, across those roots (the
    /// logical plan `explain` and the plan JSON show). A rebased plan gives the nodes of
    /// the plan it was made from.
    pub fn staged_nodes(&self) -> impl Iterator<Item = &Self> {
        std::iter::successors(Some(self.as_built()), |node| {
            node.staged_input().map(|input| input.as_built())
        })
    }

    /// This node, or the root it stands for in a plan [`Plan::rebase`] made.
    fn as_built(&self) -> &Self {
        match self {
            Self::Scan(scan) => scan.params().stands_for().map_or(self, |root| &**root),
            _ => self,
        }
    }
}

/// Whether a cell column of `dtype` can hold groups: strings, categories, integers.
fn groups_by(dtype: &ColumnDtype) -> bool {
    matches!(
        dtype,
        ColumnDtype::String
            | ColumnDtype::Enum { .. }
            | ColumnDtype::Int8
            | ColumnDtype::Int16
            | ColumnDtype::Int32
            | ColumnDtype::Int64
            | ColumnDtype::UInt8
            | ColumnDtype::UInt16
            | ColumnDtype::UInt32
            | ColumnDtype::UInt64
    )
}

/// The gene columns an aggregation of `input` keeps: all but the statistics over the
/// cells the groups replace. Those are the stored derived columns (with lineage) and the
/// columns a `highly_variable_genes` step of this plan computed ([`cells_statistics`],
/// issue #16). A column the plan computes with `with_genes` has no lineage and stays, as
/// after a cell filter.
fn kept_gene_columns(input: &Plan) -> impl Iterator<Item = &ColumnSchema> {
    let statistics = cells_statistics(input);
    input
        .schema()
        .genes
        .columns
        .iter()
        .filter(move |column| column.lineage.is_none() && !statistics.contains(&column.name))
}

/// The gene columns of `input` that a `highly_variable_genes` step computed from the
/// cells, and no later step wrote again: walked down the plan, across an aggregate and
/// a live `collect()` (whose plan the atlas remembers). Only the plan tells: a stored
/// column carries no such mark until format 0.3 (`from_cells`), so a plan over a store
/// that already holds the columns keeps them.
fn cells_statistics(input: &Plan) -> HashSet<String> {
    let mut written = HashSet::new();
    let mut statistics = HashSet::new();
    let mut next = Some(input.as_built());
    while let Some(node) = next {
        match node {
            Plan::CrossCell(step) => {
                if let CrossCellOp::HighlyVariableGenes {
                    flavor, batch_key, ..
                } = step.params().op()
                {
                    for column in hvg_columns(*flavor, batch_key.is_some()) {
                        if written.insert(column.name.clone()) {
                            statistics.insert(column.name);
                        }
                    }
                }
            }
            Plan::Scan(_) => {}
            _ => written.extend(
                node_writes(node)
                    .into_iter()
                    .filter_map(|member| match member {
                        Member::GeneColumn(name) => Some(name),
                        _ => None,
                    }),
            ),
        }
        next = match node {
            Plan::Scan(scan) => scan
                .params()
                .writer()
                .map(|root| &**root)
                .or_else(|| node.staged_input().map(|below| &**below)),
            _ => node.input().map(|below| &**below),
        }
        .map(Plan::as_built);
    }
    statistics
}

/// The schema the aggregation of `input` by `by` writes, sizes as upper bounds.
fn aggregated_schema(
    input: &Plan,
    by: &[String],
    layer: &str,
    how: AggregateHow,
    centroids: Option<&EmbeddingSchema>,
) -> AtlasSchema {
    let schema = input.schema();
    // Combinations: at most the cells, and at most the product of each column's bound.
    let n_groups = by
        .iter()
        .map(|column| groups_bound(input, column))
        .fold(1_u64, u64::saturating_mul)
        .min(schema.n_cells);
    let n_genes = schema.n_genes;
    let stored = schema
        .layers
        .iter()
        .find(|stored| stored.name == layer)
        .map_or((LayerDtype::Float32, 0), |stored| {
            (stored.dtype, stored.nnz)
        });
    let nnz = stored.1.min(n_groups.saturating_mul(n_genes));
    let mut cells = vec![ColumnSchema::new(CELL_ID, ColumnDtype::String)];
    for by in by.iter().filter(|by| *by != CELL_ID) {
        let by_dtype = schema
            .cells
            .columns
            .iter()
            .find(|column| column.name == *by)
            .map_or(ColumnDtype::String, |column| column.dtype);
        cells.push(ColumnSchema::new(by, by_dtype));
    }
    cells.push(ColumnSchema::new(GROUP_SIZE_COLUMN, ColumnDtype::Int64));
    AtlasSchema {
        n_cells: n_groups,
        n_genes,
        tiling: schema.tiling,
        cells: TableSchema { columns: cells },
        genes: TableSchema {
            columns: kept_gene_columns(input).cloned().collect(),
        },
        layers: vec![LayerSchema {
            name: layer.to_owned(),
            dtype: how.output_dtype(stored.0),
            nnz,
        }],
        embeddings: centroids
            .map(|embedding| EmbeddingSchema {
                name: embedding.name.clone(),
                axis: Axis::Cells,
                width: embedding.width,
                dtype: embedding.dtype,
            })
            .into_iter()
            .collect(),
        graphs: Vec::new(),
        modalities: Vec::new(),
    }
}

/// The most groups `by` can have: the input's cells, or fewer when its categories are
/// known (a value outside them is never stored) or the nearest step writing `by` is a
/// `metacells` (at most `n_metacells` labels).
fn groups_bound(input: &Plan, by: &str) -> u64 {
    let mut cells = input.schema().n_cells;
    let columns = &input.schema().cells.columns;
    if let Some(ColumnDtype::Enum {
        n_categories: Some(categories),
        ..
    }) = columns
        .iter()
        .find(|column| column.name == by)
        .map(|column| &column.dtype)
    {
        cells = cells.min(*categories);
    }
    let written = Member::CellColumn(by.to_owned());
    for node in input.nodes() {
        if node_writes(node).contains(&written) {
            if let Plan::Metacells(metacells) = node {
                return cells.min(metacells.params().n_metacells);
            }
            break;
        }
    }
    cells
}
