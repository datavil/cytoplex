//! What a plan built on a `collect()` records (issue #26): the steps before it too, behind
//! a `collect` step.
//!
//! `collect()` writes a plan's output to a temporary store and starts a new plan on it. A
//! sink after it must record a plan that can be replayed once that store is gone, and the
//! steps before and after must stay apart: a sum over cells (`pca`) adds them up per cell
//! block of the store it reads, and a filtered, collected atlas has other blocks than the
//! store it came from.
//!
//! Does: give the plan of a collected atlas ([`Plan::collected`]): the scan of the
//! temporary store, as before, which also remembers the plan that wrote it (the plan only:
//! it does not keep the store alive). [`Plan::recorded`] is what a sink records of such a
//! plan: one plan from the first scan, with a `COLLECT` root in the place of the temporary
//! store. That root is a [`Scan`] of a store not written yet, as an aggregated atlas's is
//! (task 6.19), but with the exact schema and features of the store `collect()` wrote, and
//! it starts a new chain as the live plan does (names read the layer the
//! store records, issue 80; no default layer, the CPU, no features removed). Only a replayed record has such a root: a run writes its store first and
//! rebases the steps above onto it ([`Plan::rebase`]).
//! Does not: run anything (the Python binding stages it, as an aggregate).

use std::sync::Arc;

use cytoplex_core::{AtlasSchema, Axis, ColumnSchema, FeatureIds};
use cytoplex_error::CytoplexError;

use crate::cross_cell::CrossCellOp;
use crate::node::{Input, Node, NodeId, NodeState};
use crate::plan::Plan;
use crate::plan_json::replay_node;
use crate::scan::Scan;

impl Plan {
    /// The `COLLECT` root over this plan: the store a `collect()` of it writes, whose
    /// schema is `schema` and whose features are `feature_ids`.
    ///
    /// # Errors
    /// `CP-E216` if this plan ends in a sink.
    pub(crate) fn collect_root(
        self: &Arc<Self>,
        schema: AtlasSchema,
        feature_ids: FeatureIds,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.check_open("collect")?;
        let schema = self.marked_from_cells(schema);
        let input = self.state();
        let scan = Scan::of_collect(
            input.source.to_string(),
            schema,
            feature_ids,
            Arc::clone(self),
        );
        let state = NodeState {
            id: NodeId(input.id.0 + 1),
            ..NodeState::root(
                scan.shared_source(),
                scan.output_schema(),
                Arc::clone(scan.feature_ids()),
            )
        };
        Ok(Arc::new(Self::Scan(Node::new(Input::none(), scan, state))))
    }

    /// `schema`, the store a `collect()` of this plan writes, with the feature columns this
    /// plan computes from the cells marked `from_cells` (issue #16): a record written
    /// before format 0.3 has no marks.
    fn marked_from_cells(&self, mut schema: AtlasSchema) -> AtlasSchema {
        for column in &mut schema.features.columns {
            column.from_cells |= column.lineage.is_none()
                && self
                    .output_schema()
                    .column(Axis::Features, &column.name)
                    .is_some_and(ColumnSchema::describes_cells);
        }
        schema
    }

    /// The `COLLECT` root over this plan, of the store that `store` scans.
    pub(crate) fn collect_root_of(
        self: &Arc<Self>,
        store: &Scan,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.collect_root(
            AtlasSchema::clone(store.schema()),
            FeatureIds::clone(store.feature_ids()),
        )
    }

    /// The plan of the atlas `collect()` returns: `store`, the scan of the temporary store
    /// this plan's output was written to, remembering this plan ([`Plan::recorded`]). It
    /// runs, explains and writes its plan JSON as `store` does.
    ///
    /// # Errors
    /// `CP-E216` if this plan ends in a sink.
    pub fn collected(self: &Arc<Self>, store: &Arc<Self>) -> Result<Arc<Self>, CytoplexError> {
        let root = self.recorded()?.collect_root_of(store.root())?;
        let scan = store.root().clone().written_by(root);
        let state = NodeState::root(
            scan.shared_source(),
            scan.output_schema(),
            Arc::clone(scan.feature_ids()),
        );
        Ok(Arc::new(Self::Scan(Node::new(Input::none(), scan, state))))
    }

    /// This plan as a sink records it: the steps before a `collect()` in front of those
    /// after it, so nothing in it names the temporary store. Its nodes have the IDs of that
    /// longer plan, all the same number higher than here. A plan with no `collect()` below
    /// it is returned as it is.
    ///
    /// # Errors
    /// None for a plan built by this crate: each step is built again on the same schema.
    pub fn recorded(self: &Arc<Self>) -> Result<Arc<Self>, CytoplexError> {
        let mut steps: Vec<&Self> = self.staged_nodes().collect();
        // Only the lowest scan can be a live collected atlas's; a plan always has one.
        let Some(Self::Scan(scan)) = steps.pop() else {
            return Ok(Arc::clone(self));
        };
        let Some(root) = scan.params().writer() else {
            return Ok(Arc::clone(self));
        };
        let mut plan = Arc::clone(root);
        for step in steps.into_iter().rev() {
            plan = replay_node(step, &plan)?;
        }
        Ok(plan)
    }

    /// The scan whose store or file holds the tissue images of this plan's output, which no step
    /// changes: below every `collect()` that a replayed plan has yet to run.
    pub fn images_scan(&self) -> &Scan {
        let mut scan = self.root();
        while let Some(input) = scan.origin_input() {
            scan = input.root();
        }
        scan
    }

    /// The stores and `.h5ad` files this plan's data come from, which a sink may not write
    /// over (issue #31): the one the whole chain started from, across every `collect()` and
    /// `aggregate()`, and the temporary store of a live collected atlas.
    /// The references of every `transfer_labels` are inputs too (issue #88).
    pub fn inputs(&self) -> impl Iterator<Item = &str> {
        let stages = std::iter::successors(Some(self), |stage| {
            let lowest = stage.staged_nodes().last()?;
            lowest.root().writer().map(|writer| &**writer)
        });
        stages.flat_map(|stage| {
            let sources = stage.staged_nodes().last();
            let sources = sources.map(|lowest| lowest.root().source());
            let references = stage.staged_nodes().filter_map(|node| match node {
                Self::CrossCell(step) => match step.params().op() {
                    CrossCellOp::TransferLabels { params, .. } => {
                        Some(params.reference.path.as_str())
                    }
                    _ => None,
                },
                _ => None,
            });
            sources.into_iter().chain(references)
        })
    }
}
