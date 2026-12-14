//! The root node of every plan: a store (or an `.h5ad` file read in its place, task
//! 2.10), its schema and its gene IDs.
//!
//! Does: hold the store location, and the `AtlasSchema` and gene IDs read from it when
//! the plan was built (R6: the plan resolves names against this one fixed snapshot,
//! whatever happens to the store later). Its output schema is the store's, every size
//! exact. Changes no axis; per-cell (it streams the store's blocks).
//! An aggregated atlas (task 6.19) is rooted on a scan with an [`Aggregate`] origin:
//! a store not written yet, whose schema is the one the aggregation will write (cell
//! count and `nnz` as upper bounds); `explain` names it `AGGREGATE`. A run writes that
//! store first and replays the steps above onto it ([`crate::Plan::rebase`]); the scan of
//! that store remembers the root it stands for, so the plan JSON shows the plan as built.
//! Does not: open or read the store; the caller passes the schema and gene IDs in.

use std::fmt;
use std::sync::Arc;

use cytoplex_core::{AtlasSchema, Axis, GeneIds, H5adScan};

use crate::aggregate::Aggregate;
use crate::node::{CellScope, LogicalNode};
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;

/// Reads a store: the root of every plan.
#[derive(Debug, Clone, PartialEq)]
pub struct Scan {
    source: Arc<str>,
    schema: Arc<AtlasSchema>,
    gene_ids: Arc<GeneIds>,
    /// How an `.h5ad` file is read in a store's place (task 2.10); `None` for a store.
    h5ad: Option<H5adScan>,
    /// The aggregation that writes the store, for an aggregated atlas (task 6.19).
    origin: Option<Arc<Aggregate>>,
    /// The aggregated root this scan of the written store replaces for a run.
    stands_for: Option<Arc<Plan>>,
}

impl Scan {
    /// A scan of the store at `source` whose `schema.json` is `schema` and whose
    /// `genes.parquet` holds `gene_ids`.
    pub fn new(source: impl Into<String>, schema: AtlasSchema, gene_ids: GeneIds) -> Self {
        Self {
            source: Arc::from(source.into()),
            schema: Arc::new(schema),
            gene_ids: Arc::new(gene_ids),
            h5ad: None,
            origin: None,
            stands_for: None,
        }
    }

    /// This scan reading the `.h5ad` file at its source as `h5ad` says.
    #[must_use]
    pub(crate) fn with_h5ad(mut self, h5ad: Option<H5adScan>) -> Self {
        self.h5ad = h5ad;
        self
    }

    /// The root of an aggregated atlas (task 6.19): the store `origin` will write,
    /// whose schema is `schema` (sizes as upper bounds) and whose genes are `gene_ids`.
    pub(crate) fn of_aggregate(
        source: impl Into<String>,
        schema: AtlasSchema,
        gene_ids: GeneIds,
        origin: Aggregate,
    ) -> Self {
        Self {
            origin: Some(Arc::new(origin)),
            ..Self::new(source, schema, gene_ids)
        }
    }

    /// This scan of the store `root`'s aggregation wrote, in the place of `root`.
    #[must_use]
    pub(crate) fn standing_for(mut self, root: Arc<Plan>) -> Self {
        self.stands_for = Some(root);
        self
    }

    /// The aggregated root this scan replaces for a run ([`Plan::rebase`]), or `None`.
    pub(crate) fn stands_for(&self) -> Option<&Arc<Plan>> {
        self.stands_for.as_ref()
    }

    /// The aggregation this root comes from, or `None` for a store's scan.
    pub fn aggregated(&self) -> Option<&Aggregate> {
        self.origin.as_deref()
    }

    /// The store location as given to the scan.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// How the `.h5ad` file at the source is read (task 2.10), or `None` for a store.
    pub fn h5ad(&self) -> Option<&H5adScan> {
        self.h5ad.as_ref()
    }

    /// The store's schema, as read when the plan was built.
    pub fn schema(&self) -> &Arc<AtlasSchema> {
        &self.schema
    }

    /// The store's gene IDs, as read when the plan was built.
    pub fn gene_ids(&self) -> &Arc<GeneIds> {
        &self.gene_ids
    }

    /// The scan's output schema: the store's, with every size exact (the schema of
    /// a store's scan; an aggregated root's is built by `Plan::aggregate`).
    pub fn output_schema(&self) -> PlanSchema {
        PlanSchema::of_store(AtlasSchema::clone(&self.schema))
    }

    pub(crate) fn shared_source(&self) -> Arc<str> {
        Arc::clone(&self.source)
    }
}

impl LogicalNode for Scan {
    fn name(&self) -> &'static str {
        if self.origin.is_some() {
            "AGGREGATE"
        } else {
            "SCAN"
        }
    }

    fn method(&self) -> &'static str {
        if self.origin.is_some() {
            "aggregate"
        } else {
            "scan"
        }
    }

    fn changes_axis(&self) -> Option<Axis> {
        self.origin.as_ref().map(|_| Axis::Cells)
    }

    fn cell_scope(&self) -> CellScope {
        CellScope::PerCell
    }

    fn describe(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        if let Some(origin) = &self.origin {
            return origin.describe(formatter, &self.schema);
        }
        write!(
            formatter,
            "{:?} ({} cells x {} genes)",
            self.source(),
            self.schema.n_cells,
            self.schema.n_genes
        )
    }
}
