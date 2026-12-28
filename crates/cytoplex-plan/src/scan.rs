//! The root node of every plan: a store (or an `.h5ad` file read in its place, task
//! 2.10), its schema and its feature IDs.
//!
//! Does: hold the store location, and the `AtlasSchema` and feature IDs read from it when
//! the plan was built (R6: the plan resolves names against this one fixed snapshot,
//! whatever happens to the store later), and which
//! version of the store that was, in memory only (issue 77). Its output schema is the store's, every size
//! exact. Changes no axis; per-cell (it streams the store's blocks).
//! An aggregated atlas (task 6.19) is rooted on a scan with an [`Aggregate`] origin:
//! a store not written yet, whose schema is the one the aggregation will write (cell
//! count and `nnz` as upper bounds); `explain` names it `AGGREGATE`. A run writes that
//! store first and replays the steps above onto it ([`crate::Plan::rebase`]); the scan of
//! that store remembers the root it stands for, so the plan JSON shows the plan as built.
//! A replayed `collect()` (issue #26, `collect.rs`) is such a root too, named `COLLECT`,
//! with the exact schema of the store it writes.
//! Does not: open or read the store; the caller passes the schema and feature IDs in.

use std::fmt;
use std::sync::{Arc, OnceLock};

use cytoplex_core::{AtlasSchema, Axis, FeatureIds, FileStamp, H5adScan};

use crate::aggregate::Aggregate;
use crate::node::{CellScope, LogicalNode};
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;

/// Reads a store: the root of every plan.
#[derive(Debug, Clone, PartialEq)]
pub struct Scan {
    source: Arc<str>,
    schema: Arc<AtlasSchema>,
    feature_ids: Arc<FeatureIds>,
    /// How an `.h5ad` file is read in a store's place (task 2.10); `None` for a store.
    h5ad: Option<H5adScan>,
    /// Which store is scanned.
    version: StoreVersion,
    /// What writes the store, when a run has to write it first.
    origin: Option<Origin>,
    /// The root with an origin that this scan of the written store replaces for a run.
    stands_for: Option<Arc<Plan>>,
    /// The `COLLECT` root of the plan that wrote this temporary store, for a live
    /// collected atlas (issue #26).
    writer: Option<Arc<Plan>>,
}

/// What writes the store of a root that no run has written yet.
#[derive(Debug, Clone, PartialEq)]
enum Origin {
    /// An aggregation (task 6.19).
    Aggregate(Arc<Aggregate>),
    /// A `collect()` of this plan (issue #26).
    Collect(Arc<Plan>),
}

/// Which store a scan reads: its stamp when it was scanned, or else when it was first read
/// (issue 77). It is not part of the plan: equal plans may differ in it, and the plan's JSON
/// leaves it out, so a saved plan runs on a copy of its store.
#[derive(Debug, Clone, Default)]
pub(crate) struct StoreVersion(Arc<OnceLock<FileStamp>>);

impl StoreVersion {
    /// The version set, or else what `now` gives the first time it is asked.
    pub(crate) fn get_or(&self, now: impl FnOnce() -> Option<FileStamp>) -> Option<FileStamp> {
        if self.0.get().is_none()
            && let Some(stamp) = now()
        {
            // Another thread may have been first: its stamp is then this one's.
            let _ = self.0.set(stamp);
        }
        self.0.get().copied()
    }
}

impl PartialEq for StoreVersion {
    fn eq(&self, _: &Self) -> bool {
        true
    }
}

impl Scan {
    /// A scan of the store at `source` whose `schema.json` is `schema` and whose
    /// `features.parquet` holds `feature_ids`.
    pub fn new(source: impl Into<String>, schema: AtlasSchema, feature_ids: FeatureIds) -> Self {
        Self {
            source: Arc::from(source.into()),
            schema: Arc::new(schema),
            feature_ids: Arc::new(feature_ids),
            h5ad: None,
            version: StoreVersion::default(),
            origin: None,
            stands_for: None,
            writer: None,
        }
    }

    /// This scan reading the `.h5ad` file at its source as `h5ad` says.
    #[must_use]
    pub(crate) fn with_h5ad(mut self, h5ad: Option<H5adScan>) -> Self {
        self.h5ad = h5ad;
        self
    }

    /// This scan of the version `stamp` of its store.
    #[must_use]
    pub(crate) fn with_version(self, stamp: FileStamp) -> Self {
        self.version(|| Some(stamp));
        self
    }

    /// The root of an aggregated atlas (task 6.19): the store `origin` will write,
    /// whose schema is `schema` (sizes as upper bounds) and whose features are
    /// `feature_ids`.
    pub(crate) fn of_aggregate(
        source: impl Into<String>,
        schema: AtlasSchema,
        feature_ids: FeatureIds,
        origin: Aggregate,
    ) -> Self {
        Self {
            origin: Some(Origin::Aggregate(Arc::new(origin))),
            ..Self::new(source, schema, feature_ids)
        }
    }

    /// The root of a replayed `collect()` of `input` (issue #26): the store it writes,
    /// whose schema is `schema` and whose features are `feature_ids`.
    pub(crate) fn of_collect(
        source: impl Into<String>,
        schema: AtlasSchema,
        feature_ids: FeatureIds,
        input: Arc<Plan>,
    ) -> Self {
        Self {
            origin: Some(Origin::Collect(input)),
            ..Self::new(source, schema, feature_ids)
        }
    }

    /// This scan of the temporary store that the plan below the `COLLECT` root `root`
    /// wrote.
    #[must_use]
    pub(crate) fn written_by(mut self, root: Arc<Plan>) -> Self {
        self.writer = Some(root);
        self
    }

    /// The `COLLECT` root of the plan that wrote this store, for a live collected atlas.
    pub(crate) fn writer(&self) -> Option<&Arc<Plan>> {
        self.writer.as_ref()
    }

    /// This scan of the store that `root`'s origin wrote, in the place of `root`.
    #[must_use]
    pub(crate) fn standing_for(mut self, root: Arc<Plan>) -> Self {
        self.stands_for = Some(root);
        self
    }

    /// The root this scan replaces for a run ([`Plan::rebase`]), or `None`.
    pub(crate) fn stands_for(&self) -> Option<&Arc<Plan>> {
        self.stands_for.as_ref()
    }

    /// The aggregation this root comes from, or `None` for a store's scan.
    pub fn aggregated(&self) -> Option<&Aggregate> {
        match &self.origin {
            Some(Origin::Aggregate(aggregate)) => Some(aggregate),
            Some(Origin::Collect(_)) | None => None,
        }
    }

    /// The plan a replayed `collect()` writes to this root's store (issue #26), or `None`
    /// for any other root.
    pub fn collected(&self) -> Option<&Arc<Plan>> {
        match &self.origin {
            Some(Origin::Collect(input)) => Some(input),
            Some(Origin::Aggregate(_)) | None => None,
        }
    }

    /// Whether the store exists and a run reads it as it is. `false` for an aggregated
    /// atlas and a replayed `collect()`, whose store a run writes first.
    pub fn is_stored(&self) -> bool {
        self.origin.is_none()
    }

    /// The plan whose output this root's origin takes, or `None` for a store's scan.
    pub(crate) fn origin_input(&self) -> Option<&Arc<Plan>> {
        self.origin.as_ref().map(|origin| match origin {
            Origin::Aggregate(aggregate) => aggregate.input(),
            Origin::Collect(input) => input,
        })
    }

    /// The store location as given to the scan.
    pub fn source(&self) -> &str {
        &self.source
    }

    /// How the `.h5ad` file at the source is read (task 2.10), or `None` for a store.
    pub fn h5ad(&self) -> Option<&H5adScan> {
        self.h5ad.as_ref()
    }

    /// The version of the store this scan reads: the one it was built with, or for a plan
    /// that says none (from its JSON) what `now` gives the first time it is asked.
    pub fn version(&self, now: impl FnOnce() -> Option<FileStamp>) -> Option<FileStamp> {
        self.version.get_or(now)
    }

    /// The store's schema, as read when the plan was built.
    pub fn schema(&self) -> &Arc<AtlasSchema> {
        &self.schema
    }

    /// The store's feature IDs, as read when the plan was built.
    pub fn feature_ids(&self) -> &Arc<FeatureIds> {
        &self.feature_ids
    }

    /// The scan's output schema: the store's, with every size exact (the schema of
    /// a store's scan; an aggregated root's is built by `Plan::aggregate`). After a
    /// `collect()` on the joint level of a store with modalities it still lists them, which
    /// the store `collect()` wrote does not (issue #54), also for the scan that takes the place
    /// of a replayed one's root in a run (issue #56).
    pub fn output_schema(&self) -> PlanSchema {
        let mut schema = AtlasSchema::clone(&self.schema);
        let before = self.collected().or(self.writer()).or(self.stands_for());
        if let Some(before) = before {
            schema.modalities.clone_from(&before.schema().modalities);
        }
        PlanSchema::of_store(schema)
    }

    pub(crate) fn shared_source(&self) -> Arc<str> {
        Arc::clone(&self.source)
    }
}

impl LogicalNode for Scan {
    fn name(&self) -> &'static str {
        match self.origin {
            Some(Origin::Aggregate(_)) => "AGGREGATE",
            Some(Origin::Collect(_)) => "COLLECT",
            None => "SCAN",
        }
    }

    fn method(&self) -> &'static str {
        match self.origin {
            Some(Origin::Aggregate(_)) => "aggregate",
            Some(Origin::Collect(_)) => "collect",
            None => "scan",
        }
    }

    fn changes_axis(&self) -> Option<Axis> {
        self.aggregated().map(|_| Axis::Cells)
    }

    fn cell_scope(&self) -> CellScope {
        CellScope::PerCell
    }

    fn describe(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match &self.origin {
            Some(Origin::Aggregate(aggregate)) => {
                return aggregate.describe(formatter, &self.schema);
            }
            Some(Origin::Collect(_)) => {}
            None => write!(formatter, "{:?} ", self.source())?,
        }
        write!(
            formatter,
            "({} cells x {} features",
            self.schema.n_cells, self.schema.n_features
        )?;
        if !self.schema.modalities.is_empty() {
            let names = self.schema.modality_names().join(", ");
            write!(formatter, ", modalities {names}")?;
        }
        formatter.write_str(")")
    }
}
