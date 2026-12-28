//! Plans on the joint level of a store with several modalities (format.md §2.2, issue #54).
//!
//! Such a plan has the store's joint cells, embeddings and graphs, no features and no layers,
//! and lists the modalities in its schema, also after a `collect()`: the temporary store that
//! writes has none of them.
//!
//! Does: refuse what needs a matrix ([`Plan::check_one_matrix`]) and what would write the
//! plan without its modalities ([`Plan::check_no_modalities`]), and find the store they are in:
//! for `sink_zarr`, which copies them ([`Plan::kept_modalities`], issue 56), for `sink_h5mu`,
//! which exports them ([`Plan::check_h5mu`], issue 59), and for taking one
//! ([`Plan::modality_scan`]).
//! Does not: open or copy a modality. It is a store of its own, so the caller scans it as one.

use cytoplex_core::Axis;
use cytoplex_error::CytoplexError;

use crate::plan::Plan;
use crate::scan::Scan;

impl Plan {
    /// The store whose modalities this plan's schema lists: the one scanned, also after a
    /// `collect()`.
    pub(crate) fn multimodal_store(&self) -> &str {
        if self.schema().modalities.is_empty() {
            // Every step asks, and the way to the root is as long as the chain.
            return &self.state().source;
        }
        self.cells_scan().0.source()
    }

    /// The scan of the store whose modalities this plan's schema lists, across every
    /// `collect()`, and the first step from it on that changed the cells; `None` for a plan
    /// without modalities. The temporary store of a `collect()` has none of them, so they are
    /// read from the store that has (issue 56).
    pub fn joint_scan(&self) -> Option<(&Scan, Option<&'static str>)> {
        if self.schema().modalities.is_empty() {
            return None;
        }
        let (scan, changed) = self.cells_scan();
        Some((scan, changed.first().copied()))
    }

    /// The scan that this plan's cells come from, across every `collect()` and `aggregate()`,
    /// and the steps after it that changed the cells, in the order they run.
    pub fn cells_scan(&self) -> (&Scan, Vec<&'static str>) {
        let mut changed = Vec::new();
        let mut stage = self;
        loop {
            let mut lowest = stage;
            for node in stage.staged_nodes() {
                if node.node().changes_axis() == Some(Axis::Cells) {
                    changed.push(node.node().method());
                }
                lowest = node;
            }
            match lowest.root().writer() {
                Some(writer) => stage = writer,
                None => {
                    changed.reverse();
                    return (lowest.root(), changed);
                }
            }
        }
    }

    /// The store whose modalities `sink_zarr` (which copies them) or `sink_h5mu` writes along
    /// with this plan: its scan, or `None` for a plan without modalities.
    ///
    /// # Errors
    /// `CP-E134` if a step changed the cells, which the modalities would not follow.
    pub fn kept_modalities(&self) -> Result<Option<&Scan>, CytoplexError> {
        let Some((scan, changed)) = self.joint_scan() else {
            return Ok(None);
        };
        let Some(step) = changed else {
            return Ok(Some(scan));
        };
        let modalities = self.schema().modality_names();
        Err(CytoplexError::ModalitiesKeepCells {
            store: scan.source().to_owned(),
            step: step.to_owned(),
            modality: modalities.first().cloned().unwrap_or_default(),
            modalities,
        })
    }

    /// The store whose modalities `sink_h5mu` writes to `path` with this plan's joint level.
    ///
    /// # Errors
    /// `CP-E135` for a plan without modalities, `CP-E134` if a step changed the cells;
    /// `CP-E215` for an empty path, `CP-E216` if this plan ends in a sink.
    pub fn check_h5mu(&self, path: &str) -> Result<&Scan, CytoplexError> {
        const METHOD: &str = "sink_h5mu";
        self.check_open(METHOD)?;
        Self::check_name(METHOD, "path", path)?;
        self.kept_modalities()?
            .ok_or_else(|| CytoplexError::NoModalities {
                method: METHOD.to_owned(),
                store: self.multimodal_store().to_owned(),
            })
    }

    /// Check that this plan has a matrix, for a step or read that needs features or a layer.
    ///
    /// # Errors
    /// `CP-E131` listing the modalities on the joint level of a store that has some.
    pub fn check_one_matrix(&self) -> Result<(), CytoplexError> {
        self.schema().check_one_matrix(self.multimodal_store())
    }

    /// Check that `method`, which writes one matrix without modalities (`sink_h5ad`,
    /// `to_anndata`), may write this plan's output.
    ///
    /// # Errors
    /// `CP-E133` listing the modalities that would be left out.
    pub fn check_no_modalities(&self, method: &str) -> Result<(), CytoplexError> {
        let Some(first) = self.schema().modalities.first() else {
            return Ok(());
        };
        Err(CytoplexError::ModalitiesLeftOut {
            method: method.to_owned(),
            store: self.multimodal_store().to_owned(),
            modalities: self.schema().modality_names(),
            modality: first.name.clone(),
        })
    }

    /// The error for `name`, which is no modality of this plan: `CP-E132` listing them, or
    /// `CP-E109` if there are none.
    pub fn unknown_modality(&self, name: &str) -> CytoplexError {
        (self.schema()).unknown_modality(name, self.multimodal_store())
    }

    /// The scan of the store that modality `name` is taken from: the one this plan starts
    /// at, across every `collect()`. A collected atlas gives it as the store that `sink_zarr`
    /// would write does: the joint steps before stay in the joint level.
    ///
    /// # Errors
    /// `CP-E132` for another name, listing the modalities (`CP-E109` if there are none);
    /// `CP-E215` for a plan with steps after its scan or `collect()`, or one whose cells a
    /// step before a `collect()` changed.
    pub fn modality_scan(&self, name: &str) -> Result<&Scan, CytoplexError> {
        let schema = self.schema();
        if !schema.modalities.iter().any(|entry| entry.name == name) {
            return Err(self.unknown_modality(name));
        }
        let refused = |problem: &str| {
            Self::invalid_argument(
                "modality",
                "name",
                &format!("'{name}'"),
                problem,
                "a modality of the atlas that scan() returned, or that collect() returned after \
                 steps that keep the cells",
            )
        };
        let mut steps: Vec<&str> = (self.staged_nodes())
            .take_while(|node| !matches!(node, Self::Scan(_)))
            .map(|node| node.node().method())
            .collect();
        steps.reverse();
        if !steps.is_empty() {
            return Err(refused(&format!(
                "this atlas has steps ({}), which the modality would not have",
                steps.join(", ")
            )));
        }
        match self.joint_scan() {
            Some((scan, None)) => Ok(scan),
            Some((_, Some(step))) => Err(refused(&format!(
                "{step} changed the cells of this atlas, and the modality still has all of its own"
            ))),
            None => Err(self.unknown_modality(name)),
        }
    }
}
