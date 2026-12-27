//! Plans on the joint level of a store with several modalities (format.md §2.2, issue #54).
//!
//! Such a plan has the store's joint cells, embeddings and graphs, no features and no layers,
//! and lists the modalities in its schema, also after a `collect()`: the temporary store that
//! writes has none of them.
//!
//! Does: refuse what needs a matrix ([`Plan::check_one_matrix`]) and what would write the
//! plan without its modalities ([`Plan::check_keeps_modalities`]), and check that a modality
//! can be taken from a plan ([`Plan::check_modality`]).
//! Does not: open a modality. It is a store of its own, so the caller scans it as one.

use cytoplex_error::CytoplexError;

use crate::plan::Plan;

impl Plan {
    /// The store whose modalities this plan's schema lists: the one scanned, also after a
    /// `collect()`.
    pub(crate) fn multimodal_store(&self) -> &str {
        if self.schema().modalities.is_empty() {
            // Every step asks, and the way to the root is as long as the chain.
            return &self.state().source;
        }
        let state = self
            .root()
            .writer()
            .map_or(self.state(), |root| root.state());
        &state.source
    }

    /// Check that this plan has a matrix, for a step or read that needs features or a layer.
    ///
    /// # Errors
    /// `CP-E131` listing the modalities on the joint level of a store that has some.
    pub fn check_one_matrix(&self) -> Result<(), CytoplexError> {
        self.schema().check_one_matrix(self.multimodal_store())
    }

    /// Check that `method` may write this plan's output for good. The output of the joint
    /// level of a store with modalities is that level alone, without them.
    ///
    /// # Errors
    /// `CP-E133` listing the modalities that would be left out.
    pub fn check_keeps_modalities(&self, method: &str) -> Result<(), CytoplexError> {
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

    /// Check that modality `name` can be taken from this plan: its store has it, and no step
    /// was added that the modality would not have.
    ///
    /// # Errors
    /// `CP-E132` for another name, listing the modalities (`CP-E109` if there are none);
    /// `CP-E215` for a plan with steps.
    pub fn check_modality(&self, name: &str) -> Result<(), CytoplexError> {
        let schema = self.schema();
        if !schema.modalities.iter().any(|entry| entry.name == name) {
            return Err(schema.unknown_modality(name, self.multimodal_store()));
        }
        let mut steps: Vec<&str> = (self.staged_nodes())
            .filter(|node| !matches!(node, Self::Scan(scan) if scan.params().is_stored()))
            .map(|node| node.node().method())
            .collect();
        if self.root().writer().is_some() {
            steps.push("collect");
        }
        steps.reverse();
        if steps.is_empty() {
            return Ok(());
        }
        Err(Self::invalid_argument(
            "modality",
            "name",
            &format!("'{name}'"),
            &format!(
                "this atlas has steps ({}), which the modality would not have",
                steps.join(", ")
            ),
            "a modality of the atlas scan() returned, taken before any step",
        ))
    }
}
