//! Clustering some cells again (issue #84, scanpy's `restrict_to`).
//!
//! Does: [`OldLabels`] reads the label of every cell reaching the step in one pass, gives the
//! cells whose label is one of the chosen groups (`leiden.rs` clusters the graph between
//! them), and builds the new column: the old label where a cell was not chosen (null stays
//! null), else the groups joined by `-`, a comma and the new cluster's number (`3,0`,
//! `3-4,1`), as scanpy names them. The categories are the labels some cell has, in natural
//! order (scanpy's `natsorted`).
//! Does not: cluster, or merge a new label with an old one of the same name (`CP-E215`;
//! scanpy merges them without a word).

use std::collections::HashMap;

use cytoplex_error::CytoplexError;
use cytoplex_plan::{Cluster, RestrictTo};
use cytoplex_store::natural_order;
use zarrs::storage::ReadableStorageTraits;

use crate::block_stream::StreamSource;
use crate::cluster_labels::ClusterLabels;
use crate::hvg_pass::{BatchColumn, row_text};
use crate::leiden::Clustering;
use crate::run_members::visit_cells;

/// The label of every cell reaching a restricted clustering.
#[derive(Debug)]
pub(crate) struct OldLabels {
    /// Store table positions, in stream order.
    cells: Vec<u64>,
    /// Each cell's position in `names`; `None` for a null label.
    codes: Vec<Option<u32>>,
    /// The labels, in order of first appearance.
    names: Vec<String>,
    /// Whether each of `names` is a chosen group.
    is_chosen: Vec<bool>,
}

impl OldLabels {
    /// The labels `column` gives the cells of `source`'s stream.
    ///
    /// # Errors
    /// `CP-E214` (for `function`) if no cell has the label of one of the groups, `CP-E215`
    /// if no cell has a label at all; those of the stream.
    pub(crate) fn read<S>(
        source: &StreamSource<S>,
        thread_pool: &rayon::ThreadPool,
        function: &str,
        column: &BatchColumn,
        restrict_to: &RestrictTo,
    ) -> Result<Self, CytoplexError>
    where
        S: ?Sized + ReadableStorageTraits + Send + Sync + 'static,
    {
        let mut codes = Vec::new();
        let mut names: Vec<String> = Vec::new();
        let mut code_of: HashMap<String, u32> = HashMap::new();
        let cells = visit_cells(source, thread_pool, |block| {
            let text = row_text(column, block)?;
            let text = text.str().map_err(|error| CytoplexError::CorruptTable {
                path: format!("{}/cells.parquet", column.store),
                problem: error.to_string(),
            })?;
            codes.extend(text.iter().map(|label| {
                let label = label?;
                if let Some(&code) = code_of.get(label) {
                    return Some(code);
                }
                // Cells are numbered in u32, so their labels are too.
                let code = names.len() as u32;
                names.push(label.to_owned());
                code_of.insert(label.to_owned(), code);
                Some(code)
            }));
            Ok(())
        })?;
        if names.is_empty() {
            return Err(CytoplexError::InvalidArgument {
                function: function.to_owned(),
                parameter: "restrict_to".to_owned(),
                value: format!("('{}', {:?})", restrict_to.column, restrict_to.groups),
                problem: "no cell reaching the step has a label in that column".to_owned(),
                accepted: "a cell column with labels".to_owned(),
            });
        }
        if let Some(group) = (restrict_to.groups.iter()).find(|group| !names.contains(group)) {
            let mut accepted = names;
            accepted.sort_by(|left, right| natural_order(left, right));
            if accepted.len() > 5 {
                accepted.truncate(5);
                accepted.push("...".to_owned());
            }
            return Err(CytoplexError::InvalidChoice {
                function: function.to_owned(),
                parameter: "restrict_to".to_owned(),
                value: format!("('{}', ['{group}'])", restrict_to.column),
                accepted,
            });
        }
        let is_chosen = (names.iter())
            .map(|name| restrict_to.groups.contains(name))
            .collect();
        Ok(Self {
            cells,
            codes,
            names,
            is_chosen,
        })
    }

    fn is_chosen(&self, code: Option<u32>) -> bool {
        code.is_some_and(|code| self.is_chosen[code as usize])
    }

    /// The store table positions of the chosen cells, in stream order.
    pub(crate) fn chosen(&self) -> Vec<u64> {
        (self.cells.iter().zip(&self.codes))
            .filter(|(_, code)| self.is_chosen(**code))
            .map(|(cell, _)| *cell)
            .collect()
    }

    /// The column of `params`: these labels, with those of `clustering` (of
    /// [`OldLabels::chosen`], in that order) for the chosen cells.
    ///
    /// # Errors
    /// `CP-E215` if a cell that was not chosen already has one of the new labels.
    pub(crate) fn relabel(
        self,
        params: &Cluster,
        restrict_to: &RestrictTo,
        clustering: &Clustering,
    ) -> Result<ClusterLabels, CytoplexError> {
        let prefix = restrict_to.groups.join("-");
        // (label, its code before sorting): the old labels kept, then the new ones.
        let n_old = self.names.len() as u32;
        let new =
            (0..clustering.n_clusters()).map(|label| (format!("{prefix},{label}"), n_old + label));
        let kept = (self.names.iter().zip(0_u32..))
            .filter(|(_, code)| !self.is_chosen(Some(*code)))
            .map(|(name, code)| (name.clone(), code));
        let mut labels: Vec<(String, u32)> = kept.chain(new).collect();
        labels.sort_by(|left, right| {
            natural_order(&left.0, &right.0).then_with(|| left.0.cmp(&right.0))
        });
        if let Some(pair) = labels.windows(2).find(|pair| pair[0].0 == pair[1].0) {
            return Err(CytoplexError::InvalidArgument {
                function: params.method.name().to_owned(),
                parameter: "restrict_to".to_owned(),
                value: format!("('{}', {:?})", restrict_to.column, restrict_to.groups),
                problem: format!(
                    "the new label '{}' is already the label of cells outside these groups",
                    pair[0].0
                ),
                accepted: format!(
                    "groups of a column without that label (rename it first with \
                     cell_column('{}').replace)",
                    restrict_to.column
                ),
            });
        }
        let mut position = vec![0_u32; self.names.len() + clustering.n_clusters() as usize];
        for ((_, code), at) in labels.iter().zip(0_u32..) {
            position[*code as usize] = at;
        }
        let mut clusters = clustering.labels().iter();
        let codes: Vec<Option<u32>> = (self.codes.iter())
            .map(|&code| {
                let code = if self.is_chosen(code) {
                    clusters.next().map(|cluster| n_old + cluster)
                } else {
                    code
                };
                code.map(|code| position[code as usize])
            })
            .collect();
        let categories = labels.into_iter().map(|(label, _)| label).collect();
        ClusterLabels::with_categories(&params.into, &self.cells, codes.into_iter(), categories)
    }
}
