//! The node that builds one neighbour graph from two modalities, weighted per cell by how
//! well each modality describes it: weighted nearest neighbours (issue #62).
//!
//! Does: hold two cell embeddings of the plan (`CP-E109` otherwise), each with the name of
//! its modality, Seurat's `k.nn` and `knn.range`, and the prefix of the names it writes. Its
//! output schema adds three `float32` cell graphs, replacing graphs of the same name:
//! `distances`, `connectivities` and `shared_neighbors` (`<key>_distances`, ...), and a
//! `float32` cell column per modality, `<name>_weight` (`<key>_<name>_weight`). The `nnz`
//! are bounds; the run refuses a `shared_neighbors` above its bound
//! ([`WeightedNeighbors::shared_bound`]), so the memory it needs is known beforehand.
//! Changes no axis; cross-cell.
//! Does not: search or weight (cytoplex-exec's `weighted_neighbors.rs`), take more than two
//! modalities, or read an embedding from a modality of the store: add it to the joint level
//! with [`Plan::with_embedding`] first.

use std::fmt;
use std::sync::Arc;

use cytoplex_core::{Axis, ColumnDtype, ColumnSchema, FloatDtype, GraphSchema};
use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::names::MemberGroup;
use crate::node::{CellScope, LogicalNode, Transform};
use crate::plan::Plan;
use crate::plan_schema::PlanSchema;

const METHOD: &str = "weighted_neighbors";
/// Edges of `shared_neighbors` that are never too many (32 MiB): all pairs of 2,048 cells.
const SHARED_EDGES: u64 = 1 << 22;

/// A modality and the cell embedding that describes its cells.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ModalityEmbedding {
    /// The modality's name, which its weight column takes.
    pub name: String,
    /// The cell embedding of the plan.
    pub embedding: String,
}

/// The parameters of weighted nearest neighbours.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WeightedNeighbors {
    /// The two modalities.
    pub modalities: Vec<ModalityEmbedding>,
    /// Seurat's `k.nn`: the neighbours per cell in the joint graph, the cell itself not
    /// counted; within a modality the cell itself is one of them.
    pub n_neighbors: u64,
    /// Seurat's `knn.range`: the cells nearest in each modality, the cell itself included,
    /// among which the joint neighbours are chosen.
    pub n_candidates: u64,
    /// The prefix of the names it writes; `None` for none.
    pub key: Option<String>,
}

impl WeightedNeighbors {
    /// Seurat's defaults for the two modalities, given as (name, cell embedding).
    pub fn new(first: (&str, &str), second: (&str, &str)) -> Self {
        let modality = |(name, embedding): (&str, &str)| ModalityEmbedding {
            name: name.to_owned(),
            embedding: embedding.to_owned(),
        };
        Self {
            modalities: vec![modality(first), modality(second)],
            n_neighbors: 20,
            n_candidates: 200,
            key: None,
        }
    }

    fn prefixed(&self, name: &str) -> String {
        match &self.key {
            Some(key) => format!("{key}_{name}"),
            None => name.to_owned(),
        }
    }

    /// The names of the graphs it writes: the distances, the connectivities and the
    /// shared neighbours.
    pub fn graph_names(&self) -> [String; 3] {
        ["distances", "connectivities", "shared_neighbors"].map(|name| self.prefixed(name))
    }

    /// The names of the weight columns it writes, one a modality.
    pub fn weight_names(&self) -> Vec<String> {
        (self.modalities.iter())
            .map(|modality| self.prefixed(&format!("{}_weight", modality.name)))
            .collect()
    }

    /// The most edges `shared_neighbors` may hold over `n_cells` cells: all pairs, up to the
    /// larger of [`SHARED_EDGES`] and on average 16 for each neighbour of a cell. Kept edges
    /// share at least an eighth of their neighbours, so only cells that crowd around the same
    /// few neighbours pass it.
    pub fn shared_bound(&self, n_cells: u64) -> u64 {
        let usual = n_cells.saturating_mul(self.n_neighbors.saturating_mul(16));
        let pairs = n_cells.saturating_mul(n_cells.saturating_sub(1));
        pairs.min(usual.max(SHARED_EDGES))
    }
}

impl LogicalNode for WeightedNeighbors {
    fn name(&self) -> &'static str {
        "WEIGHTED_NEIGHBORS"
    }

    fn method(&self) -> &'static str {
        METHOD
    }

    fn changes_axis(&self) -> Option<Axis> {
        None
    }

    fn cell_scope(&self) -> CellScope {
        CellScope::CrossCell
    }

    fn describe(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (at, modality) in self.modalities.iter().enumerate() {
            let separator = if at == 0 { "" } else { ", " };
            write!(
                formatter,
                "{separator}{}={:?}",
                modality.name, modality.embedding
            )?;
        }
        let names = [self.graph_names().to_vec(), self.weight_names()].concat();
        for (at, name) in names.iter().enumerate() {
            write!(formatter, "{}{name:?}", if at == 0 { " -> " } else { ", " })?;
        }
        write!(
            formatter,
            " n_neighbors={} n_candidates={}",
            self.n_neighbors, self.n_candidates
        )
    }
}

impl Transform for WeightedNeighbors {
    fn output_schema(&self, input: &PlanSchema) -> PlanSchema {
        let n_cells = input.axis_len_bound(Axis::Cells);
        let nnz = n_cells.saturating_mul(self.n_neighbors);
        let bounds = [nnz, nnz.saturating_mul(2), self.shared_bound(n_cells)];
        let mut output = input.clone();
        for (name, nnz) in self.graph_names().into_iter().zip(bounds) {
            let graph = GraphSchema {
                name,
                axis: Axis::Cells,
                dtype: FloatDtype::Float32,
                nnz,
            };
            output = output.with_graph(graph, false);
        }
        for name in self.weight_names() {
            let column = ColumnSchema::new(name, ColumnDtype::Float32);
            output = output.with_column(Axis::Cells, column);
        }
        output
    }
}

impl Plan {
    /// This plan with the weighted nearest neighbour graphs of two of its cell embeddings.
    ///
    /// # Errors
    /// `CP-E109` if the plan has no cell embedding of a given name; `CP-E215` unless there
    /// are two modalities with different names and embeddings, each of at least 2
    /// components, for `n_neighbors` below 2, `n_candidates` not above `n_neighbors`, or a
    /// modality name or `key` that makes names breaking format.md §2.1 or §5.6 or differing
    /// from a graph of the plan only in case; `CP-E216` if this plan ends in a sink.
    pub fn weighted_neighbors(
        self: &Arc<Self>,
        params: WeightedNeighbors,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.check_open(METHOD)?;
        let accepted = "two modalities, each with a cell embedding of its own, such as \
                        {'rna': 'rna_pca', 'protein': 'protein_pca'}";
        let given = format!(
            "{{{}}}",
            (params.modalities.iter())
                .map(|modality| format!("'{}': '{}'", modality.name, modality.embedding))
                .collect::<Vec<_>>()
                .join(", ")
        );
        let refuse = |problem: &str, accepted: &str| {
            Err(Self::invalid_argument(
                METHOD,
                "embeddings",
                &given,
                problem,
                accepted,
            ))
        };
        let [first, second] = params.modalities.as_slice() else {
            let problem = format!("it names {} modalities", params.modalities.len());
            return refuse(&problem, accepted);
        };
        if first.name == second.name {
            return refuse("it names a modality twice", accepted);
        }
        for modality in [first, second] {
            let embedding = self
                .output_schema()
                .embedding(&modality.embedding)
                .filter(|embedding| embedding.axis == Axis::Cells)
                .ok_or_else(|| self.missing_member("cell embedding", &modality.embedding))?;
            if embedding.width < 2 {
                let problem = format!(
                    "'{}' has one component, and scaled to length 1 only its sign is left",
                    modality.embedding
                );
                return refuse(&problem, "embeddings of at least 2 components");
            }
        }
        if first.embedding == second.embedding {
            return refuse("both modalities have the same embedding", accepted);
        }
        if params.n_neighbors < 2 {
            return Err(Self::invalid_argument(
                METHOD,
                "n_neighbors",
                &params.n_neighbors.to_string(),
                "within a modality it counts the cell itself, so below 2 a cell has no neighbour",
                "an int of at least 2",
            ));
        }
        if params.n_candidates <= params.n_neighbors {
            return Err(Self::invalid_argument(
                METHOD,
                "n_candidates",
                &params.n_candidates.to_string(),
                &format!(
                    "it counts the cell itself, and n_neighbors={} others are chosen among them",
                    params.n_neighbors
                ),
                &format!("an int above {}", params.n_neighbors),
            ));
        }
        if let Some(key) = &params.key {
            Self::check_name(METHOD, "key", key)?;
        }
        for name in params.graph_names() {
            let given = params.key.as_deref().unwrap_or(&name);
            self.check_member_name(METHOD, "key", given, MemberGroup::Graphs, &name)?;
        }
        for (modality, column) in params.modalities.iter().zip(params.weight_names()) {
            if modality.name.is_empty() {
                return refuse("a modality has an empty name", accepted);
            }
            Self::check_column_name(METHOD, "embeddings", Axis::Cells, &column)?;
        }
        Ok(self.extend(params, Self::WeightedNeighbors))
    }
}
