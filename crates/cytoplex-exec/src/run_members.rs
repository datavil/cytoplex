//! Embeddings and graphs in a run (task 5.11): where each one comes from at a step of
//! the stream, and its rows as the run holds them.
//!
//! Does: name the source of an embedding ([`EmbeddingSource`]: the scanned store, a
//! `pca`'s embedding or loadings, a `umap` layout) or a graph ([`GraphSource`]: the
//! store, a graph of a `neighbors` or `weighted_neighbors` node), as `Pipeline::new`
//! resolves them in plan order; give their rows keyed by store position ([`Rows`],
//! [`KeyedGraph`]), so a step reads the row of each cell (or feature) it holds, a sink
//! writes the rows of the cells it keeps, and a graph is re-indexed to the cells a
//! filter kept (the subgraph between them, as anndata subsets `obsp`); read the stored
//! ones once per run ([`StoredMembers`]); and stream the cells a step sees
//! ([`collect_cells`]) when a cell filter or `take_cells` lies between it and the
//! member it reads.
//! Does not: decide which source a name has (the pipeline walks the plan), or compute
//! anything new (the stages do).

use std::collections::BTreeMap;
use std::sync::Arc;

use cytoplex_core::Axis;
use cytoplex_error::CytoplexError;
use cytoplex_plan::GivenValues;
use cytoplex_store::{AtlasSource, FloatValues, PcaVariance};
use zarrs::storage::ReadableStorageTraits;

use crate::block_stream::{StreamSource, Windows};
use crate::cell_block_pool::CellBlockPool;
use crate::connectivities::ConnectivityGraph;
use crate::hvg_pass::{BatchColumn, row_labels};
use crate::pipeline_block::PipelineBlock;
use crate::statistics::{NodeStatistics, Statistics};

/// Where an embedding comes from, at a step of the plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum EmbeddingSource {
    /// The scanned store's embedding of that name.
    Stored { name: String, axis: Axis },
    /// The cell embedding of the `pca` node at this index of the optimized plan.
    Pca { node: usize },
    /// The feature loadings of the `pca` node at this index.
    Loadings { node: usize },
    /// The layout of the `umap` node at this index.
    Umap { node: usize },
    /// The diffusion map of the `diffmap` node at this index (issue #41).
    Diffmap { node: usize },
    /// The values of the `with_embedding` node at this index (task 6.11).
    Given { node: usize },
    /// The centroids of the `metacells` node at this index (task 6.16).
    Metacells { node: usize },
    /// The corrected embedding of the `harmony_integrate` node at this index (6.21).
    Harmony { node: usize },
    /// The layout of the `tsne` node at this index (issue #43).
    Tsne { node: usize },
    /// The projected cells of the `transfer_labels` node at this index (issue #88).
    Transferred { node: usize },
}

impl EmbeddingSource {
    /// The axis its rows follow.
    pub(crate) fn axis(&self) -> Axis {
        match self {
            Self::Stored { axis, .. } => *axis,
            Self::Loadings { .. } => Axis::Features,
            Self::Pca { .. }
            | Self::Umap { .. }
            | Self::Diffmap { .. }
            | Self::Given { .. }
            | Self::Metacells { .. }
            | Self::Harmony { .. }
            | Self::Tsne { .. }
            | Self::Transferred { .. } => Axis::Cells,
        }
    }
}

/// Where a graph comes from, at a step of the plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum GraphSource {
    /// The scanned store's graph of that name.
    Stored { name: String },
    /// The distances (or connectivities) of the `neighbors` node at this index.
    Neighbors { node: usize, distances: bool },
    /// A graph of the `weighted_neighbors` node at this index (issue #62).
    Weighted { node: usize, graph: WeightedGraph },
}

/// Which graph of a `weighted_neighbors` node.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum WeightedGraph {
    Distances,
    Connectivities,
    Shared,
}

/// An embedding's rows: row `r` is store position `keys[r]` (a cell, or a feature for
/// feature embeddings), `width` values a row.
#[derive(Debug, Clone)]
pub(crate) struct Rows {
    pub(crate) keys: Arc<Vec<u64>>,
    pub(crate) width: usize,
    pub(crate) values: FloatValues,
    /// The variances of the `pca` whose cell embedding this is (issue 47).
    pub(crate) pca: Option<PcaVariance>,
    /// The row of each store position, `u32::MAX` for none.
    row_of: Vec<u32>,
}

impl Rows {
    pub(crate) fn new(keys: Arc<Vec<u64>>, width: usize, values: FloatValues) -> Self {
        let row_of = row_index(&keys);
        Self {
            keys,
            width,
            values,
            pca: None,
            row_of,
        }
    }

    /// The same rows with the variances of their `pca`.
    pub(crate) fn with_pca(mut self, pca: Option<PcaVariance>) -> Self {
        self.pca = pca;
        self
    }

    /// The row of store position `key`, if it has one.
    pub(crate) fn row(&self, key: u64) -> Option<usize> {
        let row = *self.row_of.get(usize::try_from(key).ok()?)?;
        (row != u32::MAX).then_some(row as usize)
    }

    /// The rows of store positions `keys`, in that order; `CP-E126` naming `name` for a
    /// position without a row (a step kept a cell or feature the producer never saw).
    pub(crate) fn take(
        &self,
        keys: &[u64],
        kind: &str,
        name: &str,
    ) -> Result<FloatValues, CytoplexError> {
        let rows = keys
            .iter()
            .map(|&key| {
                self.row(key).ok_or_else(|| CytoplexError::CorruptMember {
                    kind: kind.to_owned(),
                    name: name.to_owned(),
                    problem: format!("store position {key} has no row in it"),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        let width = self.width;
        Ok(self
            .values
            .take(rows.iter().flat_map(|row| row * width..(row + 1) * width)))
    }
}

/// A cell graph whose row `r` (and column `r`) is the cell at store position
/// `cells[r]`.
#[derive(Debug, Clone)]
pub(crate) struct KeyedGraph {
    pub(crate) cells: Arc<Vec<u64>>,
    pub(crate) indptr: Vec<u64>,
    pub(crate) indices: Vec<u32>,
    pub(crate) weights: FloatValues,
}

impl KeyedGraph {
    /// The graph between the cells at store positions `kept` (in that order: row `i` is
    /// `kept[i]`): each kept cell's edges to other kept cells, re-indexed, as anndata
    /// subsets `obsp`. `CP-E126` naming `name` for a kept cell without a row.
    pub(crate) fn induced(&self, kept: &[u64], name: &str) -> Result<Self, CytoplexError> {
        let row_of = row_index(&self.cells);
        let new_of = row_index(kept);
        let lookup = |index: &[u32], key: u64| {
            usize::try_from(key)
                .ok()
                .and_then(|key| index.get(key))
                .copied()
                .filter(|row| *row != u32::MAX)
        };
        let mut indptr = Vec::with_capacity(kept.len() + 1);
        indptr.push(0_u64);
        let mut indices = Vec::new();
        let mut taken = Vec::new();
        let mut row_entries: Vec<(u32, usize)> = Vec::new();
        for &cell in kept {
            let row = lookup(&row_of, cell).ok_or_else(|| CytoplexError::CorruptMember {
                kind: "graph".to_owned(),
                name: name.to_owned(),
                problem: format!("the cell at store position {cell} has no row in it"),
            })? as usize;
            row_entries.clear();
            for entry in self.indptr[row] as usize..self.indptr[row + 1] as usize {
                let neighbour = self.cells[self.indices[entry] as usize];
                if let Some(new) = lookup(&new_of, neighbour) {
                    row_entries.push((new, entry));
                }
            }
            row_entries.sort_unstable();
            for (new, entry) in &row_entries {
                indices.push(*new);
                taken.push(*entry);
            }
            indptr.push(indices.len() as u64);
        }
        Ok(Self {
            cells: Arc::new(kept.to_vec()),
            indptr,
            indices,
            weights: self.weights.take(taken.into_iter()),
        })
    }
}

/// The position of each key in `keys`, indexed by key (`u32::MAX` for none).
fn row_index(keys: &[u64]) -> Vec<u32> {
    let size = keys.iter().max().map_or(0, |max| *max as usize + 1);
    let mut index = vec![u32::MAX; size];
    for (row, key) in keys.iter().enumerate() {
        index[*key as usize] = row as u32;
    }
    index
}

/// The scanned store's embeddings and graphs a run reads, each read once.
#[derive(Debug)]
pub(crate) struct StoredMembers {
    source: AtlasSource,
    embeddings: BTreeMap<String, Arc<Rows>>,
    graphs: BTreeMap<String, Arc<KeyedGraph>>,
}

impl StoredMembers {
    pub(crate) fn new(source: &AtlasSource) -> Self {
        Self {
            source: source.clone(),
            embeddings: BTreeMap::new(),
            graphs: BTreeMap::new(),
        }
    }

    fn embedding(&mut self, name: &str) -> Result<Arc<Rows>, CytoplexError> {
        if let Some(rows) = self.embeddings.get(name) {
            return Ok(Arc::clone(rows));
        }
        let embedding = self.source.embedding(name)?;
        let keys = Arc::new((0..embedding.n_rows()).collect());
        let width = usize::try_from(embedding.width).unwrap_or(usize::MAX);
        let rows = Arc::new(Rows::new(keys, width, embedding.values).with_pca(embedding.pca));
        self.embeddings.insert(name.to_owned(), Arc::clone(&rows));
        Ok(rows)
    }

    fn graph(&mut self, name: &str) -> Result<Arc<KeyedGraph>, CytoplexError> {
        if let Some(graph) = self.graphs.get(name) {
            return Ok(Arc::clone(graph));
        }
        let graph = self.source.graph(name)?;
        let keyed = Arc::new(KeyedGraph {
            cells: Arc::new((0..graph.n_cells()).collect()),
            indptr: graph.indptr,
            indices: graph.indices,
            weights: graph.weights,
        });
        self.graphs.insert(name.to_owned(), Arc::clone(&keyed));
        Ok(keyed)
    }

    /// The rows of the embedding from `source`, once its producer has run.
    pub(crate) fn rows(
        &mut self,
        source: &EmbeddingSource,
        statistics: &Statistics,
    ) -> Result<Arc<Rows>, CytoplexError> {
        let rows = match (source, statistics_of(source_node(source), statistics)) {
            (EmbeddingSource::Stored { name, .. }, _) => return self.embedding(name),
            (EmbeddingSource::Pca { .. }, Some(NodeStatistics::Pca(pca))) => Rows::new(
                Arc::clone(&pca.cells),
                pca.n_components(),
                FloatValues::F32(pca.embedding().to_vec()),
            )
            .with_pca(Some(PcaVariance {
                variance: pca.variance().to_vec(),
                variance_ratio: pca.variance_ratio().to_vec(),
            })),
            (EmbeddingSource::Loadings { .. }, Some(NodeStatistics::Pca(pca))) => Rows::new(
                Arc::clone(&pca.features),
                pca.n_components(),
                FloatValues::F32(pca.loadings().to_vec()),
            ),
            (EmbeddingSource::Umap { .. }, Some(NodeStatistics::Umap(umap))) => Rows::new(
                Arc::clone(&umap.cells),
                umap.layout().n_components(),
                FloatValues::F32(umap.layout().embedding().to_vec()),
            ),
            (EmbeddingSource::Diffmap { .. }, Some(NodeStatistics::Diffmap(map))) => Rows::new(
                Arc::clone(&map.cells),
                map.eigenvalues().len(),
                FloatValues::F32(map.embedding().to_vec()),
            ),
            (EmbeddingSource::Given { .. }, Some(NodeStatistics::WithEmbedding(given))) => {
                let values = match &*given.values {
                    GivenValues::Float32(values) => FloatValues::F32(values.clone()),
                    GivenValues::Float64(values) => FloatValues::F64(values.clone()),
                };
                Rows::new(Arc::clone(&given.cells), given.width, values)
            }
            (EmbeddingSource::Metacells { .. }, Some(NodeStatistics::Metacells(found))) => {
                Rows::new(
                    Arc::clone(&found.cells),
                    found.grouping.width(),
                    FloatValues::F32(found.centroid_rows()),
                )
            }
            (EmbeddingSource::Harmony { .. }, Some(NodeStatistics::Harmony(found))) => Rows::new(
                Arc::clone(&found.cells),
                found.result.width(),
                FloatValues::F32(found.result.corrected().to_vec()),
            ),
            (EmbeddingSource::Tsne { .. }, Some(NodeStatistics::Tsne(found))) => Rows::new(
                Arc::clone(&found.cells),
                found.n_components(),
                FloatValues::F32(found.layout().to_vec()),
            ),
            (EmbeddingSource::Transferred { .. }, Some(NodeStatistics::TransferLabels(found))) => {
                Rows::new(
                    Arc::clone(&found.cells),
                    found.width,
                    FloatValues::F32(found.embedding().to_vec()),
                )
            }
            _ => unreachable!("an embedding's producer runs before the steps that read it"),
        };
        Ok(Arc::new(rows))
    }

    /// The graph from `source`, once its producer has run.
    pub(crate) fn keyed_graph(
        &mut self,
        source: &GraphSource,
        statistics: &Statistics,
    ) -> Result<Arc<KeyedGraph>, CytoplexError> {
        match source {
            GraphSource::Stored { name } => self.graph(name),
            GraphSource::Neighbors { node, distances } => {
                let Some(NodeStatistics::Neighbors(found)) = statistics.get(*node) else {
                    unreachable!("a graph's neighbors node runs before the steps that read it")
                };
                let (indptr, indices, weights) = if *distances {
                    let graph = found.distances();
                    (graph.indptr(), graph.indices(), graph.distances())
                } else {
                    let graph = found.connectivities();
                    (graph.indptr(), graph.indices(), graph.weights())
                };
                Ok(Arc::new(KeyedGraph {
                    cells: Arc::clone(&found.cells),
                    indptr: indptr.to_vec(),
                    indices: indices.to_vec(),
                    weights: FloatValues::F32(weights.to_vec()),
                }))
            }
            GraphSource::Weighted { node, graph } => {
                let Some(NodeStatistics::WeightedNeighbors(found)) = statistics.get(*node) else {
                    unreachable!("a graph's node runs before the steps that read it")
                };
                let result = found.result();
                let of = |graph: &ConnectivityGraph| {
                    let weights = FloatValues::F32(graph.weights().to_vec());
                    (graph.indptr().to_vec(), graph.indices().to_vec(), weights)
                };
                let (indptr, indices, weights) = match graph {
                    WeightedGraph::Distances => {
                        let graph = result.distances();
                        let weights = FloatValues::F32(graph.distances().to_vec());
                        (graph.indptr().to_vec(), graph.indices().to_vec(), weights)
                    }
                    WeightedGraph::Connectivities => of(result.connectivities()),
                    WeightedGraph::Shared => of(result.shared()),
                };
                Ok(Arc::new(KeyedGraph {
                    cells: Arc::clone(&found.cells),
                    indptr,
                    indices,
                    weights,
                }))
            }
        }
    }
}

fn source_node(source: &EmbeddingSource) -> Option<usize> {
    match source {
        EmbeddingSource::Stored { .. } => None,
        EmbeddingSource::Pca { node }
        | EmbeddingSource::Loadings { node }
        | EmbeddingSource::Umap { node }
        | EmbeddingSource::Diffmap { node }
        | EmbeddingSource::Given { node }
        | EmbeddingSource::Metacells { node }
        | EmbeddingSource::Harmony { node }
        | EmbeddingSource::Tsne { node }
        | EmbeddingSource::Transferred { node } => Some(*node),
    }
}

fn statistics_of(node: Option<usize>, statistics: &Statistics) -> Option<&NodeStatistics> {
    node.and_then(|node| statistics.get(node))
}

/// The store positions of the cells `source`'s stream carries, in stream order: one
/// pass through the steps so far (task 5.11), reading layers only if a step needs
/// them.
///
/// # Errors
/// Any error of the stream.
pub(crate) fn collect_cells<S>(
    source: &StreamSource<S>,
    thread_pool: &rayon::ThreadPool,
) -> Result<Vec<u64>, CytoplexError>
where
    S: ?Sized + ReadableStorageTraits + Send + Sync + 'static,
{
    let pool = CellBlockPool::new(source.window.get());
    thread_pool.install(|| {
        let mut cells = Vec::new();
        let mut windows = Windows::open(source, &pool)?;
        while let Some(items) = windows.next_window() {
            for item in items {
                let block = item?;
                cells.extend_from_slice(&block.cells);
                for (_, layer) in block.layers {
                    pool.recycle(layer);
                }
            }
        }
        Ok(cells)
    })
}

/// As [`collect_cells`], calling `keep` with the labels of each block's cells in `batch` (the
/// block's computed column or the stored one, as text). For the messages of `function`, whose
/// argument `parameter` names the column of each cell's `noun`.
///
/// # Errors
/// Any error of the stream; `CP-E215` for a cell without a label (null); `CP-E113` if
/// the column cannot be read as text.
pub(crate) fn collect_cell_labels<S>(
    source: &StreamSource<S>,
    thread_pool: &rayon::ThreadPool,
    (function, parameter, noun): (&str, &str, &str),
    batch: &BatchColumn,
    keep: &mut (dyn FnMut(Vec<String>) + Send),
) -> Result<Vec<u64>, CytoplexError>
where
    S: ?Sized + ReadableStorageTraits + Send + Sync + 'static,
{
    // `row_labels` speaks of the `batch_key` most methods have.
    let renamed = |error| match error {
        CytoplexError::InvalidArgument {
            function,
            value,
            problem,
            accepted,
            ..
        } => CytoplexError::InvalidArgument {
            function,
            parameter: parameter.to_owned(),
            value,
            problem: match problem.strip_suffix("batch (null)") {
                Some(cell) => format!("{cell}{noun} (null)"),
                None => problem,
            },
            accepted,
        },
        other => other,
    };
    visit_cells(source, thread_pool, |block| {
        keep(row_labels(function, batch, block, block.cells.len()).map_err(renamed)?);
        Ok(())
    })
}

/// The cells of `source`'s stream, in order, after `visit` saw each block.
pub(crate) fn visit_cells<S>(
    source: &StreamSource<S>,
    thread_pool: &rayon::ThreadPool,
    mut visit: impl FnMut(&PipelineBlock) -> Result<(), CytoplexError> + Send,
) -> Result<Vec<u64>, CytoplexError>
where
    S: ?Sized + ReadableStorageTraits + Send + Sync + 'static,
{
    let pool = CellBlockPool::new(source.window.get());
    thread_pool.install(|| {
        let mut cells = Vec::new();
        let mut windows = Windows::open(source, &pool)?;
        while let Some(items) = windows.next_window() {
            for item in items {
                let block = item?;
                visit(&block)?;
                cells.extend_from_slice(&block.cells);
                for (_, layer) in block.layers {
                    pool.recycle(layer);
                }
            }
        }
        Ok(cells)
    })
}
