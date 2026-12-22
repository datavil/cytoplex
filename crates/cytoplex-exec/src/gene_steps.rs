//! Gene steps of a run (task 5.8): `filter_genes`, `select_genes`, `with_genes`
//! and `join_genes` (issue #21),
//! computed once, in plan order, before the output's stream starts.
//!
//! Does: keep the genes present at each step of the stream and their table
//! ([`Genes`]: the store's gene table at the kept genes, in their order, with the
//! columns `with_genes` computed); evaluate a gene predicate or column over that table,
//! with the profile of a cell (its values across the genes present) and the per-gene
//! QC metrics (task 6.13, `gene_qc.rs`) collected by one pass over the stream below
//! the step ([`collect_inputs`], the statistics pass the physical plan gives such a
//! step); and turn a change of genes into a
//! [`GeneSelection`], the operator that remaps every later block's genes (dropping
//! the others, in the selection's order). `select_genes` keeps the order it lists
//! (4.1 Open (2)); a filter keeps the table order. A gene embedding component (task
//! 5.11, `PCs` loadings or a stored one) is each gene's value in that column, found by
//! the gene's store position.
//! Does not: check names (the plan did; a gene a filter removed is `CP-E210` here, at
//! run time).

use std::collections::BTreeSet;
use std::sync::Arc;

use cytoplex_core::{ColumnDtype, GeneAxis, Source};
use cytoplex_error::CytoplexError;
use cytoplex_plan::JoinTable;
use cytoplex_store::{AtlasSource, CellBlock, CellData, CellValues, TableAxis};
use polars::prelude::{DataFrame, IdxCa, IdxSize, NamedFrom, Series};
use zarrs::storage::ReadableStorageTraits;

use crate::block_stream::StreamSource;
use crate::cell_block_pool::CellBlockPool;
use crate::cell_steps::embedding_values;
use crate::expression::{Prepared, cast, mask};
use crate::gene_qc::GeneCounts;
use crate::join_table::JoinedColumns;
use crate::pipeline_block::PipelineBlock;
use crate::reduction::reduce_blocks;
use crate::run_members::Rows;
use crate::statistics::HvgValues;

/// The genes present at a step of the stream, and their table.
#[derive(Debug, Clone)]
pub struct Genes {
    positions: Vec<u64>,
    table: DataFrame,
}

impl Genes {
    /// Every gene of the scanned atlas, as stored.
    ///
    /// # Errors
    /// As [`AtlasSource::table`].
    pub(crate) fn read(source: &AtlasSource) -> Result<Self, CytoplexError> {
        let table = source.table(TableAxis::Genes)?;
        Ok(Self {
            positions: (0..table.height() as u64).collect(),
            table,
        })
    }

    /// The store position of each gene present, in the stream's gene order (a block's
    /// gene position `j` is the store's gene `positions()[j]`).
    pub fn positions(&self) -> &[u64] {
        &self.positions
    }

    /// The gene table of the genes present, in the stream's gene order: the stored
    /// columns, with the columns `with_genes` steps computed added or replaced.
    pub fn table(&self) -> &DataFrame {
        &self.table
    }

    /// The number of genes present.
    pub fn len(&self) -> usize {
        self.positions.len()
    }

    /// Whether no gene is present.
    pub fn is_empty(&self) -> bool {
        self.positions.is_empty()
    }

    /// The gene IDs of the genes present, in the stream's gene order.
    ///
    /// # Errors
    /// `CP-E113` if the table has no string `feature_id` column.
    pub(crate) fn ids(&self, store: &str) -> Result<Vec<String>, CytoplexError> {
        let path = format!("{store}/features.parquet");
        let ids = self
            .table
            .column("feature_id")
            .and_then(|column| column.str().cloned())
            .map_err(|error| corrupt(&path, error.to_string()))?;
        Ok(ids
            .iter()
            .map(|id| id.unwrap_or_default().to_owned())
            .collect())
    }

    /// Add (or replace) the gene columns `highly_variable_genes` computed (task 6.3).
    ///
    /// # Errors
    /// `CP-E113` if a column does not have one value per gene present.
    pub(crate) fn set_columns(
        &mut self,
        columns: &[(String, HvgValues)],
        store: &str,
    ) -> Result<(), CytoplexError> {
        let path = format!("{store}/features.parquet");
        for (name, values) in columns {
            let series = match values {
                HvgValues::Boolean(values) => Series::new(name.into(), values),
                HvgValues::Float64(values) => Series::new(name.into(), values),
                HvgValues::Int64(values) => Series::new(name.into(), values),
            };
            self.table
                .with_column(series.into())
                .map_err(|error| corrupt(&path, error.to_string()))?;
        }
        Ok(())
    }

    /// The position among the genes present of the gene `feature_id`, if present.
    pub(crate) fn position(&self, feature_id: &str) -> Option<u32> {
        let ids = self.table.column("feature_id").ok()?.str().ok()?;
        ids.iter()
            .position(|id| id == Some(feature_id))
            .and_then(|position| u32::try_from(position).ok())
    }

    /// Add `values` to the table, replacing columns of the same name.
    fn add_columns(&mut self, values: Vec<Series>, path: &str) -> Result<(), CytoplexError> {
        for values in values {
            self.table
                .with_column(values.into())
                .map_err(|error| corrupt(path, error.to_string()))?;
        }
        Ok(())
    }

    /// The columns of `join` for the genes present. All null when the frame's genes were
    /// all removed by earlier steps: the plan checked them against the store's.
    fn joined(&self, join: &JoinTable, path: &str) -> Result<Vec<Series>, CytoplexError> {
        let ids = self
            .table
            .column("feature_id")
            .and_then(|column| column.str().cloned())
            .map_err(|error| corrupt(path, error.to_string()))?;
        let positions: Vec<u64> = (0..self.table.height() as u64).collect();
        JoinedColumns::of_matches(join, &ids, path)?.at(&positions)
    }

    /// Keep the genes at `selected` (positions among the genes present, in the new
    /// order); the operator that does it to blocks, or `None` when nothing changes.
    fn select(
        &mut self,
        selected: Vec<u32>,
        path: &str,
    ) -> Result<Option<GeneSelection>, CytoplexError> {
        let unchanged = selected.len() == self.positions.len()
            && selected
                .iter()
                .enumerate()
                .all(|(new, old)| *old as usize == new);
        if unchanged {
            return Ok(None);
        }
        let indices = selected.iter().map(|old| *old as IdxSize).collect();
        self.table = self
            .table
            .take(&IdxCa::from_vec("genes".into(), indices))
            .map_err(|error| corrupt(path, error.to_string()))?;
        let old_count = self.positions.len();
        self.positions = selected
            .iter()
            .map(|old| self.positions[*old as usize])
            .collect();
        Ok(Some(GeneSelection::new(&selected, old_count)))
    }
}

/// What a gene step does.
#[derive(Debug, Clone)]
pub(crate) enum GeneStepKind {
    /// `filter_genes`: keep the genes where it is true.
    Filter(Prepared),
    /// `select_genes`: these gene IDs, in this order.
    Select(Vec<String>),
    /// `with_genes`: each column's name, expression and declared dtype.
    Columns(Vec<(String, Prepared, ColumnDtype)>),
    /// `join_genes`: columns given by value, matched by gene ID.
    Join(JoinTable),
}

impl GeneStepKind {
    /// Its expressions.
    pub(crate) fn prepared(&self) -> Vec<&Prepared> {
        match self {
            Self::Filter(predicate) => vec![predicate],
            Self::Select(_) | Self::Join(_) => Vec::new(),
            Self::Columns(columns) => columns.iter().map(|(_, prepared, _)| prepared).collect(),
        }
    }

    /// Its expressions, to change (`.recompute()` leaves replaced by their recipes).
    pub(crate) fn prepared_mut(&mut self) -> Vec<&mut Prepared> {
        match self {
            Self::Filter(predicate) => vec![predicate],
            Self::Select(_) | Self::Join(_) => Vec::new(),
            Self::Columns(columns) => columns
                .iter_mut()
                .map(|(_, prepared, _)| prepared)
                .collect(),
        }
    }

    /// The cell profiles its expressions read: (layer, cell ID), without repeats.
    pub(crate) fn profiles(&self) -> Vec<(String, String)> {
        let prepared = self.prepared();
        let mut profiles = Vec::new();
        for leaf in prepared.iter().flat_map(|prepared| &prepared.leaves) {
            if let Source::Profile {
                layer: Some(layer),
                cell_id,
            } = leaf
            {
                let profile = (layer.clone(), cell_id.clone());
                if !profiles.contains(&profile) {
                    profiles.push(profile);
                }
            }
        }
        profiles
    }

    /// The layers its per-gene QC metrics read (task 6.13), without repeats.
    pub(crate) fn qc_layers(&self) -> Vec<String> {
        let prepared = self.prepared();
        let mut layers = Vec::new();
        for leaf in prepared.iter().flat_map(|prepared| &prepared.leaves) {
            if let Source::GeneQc {
                layer: Some(layer), ..
            } = leaf
                && !layers.contains(layer)
            {
                layers.push(layer.clone());
            }
        }
        layers
    }

    /// Run the step on `genes`, with the profiles of [`GeneStepKind::profiles`]
    /// (`profiles[i]` the values of the `i`-th, one per gene present), the per-gene
    /// QC counts of each layer of [`GeneStepKind::qc_layers`] and the rows of
    /// the gene embeddings its leaves read (by name; task 5.11). Returns the operator
    /// for later blocks if the genes change.
    ///
    /// # Errors
    /// - `CP-E210` if `select_genes` lists a gene an earlier step removed.
    /// - `CP-E205` if an ordered column is compared with a label it does not have.
    /// - `CP-E113` if an expression cannot be evaluated or cast over the gene table.
    pub(crate) fn apply(
        &self,
        genes: &mut Genes,
        profiles: &[((String, String), Series)],
        counts: &[(String, GeneCounts)],
        embeddings: &[(String, Arc<Rows>)],
        store: &str,
    ) -> Result<Option<GeneSelection>, CytoplexError> {
        let path = format!("{store}/features.parquet");
        let evaluate = |prepared: &Prepared, genes: &Genes| {
            let leaves = prepared
                .leaves
                .iter()
                .map(|leaf| match leaf {
                    Source::Profile {
                        layer: Some(layer),
                        cell_id,
                    } => profiles
                        .iter()
                        .find(|((known_layer, known_cell), _)| {
                            known_layer == layer && known_cell == cell_id
                        })
                        .map(|(_, values)| values.clone())
                        .ok_or_else(|| corrupt(&path, format!("no profile of cell '{cell_id}'"))),
                    Source::GeneQc {
                        layer: Some(layer),
                        metric,
                    } => counts
                        .iter()
                        .find(|(known, _)| known == layer)
                        .map(|(_, counts)| counts.values(*metric))
                        .ok_or_else(|| corrupt(&path, format!("no QC counts of layer '{layer}'"))),
                    Source::Embedding { name, component } => embeddings
                        .iter()
                        .find(|(known, _)| known == name)
                        .ok_or_else(|| corrupt(&path, format!("no rows of embedding '{name}'")))
                        .and_then(|(_, rows)| {
                            let component = usize::try_from(*component).unwrap_or(usize::MAX);
                            embedding_values("gene_embedding", rows, component, &genes.positions)
                        }),
                    other => Err(corrupt(
                        &path,
                        format!("unexpected gene expression leaf {other:?}"),
                    )),
                })
                .collect::<Result<Vec<_>, CytoplexError>>()?;
            let frame = genes
                .table
                .select(prepared.columns.iter().map(String::as_str))
                .map_err(|error| corrupt(&path, error.to_string()))?;
            let frame = if frame.width() == 0 {
                DataFrame::empty_with_height(genes.len())
            } else {
                frame
            };
            prepared.evaluate::<GeneAxis>(frame, leaves, &path)
        };
        match self {
            Self::Filter(predicate) => {
                let keep = mask(&evaluate(predicate, genes)?, &path)?;
                let selected = keep
                    .iter()
                    .enumerate()
                    .filter(|(_, kept)| **kept)
                    .map(|(position, _)| position as u32)
                    .collect();
                genes.select(selected, &path)
            }
            Self::Select(ids) => {
                let selected = ids
                    .iter()
                    .map(|id| {
                        genes
                            .position(id)
                            .ok_or_else(|| CytoplexError::UnknownName {
                                kind: "gene".to_owned(),
                                name: id.clone(),
                                expression: format!("select_genes([{} IDs])", ids.len()),
                                problem: "an earlier step (a gene filter or selection) removed it"
                                    .to_owned(),
                                suggestions: Box::default(),
                            })
                    })
                    .collect::<Result<Vec<_>, CytoplexError>>()?;
                genes.select(selected, &path)
            }
            Self::Columns(columns) => {
                let values = columns
                    .iter()
                    .map(|(name, prepared, dtype)| {
                        cast(evaluate(prepared, genes)?, name, dtype, &path)
                    })
                    .collect::<Result<Vec<_>, CytoplexError>>()?;
                genes.add_columns(values, &path)?;
                Ok(None)
            }
            Self::Join(join) => {
                let values = genes.joined(join, &path)?;
                genes.add_columns(values, &path)?;
                Ok(None)
            }
        }
    }
}

fn corrupt(path: &str, problem: String) -> CytoplexError {
    CytoplexError::CorruptTable {
        path: path.to_owned(),
        problem,
    }
}

/// What one pass over the stream below a gene step gives its expressions.
#[derive(Debug, Clone)]
pub(crate) struct GeneInputs {
    /// The profile of each cell asked for, one value per gene present (absent entries
    /// are 0, R9), in the layer's dtype; `None` for a cell the stream does not carry.
    pub(crate) profiles: Vec<Option<Series>>,
    /// The per-gene counts of each layer asked for (task 6.13), over the stream's
    /// cells.
    pub(crate) counts: Vec<GeneCounts>,
}

impl GeneInputs {
    fn empty(profiles: usize, layers: usize, n_features: usize) -> Self {
        Self {
            profiles: vec![None; profiles],
            counts: vec![GeneCounts::empty(n_features); layers],
        }
    }

    /// The inputs of `self`'s cells followed by `right`'s.
    fn combine(self, right: Self) -> Self {
        Self {
            profiles: self
                .profiles
                .into_iter()
                .zip(right.profiles)
                .map(|(left, right)| left.or(right))
                .collect(),
            counts: self
                .counts
                .into_iter()
                .zip(right.counts)
                .map(|(left, right)| left.combine(right))
                .collect(),
        }
    }
}

/// One pass over `source`'s stream for a gene step: the profile of each cell of
/// `wanted` ((layer, store position)) and the per-gene QC counts of each layer of
/// `qc_layers` over the `n_features` genes present, as a deterministic reduction (5.6:
/// the same bits on any thread count and block size).
///
/// # Errors
/// Any error of the stream; `CP-E109` if a block lacks a layer asked for and
/// `CP-E117` if its genes are not the `n_features` present (cytoplex bugs, reported).
pub(crate) fn collect_inputs<S>(
    source: &StreamSource<S>,
    thread_pool: &rayon::ThreadPool,
    wanted: &[(String, u64)],
    qc_layers: &[String],
    n_features: usize,
) -> Result<GeneInputs, CytoplexError>
where
    S: ?Sized + ReadableStorageTraits + Send + Sync + 'static,
{
    let empty = || GeneInputs::empty(wanted.len(), qc_layers.len(), n_features);
    let found = thread_pool.install(|| {
        reduce_blocks(
            source,
            false,
            empty,
            |inputs: &mut GeneInputs, block| {
                for (slot, (layer, cell)) in inputs.profiles.iter_mut().zip(wanted) {
                    if let Some(row) = block.cells.iter().position(|known| known == cell) {
                        *slot = Some(dense_row(layer_of(block, layer, &source.store)?, row));
                    }
                }
                for (counts, layer) in inputs.counts.iter_mut().zip(qc_layers) {
                    counts.fold(layer_of(block, layer, &source.store)?)?;
                }
                Ok(())
            },
            GeneInputs::combine,
        )
    })?;
    Ok(found.unwrap_or_else(empty))
}

/// Layer `name` of `block`; `CP-E109` if the stream does not carry it.
fn layer_of<'a>(
    block: &'a PipelineBlock,
    name: &str,
    store: &str,
) -> Result<&'a CellBlock, CytoplexError> {
    block
        .layers
        .get(name)
        .ok_or_else(|| CytoplexError::MissingMember {
            kind: "layer".to_owned(),
            name: name.to_owned(),
            store: store.to_owned(),
            suggestions: Box::default(),
        })
}

/// Row `row` of `block` as a dense series over its genes.
fn dense_row(block: &CellBlock, row: usize) -> Series {
    let range = block.indptr()[row] as usize..block.indptr()[row + 1] as usize;
    let indices = &block.indices()[range.clone()];
    let n_features = block.n_features() as usize;
    match block.data() {
        CellValues::F32(values) => {
            let mut dense = vec![0.0_f32; n_features];
            for (index, value) in indices.iter().zip(&values[range]) {
                dense[*index as usize] = *value;
            }
            Series::new("".into(), dense)
        }
        // `uint32` profiles are `Float64` for arithmetic (exact; see
        // `cell_steps::widen`).
        CellValues::U32(values) => {
            let mut dense = vec![0.0_f64; n_features];
            for (index, value) in indices.iter().zip(&values[range]) {
                dense[*index as usize] = f64::from(*value);
            }
            Series::new("".into(), dense)
        }
    }
}

/// Remaps the genes of every block: keeps the selected genes, at their new positions.
#[derive(Debug, Clone)]
pub(crate) struct GeneSelection {
    /// The new position of each old gene; `u32::MAX` for a gene dropped.
    new_of_old: Arc<[u32]>,
    n_features: u64,
    /// Whether the kept genes keep their relative order (no sort needed).
    in_order: bool,
}

impl GeneSelection {
    /// Keep the old genes `selected`, gene `selected[j]` becoming gene `j`; `old_count`
    /// genes before. `selected` has no repeats (the plan refuses repeated IDs).
    pub(crate) fn new(selected: &[u32], old_count: usize) -> Self {
        let mut new_of_old = vec![u32::MAX; old_count];
        for (new, old) in selected.iter().enumerate() {
            new_of_old[*old as usize] = new as u32;
        }
        Self {
            new_of_old: new_of_old.into(),
            n_features: selected.len() as u64,
            in_order: selected.windows(2).all(|pair| pair[0] < pair[1]),
        }
    }

    /// The old genes it keeps, increasing.
    pub(crate) fn old_genes(&self) -> impl Iterator<Item = u32> + '_ {
        self.new_of_old
            .iter()
            .zip(0_u32..)
            .filter(|(new, _)| **new != u32::MAX)
            .map(|(_, old)| old)
    }

    /// `block` over the selected genes.
    ///
    /// # Errors
    /// `CP-E117` if a layer's genes do not match the selection (a cytoplex bug).
    pub(crate) fn apply(
        &self,
        mut block: PipelineBlock,
        pool: &CellBlockPool,
    ) -> Result<PipelineBlock, CytoplexError> {
        let layers = std::mem::take(&mut block.layers);
        for (name, layer) in layers {
            let selected = self.remap(&layer, pool)?;
            pool.recycle(layer);
            block.layers.insert(name, selected);
        }
        Ok(block)
    }

    fn remap(&self, layer: &CellBlock, pool: &CellBlockPool) -> Result<CellBlock, CytoplexError> {
        if layer.n_features() != self.new_of_old.len() as u64 {
            return Err(CytoplexError::InvalidCellBlock {
                context: "select genes".to_owned(),
                problem: format!(
                    "a block of {} genes reaches a selection over {}",
                    layer.n_features(),
                    self.new_of_old.len()
                ),
            });
        }
        let mut parts = pool.take(layer.dtype());
        parts.indptr.push(0);
        let indptr = layer.indptr();
        let indices = layer.indices();
        let mut row_entries: Vec<(u32, usize)> = Vec::new();
        for row in 0..layer.n_rows() {
            let range = indptr[row] as usize..indptr[row + 1] as usize;
            row_entries.clear();
            row_entries.extend(range.filter_map(|entry| {
                let new = self.new_of_old[indices[entry] as usize];
                (new != u32::MAX).then_some((new, entry))
            }));
            if !self.in_order {
                row_entries.sort_unstable_by_key(|(new, _)| *new);
            }
            for (new, _) in &row_entries {
                parts.indices.push(*new);
            }
            match (&mut parts.data, layer.data()) {
                (CellData::F32(out), CellValues::F32(values)) => {
                    for (_, entry) in &row_entries {
                        out.push(values[*entry]);
                    }
                }
                (CellData::U32(out), CellValues::U32(values)) => {
                    for (_, entry) in &row_entries {
                        out.push(values[*entry]);
                    }
                }
                _ => unreachable!("the pool's parts take the layer's dtype"),
            }
            parts.indptr.push(parts.indices.len() as u64);
        }
        CellBlock::from_parts(parts, self.n_features)
    }
}

/// The layers a gene step's pass reads: its profiles' and its QC metrics'.
pub(crate) fn pass_layers(profiles: &[(String, String)], qc_layers: &[String]) -> BTreeSet<String> {
    profiles
        .iter()
        .map(|(layer, _)| layer)
        .chain(qc_layers)
        .cloned()
        .collect()
}
