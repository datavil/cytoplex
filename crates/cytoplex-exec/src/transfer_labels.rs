//! `transfer_labels` in the executor (issue #88): scanpy's `tl.ingest` from a reference
//! store.
//!
//! Does: project each row of the layer into the reference's PCA as it streams by
//! ([`TransferAccumulator::fold`]): the sum over its stored values of the value (scaled as
//! the reference's were) times the feature's loadings, in `f64`, less the reference's
//! centring, rounded once to `float32`. Check that the layer is normalized as the
//! reference's ([`LayerFacts`]). Then find each cell's nearest reference cells
//! (`neighbors_between.rs`) and count their labels: the most frequent one, the first
//! category of equal ones, and the share of all the neighbours that have it. A reference
//! cell without a label takes its place among the neighbours and votes for none. Every cell
//! is computed alone, so the bits do not depend on threads or blocks (R11).
//! Does not: read the reference (`transfer_reference.rs`), or hold more of the new cells
//! than their coordinates.

use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::TransferLabels;
use cytoplex_store::{CellBlock, CellValues};
use rayon::prelude::*;

use crate::cell_values::CellValueColumn;
use crate::cluster_labels::ClusterLabels;
use crate::kernels::KernelValue;
use crate::neighbors_between::nearest_between;
use crate::operator::Operator;
use crate::pipeline_block::PipelineBlock;
use crate::run_control::RunControl;
use crate::transfer_reference::{NOT_USED, Projection, Reference, unusable};

const METHOD: &str = "transfer_labels";

/// How far two sums of a cell may differ, relative to the larger, and count as the same
/// total: `float32` values of a normalized cell sum to it within about 1e-5.
const SAME_TOTAL: f64 = 1e-3;

/// The cells whose sums must agree before they count as normalized to one total.
const CELLS_OF_A_TOTAL: u64 = 10;

/// The least and largest sum of a cell, over cells with a value.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Sums {
    least: f64,
    most: f64,
}

impl Sums {
    fn combine(&mut self, other: &Self) {
        self.least = self.least.min(other.least);
        self.most = self.most.max(other.most);
    }

    /// The total every cell sums to, if they agree.
    fn total(&self) -> Option<f64> {
        let agree = self.most.is_finite() && self.most - self.least <= SAME_TOTAL * self.most;
        (agree && self.most > 0.0).then_some(self.most)
    }
}

impl Default for Sums {
    fn default() -> Self {
        Self {
            least: f64::INFINITY,
            most: f64::NEG_INFINITY,
        }
    }
}

/// What tells how a layer was normalized.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub(crate) struct LayerFacts {
    /// Cells with a value.
    n_cells: u64,
    has_fraction: bool,
    pub(crate) has_negative: bool,
    /// The sums of each cell's values.
    values: Sums,
    /// The sums of `exp(value) - 1`: the cell's total before a `log1p`.
    before_log1p: Sums,
}

impl LayerFacts {
    /// Of the rows of `block`.
    pub(crate) fn of(block: &CellBlock) -> Self {
        match block.data() {
            CellValues::F32(values) => Self::of_values(block, values),
            CellValues::U32(values) => Self::of_values(block, values),
        }
    }

    fn of_values<T: KernelValue>(block: &CellBlock, values: &[T]) -> Self {
        let mut facts = Self::default();
        for bounds in block.indptr().windows(2) {
            let row = &values[bounds[0] as usize..bounds[1] as usize];
            if row.is_empty() {
                continue;
            }
            let (mut sum, mut before_log1p) = (0.0, 0.0);
            for value in row {
                let value = value.to_f64();
                facts.has_fraction |= value.fract() != 0.0;
                facts.has_negative |= value < 0.0;
                sum += value;
                before_log1p += value.exp_m1();
            }
            facts.n_cells += 1;
            facts.values.combine(&Sums {
                least: sum,
                most: sum,
            });
            facts.before_log1p.combine(&Sums {
                least: before_log1p,
                most: before_log1p,
            });
        }
        facts
    }

    pub(crate) fn combine(&mut self, other: &Self) {
        self.n_cells += other.n_cells;
        self.has_fraction |= other.has_fraction;
        self.has_negative |= other.has_negative;
        self.values.combine(&other.values);
        self.before_log1p.combine(&other.before_log1p);
    }

    /// Why a layer of these facts does not compare with the reference's layer `of_reference`,
    /// and what to do, if it can be told.
    fn differs_from(&self, of_reference: &Self) -> Option<(String, String)> {
        if self.n_cells == 0 || of_reference.n_cells == 0 {
            return None;
        }
        let whole = |facts: &Self| {
            if facts.has_fraction {
                "normalized values"
            } else {
                "whole numbers"
            }
        };
        if self.has_fraction != of_reference.has_fraction {
            return Some((
                format!(
                    "its pca read {}, and the layer of the new cells holds {}",
                    whole(of_reference),
                    whole(self)
                ),
                "pass the layer of the new cells that was made as the reference's".to_owned(),
            ));
        }
        if of_reference.n_cells < CELLS_OF_A_TOTAL {
            return None;
        }
        // The totals the reference was normalized to, before log1p or without one.
        let (kind, total, sums, steps) = if let Some(total) = of_reference.before_log1p.total() {
            let steps = format!("normalize_total({}).log1p()", rounded(total));
            (" before log1p", total, &self.before_log1p, steps)
        } else {
            let total = of_reference.values.total()?;
            let steps = format!("normalize_total({}) without log1p", rounded(total));
            ("", total, &self.values, steps)
        };
        // The reference was not logged, and these were.
        if kind.is_empty()
            && self.n_cells >= CELLS_OF_A_TOTAL
            && sums.total().is_none()
            && self.before_log1p.total().is_some()
        {
            return Some((
                "its pca read values without log1p, and the layer of the new cells has one"
                    .to_owned(),
                format!("give the new cells the same steps, {steps}, over all their genes"),
            ));
        }
        // Fewer genes than were normalized over sum to less, never to more.
        let found = if sums.most > total * (1.0 + SAME_TOTAL) {
            sums.most
        } else {
            let all = (self.n_cells >= CELLS_OF_A_TOTAL)
                .then(|| sums.total())
                .flatten()?;
            if all >= total * (1.0 - SAME_TOTAL) {
                return None;
            }
            all
        };
        Some((
            format!(
                "each of its cells sums to {}{kind}, and a new cell sums to {}",
                rounded(total),
                rounded(found)
            ),
            format!("normalize the new cells over all their genes as the reference: {steps}"),
        ))
    }
}

/// `value` to five digits, without a fraction it does not need.
fn rounded(value: f64) -> String {
    if !value.is_finite() || value.abs() >= 1e15 {
        return format!("{value:.1e}");
    }
    let digits = (4 - value.abs().max(1.0).log10().floor() as i32).max(0) as usize;
    let text = format!("{value:.digits$}");
    match text.contains('.') {
        true => text.trim_end_matches('0').trim_end_matches('.').to_owned(),
        false => text,
    }
}

/// The projected rows of one part of the stream.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct ProjectedRows {
    cells: Vec<u64>,
    rows: Vec<f32>,
    facts: LayerFacts,
}

impl ProjectedRows {
    pub(crate) fn combine(mut self, mut right: Self) -> Self {
        self.cells.append(&mut right.cells);
        self.rows.append(&mut right.rows);
        self.facts.combine(&right.facts);
        self
    }
}

/// The pass of `transfer_labels`: how cells are projected, and those that were.
#[derive(Debug, Clone)]
pub(crate) struct TransferAccumulator {
    layer: String,
    params: TransferLabels,
    reference: Arc<Reference>,
    projection: Arc<Projection>,
    gathered: ProjectedRows,
}

impl TransferAccumulator {
    /// No cells yet, over the features `ids` (on the current rayon pool).
    ///
    /// # Errors
    /// Those of [`Reference::open`] and [`Reference::projection`].
    pub(crate) fn new(
        layer: &str,
        params: &TransferLabels,
        ids: &[String],
        control: &RunControl,
    ) -> Result<Self, CytoplexError> {
        let reference = Reference::open(&params.reference)?;
        let projection = reference.projection(ids, params.min_overlap, control)?;
        Ok(Self {
            layer: layer.to_owned(),
            params: params.clone(),
            reference: Arc::new(reference),
            projection: Arc::new(projection),
            gathered: ProjectedRows::default(),
        })
    }

    /// Project the rows of `layer` (the input layer of `block`) into `leaf`.
    ///
    /// # Errors
    /// `CP-E117` if the block's features are not the projection's (a cytoplex bug);
    /// `CP-E215` for a value that is negative or not finite.
    pub(crate) fn fold(
        &self,
        leaf: &mut ProjectedRows,
        layer: &CellBlock,
        block: &PipelineBlock,
    ) -> Result<(), CytoplexError> {
        if layer.n_features() as usize != self.projection.places.len() {
            return Err(CytoplexError::InvalidCellBlock {
                context: METHOD.to_owned(),
                problem: format!(
                    "a projection of {} features, a block of {} features",
                    self.projection.places.len(),
                    layer.n_features()
                ),
            });
        }
        leaf.cells.extend_from_slice(&block.cells);
        match layer.data() {
            CellValues::F32(values) => self.project(leaf, layer, values)?,
            CellValues::U32(values) => self.project(leaf, layer, values)?,
        }
        leaf.facts.combine(&LayerFacts::of(layer));
        Ok(())
    }

    fn project<T: KernelValue>(
        &self,
        leaf: &mut ProjectedRows,
        layer: &CellBlock,
        values: &[T],
    ) -> Result<(), CytoplexError> {
        let projection = &*self.projection;
        let width = self.reference.width;
        let mut row = vec![0.0_f64; width];
        for bounds in layer.indptr().windows(2) {
            let entries = bounds[0] as usize..bounds[1] as usize;
            row.copy_from_slice(&projection.of_zeros);
            for (&feature, value) in layer.indices()[entries.clone()]
                .iter()
                .zip(&values[entries])
            {
                let value = value.to_f64();
                if !(value.is_finite() && value >= 0.0) {
                    return Err(CytoplexError::InvalidArgument {
                        function: METHOD.to_owned(),
                        parameter: "layer".to_owned(),
                        value: format!("'{}'", self.layer),
                        problem: format!("it holds the value {value}"),
                        accepted: "a layer normalized cell by cell, such as \
                                   normalize_total().log1p(), before any scaling (the \
                                   reference's own is applied to the new cells)"
                            .to_owned(),
                    });
                }
                let place = projection.places[feature as usize];
                if place == NOT_USED {
                    continue;
                }
                let place = place as usize;
                let transform = &projection.transforms[place];
                let added = transform.apply(value) - transform.apply(0.0);
                let loadings = &projection.loadings[place * width..(place + 1) * width];
                for (sum, loading) in row.iter_mut().zip(loadings) {
                    *sum += added * loading;
                }
            }
            #[allow(clippy::cast_possible_truncation)]
            leaf.rows.extend(row.iter().map(|&value| value as f32));
        }
        Ok(())
    }

    /// Take the pass's rows.
    pub(crate) fn end_pass(&mut self, reduced: Option<ProjectedRows>) {
        self.gathered = reduced.unwrap_or_default();
    }

    /// Search and vote (on the current rayon pool): what the step found, the operators that
    /// add its columns, and a warning if features of the reference were missing.
    ///
    /// # Errors
    /// `CP-E225` if the layer was not normalized as the reference's; `CP-E215` for a
    /// coordinate too large for `float32`; `CP-E503` if the run was cancelled.
    pub(crate) fn finish(
        self,
        control: &RunControl,
    ) -> Result<(TransferStatistics, [Operator; 2], Option<String>), CytoplexError> {
        let Self {
            layer,
            params,
            reference,
            projection,
            gathered: ProjectedRows { cells, rows, facts },
        } = self;
        let recorded = &params.reference;
        if let Some((problem, fix)) = facts.differs_from(&projection.facts) {
            return Err(unusable(&recorded.path, problem, &fix));
        }
        if !rows.iter().all(|value| value.is_finite()) {
            return Err(CytoplexError::InvalidArgument {
                function: METHOD.to_owned(),
                parameter: "layer".to_owned(),
                value: format!("'{layer}'"),
                problem: "a cell's coordinates are too large for float32".to_owned(),
                accepted: "a layer normalized as the reference's".to_owned(),
            });
        }
        let width = reference.width;
        let used = params
            .n_components
            .and_then(|n| usize::try_from(n).ok())
            .unwrap_or(width);
        // Checked by the plan: from 1 to the reference's cells.
        let k = usize::try_from(params.n_neighbors).unwrap_or(usize::MAX);
        let nearest = if used == width {
            nearest_between(
                &rows,
                &reference.embedding,
                width,
                params.metric,
                k,
                control,
            )?
        } else {
            let leading = |rows: &[f32]| -> Vec<f32> {
                rows.chunks_exact(width)
                    .flat_map(|row| row[..used].iter().copied())
                    .collect()
            };
            let (queries, points) = (leading(&rows), leading(&reference.embedding));
            nearest_between(&queries, &points, used, params.metric, k, control)?
        };
        let n_categories = recorded.categories.len();
        let votes: Vec<(Option<u32>, f32)> = nearest
            .par_chunks(k)
            .map_init(
                || vec![0_u32; n_categories],
                |counts, neighbours| {
                    counts.fill(0);
                    for &neighbour in neighbours {
                        if let Some(label) = reference.labels[neighbour as usize] {
                            counts[label as usize] += 1;
                        }
                    }
                    winner(counts, k)
                },
            )
            .collect();
        let (labels, confidence): (Vec<Option<u32>>, Vec<f32>) = votes.into_iter().unzip();
        let operators = [
            Operator::Labels(ClusterLabels::with_categories(
                &params.into,
                &cells,
                labels.iter().copied(),
                recorded.categories.clone(),
            )?),
            Operator::Values(CellValueColumn::new(
                &params.confidence_into(),
                &cells,
                &confidence,
            )),
        ];
        let warning = (!projection.missing.is_empty()).then(|| {
            let missing = &projection.missing;
            let mut names: Vec<&str> = missing.iter().take(3).map(String::as_str).collect();
            if missing.len() > names.len() {
                names.push("...");
            }
            format!(
                "transfer_labels: {} of the {} features the PCA of the reference '{}' uses are \
                 not in the atlas and count as their mean in the reference ({}), so cells that \
                 differ in them are not told apart by them",
                missing.len(),
                recorded.features.len(),
                recorded.path,
                names.join(", ")
            )
        });
        let statistics = TransferStatistics {
            cells: Arc::new(cells),
            width,
            embedding: Arc::new(rows),
            labels,
            confidence,
        };
        Ok((statistics, operators, warning))
    }
}

/// The category with the most of a cell's `k` votes, the first of equal ones, and its
/// share; no category for a cell without votes.
fn winner(counts: &[u32], k: usize) -> (Option<u32>, f32) {
    let mut best = 0;
    for (category, count) in counts.iter().enumerate() {
        if *count > counts[best] {
            best = category;
        }
    }
    match counts.get(best) {
        Some(&count) if count > 0 => (Some(best as u32), (f64::from(count) / k as f64) as f32),
        _ => (None, 0.0),
    }
}

/// What `transfer_labels` found.
#[derive(Debug, Clone, PartialEq)]
pub struct TransferStatistics {
    pub(crate) cells: Arc<Vec<u64>>,
    pub(crate) width: usize,
    pub(crate) embedding: Arc<Vec<f32>>,
    labels: Vec<Option<u32>>,
    confidence: Vec<f32>,
}

impl TransferStatistics {
    /// The store table position of each cell, in stream order.
    pub fn cells(&self) -> &[u64] {
        &self.cells
    }

    /// The cells in the reference's PCA, row-major.
    pub fn embedding(&self) -> &[f32] {
        &self.embedding
    }

    /// Each cell's label, a position in the reference's categories.
    pub fn labels(&self) -> &[Option<u32>] {
        &self.labels
    }

    /// The share of each cell's neighbours that have its label.
    pub fn confidence(&self) -> &[f32] {
        &self.confidence
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_first_of_the_most_frequent_labels_wins() {
        assert_eq!(winner(&[1, 3, 3, 0], 10), (Some(1), 0.3));
        assert_eq!(winner(&[0, 0, 4], 4), (Some(2), 1.0));
        // No neighbour has a label.
        assert_eq!(winner(&[0, 0], 4), (None, 0.0));
    }

    /// 12 cells whose two values sum to `total`, after `log1p` if asked.
    fn facts(total: f64, log1p: bool) -> LayerFacts {
        let values = (1..=12).flat_map(|cell| {
            let first = total * f64::from(cell) / 13.0;
            [first, total - first].map(|value| {
                let value = if log1p { value.ln_1p() } else { value };
                value as f32
            })
        });
        let indptr = (0..=12).map(|row| row * 2).collect();
        let indices = [0_u32, 1].repeat(12);
        let block = CellBlock::from_f32(indptr, indices, values.collect(), 2).unwrap();
        LayerFacts::of(&block)
    }

    #[test]
    fn layers_of_other_totals_are_told_apart() {
        let reference = facts(1e4, true);
        let problem = |facts: LayerFacts| facts.differs_from(&reference).map(|(why, _)| why);
        assert_eq!(problem(facts(1e4, true)), None);
        let larger = problem(facts(12_345.6, true)).unwrap();
        assert!(larger.contains("sums to 10000 before log1p"), "{larger}");
        assert!(larger.contains("sums to 12346"), "{larger}");
        assert!(problem(facts(500.0, true)).unwrap().contains("sums to 500"));
        // Not logged, though the reference was.
        assert!(problem(facts(1e4, false)).is_some());
        assert!(facts(1e4, true).differs_from(&facts(1e4, false)).is_some());
        // Counts against normalized values.
        let counts = CellBlock::from_u32(vec![0, 1], vec![0], vec![3], 2).unwrap();
        let counts = LayerFacts::of(&counts);
        assert!(problem(counts).unwrap().contains("whole numbers"));
        // Two cells of fewer genes: sums below the total say nothing.
        let mut some = reference;
        some.n_cells = 2;
        some.before_log1p = Sums {
            least: 10.0,
            most: 9000.0,
        };
        assert_eq!(problem(some), None);
    }

    #[test]
    fn totals_are_written_short() {
        assert_eq!(rounded(9999.9999), "10000");
        assert_eq!(rounded(2196.96), "2197");
        assert_eq!(rounded(12.5), "12.5");
        assert_eq!(rounded(0.25), "0.25");
        assert_eq!(rounded(1e6), "1000000");
        assert_eq!(rounded(f64::INFINITY), "inf");
    }
}
