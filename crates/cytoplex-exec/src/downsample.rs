//! `downsample_counts` in the executor (issue #86): counts drawn without replacement.
//!
//! Does: keep the target of a cell's counts, each count as likely as any other: the entries
//! of a row in turn take their share of the draw (`hypergeometric.rs`), from a random stream
//! of the seed and the cell's store position alone, so blocks and threads change nothing
//! (R11). With a target for the matrix, one pass takes the total of every cell, the target is
//! shared out over the cells the same way, and each cell is drawn down to its share. The
//! layer written is `uint32` without zeros.
//! Does not: follow the draws of scanpy, which restarts one random stream for every cell, so
//! that equal cells are always drawn alike (deviations.md).

use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::CountTarget;
use cytoplex_store::{CellBlock, CellData, CellValues, ValueDtype};

use crate::cell_block_pool::CellBlockPool;
use crate::hypergeometric::hypergeometric;
use crate::kernels::KernelValue;
use crate::pearson::is_count;
use crate::pipeline_block::PipelineBlock;
use crate::umap_spectral::Draws;

/// Tells this step's random streams from others of the same seed.
const PURPOSE: u64 = 0x646F_776E;
/// The stream that shares a target out over the cells; a store position is a `u32`.
const SHARES: u64 = u64::MAX;

/// The statistics pass of a target for the matrix: each cell's total.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct CellCounts {
    /// Store positions, in cell order.
    cells: Vec<u64>,
    counts: Vec<u64>,
    /// The first value that is not a count.
    refused: Option<f64>,
}

impl CellCounts {
    /// `self` (the cells before) and `right` (the cells after) as one.
    pub(crate) fn combine(&mut self, right: Self) {
        self.cells.extend(right.cells);
        self.counts.extend(right.counts);
        self.refused = self.refused.or(right.refused);
    }

    /// Add the rows of `layer`, the cells of `block`.
    pub(crate) fn fold(&mut self, layer: &CellBlock, block: &PipelineBlock) {
        self.cells.extend_from_slice(&block.cells);
        match layer.data() {
            CellValues::F32(values) => self.add(layer.indptr(), values),
            CellValues::U32(values) => self.add(layer.indptr(), values),
        }
    }

    fn add<T: KernelValue>(&mut self, indptr: &[u64], values: &[T]) {
        for row in indptr.windows(2) {
            let mut total = 0;
            for value in &values[row[0] as usize..row[1] as usize] {
                match count(value.to_f64()) {
                    Ok(value) => total += u64::from(value),
                    Err(value) => self.refused = self.refused.or(Some(value)),
                }
            }
            self.counts.push(total);
        }
    }

    /// The refusal if `layer` held a value that is not a count.
    ///
    /// # Errors
    /// `CP-E215`.
    pub(crate) fn check_values(&self, layer: &str) -> Result<(), CytoplexError> {
        self.refused
            .map_or(Ok(()), |value| Err(not_a_count(layer, value)))
    }
}

/// `value` as a count that a `uint32` layer holds, or `value` if it is none.
fn count(value: f64) -> Result<u32, f64> {
    if is_count(value) && value <= f64::from(u32::MAX) {
        // A whole number in range.
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        return Ok(value as u32);
    }
    Err(value)
}

fn not_a_count(layer: &str, value: f64) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: "downsample_counts".to_owned(),
        parameter: "layer".to_owned(),
        value: format!("'{layer}'"),
        problem: format!(
            "counts are drawn one by one, but the layer holds {value}, which is not a count"
        ),
        accepted: "a layer of raw counts (non-negative integers), such as the 'counts' layer \
                   before normalize_total and log1p"
            .to_owned(),
    }
}

/// What `downsample_counts` kept of the matrix.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownsampleStatistics {
    total: Option<u64>,
}

impl DownsampleStatistics {
    /// The counts of the matrix before the draw; `None` with a target per cell, which does
    /// not need them.
    pub fn total(&self) -> Option<u64> {
        self.total
    }
}

/// How many counts each cell keeps at most.
#[derive(Debug, Clone)]
enum Kept {
    /// The same number for every cell.
    Same(u64),
    /// Each cell's share, at the place of its store position among those of the pass.
    Shares(Arc<CellCounts>),
}

/// The apply pass: writes layer `into` from layer `layer`.
#[derive(Debug, Clone)]
pub(crate) struct DownsampleMap {
    layer: String,
    into: String,
    seed: u64,
    kept: Kept,
}

impl DownsampleMap {
    /// The map for `target`, sharing a target for the matrix out over the cells of `totals`
    /// (empty with a target per cell).
    pub(crate) fn new(
        layer: String,
        into: String,
        target: CountTarget,
        seed: u64,
        mut totals: CellCounts,
    ) -> (Self, DownsampleStatistics) {
        // Two draws in a row with one seed and two targets are unrelated.
        let (kind, counts) = match target {
            CountTarget::PerCell(counts) => (0, counts),
            CountTarget::Total(counts) => (1, counts),
        };
        let seed = [kind, counts]
            .into_iter()
            .fold(Draws::new(seed, PURPOSE).next_u64(), |seed, part| {
                Draws::new(seed, part).next_u64()
            });
        let (kept, total) = match target {
            CountTarget::PerCell(counts) => (Kept::Same(counts), None),
            CountTarget::Total(target) => {
                let total: u64 = totals.counts.iter().sum();
                let (mut others, mut left) = (total, target.min(total));
                let mut draws = Draws::new(seed, SHARES);
                for counts in &mut totals.counts {
                    others -= *counts;
                    *counts = hypergeometric(&mut draws, *counts, others, left);
                    left -= *counts;
                }
                (Kept::Shares(Arc::new(totals)), Some(total))
            }
        };
        let map = Self {
            layer,
            into,
            seed,
            kept,
        };
        (map, DownsampleStatistics { total })
    }

    /// The layer it reads (task 5.16).
    pub(crate) fn input_layer(&self) -> &str {
        &self.layer
    }

    /// Write the drawn counts into `block` (replacing a layer of the same name).
    ///
    /// # Errors
    /// `CP-E215` for a value that is not a count; `CP-E109` if the input layer is not in the
    /// block, `CP-E117` for a cell the statistics pass did not see (never for a plan built by
    /// cytoplex).
    pub(crate) fn apply(
        &self,
        mut block: PipelineBlock,
        pool: &CellBlockPool,
        store: &str,
    ) -> Result<PipelineBlock, CytoplexError> {
        let input = block
            .layers
            .get(&self.layer)
            .ok_or_else(|| CytoplexError::MissingMember {
                kind: "layer".to_owned(),
                name: self.layer.clone(),
                store: store.to_owned(),
                suggestions: Box::default(),
            })?;
        let mut parts = pool.take(ValueDtype::U32);
        if let CellData::U32(data) = &mut parts.data {
            // A row gains no entry.
            parts.indptr.reserve(block.cells.len() + 1);
            let mut keep = |feature, value| {
                parts.indices.push(feature);
                data.push(value);
            };
            parts.indptr.push(0);
            let mut end = 0;
            for (&cell, row) in block.cells.iter().zip(input.indptr().windows(2)) {
                let entries = row[0] as usize..row[1] as usize;
                let features = &input.indices()[entries.clone()];
                end += match input.data() {
                    CellValues::F32(values) => {
                        self.draw(cell, features, &values[entries], &mut keep)
                    }
                    CellValues::U32(values) => {
                        self.draw(cell, features, &values[entries], &mut keep)
                    }
                }?;
                parts.indptr.push(end);
            }
        }
        let output = CellBlock::from_parts(parts, input.n_features())?;
        if let Some(replaced) = block.layers.insert(self.into.clone(), output) {
            pool.recycle(replaced);
        }
        Ok(block)
    }

    /// The counts cell `cell` keeps at most.
    fn kept_of(&self, cell: u64) -> Result<u64, CytoplexError> {
        match &self.kept {
            Kept::Same(counts) => Ok(*counts),
            Kept::Shares(shares) => shares
                .cells
                .binary_search(&cell)
                .map(|place| shares.counts[place])
                .map_err(|_| CytoplexError::InvalidCellBlock {
                    context: "downsample_counts apply pass".to_owned(),
                    problem: format!("the statistics pass did not see the cell at {cell}"),
                }),
        }
    }

    /// Call `keep` with each entry of a cell's row that keeps a count, and how many; the
    /// number of those entries.
    fn draw<T: KernelValue>(
        &self,
        cell: u64,
        features: &[u32],
        values: &[T],
        mut keep: impl FnMut(u32, u32),
    ) -> Result<u64, CytoplexError> {
        let checked =
            |value: &T| count(value.to_f64()).map_err(|value| not_a_count(&self.layer, value));
        let mut others = 0;
        for value in values {
            others += u64::from(checked(value)?);
        }
        let mut left = self.kept_of(cell)?.min(others);
        let mut draws = Draws::new(self.seed, cell);
        let mut entries = 0;
        for (&feature, value) in features.iter().zip(values) {
            if left == 0 {
                break;
            }
            let value = checked(value)?;
            others -= u64::from(value);
            let drawn = hypergeometric(&mut draws, u64::from(value), others, left);
            left -= drawn;
            if drawn > 0 {
                // At most `value`.
                #[allow(clippy::cast_possible_truncation)]
                keep(feature, drawn as u32);
                entries += 1;
            }
        }
        Ok(entries)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use polars::prelude::DataFrame;

    use super::*;

    /// `n` cells at the store positions from `first`, each with counts 10, a stored 0, 30, 60.
    fn block(first: u64, n: u64) -> PipelineBlock {
        let rows = n as usize;
        let layer = CellBlock::from_u32(
            (0..=n).map(|row| row * 4).collect(),
            [0, 1, 3, 4].repeat(rows),
            [10, 0, 30, 60].repeat(rows),
            5,
        )
        .unwrap();
        PipelineBlock {
            cell_block: 0,
            cells: (first..first + n).collect(),
            layers: BTreeMap::from([("counts".to_owned(), layer)]),
            columns: DataFrame::empty_with_height(rows),
        }
    }

    fn totals(blocks: &[PipelineBlock]) -> CellCounts {
        let mut totals = CellCounts::default();
        for block in blocks {
            let mut leaf = CellCounts::default();
            leaf.fold(&block.layers["counts"], block);
            totals.combine(leaf);
        }
        totals
    }

    /// The rows drawn, dense over the 5 features.
    fn run(target: CountTarget, seed: u64, blocks: Vec<PipelineBlock>) -> Vec<[u64; 5]> {
        let totals = match target {
            CountTarget::PerCell(_) => CellCounts::default(),
            CountTarget::Total(_) => totals(&blocks),
        };
        let (map, _) =
            DownsampleMap::new("counts".to_owned(), "d".to_owned(), target, seed, totals);
        let mut rows = Vec::new();
        for block in blocks {
            let block = map.apply(block, &CellBlockPool::new(1), "store").unwrap();
            let layer = &block.layers["d"];
            let CellValues::U32(values) = layer.data() else {
                panic!("the drawn counts are uint32");
            };
            assert!(values.iter().all(|&value| value > 0));
            for row in layer.indptr().windows(2) {
                let mut dense = [0; 5];
                for entry in row[0] as usize..row[1] as usize {
                    dense[layer.indices()[entry] as usize] = u64::from(values[entry]);
                }
                rows.push(dense);
            }
        }
        rows
    }

    #[test]
    fn a_cell_keeps_its_target_in_proportion() {
        let rows = run(CountTarget::PerCell(20), 0, vec![block(0, 5_000)]);
        let mut sums = [0; 5];
        for row in &rows {
            assert_eq!(row.iter().sum::<u64>(), 20);
            for (sum, value) in sums.iter_mut().zip(row) {
                *sum += value;
            }
        }
        // Means 2, 0, 0, 6 and 12 of 5,000 cells, with standard errors of at most 0.03.
        for (sum, mean) in sums.into_iter().zip([2.0, 0.0, 0.0, 6.0, 12.0]) {
            assert!((sum as f64 / 5_000.0 - mean).abs() < 0.12, "{sums:?}");
        }
        // Equal cells are drawn apart (scanpy draws them alike).
        assert!(rows.iter().any(|row| *row != rows[0]));
    }

    #[test]
    fn a_cell_with_fewer_counts_keeps_its_own() {
        for target in [100, 101, u64::MAX] {
            let rows = run(CountTarget::PerCell(target), 0, vec![block(0, 3)]);
            assert_eq!(rows, vec![[10, 0, 0, 30, 60]; 3]);
        }
        let rows = run(CountTarget::Total(300), 0, vec![block(0, 3)]);
        assert_eq!(rows, vec![[10, 0, 0, 30, 60]; 3]);
    }

    #[test]
    fn the_matrix_keeps_its_target() {
        let rows = run(CountTarget::Total(12_345), 3, vec![block(0, 1_000)]);
        let of_cells: Vec<u64> = rows.iter().map(|row| row.iter().sum()).collect();
        assert_eq!(of_cells.iter().sum::<u64>(), 12_345);
        // Each cell's share is 12.3 on average with a variance of 10.8.
        let mean = 12.345;
        let variance = of_cells
            .iter()
            .map(|&counts| (counts as f64 - mean).powi(2))
            .sum::<f64>()
            / 1_000.0;
        assert!((8.5..13.5).contains(&variance), "{variance}");
    }

    #[test]
    fn blocks_change_nothing_and_seeds_and_targets_do() {
        for target in [CountTarget::PerCell(20), CountTarget::Total(500)] {
            let whole = run(target, 7, vec![block(0, 100)]);
            assert_eq!(whole, run(target, 7, vec![block(0, 33), block(33, 67)]));
            assert_ne!(whole, run(target, 8, vec![block(0, 100)]));
        }
    }

    #[test]
    fn a_value_that_is_not_a_count_is_refused() {
        for value in [-1.0_f32, 0.5, f32::NAN, f32::INFINITY, 1e10] {
            let layer = CellBlock::from_f32(vec![0, 1], vec![0], vec![value], 1).unwrap();
            let mut block = block(0, 1);
            block.layers.insert("counts".to_owned(), layer);
            let refused = totals(std::slice::from_ref(&block)).check_values("counts");
            assert_eq!(refused.unwrap_err().code(), "CP-E215");
            let (map, _) = DownsampleMap::new(
                "counts".to_owned(),
                "d".to_owned(),
                CountTarget::PerCell(1),
                0,
                CellCounts::default(),
            );
            let error = map.apply(block, &CellBlockPool::new(1), "store");
            assert_eq!(error.unwrap_err().code(), "CP-E215");
        }
    }
}
