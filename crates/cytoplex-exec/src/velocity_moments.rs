//! `velocity_moments` in the executor (issue #90): one pass that gathers two layers, then an
//! apply pass that averages them over each cell's neighbours.
//!
//! Does: in the steps of scVelo's `pp.moments`, take as neighbours of a cell the cells its
//! row of the graph has a weight above 0 for, and the cell itself, each with the same
//! weight ([`Neighbourhoods`]); keep the rows of both layers reaching the step as compact
//! sparse blocks ([`MomentRows`], one per block of the stream, never joined); and compute
//! the mean of each block's cells as the block streams by ([`MomentMap`]). A mean is summed
//! in `f64` over the neighbours in the order of the cells and rounded once to `float32`, so
//! it does not depend on the blocks or threads (R11). A filter between the graph and the
//! step leaves the graph between the cells that are left, as anndata subsets `obsp`.
//! Held in memory until the run ends: the stored values of both layers and the neighbour
//! lists. The means, which are dense, exist only for the blocks in flight.
//! Does not: build the graph, normalise the layers, or use the graph's weights beyond being
//! above 0 (scVelo's `mode="distances"`; deviations.md).

use std::collections::BTreeSet;
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::VelocityMoments;
use cytoplex_store::{CellBlock, CellData, CellValues, ValueDtype};

use crate::cell_block_pool::CellBlockPool;
use crate::cluster_graph::CellGraph;
use crate::pipeline_block::PipelineBlock;
use crate::run_members::KeyedGraph;

const METHOD: &str = "velocity_moments";

/// The layer `name` of `block`; `CP-E109` if it lacks it (a cytoplex bug, reported).
pub(crate) fn layer_of<'a>(
    block: &'a PipelineBlock,
    name: &str,
    store: &str,
) -> Result<&'a CellBlock, CytoplexError> {
    (block.layers.get(name)).ok_or_else(|| CytoplexError::MissingMember {
        kind: "layer".to_owned(),
        name: name.to_owned(),
        store: store.to_owned(),
        suggestions: Box::default(),
    })
}

/// Refuse a block of `layer`, the argument `parameter` of `function`, that has other
/// features than the stream or holds a value no count or mean of counts can be.
///
/// # Errors
/// `CP-E117` for other features (a cytoplex bug, reported); `CP-E215` for a value that is
/// negative, `NaN` or infinite.
pub(crate) fn check_block(
    function: &str,
    parameter: &str,
    layer: &str,
    block: &CellBlock,
    n_features: usize,
) -> Result<(), CytoplexError> {
    if block.n_features() as usize != n_features {
        return Err(CytoplexError::InvalidCellBlock {
            context: format!("{function} statistics pass"),
            problem: format!(
                "a pass over {n_features} features got a block of {} features",
                block.n_features()
            ),
        });
    }
    let CellValues::F32(values) = block.data() else {
        return Ok(());
    };
    // NaN is in no range.
    match (values.iter()).find(|value| !(0.0..f32::INFINITY).contains(*value)) {
        None => Ok(()),
        Some(value) => Err(CytoplexError::InvalidArgument {
            function: function.to_owned(),
            parameter: parameter.to_owned(),
            value: format!("'{layer}'"),
            problem: format!("it holds the value {value}"),
            accepted: "a layer of finite values of at least 0".to_owned(),
        }),
    }
}

/// The rows of one block of the stream: its cells, and its spliced and unspliced layer.
#[derive(Debug, Clone, PartialEq)]
struct RowBlock {
    cells: Vec<u64>,
    layers: [CellBlock; 2],
}

/// The gathered rows of some cells (a leaf, or leaves combined), in cell order.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct MomentRows {
    blocks: Vec<RowBlock>,
}

impl MomentRows {
    /// Add the rows of `right`, the cells after.
    pub(crate) fn combine(&mut self, right: Self) {
        self.blocks.extend(right.blocks);
    }
}

/// What the pass gathers, and its parameters.
#[derive(Debug, Clone)]
pub(crate) struct MomentAccumulator {
    params: VelocityMoments,
    n_features: usize,
    rows: MomentRows,
}

impl MomentAccumulator {
    pub(crate) fn new(params: &VelocityMoments, n_features: usize) -> Self {
        Self {
            params: params.clone(),
            n_features,
            rows: MomentRows::default(),
        }
    }

    /// Add the rows of `block` to `leaf`, in copies without spare room.
    ///
    /// # Errors
    /// Those of [`check_block`].
    pub(crate) fn fold(
        &self,
        leaf: &mut MomentRows,
        block: &PipelineBlock,
    ) -> Result<(), CytoplexError> {
        let layer = |parameter: &str, name: &str| {
            let layer = layer_of(block, name, METHOD)?;
            check_block(METHOD, parameter, name, layer, self.n_features)?;
            Ok::<_, CytoplexError>(layer.clone())
        };
        leaf.blocks.push(RowBlock {
            cells: block.cells.clone(),
            layers: [
                layer("spliced", &self.params.spliced)?,
                layer("unspliced", &self.params.unspliced)?,
            ],
        });
        Ok(())
    }

    /// Keep the pass's reduction (`None` for a stream without cells).
    pub(crate) fn end_pass(&mut self, reduced: Option<MomentRows>) {
        self.rows = reduced.unwrap_or_default();
    }

    /// The apply pass, with the neighbours `graph` gives the cells that reached the step.
    ///
    /// # Errors
    /// `CP-E126` for a cell without a row in `graph`; `CP-E215` for a graph that is not one
    /// ([`CellGraph::new`]).
    pub(crate) fn finish(self, graph: &KeyedGraph) -> Result<MomentMap, CytoplexError> {
        let blocks = self.rows.blocks;
        let cells: Vec<u64> = (blocks.iter())
            .flat_map(|block| block.cells.iter().copied())
            .collect();
        let neighbourhoods = if *graph.cells == cells {
            Neighbourhoods::new(graph)?
        } else {
            Neighbourhoods::new(&graph.induced(&cells, &self.params.graph)?)?
        };
        let rows = (blocks.iter().enumerate())
            .flat_map(|(block, rows)| (0..rows.cells.len()).map(move |row| (block, row)))
            .map(|(block, row)| (block as u32, row as u32))
            .collect();
        let mut row_of: Vec<(u64, u32)> = (cells.iter().copied()).zip(0..).collect();
        row_of.sort_unstable();
        Ok(MomentMap {
            params: self.params,
            n_features: self.n_features,
            held: Arc::new(HeldMoments {
                blocks,
                rows,
                row_of,
                neighbourhoods,
            }),
        })
    }
}

/// The neighbours each cell is averaged over, itself among them, in the order of the cells.
#[derive(Debug)]
struct Neighbourhoods {
    indptr: Vec<u64>,
    indices: Vec<u32>,
}

impl Neighbourhoods {
    fn new(graph: &KeyedGraph) -> Result<Self, CytoplexError> {
        let weights = graph.weights.to_f32();
        // A stored graph may be anything.
        CellGraph::new(&graph.indptr, &graph.indices, &weights)?;
        let n_cells = graph.indptr.len().saturating_sub(1);
        let mut indptr = Vec::with_capacity(n_cells + 1);
        indptr.push(0);
        let mut indices = Vec::with_capacity(graph.indices.len() + n_cells);
        let mut row = Vec::new();
        for cell in 0..n_cells {
            let entries = graph.indptr[cell] as usize..graph.indptr[cell + 1] as usize;
            row.clear();
            row.push(cell as u32);
            row.extend(
                (graph.indices[entries.clone()].iter())
                    .zip(&weights[entries])
                    .filter(|&(_, &weight)| weight > 0.0)
                    .map(|(&neighbour, _)| neighbour),
            );
            row.sort_unstable();
            row.dedup();
            indices.extend_from_slice(&row);
            indptr.push(indices.len() as u64);
        }
        Ok(Self { indptr, indices })
    }

    fn of(&self, row: usize) -> &[u32] {
        &self.indices[self.indptr[row] as usize..self.indptr[row + 1] as usize]
    }
}

/// What the apply pass holds.
#[derive(Debug)]
struct HeldMoments {
    blocks: Vec<RowBlock>,
    /// Where each cell that reached the step has its rows: the block and the row in it.
    rows: Vec<(u32, u32)>,
    /// The position among those cells of each store position, by store position.
    row_of: Vec<(u64, u32)>,
    neighbourhoods: Neighbourhoods,
}

/// The apply pass: writes the means of both layers.
#[derive(Debug, Clone)]
pub(crate) struct MomentMap {
    params: VelocityMoments,
    n_features: usize,
    held: Arc<HeldMoments>,
}

impl MomentMap {
    /// `block` with its cells' means, of the layers in `kept` alone.
    ///
    /// # Errors
    /// `CP-E117` for a cell that did not reach the step (the plan order makes that
    /// impossible, so this is a bug).
    pub(crate) fn apply(
        &self,
        mut block: PipelineBlock,
        pool: &CellBlockPool,
        kept: &BTreeSet<String>,
    ) -> Result<PipelineBlock, CytoplexError> {
        let row_of = &self.held.row_of;
        let rows = (block.cells.iter())
            .map(|cell| {
                row_of
                    .binary_search_by_key(cell, |&(position, _)| position)
                    .map(|found| row_of[found].1 as usize)
                    .map_err(|_| CytoplexError::InvalidCellBlock {
                        context: format!("{METHOD} apply pass"),
                        problem: format!("the cell at table position {cell} did not reach it"),
                    })
            })
            .collect::<Result<Vec<usize>, CytoplexError>>()?;
        for (which, into) in self.params.layers_into().into_iter().enumerate() {
            if !kept.contains(into) {
                continue;
            }
            let means = self.means(which, &rows, pool)?;
            if let Some(replaced) = block.layers.insert(into.to_owned(), means) {
                pool.recycle(replaced);
            }
        }
        Ok(block)
    }

    /// The means of layer `which` (0 spliced, 1 unspliced) for the cells `rows`.
    fn means(
        &self,
        which: usize,
        rows: &[usize],
        pool: &CellBlockPool,
    ) -> Result<CellBlock, CytoplexError> {
        let mut parts = pool.take(ValueDtype::F32);
        let CellData::F32(data) = &mut parts.data else {
            unreachable!("the pool gives the dtype asked for")
        };
        parts.indptr.push(0);
        let mut sums = vec![0.0_f64; self.n_features];
        for &row in rows {
            let neighbours = self.held.neighbourhoods.of(row);
            for &neighbour in neighbours {
                let (block, row) = self.held.rows[neighbour as usize];
                let layer = &self.held.blocks[block as usize].layers[which];
                add_row(&mut sums, layer, row as usize);
            }
            let n = neighbours.len() as f64;
            for (feature, sum) in sums.iter_mut().enumerate() {
                let mean = (*sum / n) as f32;
                if mean != 0.0 {
                    parts.indices.push(feature as u32);
                    data.push(mean);
                }
                *sum = 0.0;
            }
            parts.indptr.push(parts.indices.len() as u64);
        }
        CellBlock::from_parts(parts, self.n_features as u64)
    }
}

/// Add row `row` of `layer` to `sums`.
fn add_row(sums: &mut [f64], layer: &CellBlock, row: usize) {
    let entries = layer.indptr()[row] as usize..layer.indptr()[row + 1] as usize;
    let indices = &layer.indices()[entries.clone()];
    match layer.data() {
        CellValues::F32(values) => {
            for (&feature, &value) in indices.iter().zip(&values[entries]) {
                sums[feature as usize] += f64::from(value);
            }
        }
        CellValues::U32(values) => {
            for (&feature, &value) in indices.iter().zip(&values[entries]) {
                sums[feature as usize] += f64::from(value);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use cytoplex_store::FloatValues;
    use polars::prelude::DataFrame;

    use super::*;

    /// Cells `cells` with one feature: spliced `values`, unspliced ten times that.
    fn block(cells: &[u64], values: &[f32]) -> PipelineBlock {
        let layer = |factor: f32| {
            CellBlock::from_f32(
                (0..=cells.len() as u64).collect(),
                vec![0; cells.len()],
                values.iter().map(|value| value * factor).collect(),
                1,
            )
            .unwrap()
        };
        PipelineBlock {
            cell_block: 0,
            cells: cells.to_vec(),
            layers: BTreeMap::from([
                ("spliced".to_owned(), layer(1.0)),
                ("unspliced".to_owned(), layer(10.0)),
            ]),
            columns: DataFrame::empty_with_height(cells.len()),
        }
    }

    fn graph(cells: &[u64], rows: &[&[(u32, f32)]]) -> KeyedGraph {
        let mut indptr = vec![0];
        let (mut indices, mut weights) = (Vec::new(), Vec::new());
        for row in rows {
            for &(index, weight) in *row {
                indices.push(index);
                weights.push(weight);
            }
            indptr.push(indices.len() as u64);
        }
        KeyedGraph {
            cells: Arc::new(cells.to_vec()),
            indptr,
            indices,
            weights: FloatValues::F32(weights),
        }
    }

    /// The means of the cells of `blocks`, gathered block by block.
    fn means(blocks: &[PipelineBlock], graph: &KeyedGraph) -> [Vec<f32>; 2] {
        let mut accumulator = MomentAccumulator::new(&VelocityMoments::default(), 1);
        let mut rows = MomentRows::default();
        for block in blocks {
            accumulator.fold(&mut rows, block).unwrap();
        }
        accumulator.end_pass(Some(rows));
        let map = accumulator.finish(graph).unwrap();
        let pool = CellBlockPool::new(4);
        let kept = BTreeSet::from(["Ms".to_owned(), "Mu".to_owned()]);
        let mut found = [Vec::new(), Vec::new()];
        for block in blocks {
            let block = map.apply(block.clone(), &pool, &kept).unwrap();
            for (found, name) in found.iter_mut().zip(["Ms", "Mu"]) {
                let CellValues::F32(values) = block.layers[name].data() else {
                    panic!("the means are float32")
                };
                found.extend_from_slice(values);
            }
        }
        found
    }

    #[test]
    fn each_neighbour_weighs_the_same_and_the_cell_is_one_of_them() {
        // Cell 0: neighbours 1 and 2, whatever their weights; an edge of weight 0 is none
        // (cell 1), one given twice counts once (cell 2), and so does the diagonal (cell 3).
        let graph = graph(
            &[0, 1, 2, 3],
            &[
                &[(1, 0.25), (2, 1.0)],
                &[(0, 0.0), (3, 0.5)],
                &[(0, 0.5), (0, 0.5)],
                &[(3, 1.0)],
            ],
        );
        let blocks = [block(&[0, 1], &[3.0, 6.0]), block(&[2, 3], &[9.0, 12.0])];
        let expected = vec![6.0, 9.0, 6.0, 12.0];
        assert_eq!(
            means(&blocks, &graph),
            [
                expected.clone(),
                expected.iter().map(|mean| mean * 10.0).collect()
            ]
        );
    }

    #[test]
    fn cells_removed_after_the_graph_are_no_neighbours() {
        let all: &[(u32, f32)] = &[(0, 1.0), (1, 1.0), (2, 1.0)];
        let graph = graph(&[4, 5, 6], &[all, all, all]);
        let blocks = [block(&[4], &[3.0]), block(&[6], &[9.0])];
        assert_eq!(means(&blocks, &graph)[0], vec![6.0, 6.0]);
        let error = {
            let mut accumulator = MomentAccumulator::new(&VelocityMoments::default(), 1);
            let mut rows = MomentRows::default();
            accumulator.fold(&mut rows, &block(&[7], &[1.0])).unwrap();
            accumulator.end_pass(Some(rows));
            accumulator.finish(&graph).unwrap_err()
        };
        assert_eq!(error.code(), "CP-E126");
    }

    #[test]
    fn a_value_that_is_no_count_is_refused_with_its_layer() {
        let accumulator = MomentAccumulator::new(&VelocityMoments::default(), 1);
        for value in [-1.0, f32::NAN, f32::INFINITY] {
            let error = accumulator
                .fold(&mut MomentRows::default(), &block(&[0], &[value]))
                .unwrap_err();
            assert_eq!(error.code(), "CP-E215");
            assert!(error.to_string().contains("'spliced'"), "{error}");
        }
    }
}
