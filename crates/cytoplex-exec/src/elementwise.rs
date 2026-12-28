//! The per-cell value-by-value maps of a pipeline: `normalize_total(target_sum=...)` and
//! `log1p`, one map or a fused pass of them (task 4.4's elementwise fusion).
//!
//! Does: apply the maps in order to each block, each writing a `float32` layer (its
//! logical dtype, so a fused pass gives the bits the same maps give one by one, task
//! 4.4 Open (2)), and drop the layers a fused pass does not keep. Output buffers come
//! from the [`CellBlockPool`]; replaced and dropped blocks go back to it. On the 5.3
//! [`Kernels`], in scanpy's `float32` steps (task 6.2, so the bits are scanpy's):
//! `normalize_total` sums each row in `f64` ([`Kernels::row_sums`], lane order) and
//! rounds the total to `f32` (scanpy keeps `counts_per_cell` in the data's `float32`),
//! divides it by the target in `f32` (the divisor, [`normalize_divisor`]; a divisor of
//! 0, a cell without counts, becomes 1 and leaves the cell as it is, as scanpy's
//! `counts += counts == 0`) and divides each value by it in `f32`
//! ([`Kernels::divide_rows`]); `log1p` is cytoplex's [`crate::log1p`] ([`Kernels::log1p`],
//! correctly rounded where numpy's `float32` `log1p` may be 1 ulp off, deviations.md);
//! both keep zeros at zero, so a block keeps its structure.
//! Right before a feature selection (task 12.10, [`ElementwiseMaps::apply_then_select`]),
//! the maps run on the features the selection keeps only, `normalize_total` dividing by
//! the totals of the whole rows: the same bits as mapping every feature and then selecting.
//! A median `normalize_total` runs here once its statistics pass found the median
//! ([`ElementwiseMaps::with_median`], task 5.4).
//! **On a GPU** (task 9.2, [`ElementwiseMaps::on_gpu`]): the same steps through the
//! 9.2 CubeCL kernels (`cytoplex_gpu::DeviceKernels`), each map copying the block to the
//! device and its output back. The totals of `u32` counts are exact there, as on the
//! CPU; `f32` totals, the `f32` division and `log1p` are within 1e-6 relative of the
//! CPU's bits, not equal to them (deviations.md), and the same run to run.
//! Does not: find the median (`cross_cell.rs`), or scanpy's other parameters
//! (`exclude_highly_expressed`, `log1p`'s `base`: not asked for by 6.2).

use std::collections::BTreeSet;

use cytoplex_error::CytoplexError;
use cytoplex_gpu::{DeviceKernels, RowValues};
use cytoplex_plan::{ElementwiseOp, MapElementwise};
use cytoplex_store::{CellBlock, CellData, CellValues, ValueDtype};

use crate::cell_block_pool::CellBlockPool;
use crate::feature_steps::FeatureSelection;
use crate::finite::{first_not_finite, refused};
use crate::kernels::{KernelValue, Kernels};
use crate::pipeline_block::PipelineBlock;

/// Maps run in one pass over each block, then the layers to drop.
#[derive(Debug, Clone)]
pub(crate) struct ElementwiseMaps {
    maps: Vec<MapElementwise>,
    drop: Vec<String>,
    /// The target of a median `normalize_total`, once its statistics pass found it
    /// (task 5.4).
    median: Option<f64>,
    /// The GPU the maps run on (task 9.2), `None` for the CPU.
    gpu: Option<DeviceKernels>,
}

impl ElementwiseMaps {
    /// `maps` (each per-cell) run in order; then the maps' outputs not in `keep` are
    /// dropped (`None` keeps them all, as a single unfused map does).
    pub(crate) fn new(maps: Vec<MapElementwise>, keep: Option<&BTreeSet<String>>) -> Self {
        let drop = match keep {
            None => Vec::new(),
            Some(keep) => maps
                .iter()
                .map(|map| map.output_layer().to_owned())
                .filter(|layer| !keep.contains(layer))
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect(),
        };
        Self {
            maps,
            drop,
            median: None,
            gpu: None,
        }
    }

    /// These maps on the GPU of `gpu` (`None`: the CPU), as the plan placed them.
    pub(crate) fn on_gpu(mut self, gpu: Option<DeviceKernels>) -> Self {
        self.gpu = gpu;
        self
    }

    /// These maps with `median` as the target of a median `normalize_total`.
    pub(crate) fn with_median(mut self, median: f64) -> Self {
        self.median = Some(median);
        self
    }

    /// The layers the maps read (task 5.16), a fused pass's intermediate ones too.
    pub(crate) fn input_layers(&self) -> impl Iterator<Item = &str> {
        self.maps.iter().map(MapElementwise::layer)
    }

    /// Run the maps over `block`, then drop what the pass does not keep. After each
    /// map, a layer that no later map of the pass reads and that is not in `kept` (the
    /// layers the block keeps after the pass) goes back to the pool before the next map
    /// takes its output's buffers (task 5.16): `counts` once `normalize_total` read it,
    /// when nothing after the pass reads it.
    ///
    /// # Errors
    /// `CP-E109` if a map's input layer is not in the block (a plan the optimizer
    /// trimmed wrongly; never for a plan built by cytoplex).
    pub(crate) fn apply(
        &self,
        block: PipelineBlock,
        pool: &CellBlockPool,
        store: &str,
        kept: &BTreeSet<String>,
    ) -> Result<PipelineBlock, CytoplexError> {
        self.apply_with(block, pool, store, kept, &[])
    }

    /// The divisors of the maps' `normalize_total`s on `block`'s whole rows, by map
    /// position, when the maps may run on the features of a feature selection that follows
    /// them (task 12.10, [`ElementwiseMaps::apply_then_select`]): with the CPU kernels,
    /// every `normalize_total` reading a layer the block brings (not one an earlier map
    /// of the pass writes). `None` when they may not, or when an input layer is
    /// missing (the maps then report it as they would).
    pub(crate) fn divisors_before_selection(
        &self,
        block: &PipelineBlock,
    ) -> Option<Vec<(usize, Vec<f32>)>> {
        if self.gpu.is_some() {
            return None;
        }
        let mut divisors = Vec::new();
        for (position, map) in self.maps.iter().enumerate() {
            let ElementwiseOp::NormalizeTotal { target_sum } = self.resolved(map) else {
                continue;
            };
            let written_before = self.maps[..position]
                .iter()
                .any(|earlier| earlier.output_layer() == map.layer());
            if written_before {
                return None;
            }
            let input = block.layers.get(map.layer())?;
            divisors.push((position, row_divisors(input, target_sum)));
        }
        Some(divisors)
    }

    /// The maps, then `selection`, on `block` (task 12.10), given
    /// [`ElementwiseMaps::divisors_before_selection`]: the block's layers are cut to
    /// the selected features first, then the maps run on the kept features only, each
    /// `normalize_total` dividing by the divisors of its input's whole rows and each
    /// kept value going through the same division and `log1p`. So the bits are those
    /// of the maps and then the selection, without mapping the features the selection
    /// drops. `kept` are the layers the block keeps after both (a selection reads none).
    ///
    /// # Errors
    /// As [`ElementwiseMaps::apply`] and [`FeatureSelection::apply`].
    pub(crate) fn apply_then_select(
        &self,
        mut block: PipelineBlock,
        selection: &FeatureSelection,
        divisors: &[(usize, Vec<f32>)],
        pool: &CellBlockPool,
        store: &str,
        kept: &BTreeSet<String>,
    ) -> Result<PipelineBlock, CytoplexError> {
        // The layers the maps and the selection carry: those the block keeps after
        // them or a map reads. The maps would drop the rest before the selection.
        let dead = block.layers.extract_if(.., |layer, _| {
            !kept.contains(layer) && !self.maps.iter().any(|map| map.layer() == layer)
        });
        for (_, dropped) in dead {
            pool.recycle(dropped);
        }
        let block = selection.apply(block, pool)?;
        self.apply_with(block, pool, store, kept, divisors)
    }

    /// `map`'s operation, a median `normalize_total` given its target.
    fn resolved(&self, map: &MapElementwise) -> ElementwiseOp {
        match map.op() {
            ElementwiseOp::NormalizeTotal { target_sum: None } => ElementwiseOp::NormalizeTotal {
                target_sum: self.median,
            },
            op => op,
        }
    }

    /// [`ElementwiseMaps::apply`], the maps at the positions in `divisors` dividing
    /// each row by the divisor given (found before a feature selection) instead of their
    /// input's own totals.
    fn apply_with(
        &self,
        mut block: PipelineBlock,
        pool: &CellBlockPool,
        store: &str,
        kept: &BTreeSet<String>,
        divisors: &[(usize, Vec<f32>)],
    ) -> Result<PipelineBlock, CytoplexError> {
        for (position, map) in self.maps.iter().enumerate() {
            let input =
                block
                    .layers
                    .get(map.layer())
                    .ok_or_else(|| CytoplexError::MissingMember {
                        kind: "layer".to_owned(),
                        name: map.layer().to_owned(),
                        store: store.to_owned(),
                        suggestions: Box::default(),
                    })?;
            let op = self.resolved(map);
            let given = divisors
                .iter()
                .find(|(at, _)| *at == position)
                .map(|(_, divisors)| divisors.as_slice());
            let output = map_block(op, input, pool, self.gpu.as_ref(), given)?;
            if first_not_finite(&output).is_some() {
                return Err(not_finite(op, map.layer(), input));
            }
            if let Some(replaced) = block.layers.insert(map.output_layer().to_owned(), output) {
                pool.recycle(replaced);
            }
            let later = &self.maps[position + 1..];
            let dead = block.layers.extract_if(.., |layer, _| {
                !kept.contains(layer) && !later.iter().any(|map| map.layer() == layer)
            });
            for (_, dropped) in dead {
                pool.recycle(dropped);
            }
        }
        for layer in &self.drop {
            if let Some(dropped) = block.layers.remove(layer) {
                pool.recycle(dropped);
            }
        }
        Ok(block)
    }
}

/// `CP-E215` for `input`, the block of `layer` for which `op` gave `NaN` or an infinity:
/// for its own value that is not finite, or for what made one of its values so.
fn not_finite(op: ElementwiseOp, layer: &str, input: &CellBlock) -> CytoplexError {
    let function = match op {
        ElementwiseOp::NormalizeTotal { .. } => "normalize_total",
        ElementwiseOp::Log1p => "log1p",
    };
    let below = match (op, input.data()) {
        (ElementwiseOp::Log1p, CellValues::F32(values)) => {
            values.iter().find(|value| **value <= -1.0)
        }
        _ => None,
    };
    let problem = match (first_not_finite(input), below) {
        // The infinite divisor of `normalize_divisor`.
        (None, None) => {
            return CytoplexError::InvalidArgument {
                function: function.to_owned(),
                parameter: "layer".to_owned(),
                value: format!("'{layer}'"),
                problem: "the values of a cell add up to more than float32 can scale, so all \
                          of them would become 0"
                    .to_owned(),
                accepted: "a layer of smaller values, or a larger target_sum".to_owned(),
            };
        }
        (Some(value), _) => format!("it holds the value {value}"),
        (None, Some(value)) => format!("it holds the value {value}, which has no log1p"),
    };
    refused(function, layer, &problem)
}

/// `op` of every value of `input`, as a new `float32` block with the same structure,
/// on `gpu` if given.
///
/// # Errors
/// `CP-E505` if a GPU kernel or copy fails.
fn map_block(
    op: ElementwiseOp,
    input: &CellBlock,
    pool: &CellBlockPool,
    gpu: Option<&DeviceKernels>,
    divisors: Option<&[f32]>,
) -> Result<CellBlock, CytoplexError> {
    let mut parts = pool.take(ValueDtype::F32);
    parts.indptr.extend_from_slice(input.indptr());
    parts.indices.extend_from_slice(input.indices());
    if let CellData::F32(data) = &mut parts.data {
        // AlignedBuffer has no `resize`: zeros first, then the kernel writes over them.
        let len = input.indices().len();
        data.reserve(len);
        while data.len() < len {
            data.extend_from_slice(&ZEROS[..(len - data.len()).min(ZEROS.len())]);
        }
        let out = data.as_mut_slice();
        match (gpu, input.data()) {
            (Some(gpu), CellValues::F32(values)) => {
                map_values_gpu(gpu, op, input.indptr(), RowValues::F32(values), out)?;
            }
            (Some(gpu), CellValues::U32(values)) => {
                map_values_gpu(gpu, op, input.indptr(), RowValues::U32(values), out)?;
            }
            (None, CellValues::F32(values)) => {
                map_values(op, input.indptr(), values, out, divisors);
            }
            (None, CellValues::U32(values)) => {
                map_values(op, input.indptr(), values, out, divisors);
            }
        }
    }
    // The structure is a copy of the input's, checked by comparing (task 12.10).
    CellBlock::from_parts_like(parts, input)
}

/// What `normalize_total` with `target_sum` divides each row of `input` by
/// ([`cell_totals`], [`normalize_divisor`]).
fn row_divisors(input: &CellBlock, target_sum: Option<f64>) -> Vec<f32> {
    let kernels = Kernels::detected();
    let mut totals = Vec::new();
    match input.data() {
        CellValues::F32(values) => cell_totals(kernels, input.indptr(), values, &mut totals),
        CellValues::U32(values) => cell_totals(kernels, input.indptr(), values, &mut totals),
    }
    totals
        .into_iter()
        .map(|total| normalize_divisor(total, target_sum))
        .collect()
}

/// Zeros to grow an output buffer by.
static ZEROS: [f32; 1024] = [0.0; 1024];

/// `op` of each value of the rows `indptr` cuts from `values`, written to `out`.
fn map_values<T: KernelValue>(
    op: ElementwiseOp,
    indptr: &[u64],
    values: &[T],
    out: &mut [f32],
    divisors: Option<&[f32]>,
) {
    let kernels = Kernels::detected();
    match op {
        ElementwiseOp::NormalizeTotal { .. } if divisors.is_some() => {
            let divisors = divisors.unwrap_or_default();
            kernels.divide_rows(indptr, values, divisors, out);
        }
        ElementwiseOp::NormalizeTotal { target_sum } => {
            let mut totals = Vec::new();
            cell_totals(kernels, indptr, values, &mut totals);
            let divisors: Vec<f32> = totals
                .into_iter()
                .map(|total| normalize_divisor(total, target_sum))
                .collect();
            kernels.divide_rows(indptr, values, &divisors, out);
        }
        // A u32 count is rounded to f32 first: the input layer as stored.
        ElementwiseOp::Log1p => kernels.log1p(values, out),
    }
}

/// [`map_values`] on `gpu`: the same steps through the 9.2 kernels.
///
/// # Errors
/// `CP-E505` if a GPU kernel or copy fails.
fn map_values_gpu(
    gpu: &DeviceKernels,
    op: ElementwiseOp,
    indptr: &[u64],
    values: RowValues<'_>,
    out: &mut [f32],
) -> Result<(), CytoplexError> {
    match op {
        ElementwiseOp::NormalizeTotal { target_sum } => {
            let operation = "normalize_total";
            // As `cell_totals`: counts above 2^24 that are not a float32 are rounded first.
            let rounded: Option<Vec<f32>> = match values {
                RowValues::U32(counts) if counts.iter().any(|&count| count > 1 << 24) => {
                    let exact = counts
                        .iter()
                        .all(|&count| f64::from(count) == f64::from(count as f32));
                    (!exact).then(|| counts.iter().map(|&count| count as f32).collect())
                }
                _ => None,
            };
            let summed = rounded.as_deref().map_or(values, RowValues::F32);
            let divisors: Vec<f32> = gpu
                .row_sums(indptr, summed, operation)?
                .into_iter()
                .map(|total| normalize_divisor(total, target_sum))
                .collect();
            gpu.divide_rows(indptr, values, &divisors, out, operation)
        }
        ElementwiseOp::Log1p => gpu.log1p(values, out, "log1p"),
    }
}

/// Each row's total as scanpy's `normalize_total` sums it: of the values as `float32`
/// (scanpy casts integer data to `float32` first), in `f64` ([`Kernels::row_sums`]),
/// into `totals` (cleared first). A `uint32` count above 2^24 that is not a `float32`
/// is rounded before summing (bug-hunter, 6.2); other blocks are summed as they are.
pub(crate) fn cell_totals<T: KernelValue>(
    kernels: Kernels,
    indptr: &[u64],
    values: &[T],
    totals: &mut Vec<f64>,
) {
    let exact = values
        .iter()
        .all(|value| value.to_f64().to_bits() == f64::from(value.to_f32()).to_bits());
    if exact {
        kernels.row_sums(indptr, values, totals);
    } else {
        let rounded: Vec<f32> = values.iter().map(|value| value.to_f32()).collect();
        kernels.row_sums(indptr, &rounded, totals);
    }
}

/// What `normalize_total` divides a cell's values by, in scanpy's `float32` steps:
/// `f32(total) / f32(target_sum)`, or 1 when that is 0 (a cell without counts, or a
/// quotient that underflows: scanpy's `counts += counts == 0`). A NaN total gives NaN, and so
/// does a quotient above the largest `float32`: it would make every value of the cell 0, and
/// NaN is refused (issue #95).
/// `None` (a median not found yet) is 1; the pipeline always sets the median first.
pub(crate) fn normalize_divisor(total: f64, target_sum: Option<f64>) -> f32 {
    let Some(target_sum) = target_sum else {
        return 1.0;
    };
    // scanpy: counts_per_cell (float32) / target_sum, a float32 division.
    let divisor = total as f32 / target_sum as f32;
    if divisor == 0.0 {
        1.0
    } else if divisor.is_infinite() {
        f32::NAN
    } else {
        divisor
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counts() -> CellBlock {
        // Rows: [1, 3] [] [2]
        CellBlock::from_u32(vec![0, 2, 2, 3], vec![0, 2, 1], vec![1, 3, 2], 3).unwrap()
    }

    fn values(block: &CellBlock) -> Vec<f32> {
        match block.data() {
            CellValues::F32(values) => values.to_vec(),
            CellValues::U32(_) => panic!("expected float32"),
        }
    }

    /// `normalize_total(10)` of `counts` into `norm`, then `log1p` of `norm` into `log1p`.
    fn normalize_then_log1p() -> Vec<MapElementwise> {
        serde_json::from_str(
            r#"[{"op": {"op": "normalize_total", "target_sum": 10.0}, "layer": "counts", "into": "norm"},
                {"op": {"op": "log1p"}, "layer": "norm", "into": "log1p"}]"#,
        )
        .unwrap()
    }

    fn block_of_counts() -> PipelineBlock {
        PipelineBlock {
            cell_block: 0,
            cells: vec![0, 1, 2],
            layers: [("counts".to_owned(), counts())].into(),
            columns: polars::prelude::DataFrame::empty_with_height(3),
        }
    }

    #[test]
    fn a_fused_pass_frees_a_layer_before_the_next_map_takes_buffers() {
        // Task 5.16: with only log1p kept, counts goes back to the pool once
        // normalize_total read it, and log1p takes its buffers: one block's buffers
        // (norm's) are left free, not two.
        let maps = normalize_then_log1p();
        let only_log1p = BTreeSet::from(["log1p".to_owned()]);
        let pool = CellBlockPool::new(4);
        let fused = ElementwiseMaps::new(maps.clone(), Some(&only_log1p));
        let block = fused
            .apply(block_of_counts(), &pool, "store", &only_log1p)
            .unwrap();
        assert_eq!(block.layers.keys().collect::<Vec<_>>(), ["log1p"]);
        assert_eq!(pool.free_blocks(), 1);
        // Keeping every layer gives the same log1p bits.
        let every = BTreeSet::from(["counts", "norm", "log1p"].map(str::to_owned));
        let pool = CellBlockPool::new(4);
        let kept = ElementwiseMaps::new(maps, Some(&every))
            .apply(block_of_counts(), &pool, "store", &every)
            .unwrap();
        assert_eq!(kept.layers.len(), 3);
        assert_eq!(pool.free_blocks(), 0);
        let bits = |block: &PipelineBlock| {
            values(&block.layers["log1p"])
                .iter()
                .map(|value| value.to_bits())
                .collect::<Vec<_>>()
        };
        assert_eq!(bits(&block), bits(&kept));
        assert_eq!(
            block.layers["log1p"].indptr(),
            kept.layers["log1p"].indptr()
        );
    }

    #[test]
    fn maps_before_a_feature_selection_give_the_bits_of_maps_then_selection() {
        // Task 12.10: totals from the whole rows, then only the kept features mapped.
        let counts = CellBlock::from_u32(
            vec![0, 3, 3, 6],
            vec![0, 2, 4, 1, 2, 3],
            vec![1, 3, 7, 2, 5, 11],
            5,
        )
        .unwrap();
        let block = || PipelineBlock {
            cell_block: 0,
            cells: vec![0, 1, 2],
            layers: [("counts".to_owned(), counts.clone())].into(),
            columns: polars::prelude::DataFrame::empty_with_height(3),
        };
        let every = BTreeSet::from(["counts", "norm", "log1p"].map(str::to_owned));
        let only_log1p = BTreeSet::from(["log1p".to_owned()]);
        // Features 2 and 4 kept in order, and 4, 1, 2 reordered.
        for (selected, kept) in [
            (vec![2_u32, 4], &every),
            (vec![2, 4], &only_log1p),
            (vec![4, 1, 2], &every),
        ] {
            let selection = FeatureSelection::new(&selected, 5);
            let maps = ElementwiseMaps::new(normalize_then_log1p(), Some(kept));
            let pool = CellBlockPool::new(8);
            let expected = maps.apply(block(), &pool, "store", kept).unwrap();
            let expected = selection.apply(expected, &pool).unwrap();
            let divisors = maps.divisors_before_selection(&block()).unwrap();
            let got = maps
                .apply_then_select(block(), &selection, &divisors, &pool, "store", kept)
                .unwrap();
            assert_eq!(
                got.layers.keys().collect::<Vec<_>>(),
                expected.layers.keys().collect::<Vec<_>>()
            );
            for (name, layer) in &expected.layers {
                assert_eq!(
                    &got.layers[name], layer,
                    "layer {name}, features {selected:?}"
                );
            }
        }
        // A normalize_total of a layer the pass writes does not qualify.
        let after_log1p: Vec<MapElementwise> = serde_json::from_str(
            r#"[{"op": {"op": "log1p"}, "layer": "counts", "into": "log1p"},
                {"op": {"op": "normalize_total", "target_sum": 10.0}, "layer": "log1p", "into": "norm"}]"#,
        )
        .unwrap();
        let maps = ElementwiseMaps::new(after_log1p, None);
        assert!(maps.divisors_before_selection(&block()).is_none());
    }

    #[test]
    fn normalize_total_scales_each_row_to_the_target() {
        let pool = CellBlockPool::new(2);
        let block = map_block(
            ElementwiseOp::NormalizeTotal {
                target_sum: Some(10.0),
            },
            &counts(),
            &pool,
            None,
            None,
        )
        .unwrap();
        assert_eq!(values(&block), [2.5, 7.5, 10.0]);
        assert_eq!(block.indptr(), counts().indptr());
        assert_eq!(block.indices(), counts().indices());
    }

    #[test]
    fn normalize_total_leaves_a_zero_total_cell_as_it_is() {
        let pool = CellBlockPool::new(2);
        let block = CellBlock::from_f32(vec![0, 2], vec![0, 1], vec![-1.0, 1.0], 2).unwrap();
        let output = map_block(
            ElementwiseOp::NormalizeTotal {
                target_sum: Some(10.0),
            },
            &block,
            &pool,
            None,
            None,
        )
        .unwrap();
        assert_eq!(values(&output), [-1.0, 1.0]);
    }

    #[test]
    fn normalize_total_divides_in_float32_as_scanpy() {
        // Totals 5 and 7: scanpy's divisors f32(5) / f32(1e4) and f32(7) / f32(1e4),
        // then value / divisor in f32 (not value * (1e4 / total) in f64: 1 of 5 counts
        // is 1999.9999 in scanpy, not 2000).
        let pool = CellBlockPool::new(2);
        let block = CellBlock::from_u32(vec![0, 2, 3], vec![0, 1, 2], vec![1, 4, 7], 3).unwrap();
        let output = map_block(
            ElementwiseOp::NormalizeTotal {
                target_sum: Some(1e4),
            },
            &block,
            &pool,
            None,
            None,
        )
        .unwrap();
        let first = 5.0_f32 / 1e4_f32;
        let second = 7.0_f32 / 1e4_f32;
        assert_eq!(values(&output), [1.0 / first, 4.0 / first, 7.0 / second]);
        assert_eq!(values(&output)[0], 1999.9999);
    }

    #[test]
    fn counts_above_2_pow_24_are_summed_as_float32_as_scanpy() {
        // The bug-hunter's row: scanpy casts to float32, then sums.
        let counts = [
            16_777_266_u32,
            16_777_226,
            16_777_221,
            16_777_267,
            16_777_217,
        ];
        let pool = CellBlockPool::new(2);
        let block = CellBlock::from_u32(vec![0, 5], (0..5).collect(), counts.to_vec(), 5).unwrap();
        let output = map_block(
            ElementwiseOp::NormalizeTotal {
                target_sum: Some(1e4),
            },
            &block,
            &pool,
            None,
            None,
        )
        .unwrap();
        // scanpy 1.12.5 on this uint32 row.
        assert_eq!(
            values(&output),
            [2000.0033, 1999.9985, 1999.9978, 2000.0035, 1999.9973]
        );
    }

    #[test]
    fn normalize_divisor_edges() {
        assert_eq!(normalize_divisor(0.0, Some(1e4)), 1.0);
        assert_eq!(normalize_divisor(5.0, None), 1.0);
        // A quotient that underflows to 0 leaves the cell as it is, as scanpy.
        assert_eq!(normalize_divisor(1e-30, Some(1e30)), 1.0);
        assert!(normalize_divisor(f64::NAN, Some(1e4)).is_nan());
        // Above the largest float32, in the total or once divided by the target.
        assert!(normalize_divisor(6e38, Some(1e4)).is_nan());
        assert!(normalize_divisor(1e30, Some(1e-20)).is_nan());
        assert_eq!(normalize_divisor(3e38, Some(1.0)), 3e38);
        assert_eq!(normalize_divisor(-2.0, Some(4.0)), -0.5);
        // The total is rounded to f32 first (2^24 + 1 is not a float32).
        assert_eq!(normalize_divisor(16_777_217.0, Some(1.0)), 16_777_216.0);
    }

    #[test]
    fn log1p_is_cytoplex_log1p() {
        let pool = CellBlockPool::new(2);
        let block = map_block(ElementwiseOp::Log1p, &counts(), &pool, None, None).unwrap();
        assert_eq!(
            values(&block),
            [crate::log1p(1.0), crate::log1p(3.0), crate::log1p(2.0)]
        );
    }

    #[test]
    fn a_block_longer_than_the_zeros_is_mapped_whole() {
        let pool = CellBlockPool::new(2);
        let n = ZEROS.len() * 2 + 3;
        let block = CellBlock::from_u32(
            vec![0, n as u64],
            (0..n as u32).collect(),
            (0..n as u32).collect(),
            n as u64,
        )
        .unwrap();
        let output = map_block(ElementwiseOp::Log1p, &block, &pool, None, None).unwrap();
        let expected: Vec<f32> = (0..n).map(|value| crate::log1p(value as f32)).collect();
        assert_eq!(values(&output), expected);
    }
}
