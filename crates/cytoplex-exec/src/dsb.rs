//! dsb normalization in the executor (issue #61): `normalize_dsb`'s statistics pass and
//! apply pass, the R package `dsb`'s `DSBNormalizeProtein` (Mulè et al. 2022).
//!
//! Does: take `x = (ln(count + 10) - mean) / std` of each protein's background, its zeros
//! included (step I). To remove the noise of each cell (step II), one pass finds the
//! background of every cell ([`Mixture`]) and adds up its products and those of the isotype
//! controls with every protein. The noise of a cell is then the first principal component of
//! the scaled controls and background, or without controls the background alone, less its
//! mean over the cells; the apply pass writes `x - slope * noise`, with `slope` that of the
//! least squares line of the protein on the noise. Everything is in `f64`, rounded once to a
//! `float32` layer that stores what is not 0. The backgrounds of a block are found in
//! parallel, its sums are added up in cell order: the same bits on any number of threads
//! (R11).
//! Does not: read empty droplets (`dsb_background.rs`), hold more than a number per cell
//! beside the sums, or accept a negative or non-finite value.

use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::{DSB_MIN_FEATURES, DSB_PSEUDOCOUNT, Dsb, too_few_features};
use cytoplex_store::{CellBlock, CellData, CellValues, ValueDtype};
use faer::{Mat, Side};
use rayon::prelude::*;

use crate::cell_block_pool::CellBlockPool;
use crate::dsb_background::not_a_count;
use crate::dsb_mixture::Mixture;
use crate::kernels::KernelValue;
use crate::pipeline_block::PipelineBlock;

const METHOD: &str = "normalize_dsb";

/// Cells whose backgrounds one thread finds at a time.
const CELLS_PER_TASK: usize = 32;

/// The standard deviation of a background below which the R package prints a warning.
const LOW_STD: f64 = 0.05;

/// The largest difference between the backgrounds of the cells, relative to them, that counts
/// as none.
const SAME_BACKGROUND: f64 = 1e-7;

/// Step I: the background of the features that reach the step.
#[derive(Debug, Clone, PartialEq, Default)]
struct Scaling {
    means: Vec<f64>,
    stds: Vec<f64>,
    /// The value of a count of 0.
    zeros: Vec<f64>,
}

impl Scaling {
    fn value(&self, feature: usize, count: f64) -> f64 {
        (libm::log(count + DSB_PSEUDOCOUNT) - self.means[feature]) / self.stds[feature]
    }

    /// Write the values of a cell with these counts to `row`, one per feature.
    ///
    /// # Errors
    /// The first count that is negative or not finite.
    fn fill<T: KernelValue>(
        &self,
        indices: &[u32],
        counts: &[T],
        row: &mut [f64],
    ) -> Result<(), f64> {
        row.copy_from_slice(&self.zeros);
        for (&feature, count) in indices.iter().zip(counts) {
            let count = count.to_f64();
            if !(count >= 0.0 && count.is_finite()) {
                return Err(count);
            }
            row[feature as usize] = self.value(feature as usize, count);
        }
        Ok(())
    }
}

/// The sums of the statistics pass, over a leaf's cells or all of them. The `noises` are the
/// isotype controls and then the cell's background.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct DsbSums {
    /// Store positions, in cell order, and the background of each cell.
    cells: Vec<u64>,
    backgrounds: Vec<f64>,
    /// Each feature's values.
    features: Vec<f64>,
    /// Per noise, its product with each feature.
    products: Vec<Vec<f64>>,
    /// Per noise, its least and largest value.
    ranges: Vec<(f64, f64)>,
    /// The first value that is negative or not finite.
    refused: Option<f64>,
}

impl DsbSums {
    fn new(n_features: usize, n_controls: usize) -> Self {
        Self {
            features: vec![0.0; n_features],
            products: vec![vec![0.0; n_features]; n_controls + 1],
            ranges: vec![(f64::INFINITY, f64::NEG_INFINITY); n_controls + 1],
            ..Self::default()
        }
    }

    /// `self` (the cells before) and `right` (the cells after) as one.
    pub(crate) fn combine(&mut self, right: Self) {
        self.cells.extend(right.cells);
        self.backgrounds.extend(right.backgrounds);
        for (sum, right) in self.features.iter_mut().zip(&right.features) {
            *sum += right;
        }
        for (left, right) in self.products.iter_mut().zip(&right.products) {
            for (sum, right) in left.iter_mut().zip(right) {
                *sum += right;
            }
        }
        for (left, right) in self.ranges.iter_mut().zip(&right.ranges) {
            *left = (left.0.min(right.0), left.1.max(right.1));
        }
        self.refused = self.refused.or(right.refused);
    }

    /// Add a cell with these values and this background.
    fn add(&mut self, cell: u64, background: f64, row: &[f64], controls: &[usize]) {
        self.cells.push(cell);
        self.backgrounds.push(background);
        for (sum, value) in self.features.iter_mut().zip(row) {
            *sum += value;
        }
        let noises = (controls.iter().map(|&control| row[control])).chain([background]);
        for ((noise, products), range) in (noises.zip(&mut self.products)).zip(&mut self.ranges) {
            *range = (range.0.min(noise), range.1.max(noise));
            for (sum, value) in products.iter_mut().zip(row) {
                *sum += noise * value;
            }
        }
    }
}

/// What `normalize_dsb` has found so far.
#[derive(Debug, Clone)]
pub(crate) struct DsbAccumulator {
    layer: String,
    into: String,
    params: Dsb,
    n_features: usize,
    scaling: Arc<Scaling>,
    feature_ids: Vec<String>,
    /// The places of the isotype controls among the features.
    controls: Vec<usize>,
    sums: DsbSums,
}

impl DsbAccumulator {
    pub(crate) fn new(layer: &str, into: &str, params: &Dsb, n_features: usize) -> Self {
        Self {
            layer: layer.to_owned(),
            into: into.to_owned(),
            params: params.clone(),
            n_features,
            scaling: Arc::default(),
            feature_ids: Vec::new(),
            controls: Vec::new(),
            sums: DsbSums::default(),
        }
    }

    /// Take the background of `ids`, the features that reach the step.
    ///
    /// # Errors
    /// `CP-E215` if the background lacks one or has no variation for it, an isotype control
    /// is not among them (a filter on data took it out), or they are too few to find the
    /// noise of a cell.
    pub(crate) fn set_features(&mut self, ids: &[String]) -> Result<(), CytoplexError> {
        self.params.check_features(ids)?;
        let places: std::collections::HashMap<&str, usize> = (self.params.feature_ids.iter())
            .enumerate()
            .map(|(place, id)| (id.as_str(), place))
            .collect();
        let mut scaling = Scaling::default();
        for id in ids {
            let place = places.get(id.as_str()).copied().ok_or_else(|| {
                bug(
                    "statistics",
                    format!("the background has no feature '{id}'"),
                )
            })?;
            scaling.means.push(self.params.means[place]);
            scaling.stds.push(self.params.stds[place]);
        }
        scaling.zeros = (0..ids.len())
            .map(|feature| scaling.value(feature, 0.0))
            .collect();
        self.scaling = Arc::new(scaling);
        if self.params.denoise && (1..DSB_MIN_FEATURES).contains(&ids.len()) {
            return Err(too_few_features(ids.len()));
        }
        // Without features nothing is written, so nothing is missing.
        if !ids.is_empty() {
            self.controls = (self.params.isotype_controls.iter())
                .map(|control| {
                    ids.iter().position(|id| id == control).ok_or_else(|| {
                        refuse_control(
                            control,
                            "a filter before this step removes it",
                            "isotype controls that reach the step",
                        )
                    })
                })
                .collect::<Result<_, _>>()?;
        }
        self.feature_ids = ids.to_vec();
        self.sums = self.leaf();
        Ok(())
    }

    /// Empty sums.
    pub(crate) fn leaf(&self) -> DsbSums {
        DsbSums::new(self.n_features, self.controls.len())
    }

    /// Add the rows of `layer`, the cells of `block`, to `sums`.
    ///
    /// # Errors
    /// `CP-E117` for a block of other features (a cytoplex bug).
    pub(crate) fn fold(
        &self,
        sums: &mut DsbSums,
        layer: &CellBlock,
        block: &PipelineBlock,
    ) -> Result<(), CytoplexError> {
        check_features("statistics", self.n_features, layer)?;
        match layer.data() {
            CellValues::F32(values) => self.fold_rows(sums, layer, values, &block.cells),
            CellValues::U32(values) => self.fold_rows(sums, layer, values, &block.cells),
        }
        Ok(())
    }

    fn fold_rows<T: KernelValue + Sync>(
        &self,
        sums: &mut DsbSums,
        layer: &CellBlock,
        values: &[T],
        cells: &[u64],
    ) {
        if self.n_features == 0 {
            return;
        }
        let fill = |row: usize, into: &mut [f64]| {
            let entries = layer.indptr()[row] as usize..layer.indptr()[row + 1] as usize;
            let (indices, counts) = (&layer.indices()[entries.clone()], &values[entries]);
            self.scaling.fill(indices, counts, into)
        };
        // A refused value stops the run once the pass ends: its cell needs no background.
        let backgrounds: Vec<Result<f64, f64>> = (0..cells.len())
            .into_par_iter()
            .with_min_len(CELLS_PER_TASK)
            .map_init(
                || (Mixture::default(), vec![0.0; self.n_features]),
                |(mixture, scratch), row| {
                    fill(row, scratch)?;
                    Ok(mixture.background(scratch))
                },
            )
            .collect();
        let mut scratch = vec![0.0; self.n_features];
        for ((row, &cell), background) in cells.iter().enumerate().zip(backgrounds) {
            match background.and_then(|background| {
                fill(row, &mut scratch)?;
                Ok(background)
            }) {
                Ok(background) => sums.add(cell, background, &scratch, &self.controls),
                Err(value) => {
                    sums.refused = sums.refused.or(Some(value));
                    return;
                }
            }
        }
    }

    /// Keep the sums of the pass (`None` for a stream without cells).
    ///
    /// # Errors
    /// `CP-E215` if the layer held a value that is negative or not finite.
    pub(crate) fn end_pass(&mut self, reduced: Option<DsbSums>) -> Result<(), CytoplexError> {
        self.sums = reduced.unwrap_or_else(|| self.leaf());
        (self.sums.refused).map_or(Ok(()), |value| Err(not_a_count(METHOD, &self.layer, value)))
    }

    /// What the pass found, what the run warns about and the apply pass.
    ///
    /// # Errors
    /// `CP-E215` for an isotype control with the same count in every cell, or controls whose
    /// first principal component cannot be found.
    pub(crate) fn finish(self) -> Result<(DsbStatistics, Option<String>, DsbMap), CytoplexError> {
        let low: Vec<String> = (self.feature_ids.iter().zip(&self.scaling.stds))
            .filter(|(_, std)| **std < LOW_STD)
            .map(|(id, _)| format!("'{id}'"))
            .collect();
        let warning = (!low.is_empty()).then(|| {
            format!(
                "{METHOD}: the background of {} features hardly varies (std below {LOW_STD}), \
                 which makes their values very large: {}. Check them, or give \
                 dsb_background() other droplets",
                low.len(),
                low[..low.len().min(10)].join(", ")
            )
        });
        let noise = if self.params.denoise {
            Some(Arc::new(self.noise()?))
        } else {
            None
        };
        let map = DsbMap {
            layer: self.layer,
            into: self.into,
            scaling: self.scaling,
            noise: noise.clone(),
        };
        Ok((DsbStatistics { noise }, warning, map))
    }

    /// The noise of the cells and each feature's slope on it.
    fn noise(&self) -> Result<Noise, CytoplexError> {
        let (sums, n_controls) = (&self.sums, self.controls.len());
        let n = sums.cells.len() as f64;
        let mut noise = Noise {
            cells: sums.cells.clone(),
            backgrounds: sums.backgrounds.clone(),
            controls: self.controls.clone(),
            weights: vec![0.0; n_controls + 1],
            offset: 0.0,
            slopes: vec![0.0; self.n_features],
        };
        // One cell has nothing to compare with: no noise is removed.
        if sums.cells.len() < 2 {
            return Ok(noise);
        }
        // Counts differ or not, but backgrounds that are the same can differ by rounding,
        // which a slope would blow up.
        let varies = |place: usize| {
            let (least, largest) = sums.ranges[place];
            let same = if place < n_controls {
                0.0
            } else {
                SAME_BACKGROUND * least.abs().max(largest.abs())
            };
            largest - least > same
        };
        if let Some(place) = (0..n_controls).find(|&place| !varies(place)) {
            return Err(refuse_control(
                &self.feature_ids[self.controls[place]],
                "it has the same count in every cell, so it says nothing about their noise",
                "isotype controls whose counts differ between the cells",
            ));
        }
        // The controls, then the background if it is not the same in every cell.
        let used: Vec<usize> = (0..=n_controls).filter(|&place| varies(place)).collect();
        if used.is_empty() {
            return Ok(noise);
        }
        let mean_background = sums.backgrounds.iter().sum::<f64>() / n;
        let mean = |place: usize| match self.controls.get(place) {
            Some(&control) => sums.features[control] / n,
            None => mean_background,
        };
        // Of a noise with a feature.
        let covariance = |place: usize, feature: usize| {
            (sums.products[place][feature] - mean(place) * sums.features[feature]) / (n - 1.0)
        };
        let std = |place: usize| {
            let variance = match self.controls.get(place) {
                Some(&control) => covariance(place, control),
                None => {
                    let squares = (sums.backgrounds.iter())
                        .map(|background| (background - mean_background).powi(2));
                    squares.sum::<f64>() / (n - 1.0)
                }
            };
            variance.sqrt()
        };
        let stds: Vec<f64> = used.iter().map(|&place| std(place)).collect();
        // The variance of the noise that the weights give.
        let variance = if n_controls == 0 {
            noise.weights[0] = 1.0;
            stds[0] * stds[0]
        } else {
            let correlations = Mat::from_fn(used.len(), used.len(), |row, column| {
                // The same number on both sides of the diagonal. The smaller place is that
                // of a control: only the last can be the background.
                let (left, right) = (row.min(column), row.max(column));
                if left == right {
                    return 1.0;
                }
                covariance(used[right], self.controls[left]) / (stds[left] * stds[right])
            });
            let eigen = correlations.self_adjoint_eigen(Side::Lower).map_err(|_| {
                refuse_control(
                    &self.params.isotype_controls.join(", "),
                    "their first principal component cannot be found",
                    "finite counts",
                )
            })?;
            // faer sorts the eigenvalues increasing. The sign of the vector does not matter,
            // as the slopes have it too.
            let last = used.len() - 1;
            for (row, (&place, std)) in used.iter().zip(&stds).enumerate() {
                noise.weights[place] = eigen.U()[(row, last)] / std;
            }
            eigen.S()[last]
        };
        for (feature, slope) in noise.slopes.iter_mut().enumerate() {
            let shared: f64 = (used.iter())
                .map(|&place| noise.weights[place] * covariance(place, feature))
                .sum();
            *slope = shared / variance;
        }
        noise.offset = (used.iter())
            .map(|&place| noise.weights[place] * mean(place))
            .sum();
        Ok(noise)
    }
}

/// The noise of each cell and what it explains of each feature.
#[derive(Debug, Clone, PartialEq)]
struct Noise {
    /// Store positions, in cell order, and the background of each cell.
    cells: Vec<u64>,
    backgrounds: Vec<f64>,
    /// The places of the isotype controls among the features.
    controls: Vec<usize>,
    /// The weight of each control and of the background in the noise.
    weights: Vec<f64>,
    /// The mean over the cells of what the weights give.
    offset: f64,
    /// Each feature's slope on the noise.
    slopes: Vec<f64>,
}

impl Noise {
    /// Take the noise of `cell` off its values.
    ///
    /// # Errors
    /// `CP-E117` for a cell the statistics pass did not see (a cytoplex bug).
    fn remove(&self, cell: u64, row: &mut [f64]) -> Result<(), CytoplexError> {
        let place = self.cells.binary_search(&cell).map_err(|_| {
            bug(
                "apply",
                format!("the statistics pass did not see the cell at {cell}"),
            )
        })?;
        let noises =
            (self.controls.iter().map(|&control| row[control])).chain([self.backgrounds[place]]);
        let noise = (noises.zip(&self.weights))
            .map(|(noise, weight)| noise * weight)
            .sum::<f64>()
            - self.offset;
        for (value, slope) in row.iter_mut().zip(&self.slopes) {
            *value -= slope * noise;
        }
        Ok(())
    }
}

/// What `normalize_dsb`'s statistics pass found.
#[derive(Debug, Clone, PartialEq)]
pub struct DsbStatistics {
    noise: Option<Arc<Noise>>,
}

impl DsbStatistics {
    /// The background of each cell, in cell order; `None` without `denoise`.
    pub fn backgrounds(&self) -> Option<&[f64]> {
        self.noise.as_ref().map(|noise| &*noise.backgrounds)
    }

    /// Each feature's slope on the noise of the cells; `None` without `denoise`.
    pub fn slopes(&self) -> Option<&[f64]> {
        self.noise.as_ref().map(|noise| &*noise.slopes)
    }
}

/// The apply pass: writes layer `into` from layer `layer`.
#[derive(Debug, Clone)]
pub(crate) struct DsbMap {
    layer: String,
    into: String,
    scaling: Arc<Scaling>,
    /// `None` for step I alone.
    noise: Option<Arc<Noise>>,
}

impl DsbMap {
    /// The layer it reads (task 5.16).
    pub(crate) fn input_layer(&self) -> &str {
        &self.layer
    }

    /// Write the normalized values into `block` (replacing a layer of the same name).
    ///
    /// # Errors
    /// `CP-E215` for a value that is negative or not finite; `CP-E109` if the input layer is
    /// not in the block, `CP-E117` for a cell or features the statistics pass did not see
    /// (never for a plan built by cytoplex).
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
        check_features("apply", self.scaling.means.len(), input)?;
        let output = match input.data() {
            CellValues::F32(values) => self.normalize(input, values, &block.cells, pool)?,
            CellValues::U32(values) => self.normalize(input, values, &block.cells, pool)?,
        };
        if let Some(replaced) = block.layers.insert(self.into.clone(), output) {
            pool.recycle(replaced);
        }
        Ok(block)
    }

    fn normalize<T: KernelValue>(
        &self,
        input: &CellBlock,
        values: &[T],
        cells: &[u64],
        pool: &CellBlockPool,
    ) -> Result<CellBlock, CytoplexError> {
        let n_features = self.scaling.means.len();
        let mut parts = pool.take(ValueDtype::F32);
        let CellData::F32(data) = &mut parts.data else {
            unreachable!("the pool gives the dtype asked for")
        };
        let (indptr, indices) = (&mut parts.indptr, &mut parts.indices);
        indptr.push(0);
        indices.reserve(cells.len() * n_features);
        data.reserve(cells.len() * n_features);
        let mut scratch = vec![0.0; n_features];
        for (&cell, entries) in cells.iter().zip(input.indptr().windows(2)) {
            let entries = entries[0] as usize..entries[1] as usize;
            self.scaling
                .fill(
                    &input.indices()[entries.clone()],
                    &values[entries],
                    &mut scratch,
                )
                .map_err(|value| not_a_count(METHOD, &self.layer, value))?;
            if let Some(noise) = &self.noise
                && n_features > 0
            {
                noise.remove(cell, &mut scratch)?;
            }
            for (feature, &value) in scratch.iter().enumerate() {
                let value = value as f32;
                if value != 0.0 {
                    indices.push(feature as u32);
                    data.push(value);
                }
            }
            indptr.push(indices.len() as u64);
        }
        CellBlock::from_parts(parts, input.n_features())
    }
}

fn refuse_control(control: &str, problem: &str, accepted: &str) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: METHOD.to_owned(),
        parameter: "isotype_controls".to_owned(),
        value: format!("'{control}'"),
        problem: problem.to_owned(),
        accepted: accepted.to_owned(),
    }
}

/// `CP-E117`: a block or a plan that cytoplex should not have given.
fn bug(pass: &str, problem: String) -> CytoplexError {
    CytoplexError::InvalidCellBlock {
        context: format!("{METHOD} {pass} pass"),
        problem,
    }
}

/// `CP-E117` for a block of other features than the `expected` ones.
fn check_features(pass: &str, expected: usize, layer: &CellBlock) -> Result<(), CytoplexError> {
    if layer.n_features() as usize == expected {
        return Ok(());
    }
    let found = layer.n_features();
    Err(bug(
        pass,
        format!("statistics of {expected} features, a block of {found} features"),
    ))
}
