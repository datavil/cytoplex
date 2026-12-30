//! `velocity` in the executor (issue #90): three statistics passes that fit each feature's
//! steady state, then an apply pass that writes the velocities.
//!
//! Does: follow scVelo's `tl.velocity(mode="deterministic")` for a feature with spliced
//! moments `s` and unspliced moments `u`:
//! 1. the largest `s` and `u`, and the sums `u`, `u^2`, `u s` and `s^2` over the cells;
//! 2. the percentile of `z = s / max(s) + u / max(u)` over the cells (each maximum at least
//!    0.001; `float32`, as scVelo computes it), interpolated as `np.percentile` does. Only
//!    the values from the percentile up are kept, 1 in 20 by default;
//! 3. the sums `s^2` and `u s` over the cells whose `z` is at least that.
//!
//! The rate is `gamma = sum(u s) / sum(s^2)` of the third pass, a line through the origin (0
//! without spliced counts); `r2 = 1 - sum((u - gamma s)^2) / sum((u - mean(u))^2)` over
//! every cell, from the sums of the first (0 where `u` does not vary). The apply pass
//! writes `u - gamma s`, computed in `f64` and rounded once to `float32`, for every feature,
//! velocity gene or not. Every sum is taken in `f64` in a tree of fixed shape (R11).
//! Holds per feature the sums and the values above the percentile, never the moments.
//! Does not: compute the moments (`velocity_moments.rs`), or fit scVelo's stochastic and
//! dynamical models or an offset (deviations.md).

use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::{Velocity, velocity_columns};
use cytoplex_store::{CellBlock, CellData, CellValues, ValueDtype};

use crate::cell_block_pool::CellBlockPool;
use crate::pipeline_block::PipelineBlock;
use crate::statistics::HvgValues;
use crate::velocity_moments::{check_block, layer_of};

const METHOD: &str = "velocity";

/// The least a feature's largest moment is divided by (scVelo's `clip(1e-3, None)`).
const LEAST_SCALE: f32 = 1e-3;

/// Below this share of a feature's sum of squares, its variance is the rounding of the sums.
const ROUNDING: f64 = 1e-12;

/// Call `each` with the feature, spliced and unspliced value of every feature that has a
/// stored value in row `row` of either layer, in feature order.
fn for_each_pair(
    spliced: &CellBlock,
    unspliced: &CellBlock,
    row: usize,
    mut each: impl FnMut(u32, f32, f32),
) {
    let entries =
        |layer: &CellBlock| layer.indptr()[row] as usize..layer.indptr()[row + 1] as usize;
    let value = |values: CellValues<'_>, entry: usize| match values {
        CellValues::F32(values) => values[entry],
        CellValues::U32(values) => values[entry] as f32,
    };
    let (mut left, mut right) = (entries(spliced), entries(unspliced));
    let feature = |layer: &CellBlock, entry: Option<usize>| {
        entry.map_or(u32::MAX, |entry| layer.indices()[entry])
    };
    let (mut next_left, mut next_right) = (left.next(), right.next());
    while next_left.is_some() || next_right.is_some() {
        let (of_left, of_right) = (feature(spliced, next_left), feature(unspliced, next_right));
        let first = of_left.min(of_right);
        let (mut s, mut u) = (0.0, 0.0);
        if of_left == first
            && let Some(entry) = next_left
        {
            s = value(spliced.data(), entry);
            next_left = left.next();
        }
        if of_right == first
            && let Some(entry) = next_right
        {
            u = value(unspliced.data(), entry);
            next_right = right.next();
        }
        each(first, s, u);
    }
}

/// The first pass: maxima and sums per feature.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MomentSums {
    n_cells: u64,
    max_s: Vec<f32>,
    max_u: Vec<f32>,
    u: Vec<f64>,
    uu: Vec<f64>,
    us: Vec<f64>,
    ss: Vec<f64>,
}

impl MomentSums {
    fn new(n_features: usize) -> Self {
        Self {
            n_cells: 0,
            max_s: vec![0.0; n_features],
            max_u: vec![0.0; n_features],
            u: vec![0.0; n_features],
            uu: vec![0.0; n_features],
            us: vec![0.0; n_features],
            ss: vec![0.0; n_features],
        }
    }

    fn combine(&mut self, right: &Self) {
        self.n_cells += right.n_cells;
        for (left, right) in [
            (&mut self.max_s, &right.max_s),
            (&mut self.max_u, &right.max_u),
        ] {
            for (left, right) in left.iter_mut().zip(right) {
                *left = left.max(*right);
            }
        }
        add(&mut self.u, &right.u);
        add(&mut self.uu, &right.uu);
        add(&mut self.us, &right.us);
        add(&mut self.ss, &right.ss);
    }

    /// Where a cell with the moments `s` and `u` of `feature` lies along its two maxima.
    fn position(&self, feature: usize, s: f32, u: f32) -> f32 {
        s / self.max_s[feature].max(LEAST_SCALE) + u / self.max_u[feature].max(LEAST_SCALE)
    }
}

fn add(left: &mut [f64], right: &[f64]) {
    for (left, right) in left.iter_mut().zip(right) {
        *left += right;
    }
}

/// Keep the `most` largest of `values`, in any order.
fn keep_largest(values: &mut Vec<f32>, most: usize) {
    if values.len() > most {
        if most > 0 {
            values.select_nth_unstable_by(most - 1, |left, right| right.total_cmp(left));
        }
        values.truncate(most);
    }
}

/// The `percentile` of `n` values of at least 0, as `np.percentile` interpolates it, from
/// the largest of them in `largest` (from the percentile up; one that is missing is 0).
fn percentile_of(largest: &mut [f32], n: u64, percentile: f64) -> f64 {
    if n == 0 {
        return 0.0;
    }
    largest.sort_unstable_by(|left, right| right.total_cmp(left));
    let position = percentile / 100.0 * (n - 1) as f64;
    let below = position.floor();
    let from_top = (n - 1).saturating_sub(below as u64) as usize;
    let value = |from_top: usize| largest.get(from_top).copied().unwrap_or(0.0);
    let low = value(from_top);
    let high = value(from_top.saturating_sub(1));
    let (step, share) = (f64::from(high - low), position - below);
    if share < 0.5 {
        f64::from(low) + step * share
    } else {
        f64::from(high) - step * (1.0 - share)
    }
}

/// What one leaf of a pass holds.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum VelocityPartial {
    Sums(MomentSums),
    /// The largest positions per feature, and how many of them are kept.
    Largest(Vec<Vec<f32>>, usize),
    /// The sums `s^2` and `u s` of the cells the line is fitted on.
    Fit(Vec<f64>, Vec<f64>),
}

impl VelocityPartial {
    /// Add `right`, the cells after.
    pub(crate) fn combine(&mut self, right: Self) {
        match (self, right) {
            (Self::Sums(left), Self::Sums(right)) => left.combine(&right),
            (Self::Largest(left, most), Self::Largest(right, _)) => {
                for (left, right) in left.iter_mut().zip(right) {
                    left.extend_from_slice(&right);
                    keep_largest(left, *most);
                }
            }
            (Self::Fit(ss, us), Self::Fit(right_ss, right_us)) => {
                add(ss, &right_ss);
                add(us, &right_us);
            }
            _ => unreachable!("one pass's leaves come from VelocityAccumulator::leaf"),
        }
    }
}

/// What the passes have found so far.
#[derive(Debug, Clone)]
pub(crate) struct VelocityAccumulator {
    params: Velocity,
    /// The features that may be velocity genes; `None` for all.
    allowed: Option<Vec<bool>>,
    sums: MomentSums,
    /// The percentile of each feature.
    bounds: Vec<f64>,
    gamma: Vec<f64>,
}

impl VelocityAccumulator {
    pub(crate) fn new(params: &Velocity, n_features: usize, allowed: Option<&[bool]>) -> Self {
        Self {
            params: params.clone(),
            allowed: allowed.map(<[bool]>::to_vec),
            sums: MomentSums::new(n_features),
            bounds: vec![0.0; n_features],
            gamma: vec![0.0; n_features],
        }
    }

    fn n_features(&self) -> usize {
        self.gamma.len()
    }

    /// How many of the largest values lie at or above the percentile's lower neighbour.
    fn n_largest(&self) -> usize {
        let last = self.sums.n_cells.saturating_sub(1);
        let below = (self.params.percentile / 100.0 * last as f64).floor() as u64;
        usize::try_from(last.saturating_sub(below).saturating_add(1)).unwrap_or(usize::MAX)
    }

    pub(crate) fn leaf(&self, pass: u32) -> VelocityPartial {
        let n = self.n_features();
        match pass {
            0 => VelocityPartial::Sums(MomentSums::new(n)),
            1 => VelocityPartial::Largest(vec![Vec::new(); n], self.n_largest()),
            _ => VelocityPartial::Fit(vec![0.0; n], vec![0.0; n]),
        }
    }

    /// Add the cells of `block` to `leaf`.
    ///
    /// # Errors
    /// Those of [`check_block`].
    pub(crate) fn fold(
        &self,
        leaf: &mut VelocityPartial,
        block: &PipelineBlock,
    ) -> Result<(), CytoplexError> {
        let layer = |parameter: &str, name: &str| {
            let layer = layer_of(block, name, METHOD)?;
            if matches!(leaf, VelocityPartial::Sums(_)) {
                check_block(METHOD, parameter, name, layer, self.n_features())?;
            }
            Ok::<_, CytoplexError>(layer)
        };
        let spliced = layer("spliced", &self.params.spliced)?;
        let unspliced = layer("unspliced", &self.params.unspliced)?;
        let rows = 0..block.cells.len();
        match leaf {
            VelocityPartial::Sums(sums) => {
                sums.n_cells += rows.len() as u64;
                for row in rows {
                    for_each_pair(spliced, unspliced, row, |feature, s, u| {
                        let feature = feature as usize;
                        sums.max_s[feature] = sums.max_s[feature].max(s);
                        sums.max_u[feature] = sums.max_u[feature].max(u);
                        let (s, u) = (f64::from(s), f64::from(u));
                        sums.u[feature] += u;
                        sums.uu[feature] += u * u;
                        sums.us[feature] += u * s;
                        sums.ss[feature] += s * s;
                    });
                }
            }
            VelocityPartial::Largest(largest, most) => {
                for row in rows {
                    for_each_pair(spliced, unspliced, row, |feature, s, u| {
                        let position = self.sums.position(feature as usize, s, u);
                        if position > 0.0 {
                            let kept = &mut largest[feature as usize];
                            kept.push(position);
                            if kept.len() >= most.saturating_mul(2).max(64) {
                                keep_largest(kept, *most);
                            }
                        }
                    });
                }
                for kept in largest.iter_mut() {
                    keep_largest(kept, *most);
                }
            }
            VelocityPartial::Fit(ss, us) => {
                for row in rows {
                    for_each_pair(spliced, unspliced, row, |feature, s, u| {
                        let feature = feature as usize;
                        let position = f64::from(self.sums.position(feature, s, u));
                        if position >= self.bounds[feature] {
                            let (s, u) = (f64::from(s), f64::from(u));
                            ss[feature] += s * s;
                            us[feature] += u * s;
                        }
                    });
                }
            }
        }
        Ok(())
    }

    /// Keep a pass's reduction (`None` for a stream without cells, which has no line).
    pub(crate) fn end_pass(&mut self, reduced: Option<VelocityPartial>) {
        match reduced {
            Some(VelocityPartial::Sums(sums)) => self.sums = sums,
            Some(VelocityPartial::Largest(mut largest, _)) => {
                let (n, percentile) = (self.sums.n_cells, self.params.percentile);
                self.bounds = (largest.iter_mut())
                    .map(|largest| percentile_of(largest, n, percentile))
                    .collect();
            }
            Some(VelocityPartial::Fit(ss, us)) => {
                self.gamma = (ss.iter().zip(&us))
                    .map(|(&ss, &us)| if ss > 0.0 { us / ss } else { 0.0 })
                    .collect();
            }
            None => {}
        }
    }

    /// The feature columns, and the apply pass.
    pub(crate) fn finish(self) -> (VelocityStatistics, VelocityMap) {
        let sums = &self.sums;
        let r2: Vec<f64> = (0..self.n_features())
            .map(|feature| {
                let (gamma, uu) = (self.gamma[feature], sums.uu[feature]);
                let total = uu - sums.u[feature] * sums.u[feature] / sums.n_cells as f64;
                // A feature without counts too: its sums are 0. NaN without cells.
                if total.is_nan() || total <= uu * ROUNDING {
                    return 0.0;
                }
                let residual =
                    uu - 2.0 * gamma * sums.us[feature] + gamma * gamma * sums.ss[feature];
                1.0 - residual / total
            })
            .collect();
        let genes = (0..self.n_features())
            .map(|feature| {
                r2[feature] > self.params.min_r2
                    && self.gamma[feature] > self.params.min_ratio
                    && sums.max_s[feature] > 0.0
                    && sums.max_u[feature] > 0.0
                    && self.allowed.as_ref().is_none_or(|allowed| allowed[feature])
            })
            .collect();
        let gamma = Arc::new(self.gamma);
        let [gamma_name, r2_name, genes_name] = velocity_columns(&self.params.into);
        let statistics = VelocityStatistics {
            columns: vec![
                (gamma_name, HvgValues::Float64(gamma.to_vec())),
                (r2_name, HvgValues::Float64(r2)),
                (genes_name, HvgValues::Boolean(genes)),
            ],
        };
        let map = VelocityMap {
            params: self.params,
            gamma,
        };
        (statistics, map)
    }
}

/// What `velocity`'s passes found.
#[derive(Debug, Clone, PartialEq)]
pub struct VelocityStatistics {
    pub(crate) columns: Vec<(String, HvgValues)>,
}

impl VelocityStatistics {
    /// The feature columns written, one value per feature present: the rate, the share of
    /// the variance its line explains and whether it is a velocity gene.
    pub fn columns(&self) -> &[(String, HvgValues)] {
        &self.columns
    }
}

/// The apply pass: writes the velocities.
#[derive(Debug, Clone)]
pub(crate) struct VelocityMap {
    params: Velocity,
    gamma: Arc<Vec<f64>>,
}

impl VelocityMap {
    /// The layers it reads.
    pub(crate) fn input_layers(&self) -> [&str; 2] {
        [&self.params.spliced, &self.params.unspliced]
    }

    /// `block` with its cells' velocities.
    ///
    /// # Errors
    /// `CP-E109` if the block lacks a layer, `CP-E117` if it has other features than the
    /// passes saw (cytoplex bugs, reported).
    pub(crate) fn apply(
        &self,
        mut block: PipelineBlock,
        pool: &CellBlockPool,
        store: &str,
    ) -> Result<PipelineBlock, CytoplexError> {
        let [spliced, unspliced] = self.input_layers();
        let spliced = layer_of(&block, spliced, store)?;
        let unspliced = layer_of(&block, unspliced, store)?;
        for layer in [spliced, unspliced] {
            if layer.n_features() as usize != self.gamma.len() {
                return Err(CytoplexError::InvalidCellBlock {
                    context: "velocity apply pass".to_owned(),
                    problem: format!(
                        "rates of {} features, a block of {} features",
                        self.gamma.len(),
                        layer.n_features()
                    ),
                });
            }
        }
        let mut parts = pool.take(ValueDtype::F32);
        let CellData::F32(data) = &mut parts.data else {
            unreachable!("the pool gives the dtype asked for")
        };
        parts.indptr.push(0);
        for row in 0..block.cells.len() {
            for_each_pair(spliced, unspliced, row, |feature, s, u| {
                let velocity = f64::from(u) - self.gamma[feature as usize] * f64::from(s);
                let velocity = velocity as f32;
                if velocity != 0.0 {
                    parts.indices.push(feature);
                    data.push(velocity);
                }
            });
            parts.indptr.push(parts.indices.len() as u64);
        }
        let velocities = CellBlock::from_parts(parts, self.gamma.len() as u64)?;
        if let Some(replaced) = block.layers.insert(self.params.into.clone(), velocities) {
            pool.recycle(replaced);
        }
        Ok(block)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_percentile_is_numpys() {
        // np.percentile(np.arange(1, 11, dtype="float32"), p)
        let values: Vec<f32> = (1..=10).map(|value| value as f32).collect();
        for (percentile, expected) in [(0.0, 1.0), (50.0, 5.5), (95.0, 9.55), (100.0, 10.0)] {
            let most = 10 - (percentile / 100.0 * 9.0_f64).floor() as usize;
            let mut largest = values.clone();
            keep_largest(&mut largest, most);
            assert_eq!(largest.len(), most);
            let found = percentile_of(&mut largest, 10, percentile);
            assert!((found - expected).abs() < 1e-12, "{percentile}: {found}");
        }
        // Zeros are not kept: 8 of 10 values are 0.
        assert_eq!(percentile_of(&mut [4.0, 2.0], 10, 50.0), 0.0);
        assert!((percentile_of(&mut [4.0, 2.0], 10, 85.0) - 1.3).abs() < 1e-6);
        assert_eq!(percentile_of(&mut [], 0, 95.0), 0.0);
        assert_eq!(percentile_of(&mut [3.0], 1, 95.0), 3.0);
    }

    #[test]
    fn pairs_cover_the_features_of_either_layer_once() {
        let spliced = CellBlock::from_f32(vec![0, 2, 2], vec![0, 2], vec![1.0, 2.0], 4).unwrap();
        let unspliced =
            CellBlock::from_u32(vec![0, 2, 3], vec![1, 2, 3], vec![5, 6, 7], 4).unwrap();
        let pairs = |row| {
            let mut found = Vec::new();
            for_each_pair(&spliced, &unspliced, row, |feature, s, u| {
                found.push((feature, s, u))
            });
            found
        };
        assert_eq!(pairs(0), [(0, 1.0, 0.0), (1, 0.0, 5.0), (2, 2.0, 6.0)]);
        assert_eq!(pairs(1), [(3, 0.0, 7.0)]);
    }
}
