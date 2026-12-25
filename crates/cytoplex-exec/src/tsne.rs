//! t-SNE (issue #43), as scikit-learn's Barnes-Hut `TSNE`, which scanpy's `tl.tsne` runs,
//! with openTSNE's learning rate, epochs and start.
//!
//! Does: find each cell's `3 perplexity + 1` nearest neighbours in the embedding
//! (`neighbors.rs`), weight them by a Gaussian whose width gives the perplexity
//! (scikit-learn's search and tolerance), add both directions of an edge and normalise to
//! the joint probabilities; start from the embedding's principal components scaled to a
//! standard deviation of 1e-4 (or random positions) with a little noise, which parts
//! cells of the same position; then descend the Kullback-Leibler divergence with momentum
//! and gains, the attraction exaggerated in the first 250 epochs (`tsne_forces.rs` has the
//! forces). A step of a cell is at most [`LARGEST_STEP`] long, as openTSNE's.
//! Sums over cells add fixed parts in row order: the same bits on any thread count (R11).
//! Does not: stop early (scikit-learn may after 300 epochs without progress), report the
//! divergence, or keep scikit-learn's heavier tail in three dimensions (openTSNE does not
//! either).

use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::{Neighbors, TSNE_EXAGGERATED_EPOCHS, Tsne, TsneInit};
use faer::{Mat, Side};
use rayon::prelude::*;

use crate::neighbors::{self, NeighborGraph};
use crate::run_control::RunControl;
use crate::tsne_forces::{CELL_CHUNK, JointProbabilities, attraction, repulsion};
use crate::umap_spectral::Draws;

/// The entropy a cell's Gaussian may miss the perplexity's by (scikit-learn's).
const ENTROPY_TOLERANCE: f64 = 1e-5;

/// Halvings and doublings of a Gaussian's precision before the last one is taken.
const PRECISION_STEPS: usize = 200;

/// The standard deviation of the start's first dimension (scikit-learn's and openTSNE's).
const START_SCALE: f64 = 1e-4;

/// The noise added to a start from principal components, of [`START_SCALE`] (openTSNE's).
const START_NOISE: f64 = 0.01;

/// The momentum of every epoch (openTSNE's; scikit-learn has 0.5 in the exaggerated ones).
const MOMENTUM: f64 = 0.8;

/// The smallest gain of a coordinate.
const SMALLEST_GAIN: f64 = 0.01;

/// The smallest learning rate chosen from the number of cells (scikit-learn's).
const SMALLEST_RATE: f64 = 50.0;

/// The longest step of a cell in an epoch (openTSNE's `max_step_norm`).
const LARGEST_STEP: f64 = 5.0;

/// What a `tsne` node computed.
#[derive(Debug, Clone, PartialEq)]
pub struct TsneStatistics {
    pub(crate) cells: Arc<Vec<u64>>,
    pub(crate) n_components: usize,
    pub(crate) layout: Vec<f32>,
}

impl TsneStatistics {
    /// The store table position of each row.
    pub fn cells(&self) -> &[u64] {
        &self.cells
    }

    /// The dimensions of the layout.
    pub fn n_components(&self) -> usize {
        self.n_components
    }

    /// The layout, row-major (scanpy's `X_tsne`).
    pub fn layout(&self) -> &[f32] {
        &self.layout
    }
}

/// The row-major t-SNE layout of the rows of `values` (row-major, `width` a row) as `params`
/// ask (`params.embedding` and `params.into` are not read), on the current rayon pool.
///
/// # Errors
/// `CP-E215` for a perplexity that is not below the number of rows, or a value that is not
/// finite; `CP-E503` when cancelled.
pub(crate) fn layout(
    values: &[f32],
    width: usize,
    params: &Tsne,
    control: &RunControl,
) -> Result<Vec<f32>, CytoplexError> {
    let n = values.len() / width.max(1);
    if params.perplexity >= n as f64 {
        return Err(invalid(
            "perplexity",
            &params.perplexity.to_string(),
            &format!("{n} cells reach the step when the plan runs"),
            "a perplexity below the number of cells",
        ));
    }
    if let Some(position) = values.iter().position(|value| !value.is_finite()) {
        return Err(invalid(
            "embedding",
            &format!("'{}'", params.embedding),
            &format!(
                "row {}, component {} is {}",
                position / width,
                position % width,
                values[position]
            ),
            "an embedding of finite values",
        ));
    }
    let search = Neighbors {
        embedding: params.embedding.clone(),
        n_components: None,
        // The cell itself counts there.
        n_neighbors: params.n_neighbors(n as u64) + 1,
        metric: params.metric,
        search: params.search,
        seed: params.seed,
        key: None,
    };
    let graph = neighbors::search(values, width, &search, None, control)?;
    let joint = joint_probabilities(graph, params.perplexity);
    if params.n_components == 2 {
        descend::<2>(&joint, start(values, width, params)?, params, control)
    } else {
        descend::<3>(&joint, start(values, width, params)?, params, control)
    }
}

/// The joint probabilities of the cells of `graph` (scikit-learn's
/// `_joint_probabilities_nn`): each cell's Gaussian weights of its neighbours, both
/// directions of an edge added, over their sum.
fn joint_probabilities(graph: NeighborGraph, perplexity: f64) -> JointProbabilities {
    let n = graph.n_cells();
    let k = graph.n_neighbors() - 1;
    let mut weights = vec![0.0_f32; n * k];
    weights
        .par_chunks_mut(k)
        .zip(graph.distances().par_chunks(k))
        .for_each_init(Vec::new, |squared, (weights, distances)| {
            squared.clear();
            squared.extend(distances.iter().map(|&d| f64::from(d) * f64::from(d)));
            gaussian_weights(squared, perplexity, weights);
        });
    // The transpose: rows in order, so each of its rows has increasing columns.
    let mut starts = vec![0_usize; n + 1];
    for &column in graph.indices() {
        starts[column as usize + 1] += 1;
    }
    for row in 0..n {
        starts[row + 1] += starts[row];
    }
    let mut next = starts.clone();
    let mut mirrored = vec![(0_u32, 0.0_f32); n * k];
    for (entry, (&column, &weight)) in graph.indices().iter().zip(&weights).enumerate() {
        let slot = &mut next[column as usize];
        mirrored[*slot] = ((entry / k) as u32, weight);
        *slot += 1;
    }
    let scale = 1.0 / (2.0 * n as f64);
    let parts: Vec<(Vec<usize>, Vec<u32>, Vec<f32>)> = (0..n.div_ceil(CELL_CHUNK))
        .into_par_iter()
        .map(|chunk| {
            let rows = chunk * CELL_CHUNK..n.min((chunk + 1) * CELL_CHUNK);
            // Every edge has a place at most twice: growing the buffers would copy them.
            let most = rows.len() * k + starts[rows.end] - starts[rows.start];
            let mut lengths = Vec::with_capacity(rows.len());
            let mut indices = Vec::with_capacity(most);
            let mut values = Vec::with_capacity(most);
            for row in rows {
                let before = indices.len();
                let own = row * k..(row + 1) * k;
                let mut left = (graph.indices()[own.clone()].iter().copied())
                    .zip(weights[own].iter().copied())
                    .peekable();
                let mut right = (mirrored[starts[row]..starts[row + 1]].iter().copied()).peekable();
                loop {
                    let column = match (left.peek(), right.peek()) {
                        (Some(a), Some(b)) => a.0.min(b.0),
                        (Some(a), None) => a.0,
                        (None, Some(b)) => b.0,
                        (None, None) => break,
                    };
                    let mut sum = 0.0;
                    for (_, weight) in left
                        .next_if(|entry| entry.0 == column)
                        .into_iter()
                        .chain(right.next_if(|entry| entry.0 == column))
                    {
                        sum += f64::from(weight);
                    }
                    if sum > 0.0 {
                        indices.push(column);
                        values.push((sum * scale) as f32);
                    }
                }
                lengths.push(indices.len() - before);
            }
            (lengths, indices, values)
        })
        .collect();
    // Freed before the parts are copied: `estimate()` prices no more than what is held here.
    drop((graph, weights, mirrored));
    let entries = parts.iter().map(|part| part.1.len()).sum();
    let mut joint = JointProbabilities {
        indptr: Vec::with_capacity(n + 1),
        indices: Vec::with_capacity(entries),
        values: Vec::with_capacity(entries),
    };
    let mut end = 0;
    joint.indptr.push(0);
    for (lengths, indices, values) in parts {
        for length in lengths {
            end += length;
            joint.indptr.push(end);
        }
        joint.indices.extend(indices);
        joint.values.extend(values);
    }
    joint
}

/// The weights `exp(-b d)` of the `squared` distances `d` over their sum, `b` such that their
/// entropy is the logarithm of `perplexity` (as near as distances of the same value let it
/// come).
fn gaussian_weights(squared: &[f64], perplexity: f64, weights: &mut [f32]) {
    let nearest = squared.iter().copied().fold(f64::INFINITY, f64::min);
    let wanted = perplexity.ln();
    let (mut precision, mut low, mut high) = (1.0_f64, None, None);
    for _ in 0..PRECISION_STEPS {
        let (mut sum, mut moment) = (0.0, 0.0);
        for &distance in squared {
            // From the nearest: the weights' ratios are the same and none underflow.
            let distance = distance - nearest;
            let weight = (-distance * precision).exp();
            sum += weight;
            moment += distance * weight;
        }
        for (out, &distance) in weights.iter_mut().zip(squared) {
            *out = ((-(distance - nearest) * precision).exp() / sum) as f32;
        }
        let entropy = sum.ln() + precision * moment / sum;
        if (entropy - wanted).abs() <= ENTROPY_TOLERANCE {
            break;
        }
        if entropy > wanted {
            low = Some(precision);
            precision = high.map_or(precision * 2.0, |high| (precision + high) / 2.0);
        } else {
            high = Some(precision);
            precision = low.map_or(precision / 2.0, |low| (precision + low) / 2.0);
        }
    }
}

/// The positions the layout starts from.
fn start<const D: usize>(
    values: &[f32],
    width: usize,
    params: &Tsne,
) -> Result<Vec<[f64; D]>, CytoplexError> {
    let mut draws = Draws::new(params.seed, 0x7453_4E45);
    let mut positions = match params.init {
        TsneInit::Pca => principal_components(values, width)?,
        TsneInit::Random => vec![[0.0; D]; values.len() / width],
    };
    let first: Vec<[f64; 1]> = positions.iter().map(|position| [position[0]]).collect();
    let spread = mean(&first.iter().map(|x| [x[0] * x[0]]).collect::<Vec<_>>())[0].sqrt();
    // All rows equal: the noise alone.
    let scale = if spread > 0.0 {
        START_SCALE / spread
    } else {
        0.0
    };
    let noise = match params.init {
        TsneInit::Pca => START_SCALE * START_NOISE,
        TsneInit::Random => START_SCALE,
    };
    for value in positions.iter_mut().flatten() {
        *value = *value * scale + noise * draws.normal();
    }
    Ok(positions)
}

/// The rows of `values` on their first `D` principal axes, each signed so that its largest
/// absolute entry is positive (0 past the embedding's width).
fn principal_components<const D: usize>(
    values: &[f32],
    width: usize,
) -> Result<Vec<[f64; D]>, CytoplexError> {
    let n = values.len() / width;
    let sums = |of: &(dyn Fn(&[f32], &mut [f64]) + Sync), length: usize| -> Vec<f64> {
        let parts: Vec<Vec<f64>> = values
            .par_chunks(CELL_CHUNK * width)
            .map(|rows| {
                let mut sums = vec![0.0; length];
                rows.chunks(width).for_each(|row| of(row, &mut sums));
                sums
            })
            .collect();
        let mut total = vec![0.0; length];
        for part in parts {
            for (total, value) in total.iter_mut().zip(part) {
                *total += value;
            }
        }
        total
    };
    let mut means = sums(
        &|row, sums| {
            for (sum, &value) in sums.iter_mut().zip(row) {
                *sum += f64::from(value);
            }
        },
        width,
    );
    means.iter_mut().for_each(|value| *value /= n as f64);
    let products = sums(
        &|row, sums| {
            for (i, &a) in row.iter().enumerate() {
                let a = f64::from(a) - means[i];
                for (j, &b) in row.iter().enumerate().skip(i) {
                    sums[i * width + j] += a * (f64::from(b) - means[j]);
                }
            }
        },
        width * width,
    );
    let covariance = Mat::from_fn(width, width, |i, j| products[i.min(j) * width + i.max(j)]);
    let eigen = covariance.self_adjoint_eigen(Side::Lower).map_err(|_| {
        invalid(
            "embedding",
            "the embedding's covariance",
            "its principal components did not converge",
            "an embedding of moderate values, or init=\"random\"",
        )
    })?;
    // Eigenvalues rise: the last columns are the first axes.
    let axes: Vec<Vec<f64>> =
        (0..D.min(width))
            .map(|rank| {
                let axis: Vec<f64> = (0..width)
                    .map(|row| eigen.U()[(row, width - 1 - rank)])
                    .collect();
                let largest = (axis.iter().copied()).fold(0.0_f64, |best, v| {
                    if v.abs() > best.abs() { v } else { best }
                });
                axis.iter().map(|value| value * largest.signum()).collect()
            })
            .collect();
    Ok(values
        .par_chunks(width)
        .map(|row| {
            std::array::from_fn(|rank| {
                axes.get(rank).map_or(0.0, |axis| {
                    (axis.iter().zip(row).zip(&means))
                        .map(|((axis, &value), mean)| axis * (f64::from(value) - mean))
                        .sum()
                })
            })
        })
        .collect())
}

/// The mean position, summed by chunks.
fn mean<const D: usize>(positions: &[[f64; D]]) -> [f64; D] {
    let parts: Vec<[f64; D]> = positions
        .par_chunks(CELL_CHUNK)
        .map(|chunk| std::array::from_fn(|axis| chunk.iter().map(|position| position[axis]).sum()))
        .collect();
    std::array::from_fn(|axis| {
        parts.iter().map(|part| part[axis]).sum::<f64>() / positions.len() as f64
    })
}

/// A coordinate's last step and gain.
#[derive(Clone, Copy)]
struct Momentum<const D: usize> {
    step: [f64; D],
    gain: [f64; D],
}

/// `params.n_epochs` epochs of gradient descent from `positions`; the layout, row-major.
fn descend<const D: usize>(
    joint: &JointProbabilities,
    mut positions: Vec<[f64; D]>,
    params: &Tsne,
    control: &RunControl,
) -> Result<Vec<f32>, CytoplexError> {
    let n = positions.len() as f64;
    let rest = Momentum {
        step: [0.0; D],
        gain: [1.0; D],
    };
    let mut momenta = vec![rest; positions.len()];
    for epoch in 0..params.n_epochs {
        control.check()?;
        if epoch == TSNE_EXAGGERATED_EPOCHS {
            momenta.fill(rest);
        }
        let exaggeration = if epoch < TSNE_EXAGGERATED_EPOCHS {
            params.early_exaggeration
        } else {
            1.0
        };
        let rate =
            (params.learning_rate).unwrap_or_else(|| (n / (4.0 * exaggeration)).max(SMALLEST_RATE));
        let (repulsions, total) = repulsion(&positions);
        let attractions = attraction(joint, &positions);
        (positions.par_iter_mut())
            .zip(&mut momenta)
            .zip(attractions.par_iter().zip(&repulsions))
            .with_min_len(1024)
            .for_each(|((position, momentum), (attraction, repulsion))| {
                for axis in 0..D {
                    let gradient =
                        4.0 * (exaggeration * attraction[axis] - repulsion[axis] / total);
                    let (step, gain) = (&mut momentum.step[axis], &mut momentum.gain[axis]);
                    *gain = if *step * gradient < 0.0 {
                        *gain + 0.2
                    } else {
                        (*gain * 0.8).max(SMALLEST_GAIN)
                    };
                    *step = MOMENTUM * *step - rate * *gain * gradient;
                }
                let length = momentum.step.iter().map(|v| v * v).sum::<f64>().sqrt();
                let shorten = if length > LARGEST_STEP {
                    LARGEST_STEP / length
                } else {
                    1.0
                };
                for (value, step) in position.iter_mut().zip(&mut momentum.step) {
                    *step *= shorten;
                    *value += *step;
                }
            });
        let centre = mean(&positions);
        positions.par_iter_mut().for_each(|position| {
            for (value, centre) in position.iter_mut().zip(centre) {
                *value -= centre;
            }
        });
    }
    Ok(positions
        .iter()
        .flatten()
        .map(|&value| value as f32)
        .collect())
}

fn invalid(parameter: &str, value: &str, problem: &str, accepted: &str) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: "tsne".to_owned(),
        parameter: parameter.to_owned(),
        value: value.to_owned(),
        problem: problem.to_owned(),
        accepted: accepted.to_owned(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_weights_have_the_perplexity() {
        let squared: Vec<f64> = (0..90).map(|i| 1e6 + f64::from(i * i)).collect();
        let mut weights = vec![0.0_f32; 90];
        gaussian_weights(&squared, 30.0, &mut weights);
        let entropy: f64 = (weights.iter())
            .map(|&w| f64::from(w))
            .filter(|&w| w > 0.0)
            .map(|w| -w * w.ln())
            .sum();
        assert!((entropy.exp() - 30.0).abs() < 1e-3, "{}", entropy.exp());
        // More neighbours at the smallest distance than the perplexity: they share it.
        let squared: Vec<f64> = (0..90).map(|i| f64::from(u8::from(i >= 40))).collect();
        gaussian_weights(&squared, 30.0, &mut weights);
        assert!(weights[..40].iter().all(|w| (w - 0.025).abs() < 1e-6));
        assert!(weights[40..].iter().all(|&w| w < 1e-6));
    }

    #[test]
    fn the_joint_probabilities_are_symmetric_and_sum_to_1() {
        let mut draws = Draws::new(1, 1);
        let values: Vec<f32> = (0..600).map(|_| draws.normal() as f32).collect();
        let params = Tsne {
            perplexity: 10.0,
            ..Tsne::new("X_pca")
        };
        let search = Neighbors {
            embedding: String::new(),
            n_components: None,
            n_neighbors: params.n_neighbors(200) + 1,
            metric: params.metric,
            search: params.search,
            seed: 0,
            key: None,
        };
        let graph = neighbors::nearest_neighbors(&values, 3, &search).unwrap();
        let joint = joint_probabilities(graph, 10.0);
        let mut dense = vec![0.0_f64; 200 * 200];
        for row in 0..200 {
            for entry in joint.indptr[row]..joint.indptr[row + 1] {
                dense[row * 200 + joint.indices[entry] as usize] = joint.values[entry].into();
            }
        }
        assert!((dense.iter().sum::<f64>() - 1.0).abs() < 1e-5);
        assert!((0..200).all(|i| (0..i).all(|j| dense[i * 200 + j] == dense[j * 200 + i])));
    }

    #[test]
    fn small_and_equal_rows_are_laid_out() {
        let control = RunControl::new();
        for n_components in [2_u64, 3] {
            let params = Tsne {
                n_components,
                perplexity: 1.0,
                ..Tsne::new("X_pca")
            };
            // Two cells, one component; then rows that are all equal.
            for values in [vec![0.0_f32, 1.0], vec![2.0; 50]] {
                let found = layout(&values, 1, &params, &control).unwrap();
                assert_eq!(found.len(), values.len() * n_components as usize);
                assert!(found.iter().all(|value| value.is_finite()));
            }
            let error = layout(&[1.0], 1, &params, &control).unwrap_err();
            assert_eq!(error.code(), "CP-E215");
        }
    }
}
