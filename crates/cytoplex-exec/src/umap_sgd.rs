//! The UMAP SGD (task 6.9; made faster by 12.6): umap-learn's
//! `optimize_layout_euclidean(move_other=True, parallel=False)`, as scanpy runs it.
//!
//! Epoch by epoch, edge by edge in CSR order: a due edge pulls its two ends together,
//! then its negative samples (drawn from the head's own Tausworthe state) push the head
//! away. Gradients in `f64` clipped to 4, positions in `float32`, the learning rate
//! falling linearly. The powers of the squared distance come from cytoplex's own kernel
//! (`umap_power`), not libm, so the layout has the same bits on every platform (R11).
//!
//! This is the sequential order, the reference: `umap_sgd_parallel` runs the same samples
//! on any number of threads with the same bits (R11), through the same [`attract`] and
//! [`repel`]. [`Schedule`] holds what each sample touches (its edge's ends, its negative
//! targets), which depends only on the edges' counters and the generator states, never
//! on positions.
//!
//! Does not: densMAP, output metrics other than Euclidean.

use std::sync::atomic::{AtomicU32, Ordering};

use cytoplex_error::CytoplexError;

use crate::run_control::RunControl;
use crate::umap_power::Powers;
use crate::umap_spectral::Draws;

/// One kept edge: its tail and its sampling schedule (umap's `epochs_per_sample`,
/// `epochs_per_negative_sample`, `epoch_of_next_sample`, `epoch_of_next_negative_sample`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct Edge {
    pub(crate) tail: u32,
    epochs_per_sample: f64,
    epochs_per_negative: f64,
    next_sample: f64,
    next_negative: f64,
}

impl Edge {
    /// An edge sampled every `epochs_per_sample` epochs (-1 for never), with
    /// `negative_sample_rate` negative samples per sample.
    pub(crate) fn new(tail: u32, epochs_per_sample: f64, negative_sample_rate: u64) -> Self {
        let epochs_per_negative = epochs_per_sample / negative_sample_rate as f64;
        Self {
            tail,
            epochs_per_sample,
            epochs_per_negative,
            next_sample: epochs_per_sample,
            next_negative: epochs_per_negative,
        }
    }

    /// Whether the edge is due in `epoch`; if so, advances its schedule and returns its
    /// negative samples' count (umap truncates toward zero; a negative count samples
    /// nothing; a rate of 0 samples nothing and leaves the negative schedule alone).
    #[inline(always)]
    pub(crate) fn sample(&mut self, epoch: f64, negative_sample_rate: u64) -> Option<usize> {
        if self.next_sample > epoch {
            return None;
        }
        self.next_sample += self.epochs_per_sample;
        if negative_sample_rate == 0 {
            return Some(0);
        }
        let count = ((epoch - self.next_negative) / self.epochs_per_negative) as i64;
        self.next_negative += count as f64 * self.epochs_per_negative;
        Some(usize::try_from(count).unwrap_or(0))
    }
}

/// The kept edges in CSR order, by head, with their schedules and every vertex's
/// generator state: what decides which samples run and what they touch.
#[derive(Debug, Clone)]
pub(crate) struct Schedule {
    /// `edges[offsets[j]..offsets[j + 1]]` are head `j`'s.
    pub(crate) offsets: Vec<usize>,
    pub(crate) edges: Vec<Edge>,
    pub(crate) states: Vec<[i64; 3]>,
    pub(crate) negative_sample_rate: u64,
    pub(crate) modulo: Modulo,
}

impl Schedule {
    /// The schedule of `edges` (head `j`'s from `offsets[j]` to `offsets[j + 1]`), the
    /// generator states seeded from `seed`.
    pub(crate) fn new(
        offsets: Vec<usize>,
        edges: Vec<Edge>,
        negative_sample_rate: u64,
        seed: u64,
    ) -> Self {
        let n = offsets.len() - 1;
        Self {
            offsets,
            edges,
            states: vertex_states(n, seed),
            negative_sample_rate,
            // A graph without vertices has no edges, so never draws.
            modulo: Modulo::new(n.max(1) as u64),
        }
    }

    /// The number of vertices.
    pub(crate) fn n(&self) -> usize {
        self.offsets.len() - 1
    }

    /// Head `j`'s next negative target.
    #[inline(always)]
    pub(crate) fn draw(state: &mut [i64; 3], modulo: &Modulo) -> usize {
        modulo.of(tau_rand_int(state))
    }
}

/// The SGD's constants that every sample reads.
#[derive(Debug, Clone)]
pub(crate) struct Curve {
    pub(crate) dim: usize,
    pub(crate) a: f64,
    pub(crate) b: f64,
    pub(crate) gamma: f64,
    pub(crate) powers: Powers,
}

/// Where the positions live: a plain slice on one thread, atomics (relaxed loads and
/// stores, plain ones on aarch64 and x86) when units run on many.
pub(crate) trait Positions {
    fn get(&self, index: usize) -> f32;
    fn set(&mut self, index: usize, value: f32);
}

impl Positions for &mut [f32] {
    #[inline(always)]
    fn get(&self, index: usize) -> f32 {
        self[index]
    }

    #[inline(always)]
    fn set(&mut self, index: usize, value: f32) {
        self[index] = value;
    }
}

/// The positions shared by the parallel runner's threads.
#[derive(Clone, Copy)]
pub(crate) struct Shared<'a>(pub(crate) &'a [AtomicU32]);

impl Positions for Shared<'_> {
    #[inline(always)]
    fn get(&self, index: usize) -> f32 {
        f32::from_bits(self.0[index].load(Ordering::Relaxed))
    }

    #[inline(always)]
    fn set(&mut self, index: usize, value: f32) {
        self.0[index].store(value.to_bits(), Ordering::Relaxed);
    }
}

/// umap's `clip`: the gradient bounded to `[-4, 4]`.
#[inline(always)]
fn clip(value: f64) -> f64 {
    value.clamp(-4.0, 4.0)
}

/// umap's `rdist`: the squared distance in `float32`.
#[inline(always)]
fn rdist<P: Positions>(positions: &P, j: usize, k: usize, dim: usize) -> f32 {
    let mut result = 0.0_f32;
    for axis in 0..dim {
        let difference = positions.get(j * dim + axis) - positions.get(k * dim + axis);
        result += difference * difference;
    }
    result
}

/// An edge's attraction: both ends move.
#[inline(always)]
pub(crate) fn attract<P: Positions>(
    positions: &mut P,
    curve: &Curve,
    j: usize,
    k: usize,
    alpha: f64,
) {
    if curve.dim == 2 && j != k {
        attract_plane(positions, curve, j, k, alpha);
        return;
    }
    let Curve { dim, a, b, .. } = *curve;
    let distance = rdist(positions, j, k, dim);
    let grad_coeff = if distance > 0.0 {
        let (below, power) = curve.powers.both(distance);
        -2.0 * a * b * below / (a * power + 1.0)
    } else {
        0.0
    };
    for axis in 0..dim {
        let (head, tail) = (j * dim + axis, k * dim + axis);
        let difference = positions.get(head) - positions.get(tail);
        let grad = clip(grad_coeff * f64::from(difference));
        positions.set(head, (f64::from(positions.get(head)) + grad * alpha) as f32);
        positions.set(tail, (f64::from(positions.get(tail)) - grad * alpha) as f32);
    }
}

/// [`attract`] in two dimensions for `j != k`: the four coordinates are distinct, so each
/// is read once, up front, and every operation is the loop's, in its order (12.12: the
/// loads leave the dependent chain).
#[inline(always)]
fn attract_plane<P: Positions>(positions: &mut P, curve: &Curve, j: usize, k: usize, alpha: f64) {
    let Curve { a, b, .. } = *curve;
    let (j0, j1) = (positions.get(2 * j), positions.get(2 * j + 1));
    let (k0, k1) = (positions.get(2 * k), positions.get(2 * k + 1));
    let (d0, d1) = (j0 - k0, j1 - k1);
    let mut distance = 0.0_f32;
    distance += d0 * d0;
    distance += d1 * d1;
    let grad_coeff = if distance > 0.0 {
        let (below, power) = curve.powers.both(distance);
        -2.0 * a * b * below / (a * power + 1.0)
    } else {
        0.0
    };
    let grad = clip(grad_coeff * f64::from(d0));
    positions.set(2 * j, (f64::from(j0) + grad * alpha) as f32);
    positions.set(2 * k, (f64::from(k0) - grad * alpha) as f32);
    let grad = clip(grad_coeff * f64::from(d1));
    positions.set(2 * j + 1, (f64::from(j1) + grad * alpha) as f32);
    positions.set(2 * k + 1, (f64::from(k1) - grad * alpha) as f32);
}

/// A negative sample's repulsion: only the head moves.
#[inline(always)]
pub(crate) fn repel<P: Positions>(
    positions: &mut P,
    curve: &Curve,
    j: usize,
    k: usize,
    alpha: f64,
) {
    if curve.dim == 2 {
        repel_plane(positions, curve, j, k, alpha);
        return;
    }
    let Curve {
        dim, a, b, gamma, ..
    } = *curve;
    let distance = rdist(positions, j, k, dim);
    let grad_coeff = if distance > 0.0 {
        let dist_squared = f64::from(distance);
        2.0 * gamma * b / ((0.001 + dist_squared) * (a * curve.powers.power(distance) + 1.0))
    } else {
        // umap skips j == k and moves nothing for a coincident other vertex.
        0.0
    };
    if grad_coeff > 0.0 {
        for axis in 0..dim {
            let (head, other) = (j * dim + axis, k * dim + axis);
            let difference = positions.get(head) - positions.get(other);
            let grad = clip(grad_coeff * f64::from(difference));
            positions.set(head, (f64::from(positions.get(head)) + grad * alpha) as f32);
        }
    }
}

/// [`repel`] in two dimensions, each coordinate read once: only the head moves, and only
/// when the distance is positive, so `k != j` and no write changes a later read.
#[inline(always)]
fn repel_plane<P: Positions>(positions: &mut P, curve: &Curve, j: usize, k: usize, alpha: f64) {
    let Curve { a, b, gamma, .. } = *curve;
    let (j0, j1) = (positions.get(2 * j), positions.get(2 * j + 1));
    let (k0, k1) = (positions.get(2 * k), positions.get(2 * k + 1));
    let (d0, d1) = (j0 - k0, j1 - k1);
    let mut distance = 0.0_f32;
    distance += d0 * d0;
    distance += d1 * d1;
    if distance > 0.0 {
        let dist_squared = f64::from(distance);
        let grad_coeff =
            2.0 * gamma * b / ((0.001 + dist_squared) * (a * curve.powers.power(distance) + 1.0));
        if grad_coeff > 0.0 {
            let grad = clip(grad_coeff * f64::from(d0));
            positions.set(2 * j, (f64::from(j0) + grad * alpha) as f32);
            let grad = clip(grad_coeff * f64::from(d1));
            positions.set(2 * j + 1, (f64::from(j1) + grad * alpha) as f32);
        }
    }
}

/// umap's learning rate in `epoch`.
pub(crate) fn learning_rate(initial_alpha: f64, epoch: usize, n_epochs: usize) -> f64 {
    if epoch == 0 {
        initial_alpha
    } else {
        initial_alpha * (1.0 - (epoch - 1) as f64 / n_epochs as f64)
    }
}

/// The SGD in the sequential order (one thread: every sample depends on the last), the
/// reference the parallel runner is tested against.
#[cfg_attr(not(test), allow(dead_code))]
pub(crate) fn optimize_sequential(
    embedding: &mut [f32],
    schedule: &mut Schedule,
    curve: &Curve,
    n_epochs: usize,
    initial_alpha: f64,
    control: &RunControl,
) -> Result<(), CytoplexError> {
    let n = schedule.n();
    let rate = schedule.negative_sample_rate;
    let Schedule {
        offsets,
        edges,
        states,
        modulo,
        ..
    } = schedule;
    let mut embedding = embedding;
    for epoch in 0..n_epochs {
        control.check()?;
        let alpha = learning_rate(initial_alpha, epoch, n_epochs);
        let current_epoch = epoch as f64;
        for j in 0..n {
            let state = &mut states[j];
            for edge in &mut edges[offsets[j]..offsets[j + 1]] {
                let Some(count) = edge.sample(current_epoch, rate) else {
                    continue;
                };
                attract(&mut embedding, curve, j, edge.tail as usize, alpha);
                for _ in 0..count {
                    let k = Schedule::draw(state, modulo);
                    repel(&mut embedding, curve, j, k, alpha);
                }
            }
        }
    }
    Ok(())
}

/// umap's `tau_rand_int` on a vertex's three states (Tausworthe, 32-bit states held in
/// `i64` as umap holds them; the result truncated to `int32`, umap's signature).
#[inline(always)]
pub(crate) fn tau_rand_int(state: &mut [i64; 3]) -> i64 {
    state[0] = (((state[0] & 4_294_967_294) << 12) & 0xFFFF_FFFF)
        ^ ((((state[0] << 13) & 0xFFFF_FFFF) ^ state[0]) >> 19);
    state[1] = (((state[1] & 4_294_967_288) << 4) & 0xFFFF_FFFF)
        ^ ((((state[1] << 2) & 0xFFFF_FFFF) ^ state[1]) >> 25);
    state[2] = (((state[2] & 4_294_967_280) << 17) & 0xFFFF_FFFF)
        ^ ((((state[2] << 3) & 0xFFFF_FFFF) ^ state[2]) >> 11);
    i64::from((state[0] ^ state[1] ^ state[2]) as i32)
}

/// The generator states of every vertex: 32-bit values from the seed, each above the
/// Tausworthe minimum of its component (2, 8, 16).
fn vertex_states(n: usize, seed: u64) -> Vec<[i64; 3]> {
    let mut draws = Draws::new(seed, 0x5441_5553);
    (0..n)
        .map(|_| {
            let mut state = [0_i64; 3];
            for (value, minimum) in state.iter_mut().zip([2_i64, 8, 16]) {
                *value = i64::from((draws.next_u64() >> 32) as u32) | minimum;
            }
            state
        })
        .collect()
}

/// numba's `%` on a signed `int32` draw (Python's: never negative), as a multiply by a
/// precomputed reciprocal (Lemire's `fastmod`, exact for every 32-bit dividend and
/// divisor) instead of a division.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Modulo {
    n: u64,
    multiplier: u64,
    /// `2^31 mod n`: the draw is shifted by `2^31` to be unsigned.
    offset: u64,
}

impl Modulo {
    /// Python's `x % n` for `n` from 1 to `2^32 - 1` (a graph's vertices: its indices are
    /// `u32`).
    pub(crate) fn new(n: u64) -> Self {
        assert!((1..=u64::from(u32::MAX)).contains(&n), "{n} vertices");
        Self {
            n,
            multiplier: (u64::MAX / n).wrapping_add(1),
            offset: (1_u64 << 31) % n,
        }
    }

    /// `x mod n` in `[0, n)` for `x` in the `i32` range.
    #[inline(always)]
    pub(crate) fn of(&self, x: i64) -> usize {
        let shifted = (x + (1 << 31)) as u64;
        let low = self.multiplier.wrapping_mul(shifted);
        let remainder = ((u128::from(low) * u128::from(self.n)) >> 64) as u64;
        let value = if remainder >= self.offset {
            remainder - self.offset
        } else {
            remainder + self.n - self.offset
        };
        value as usize
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tau_rand_int_matches_umap() {
        // umap.utils.tau_rand_int on np.array([12345, 67890, 13579]), five draws.
        let mut state = [12_345_i64, 67_890, 13_579];
        let draws: Vec<i64> = (0..5).map(|_| tau_rand_int(&mut state)).collect();
        assert_eq!(
            draws,
            [
                1_762_857_971,
                962_756_195,
                1_349_868_690,
                -1_122_795_377,
                -1_413_367_045,
            ]
        );
    }

    #[test]
    fn modulo_is_pythons() {
        let mut draws = Draws::new(7, 1);
        let mut divisors = vec![
            1_u64,
            2,
            3,
            7,
            49_888,
            1 << 31,
            (1 << 31) + 1,
            u64::from(u32::MAX),
        ];
        divisors.extend((0..200).map(|_| 1 + (draws.next_u64() >> 40)));
        divisors.extend((0..50).map(|_| 1 + (draws.next_u64() >> 33)));
        for n in divisors {
            let modulo = Modulo::new(n);
            let mut values = vec![
                i64::from(i32::MIN),
                i64::from(i32::MIN) + 1,
                -1,
                0,
                1,
                i64::from(i32::MAX),
                i64::from(i32::MAX) - 1,
            ];
            values.extend((0..2_000).map(|_| i64::from(draws.next_u64() as i32)));
            for x in values {
                assert_eq!(modulo.of(x) as i64, x.rem_euclid(n as i64), "{x} mod {n}");
            }
        }
    }

    #[test]
    fn edges_follow_umaps_schedule() {
        // epochs_per_sample 2.5, rate 5: due at epochs 3, 5, 8, ...; negative counts as
        // umap's loop computes them.
        let mut edge = Edge::new(0, 2.5, 5);
        let due: Vec<(usize, usize)> = (0..10)
            .filter_map(|epoch| edge.sample(epoch as f64, 5).map(|count| (epoch, count)))
            .collect();
        assert_eq!(due, [(3, 5), (5, 4), (8, 6)]);
        let mut never = Edge::new(0, -1.0, 5);
        // -1 epochs per sample: due every epoch with next_sample moving down, as umap.
        assert!(never.sample(0.0, 5).is_some());
        let mut no_negatives = Edge::new(0, 1.0, 0);
        assert_eq!(no_negatives.sample(1.0, 0), Some(0));
    }
}
