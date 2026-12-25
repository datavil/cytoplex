//! The forces of a t-SNE layout (issue #43): Barnes and Hut's approximate repulsion and the
//! exact attraction along the joint probabilities' edges.
//!
//! Does: sort the cells along a Morton curve, build a quadtree (an octree in three
//! dimensions) over them and give each cell the sum of the forces of all others, a square of
//! the tree seen under less than [`ANGLE`] acting from its centre of mass (scikit-learn's
//! `angle`). The cells of a leaf share one walk of the tree, which tests a square against
//! the nearest point of the leaf's box: at least as exact as a walk for each cell. Sums run
//! over parts that depend on the cells alone, in their order: the same bits on any
//! thread count (R11).
//! Does not: move the cells (`tsne.rs`).

use rayon::prelude::*;

/// The largest angle a square is seen under and still acts as one point: its side divided
/// by its distance (scikit-learn's default).
const ANGLE: f64 = 0.5;

/// The most cells of a leaf (but at the tree's full depth).
const LEAF_CELLS: usize = 16;

/// The leaves a parallel task handles.
const LEAF_CHUNK: usize = 32;

/// The cells a parallel task handles where the tree is not walked.
pub(crate) const CELL_CHUNK: usize = 4096;

/// Squares of more cells than this build their children in parallel.
const PARALLEL_CELLS: usize = 4096;

/// The joint probabilities of the cells in CSR, both directions of an edge stored; they
/// sum to 1.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct JointProbabilities {
    pub(crate) indptr: Vec<usize>,
    pub(crate) indices: Vec<u32>,
    pub(crate) values: Vec<f32>,
}

/// A square of the tree with the squares inside it after it (depth first).
#[derive(Debug, Clone, Copy)]
struct Square<const D: usize> {
    /// The centre of mass of its cells.
    centre: [f64; D],
    /// The squared side.
    side_squared: f64,
    /// Its first cell in Morton order.
    start: u32,
    cells: u32,
    /// Itself and the squares inside it.
    squares: u32,
    leaf: bool,
}

/// The bits of each coordinate in a Morton code.
const fn bits(dimensions: usize) -> u32 {
    if dimensions == 2 { 31 } else { 21 }
}

/// The sum over the other cells `j` of `q_ij^2 (y_i - y_j)` for each cell `i`, with
/// `q_ij = 1 / (1 + |y_i - y_j|^2)`, and the sum of `q_ij` over all pairs.
pub(crate) fn repulsion<const D: usize>(positions: &[[f64; D]]) -> (Vec<[f64; D]>, f64) {
    let tree = Tree::new(positions);
    let leaves: Vec<u32> = (0..tree.squares.len() as u32)
        .filter(|&index| tree.squares[index as usize].leaf)
        .collect();
    let parts: Vec<(Vec<[f64; D]>, f64)> = leaves
        .par_chunks(LEAF_CHUNK)
        .map_init(Sources::default, |sources, leaves| {
            let (mut forces, mut total) = (Vec::with_capacity(LEAF_CHUNK * LEAF_CELLS), 0.0);
            for &leaf in leaves {
                total += tree.leaf_forces(leaf as usize, sources, &mut forces);
            }
            (forces, total)
        })
        .collect();
    let mut forces = vec![[0.0; D]; positions.len()];
    let mut total = 0.0;
    let mut order = tree.order.iter();
    for (part, sum) in parts {
        total += sum;
        // The leaves hold the cells in Morton order.
        for (force, &(_, cell)) in part.into_iter().zip(&mut order) {
            forces[cell as usize] = force;
        }
    }
    (forces, total)
}

/// The sum over the edges of cell `i` of `p_ij q_ij (y_i - y_j)` for each cell.
pub(crate) fn attraction<const D: usize>(
    joint: &JointProbabilities,
    positions: &[[f64; D]],
) -> Vec<[f64; D]> {
    (0..positions.len())
        .into_par_iter()
        .with_min_len(256)
        .map(|cell| {
            let here = &positions[cell];
            let mut force = [0.0; D];
            let edges = joint.indptr[cell]..joint.indptr[cell + 1];
            for (&other, &p) in joint.indices[edges.clone()]
                .iter()
                .zip(&joint.values[edges])
            {
                let there = &positions[other as usize];
                let offset: [f64; D] = std::array::from_fn(|axis| here[axis] - there[axis]);
                let squared: f64 = offset.iter().map(|value| value * value).sum();
                let weight = f64::from(p) / (1.0 + squared);
                for (sum, value) in force.iter_mut().zip(offset) {
                    *sum += weight * value;
                }
            }
            force
        })
        .collect()
}

struct Tree<const D: usize> {
    /// Each cell's Morton code and row, sorted.
    order: Vec<(u64, u32)>,
    /// The positions in that order.
    sorted: Vec<[f64; D]>,
    squares: Vec<Square<D>>,
}

impl<const D: usize> Tree<D> {
    fn new(positions: &[[f64; D]]) -> Self {
        let (mut low, mut high) = (positions[0], positions[0]);
        for position in positions {
            for axis in 0..D {
                low[axis] = low[axis].min(position[axis]);
                high[axis] = high[axis].max(position[axis]);
            }
        }
        let side = (0..D)
            .map(|axis| high[axis] - low[axis])
            .fold(0.0, f64::max);
        let last = (1_u64 << bits(D)) - 1;
        let scale = if side > 0.0 { last as f64 / side } else { 0.0 };
        let mut order: Vec<(u64, u32)> = positions
            .par_iter()
            .enumerate()
            .map(|(cell, position)| {
                let code = (0..D).fold(0, |code, axis| {
                    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                    let step = (((position[axis] - low[axis]) * scale) as u64).min(last);
                    code | (spread::<D>(step) << axis)
                });
                (code, cell as u32)
            })
            .collect();
        order.par_sort_unstable();
        let sorted: Vec<[f64; D]> = order
            .par_iter()
            .map(|&(_, cell)| positions[cell as usize])
            .collect();
        // The codes cut the box into `last` steps, so a full square is a little larger.
        let side = side * (1.0 + 1.0 / last as f64);
        let squares = grow(&order, &sorted, 0, 0, side);
        Self {
            order,
            sorted,
            squares,
        }
    }

    /// Append the force on each cell of the leaf `index` to `forces`; the sum of their
    /// `q` with every other cell.
    fn leaf_forces(
        &self,
        index: usize,
        sources: &mut Sources<D>,
        forces: &mut Vec<[f64; D]>,
    ) -> f64 {
        let leaf = &self.squares[index];
        let cells = &self.sorted[leaf.start as usize..(leaf.start + leaf.cells) as usize];
        let (mut low, mut high) = (cells[0], cells[0]);
        for cell in cells {
            for axis in 0..D {
                low[axis] = low[axis].min(cell[axis]);
                high[axis] = high[axis].max(cell[axis]);
            }
        }
        let origin = leaf.centre;
        sources.clear();
        let mut next = 0;
        while let Some(square) = self.squares.get(next) {
            let squared: f64 = (0..D)
                .map(|axis| {
                    let centre = square.centre[axis];
                    (low[axis] - centre)
                        .max(centre - high[axis])
                        .max(0.0)
                        .powi(2)
                })
                .sum();
            if square.side_squared < ANGLE * ANGLE * squared {
                sources.push(&square.centre, &origin, square.cells as f32);
                next += square.squares as usize;
                continue;
            }
            if square.leaf {
                let start = square.start as usize;
                for cell in &self.sorted[start..start + square.cells as usize] {
                    sources.push(cell, &origin, 1.0);
                }
            }
            next += 1;
        }
        let mut total = 0.0;
        for cell in cells {
            let (force, sum) = sources.force(std::array::from_fn(|axis| {
                (cell[axis] - origin[axis]) as f32
            }));
            forces.push(force);
            // The cell itself is among the sources, at distance 0: `q` is 1, its force 0.
            total += sum - 1.0;
        }
        total
    }
}

/// `step` with `D - 1` zero bits between its bits.
fn spread<const D: usize>(step: u64) -> u64 {
    let masks: [(u32, u64); 5] = if D == 2 {
        [
            (16, 0x0000_FFFF_0000_FFFF),
            (8, 0x00FF_00FF_00FF_00FF),
            (4, 0x0F0F_0F0F_0F0F_0F0F),
            (2, 0x3333_3333_3333_3333),
            (1, 0x5555_5555_5555_5555),
        ]
    } else {
        [
            (32, 0x001F_0000_0000_FFFF),
            (16, 0x001F_0000_FF00_00FF),
            (8, 0x100F_00F0_0F00_F00F),
            (4, 0x10C3_0C30_C30C_30C3),
            (2, 0x1249_2492_4924_9249),
        ]
    };
    masks.iter().fold(step, |value, &(shift, mask)| {
        (value | (value << shift)) & mask
    })
}

/// The squares over the cells of `order` and `sorted` (which start at cell `start`), the
/// square of all of them first; it lies `depth` levels down and has this `side`.
fn grow<const D: usize>(
    order: &[(u64, u32)],
    sorted: &[[f64; D]],
    start: usize,
    depth: u32,
    side: f64,
) -> Vec<Square<D>> {
    let mut squares = Vec::with_capacity(order.len() / 4 + 1);
    grow_into(&mut squares, order, sorted, start, depth, side);
    squares
}

fn grow_into<const D: usize>(
    squares: &mut Vec<Square<D>>,
    order: &[(u64, u32)],
    sorted: &[[f64; D]],
    start: usize,
    depth: u32,
    side: f64,
) {
    let leaf = order.len() <= LEAF_CELLS || depth == bits(D);
    let index = squares.len();
    squares.push(Square {
        centre: [0.0; D],
        side_squared: side * side,
        start: start as u32,
        cells: order.len() as u32,
        squares: 1,
        leaf,
    });
    let mut sum = [0.0; D];
    if leaf {
        for cell in sorted {
            for (sum, value) in sum.iter_mut().zip(cell) {
                *sum += value;
            }
        }
    } else {
        let shift = D as u32 * (bits(D) - depth - 1);
        let child_of = |code: u64| (code >> shift) & ((1 << D) - 1);
        let mut children = Vec::with_capacity(1 << D);
        let mut from = 0;
        while from < order.len() {
            let child = child_of(order[from].0);
            let to = from + order[from..].partition_point(|&(code, _)| child_of(code) <= child);
            children.push((from, to));
            from = to;
        }
        let half = side / 2.0;
        if order.len() > PARALLEL_CELLS {
            let grown: Vec<Vec<Square<D>>> = children
                .par_iter()
                .map(|&(from, to)| {
                    let (order, sorted) = (&order[from..to], &sorted[from..to]);
                    grow(order, sorted, start + from, depth + 1, half)
                })
                .collect();
            for child in grown {
                squares.extend(child);
            }
        } else {
            for (from, to) in children {
                let (order, sorted) = (&order[from..to], &sorted[from..to]);
                grow_into(squares, order, sorted, start + from, depth + 1, half);
            }
        }
        let mut child = index + 1;
        while child < squares.len() {
            for (sum, value) in sum.iter_mut().zip(squares[child].centre) {
                *sum += value * f64::from(squares[child].cells);
            }
            child += squares[child].squares as usize;
        }
    }
    let inside = (squares.len() - index) as u32;
    let square = &mut squares[index];
    square.squares = inside;
    square.centre = sum.map(|sum| sum / order.len() as f64);
}

/// Lanes of the sums over the sources (the compiler vectorises them; the same bits
/// anywhere).
const LANES: usize = 8;

/// The points acting on a leaf's cells, relative to its centre, and how many cells each
/// stands for.
struct Sources<const D: usize> {
    offsets: [Vec<f32>; D],
    cells: Vec<f32>,
}

impl<const D: usize> Default for Sources<D> {
    fn default() -> Self {
        Self {
            offsets: std::array::from_fn(|_| Vec::new()),
            cells: Vec::new(),
        }
    }
}

impl<const D: usize> Sources<D> {
    fn clear(&mut self) {
        self.offsets.iter_mut().for_each(Vec::clear);
        self.cells.clear();
    }

    fn push(&mut self, position: &[f64; D], origin: &[f64; D], cells: f32) {
        for axis in 0..D {
            self.offsets[axis].push((position[axis] - origin[axis]) as f32);
        }
        self.cells.push(cells);
    }

    /// The sum over the sources of `cells q^2 (here - source)`, and of `cells q`.
    fn force(&self, here: [f32; D]) -> ([f64; D], f64) {
        let mut forces = [[0.0_f32; LANES]; D];
        let mut totals = [0.0_f32; LANES];
        let n = self.cells.len();
        let whole = n - n % LANES;
        let mut chunk = |start: usize, lanes: usize| {
            let mut offsets = [[0.0_f32; LANES]; D];
            let mut cells = [0.0_f32; LANES];
            cells[..lanes].copy_from_slice(&self.cells[start..start + lanes]);
            let mut squared = [1.0_f32; LANES];
            for axis in 0..D {
                let values = &self.offsets[axis][start..start + lanes];
                for (offset, value) in offsets[axis].iter_mut().zip(values) {
                    *offset = here[axis] - value;
                }
                for lane in 0..LANES {
                    squared[lane] += offsets[axis][lane] * offsets[axis][lane];
                }
            }
            let mut weights = [0.0_f32; LANES];
            for lane in 0..LANES {
                let q = 1.0 / squared[lane];
                let weight = cells[lane] * q;
                totals[lane] += weight;
                weights[lane] = weight * q;
            }
            for axis in 0..D {
                for lane in 0..LANES {
                    forces[axis][lane] += weights[lane] * offsets[axis][lane];
                }
            }
        };
        for start in (0..whole).step_by(LANES) {
            chunk(start, LANES);
        }
        if whole < n {
            chunk(whole, n - whole);
        }
        let add = |lanes: &[f32; LANES]| lanes.iter().map(|&lane| f64::from(lane)).sum::<f64>();
        (std::array::from_fn(|axis| add(&forces[axis])), add(&totals))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::umap_spectral::Draws;

    /// `n` cells in three clumps of very different size, and some at one position.
    fn cells<const D: usize>(n: usize) -> Vec<[f64; D]> {
        let mut draws = Draws::new(3, 1);
        (0..n)
            .map(|cell| {
                let (centre, scale) = [(0.0, 20.0), (60.0, 0.01), (-40.0, 3.0)][cell % 3];
                if cell % 10 == 1 {
                    return [7.0; D];
                }
                std::array::from_fn(|_| centre + scale * draws.normal())
            })
            .collect()
    }

    fn exact<const D: usize>(positions: &[[f64; D]]) -> (Vec<[f64; D]>, f64) {
        let mut total = 0.0;
        let forces = (0..positions.len())
            .map(|i| {
                let mut force = [0.0; D];
                for j in (0..positions.len()).filter(|&j| j != i) {
                    let offset: [f64; D] =
                        std::array::from_fn(|axis| positions[i][axis] - positions[j][axis]);
                    let q = 1.0 / (1.0 + offset.iter().map(|v| v * v).sum::<f64>());
                    total += q;
                    for axis in 0..D {
                        force[axis] += q * q * offset[axis];
                    }
                }
                force
            })
            .collect();
        (forces, total)
    }

    fn check<const D: usize>() {
        for n in [2, 16, 17, 1500] {
            let positions = cells::<D>(n);
            let (found, total) = repulsion(&positions);
            let (expected, sum) = exact(&positions);
            assert!((total / sum - 1.0).abs() < 0.03, "{D} {n}: {total} {sum}");
            let norm = |forces: &[[f64; D]]| -> f64 {
                forces.iter().flatten().map(|v| v * v).sum::<f64>().sqrt()
            };
            let gaps: Vec<[f64; D]> = (found.iter().zip(&expected))
                .map(|(a, b)| std::array::from_fn(|axis| a[axis] - b[axis]))
                .collect();
            let error = norm(&gaps) / norm(&expected);
            assert!(
                error < if n <= 17 { 2e-4 } else { 0.03 },
                "{D} {n}: {error}"
            );
        }
        // Every cell at one position: no force, and `q` is 1 for each pair.
        let (forces, total) = repulsion(&[[1.0; D]; 100]);
        assert!(forces.iter().flatten().all(|&value| value == 0.0));
        assert!((total - 9900.0).abs() < 1e-6);
    }

    #[test]
    fn the_repulsion_is_close_to_the_exact_sum() {
        check::<2>();
        check::<3>();
    }

    #[test]
    fn the_same_bits_on_any_thread_count() {
        let positions = cells::<2>(20_000);
        let run = |threads: usize| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap()
                .install(|| repulsion(&positions))
        };
        assert_eq!(run(1), run(5));
    }
}
