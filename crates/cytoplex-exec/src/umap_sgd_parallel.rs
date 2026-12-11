//! The UMAP SGD on any number of threads with the sequential order's bits (task 12.12,
//! R11), and robust on a busy machine.
//!
//! What a sample touches is known before it runs: its edge's ends, and its negative
//! targets, drawn from the head's own generator state, which only the head's samples
//! advance. Which edges are due, and how many negative samples each draws, depend only on
//! the schedule. So the sequential order splits into **units** (one head's due edges in
//! one epoch, in CSR order). Each unit writes its head and its tails and reads its
//! targets. A unit's **level** is one more than the highest level of an earlier unit that
//! writes something it touches or reads something it writes. Units of one level never
//! conflict, and every unit runs after all units of the lower levels, so every read sees
//! the value the sequential order gives it.
//!
//! Per **chunk** (consecutive heads of one epoch, about [`CHUNK_EDGES`] edges, fixed by
//! the graph alone):
//! 1. plan: phase A samples the due edges and draws the negative targets (per head, so in
//!    parallel over head ranges joined in head order, or serially); phase B gives each unit
//!    its level in one sequential pass; the units are then counted into level order;
//! 2. run: workers claim only units of the open level (a compare-and-swap below its end),
//!    two at a time, and run the two interleaved sample by sample, so a core overlaps two
//!    dependent chains. A worker with nothing to claim spins briefly, then sleeps: it never
//!    holds a unit while it waits, and a sleeping worker frees its core for the thread that
//!    holds the open level's last unit.
//!
//! While chunk c runs on the other threads, the calling thread plans chunk c + 1, then
//! joins the work. A chunk with few units a level runs on one thread.
//!
//! Does not: change any value or order of a unit's samples (the sequential SGD in
//! `umap_sgd` is the reference; both call [`attract`] and [`repel`]).

use std::sync::atomic::{AtomicBool, AtomicU32, AtomicUsize, Ordering};
use std::time::Duration;

use cytoplex_error::CytoplexError;
use rayon::prelude::*;

use crate::run_control::RunControl;
use crate::umap_sgd::{Curve, Edge, Positions, Schedule, Shared, attract, learning_rate, repel};

/// Edges in one chunk of heads (about a third of them due in an epoch). Each chunk ends
/// with a barrier and starts its levels afresh; the limit bounds the plans' memory (12.12:
/// at 1M cells, 23.6M edges, one chunk an epoch cost 1.2 GB more peak memory than the
/// sequential SGD, about six chunks an epoch none, for 5 s more of a 40 s SGD). The 50k
/// graph is one chunk an epoch.
pub(crate) const CHUNK_EDGES: usize = 1 << 22;
/// From this many edges a chunk, phase A runs on the whole pool before the chunk's workers
/// start; below it, on the planning thread beside them (12.12: the 1M graph's phase A on
/// one thread is slower than its run; the 50k graph's is hidden).
const PARALLEL_GATHER_EDGES: usize = 1 << 21;
/// A chunk whose average level holds fewer units than this runs on one thread.
const MIN_UNITS_PER_LEVEL: usize = 8;
/// Spins before a waiting worker sleeps (a few microseconds, longer than a level's usual
/// wait), and the sleep.
const SPINS: u32 = 2_000;
const SLEEP: Duration = Duration::from_micros(20);
/// Units a worker claims at once (and runs interleaved).
const CLAIM: usize = 2;

/// One unit: a head's due edges `dues[due_start..due_end]` and its negative targets
/// `targets[target_start..target_end]`, `count` for each due edge in turn.
#[derive(Debug, Clone, Copy, Default)]
struct Unit {
    head: usize,
    due_start: usize,
    due_end: usize,
    target_start: usize,
    target_end: usize,
}

/// A due edge: its tail and its negative samples' count.
#[derive(Debug, Clone, Copy)]
struct Due {
    tail: u32,
    count: usize,
}

/// A chunk's units in sequential order (phase A's output).
#[derive(Debug, Default)]
struct Gathered {
    units: Vec<Unit>,
    dues: Vec<Due>,
    targets: Vec<u32>,
}

impl Gathered {
    /// Empties the buffers, keeping their memory.
    fn clear(&mut self) {
        self.units.clear();
        self.dues.clear();
        self.targets.clear();
    }

    /// Appends `part`, shifting its offsets.
    fn append(&mut self, part: &Gathered) {
        let (dues, targets) = (self.dues.len(), self.targets.len());
        self.units.extend(part.units.iter().map(|unit| Unit {
            head: unit.head,
            due_start: unit.due_start + dues,
            due_end: unit.due_end + dues,
            target_start: unit.target_start + targets,
            target_end: unit.target_end + targets,
        }));
        self.dues.extend_from_slice(&part.dues);
        self.targets.extend_from_slice(&part.targets);
    }
}

/// A chunk ready to run: its units in level order and where each level starts.
#[derive(Debug, Default)]
struct Plan {
    units: Vec<Unit>,
    level_starts: Vec<usize>,
    dues: Vec<Due>,
    targets: Vec<u32>,
    alpha: f64,
    /// Too few units a level to gain from more threads.
    serial: bool,
}

/// Phase A for heads `first..` with their `edges` and `states`: due edges and targets in
/// the sequential order, into `out` (emptied).
fn gather(
    (first, offsets): (usize, &[usize]),
    edges: &mut [Edge],
    states: &mut [[i64; 3]],
    schedule: (u64, &crate::umap_sgd::Modulo, f64),
    out: &mut Gathered,
) {
    let (rate, modulo, epoch) = schedule;
    out.clear();
    let base = offsets[first];
    for (index, state) in states.iter_mut().enumerate() {
        let head = first + index;
        let (due_start, target_start) = (out.dues.len(), out.targets.len());
        for edge in &mut edges[offsets[head] - base..offsets[head + 1] - base] {
            let Some(count) = edge.sample(epoch, rate) else {
                continue;
            };
            out.dues.push(Due {
                tail: edge.tail,
                count,
            });
            for _ in 0..count {
                // Below the vertex count, a `u32` (`Modulo::new`).
                out.targets.push(Schedule::draw(state, modulo) as u32);
            }
        }
        if out.dues.len() > due_start {
            out.units.push(Unit {
                head,
                due_start,
                due_end: out.dues.len(),
                target_start,
                target_end: out.targets.len(),
            });
        }
    }
}

/// Plans chunk after chunk in the sequential order.
struct Planner<'a> {
    schedule: &'a mut Schedule,
    chunks: Vec<(usize, usize)>,
    /// Per vertex: the last level that wrote it and the highest that read it (one pair,
    /// one cache line to look up).
    levels: Vec<[u32; 2]>,
    /// The highest level so far: a new chunk's units all start above it.
    base: u32,
    n_epochs: usize,
    initial_alpha: f64,
    /// [`MIN_UNITS_PER_LEVEL`] and [`PARALLEL_GATHER_EDGES`] (tests lower them to reach
    /// every path on small graphs).
    min_units_per_level: usize,
    parallel_gather_edges: usize,
    /// Buffers of finished plans and of phase A's parts, reused: fresh ones every chunk
    /// kept about 350 MB more resident at 50k (macOS keeps freed large blocks mapped).
    spare: Vec<Gathered>,
    unit_levels: Vec<usize>,
}

impl Planner<'_> {
    fn steps(&self) -> usize {
        self.n_epochs * self.chunks.len()
    }

    /// The head ranges for phase A of `step`: the pool's threads for a large chunk (run
    /// before its workers start), else one (on the planning thread, beside them).
    fn gather_parts(&self, step: usize, threads: usize) -> usize {
        let (first, last) = self.chunks[step % self.chunks.len()];
        let offsets = &self.schedule.offsets;
        if offsets[last] - offsets[first] >= self.parallel_gather_edges {
            threads
        } else {
            1
        }
    }

    /// Phase A of `step`, over `parts` head ranges in parallel (one: on this thread).
    fn gather(&mut self, step: usize, parts: usize) -> Gathered {
        let mut out = self.spare.pop().unwrap_or_default();
        let epoch = step / self.chunks.len();
        let (first, last) = self.chunks[step % self.chunks.len()];
        let Schedule {
            offsets,
            edges,
            states,
            negative_sample_rate,
            modulo,
        } = &mut *self.schedule;
        let schedule = (*negative_sample_rate, &*modulo, epoch as f64);
        let offsets = &offsets[..];
        let mut edges = &mut edges[offsets[first]..offsets[last]];
        let mut states = &mut states[first..last];
        let parts = parts.clamp(1, (last - first).max(1));
        // Fixed head ranges, each owning its heads' edges and states.
        let mut ranges = Vec::with_capacity(parts);
        for part in 0..parts {
            let start = first + part * (last - first) / parts;
            let end = first + (part + 1) * (last - first) / parts;
            let (range_edges, rest_edges) =
                std::mem::take(&mut edges).split_at_mut(offsets[end] - offsets[start]);
            let (range_states, rest_states) = std::mem::take(&mut states).split_at_mut(end - start);
            ranges.push((start, range_edges, range_states));
            edges = rest_edges;
            states = rest_states;
        }
        if parts == 1 {
            for (start, edges, states) in ranges {
                gather((start, offsets), edges, states, schedule, &mut out);
            }
            return out;
        }
        let spare = &mut self.spare;
        let mut buffers: Vec<Gathered> = (0..parts)
            .map(|_| spare.pop().unwrap_or_default())
            .collect();
        ranges.into_par_iter().zip(buffers.par_iter_mut()).for_each(
            |((start, edges, states), buffer)| {
                gather((start, offsets), edges, states, schedule, buffer);
            },
        );
        out.clear();
        for buffer in &buffers {
            out.append(buffer);
        }
        spare.append(&mut buffers);
        out
    }

    /// Takes back a finished plan's buffers.
    fn recycle(&mut self, plan: Plan) {
        self.spare.push(Gathered {
            units: plan.units,
            dues: plan.dues,
            targets: plan.targets,
        });
    }

    /// Phase B and the level order (one thread).
    fn finish(&mut self, step: usize, gathered: Gathered) -> Plan {
        let epoch = step / self.chunks.len();
        let Gathered {
            units,
            dues,
            targets,
        } = gathered;
        // Only levels above `base` matter, and every stored one is at most `base`: before
        // the levels could pass `u32::MAX` (a chunk adds at most one a unit), all restart
        // at 0.
        if u64::from(self.base) + units.len() as u64 >= u64::from(u32::MAX) {
            self.levels.fill([0, 0]);
            self.base = 0;
        }
        let base = self.base;
        let mut highest = base;
        let mut unit_levels = std::mem::take(&mut self.unit_levels);
        unit_levels.clear();
        let vertex_levels = &mut self.levels;
        for unit in &units {
            let unit_dues = &dues[unit.due_start..unit.due_end];
            let unit_targets = &targets[unit.target_start..unit.target_end];
            let [written, read] = vertex_levels[unit.head];
            let mut level = base.max(written).max(read);
            for due in unit_dues {
                let [written, read] = vertex_levels[due.tail as usize];
                level = level.max(written).max(read);
            }
            for &target in unit_targets {
                level = level.max(vertex_levels[target as usize][0]);
            }
            level += 1;
            vertex_levels[unit.head][0] = level;
            for due in unit_dues {
                vertex_levels[due.tail as usize][0] = level;
            }
            for &target in unit_targets {
                let read = &mut vertex_levels[target as usize][1];
                *read = (*read).max(level);
            }
            highest = highest.max(level);
            unit_levels.push((level - base - 1) as usize);
        }
        self.base = highest;
        let count = (highest - base) as usize;
        let mut level_starts = vec![0; count + 1];
        for &level in &unit_levels {
            level_starts[level + 1] += 1;
        }
        for level in 1..=count {
            level_starts[level] += level_starts[level - 1];
        }
        let mut next = level_starts.clone();
        // The level order goes into a spare buffer; the sequential order's buffer becomes
        // a spare.
        let mut spare = self.spare.pop().unwrap_or_default();
        let mut ordered = std::mem::take(&mut spare.units);
        ordered.clear();
        ordered.resize(units.len(), Unit::default());
        for (unit, &level) in units.iter().zip(&unit_levels) {
            ordered[next[level]] = *unit;
            next[level] += 1;
        }
        spare.units = units;
        self.spare.push(spare);
        self.unit_levels = unit_levels;
        Plan {
            serial: ordered.len() < self.min_units_per_level * count,
            units: ordered,
            level_starts,
            dues,
            targets,
            alpha: learning_rate(self.initial_alpha, epoch, self.n_epochs),
        }
    }
}

/// A unit's samples one at a time: `(other vertex, attraction)`.
struct Lane {
    head: usize,
    due: usize,
    due_end: usize,
    target: usize,
    left: usize,
}

impl Lane {
    fn new(unit: &Unit) -> Self {
        Self {
            head: unit.head,
            due: unit.due_start,
            due_end: unit.due_end,
            target: unit.target_start,
            left: 0,
        }
    }

    #[inline(always)]
    fn next(&mut self, plan: &Plan) -> Option<(usize, bool)> {
        if self.left > 0 {
            self.left -= 1;
            let target = plan.targets[self.target] as usize;
            self.target += 1;
            Some((target, false))
        } else if self.due < self.due_end {
            let due = plan.dues[self.due];
            self.due += 1;
            self.left = due.count;
            Some((due.tail as usize, true))
        } else {
            None
        }
    }
}

/// One sample of a lane.
#[inline(always)]
fn sample<P: Positions>(
    positions: &mut P,
    curve: &Curve,
    alpha: f64,
    head: usize,
    (other, attraction): (usize, bool),
) {
    if attraction {
        attract(positions, curve, head, other, alpha);
    } else {
        repel(positions, curve, head, other, alpha);
    }
}

/// Units `range` of one level of `plan`, two at a time interleaved sample by sample (they
/// do not conflict, and each keeps its own order).
fn run_range<P: Positions>(
    positions: &mut P,
    curve: &Curve,
    plan: &Plan,
    range: std::ops::Range<usize>,
) {
    let alpha = plan.alpha;
    let units = &plan.units[range];
    for pair in units.chunks(2) {
        let mut first = Lane::new(&pair[0]);
        let Some(second) = pair.get(1) else {
            while let Some(next) = first.next(plan) {
                sample(positions, curve, alpha, first.head, next);
            }
            continue;
        };
        let mut second = Lane::new(second);
        loop {
            match (first.next(plan), second.next(plan)) {
                (Some(a), Some(b)) => {
                    sample(positions, curve, alpha, first.head, a);
                    sample(positions, curve, alpha, second.head, b);
                }
                (Some(a), None) => {
                    sample(positions, curve, alpha, first.head, a);
                    while let Some(next) = first.next(plan) {
                        sample(positions, curve, alpha, first.head, next);
                    }
                    break;
                }
                (None, Some(b)) => {
                    sample(positions, curve, alpha, second.head, b);
                    while let Some(next) = second.next(plan) {
                        sample(positions, curve, alpha, second.head, next);
                    }
                    break;
                }
                (None, None) => break,
            }
        }
    }
}

/// A whole plan on this thread, level by level.
fn run_alone<P: Positions>(positions: &mut P, curve: &Curve, plan: &Plan) {
    for level in plan.level_starts.windows(2) {
        run_range(positions, curve, plan, level[0]..level[1]);
    }
}

#[repr(align(128))]
#[derive(Default)]
struct Padded(AtomicUsize);

/// The shared counters of one running chunk.
#[derive(Default)]
struct Progress {
    /// Units claimed (in level order) and units finished.
    claimed: Padded,
    finished: Padded,
    /// Set when a worker panics, so the others stop waiting on its units.
    poisoned: AtomicBool,
}

/// Marks `poisoned` if its worker unwinds.
struct PanicFlag<'a>(&'a AtomicBool);

impl Drop for PanicFlag<'_> {
    fn drop(&mut self) {
        if std::thread::panicking() {
            self.0.store(true, Ordering::Relaxed);
        }
    }
}

/// Runs units of `plan` until none is left to claim. Any number of threads may call it at
/// once. A worker claims only units of the open level (every lower level finished), so it
/// never holds a unit while it waits.
fn work(mut positions: Shared, curve: &Curve, plan: &Plan, progress: &Progress) {
    let _flag = PanicFlag(&progress.poisoned);
    let (claimed, finished) = (&progress.claimed.0, &progress.finished.0);
    let (total, starts) = (plan.units.len(), &plan.level_starts);
    // Levels known to be finished: units below `starts[complete + 1]` may run.
    let mut complete = 0;
    let mut spins = 0_u32;
    loop {
        let next = claimed.load(Ordering::Relaxed);
        if next >= total || progress.poisoned.load(Ordering::Relaxed) {
            return;
        }
        // Acquire: the writes of every finished unit are visible from here on.
        let done = finished.load(Ordering::Acquire);
        while complete + 1 < starts.len() && starts[complete + 1] <= done {
            complete += 1;
        }
        let limit = starts[(complete + 1).min(starts.len() - 1)];
        if next < limit {
            let end = (next + CLAIM).min(limit);
            if claimed
                .compare_exchange_weak(next, end, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                run_range(&mut positions, curve, plan, next..end);
                finished.fetch_add(end - next, Ordering::Release);
                spins = 0;
            }
            continue;
        }
        spins = spins.saturating_add(1);
        if spins < SPINS {
            std::hint::spin_loop();
        } else {
            std::thread::sleep(SLEEP);
        }
    }
}

/// The SGD on the current rayon pool, with the sequential order's bits on any number of
/// threads ([`optimize_sequential`] is the reference). Cancellation is checked once a
/// chunk.
///
/// [`optimize_sequential`]: crate::umap_sgd::optimize_sequential
pub(crate) fn optimize_parallel(
    embedding: &mut [f32],
    schedule: &mut Schedule,
    curve: &Curve,
    n_epochs: usize,
    initial_alpha: f64,
    control: &RunControl,
) -> Result<(), CytoplexError> {
    optimize_in_chunks(
        embedding,
        schedule,
        curve,
        (n_epochs, initial_alpha),
        control,
        (CHUNK_EDGES, MIN_UNITS_PER_LEVEL, PARALLEL_GATHER_EDGES),
    )
}

/// [`optimize_parallel`] with chunks of about `chunk_edges` edges, chunks of fewer than
/// `min_units_per_level` units a level on one thread, and phase A on the pool from
/// `parallel_gather_edges` edges a chunk.
fn optimize_in_chunks(
    embedding: &mut [f32],
    schedule: &mut Schedule,
    curve: &Curve,
    (n_epochs, initial_alpha): (usize, f64),
    control: &RunControl,
    (chunk_edges, min_units_per_level, parallel_gather_edges): (usize, usize, usize),
) -> Result<(), CytoplexError> {
    let n = schedule.n();
    let chunks = chunks(&schedule.offsets, chunk_edges);
    let mut planner = Planner {
        schedule,
        chunks,
        levels: vec![[0, 0]; n],
        base: 0,
        n_epochs,
        initial_alpha,
        min_units_per_level,
        parallel_gather_edges,
        spare: Vec::new(),
        unit_levels: Vec::new(),
    };
    let threads = rayon::current_num_threads();
    let steps = planner.steps();
    // On one thread everything runs on this thread, in turn (the scope spawns no worker).
    let atomics: Vec<AtomicU32> = embedding
        .iter()
        .map(|value| AtomicU32::new(value.to_bits()))
        .collect();
    let shared = Shared(&atomics);
    let mut current = if steps > 0 {
        let gathered = planner.gather(0, planner.gather_parts(0, threads));
        Some(planner.finish(0, gathered))
    } else {
        None
    };
    for step in 0..steps {
        control.check()?;
        let Some(plan) = current.take() else {
            break;
        };
        let has_next = step + 1 < steps;
        let parts = if has_next {
            planner.gather_parts(step + 1, threads)
        } else {
            1
        };
        let gathered = if parts > 1 {
            Some(planner.gather(step + 1, parts))
        } else {
            None
        };
        let mut next = None;
        if plan.serial {
            run_alone(&mut { shared }, curve, &plan);
            if has_next {
                let gathered = gathered.unwrap_or_else(|| planner.gather(step + 1, 1));
                next = Some(planner.finish(step + 1, gathered));
            }
        } else {
            let progress = Progress::default();
            let (plan_ref, progress_ref, planner_ref, next_ref) =
                (&plan, &progress, &mut planner, &mut next);
            rayon::scope(|scope| {
                for _ in 1..threads {
                    scope.spawn(move |_| work(shared, curve, plan_ref, progress_ref));
                }
                if has_next {
                    let gathered = gathered.unwrap_or_else(|| planner_ref.gather(step + 1, 1));
                    *next_ref = Some(planner_ref.finish(step + 1, gathered));
                }
                work(shared, curve, plan_ref, progress_ref);
            });
        }
        planner.recycle(plan);
        current = next;
    }
    for (value, position) in embedding.iter_mut().zip(&atomics) {
        *value = f32::from_bits(position.load(Ordering::Relaxed));
    }
    Ok(())
}

/// Chunks of consecutive heads, each at most `limit` edges or one head.
fn chunks(offsets: &[usize], limit: usize) -> Vec<(usize, usize)> {
    let n = offsets.len() - 1;
    let mut chunks = Vec::new();
    let mut first = 0;
    while first < n {
        let mut last = first + 1;
        while last < n && offsets[last + 1] - offsets[first] <= limit {
            last += 1;
        }
        chunks.push((first, last));
        first = last;
    }
    chunks
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::umap_power::Powers;
    use crate::umap_sgd::optimize_sequential;
    use crate::umap_spectral::Draws;

    type Graph = (Vec<usize>, Vec<(u32, f64)>);

    #[test]
    fn chunks_cover_every_head_once() {
        let offsets = [0, 3, 3, 10, 11];
        assert_eq!(chunks(&offsets, 4), [(0, 2), (2, 3), (3, 4)]);
        assert_eq!(chunks(&[0], 4), []);
    }

    /// A random graph of `n` vertices, `degree` draws of tails a head (sorted; duplicates
    /// kept if `duplicates`; self loops kept if `self_loops`), epochs per sample from
    /// weights in (0, 1].
    fn graph(n: usize, degree: usize, seed: u64, self_loops: bool, duplicates: bool) -> Graph {
        let mut draws = Draws::new(seed, 9);
        let mut offsets = vec![0];
        let mut edges = Vec::new();
        for head in 0..n {
            let mut tails: Vec<u32> = (0..degree)
                .map(|_| (draws.next_u64() % n as u64) as u32)
                .filter(|&tail| self_loops || tail as usize != head)
                .collect();
            tails.sort_unstable();
            if !duplicates {
                tails.dedup();
            }
            for tail in tails {
                let weight = (draws.next_u64() >> 11) as f64 / (1_u64 << 53) as f64;
                edges.push((tail, 1.0 / weight.max(0.01)));
            }
            offsets.push(edges.len());
        }
        (offsets, edges)
    }

    /// A star: every edge touches vertex 0, so every unit conflicts with the one before.
    fn star(n: usize) -> Graph {
        let mut offsets = vec![0];
        let mut edges = Vec::new();
        for head in 0..n {
            if head == 0 {
                edges.extend((1..n as u32).map(|tail| (tail, 1.5)));
            } else {
                edges.push((0, 1.0));
            }
            offsets.push(edges.len());
        }
        (offsets, edges)
    }

    fn schedule(graph: &Graph, rate: u64, seed: u64) -> Schedule {
        let edges = graph
            .1
            .iter()
            .map(|&(tail, epochs)| Edge::new(tail, epochs, rate))
            .collect();
        Schedule::new(graph.0.clone(), edges, rate, seed)
    }

    fn start(n: usize, dim: usize, seed: u64) -> Vec<f32> {
        let mut draws = Draws::new(seed, 3);
        (0..n * dim)
            .map(|_| draws.uniform_in(0.0, 10.0) as f32)
            .collect()
    }

    fn curve(dim: usize) -> Curve {
        Curve {
            dim,
            a: 1.576_943_460_575_499_3,
            b: 0.895_060_878_168_034_7,
            gamma: 1.0,
            powers: Powers::new(0.895_060_878_168_034_7),
        }
    }

    /// The layout on 1, 2, 3, 4, 8 and 10 threads against the sequential SGD, bit for bit,
    /// with chunks of `chunk_edges`: with and without the one-thread guard, phase A on the
    /// planning thread and on the pool.
    fn check(graph: Graph, dim: usize, rate: u64, epochs: usize, chunk_edges: usize) {
        let n = graph.0.len() - 1;
        let curve = curve(dim);
        let control = RunControl::new();
        let mut expected = start(n, dim, 5);
        optimize_sequential(
            &mut expected,
            &mut schedule(&graph, rate, 7),
            &curve,
            epochs,
            1.0,
            &control,
        )
        .unwrap();
        for threads in [1, 2, 3, 4, 8, 10] {
            for (min_units, gather_edges) in [(0, 0), (0, usize::MAX), (MIN_UNITS_PER_LEVEL, 0)] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let mut got = start(n, dim, 5);
                pool.install(|| {
                    optimize_in_chunks(
                        &mut got,
                        &mut schedule(&graph, rate, 7),
                        &curve,
                        (epochs, 1.0),
                        &control,
                        (chunk_edges, min_units, gather_edges),
                    )
                })
                .unwrap();
                let same = got
                    .iter()
                    .zip(&expected)
                    .all(|(a, b)| a.to_bits() == b.to_bits());
                assert!(
                    same,
                    "{threads} threads, guard {min_units}, gather {gather_edges}, n {n}, dim {dim}, rate {rate}"
                );
            }
        }
    }

    #[test]
    fn parallel_equals_sequential_bit_for_bit() {
        // Wide levels: the guard keeps the parallel path.
        check(graph(4_000, 15, 1, false, false), 2, 5, 30, CHUNK_EDGES);
        // Many chunks an epoch (phase A in parallel), three dimensions, self loops.
        check(graph(400, 10, 2, true, false), 3, 5, 40, 97);
        // One head a chunk where a head alone exceeds the limit.
        check(graph(60, 30, 3, false, false), 2, 5, 30, 8);
        // Duplicate edges.
        check(graph(300, 12, 8, true, true), 2, 5, 40, CHUNK_EDGES);
        // No negative samples; a high rate.
        check(graph(300, 8, 4, false, false), 2, 0, 50, 500);
        check(graph(200, 8, 5, false, false), 2, 20, 30, 300);
        // Every unit conflicts.
        check(star(200), 2, 5, 50, 64);
    }

    #[test]
    fn tiny_graphs() {
        for n in 1..6 {
            check(graph(n, 3, n as u64, true, true), 2, 5, 20, CHUNK_EDGES);
        }
        check((vec![0, 0, 0], Vec::new()), 2, 5, 10, CHUNK_EDGES);
        check((vec![0], Vec::new()), 2, 5, 10, CHUNK_EDGES);
        check(graph(50, 5, 9, false, false), 2, 5, 0, CHUNK_EDGES);
    }

    #[test]
    fn cancelled_runs_stop() {
        let graph = graph(100, 5, 6, false, false);
        let control = RunControl::new();
        control.cancel();
        for threads in [1, 4] {
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()
                .unwrap();
            let mut layout = start(100, 2, 1);
            let result = pool.install(|| {
                optimize_parallel(
                    &mut layout,
                    &mut schedule(&graph, 5, 1),
                    &curve(2),
                    10,
                    1.0,
                    &control,
                )
            });
            assert_eq!(result.unwrap_err().code(), "CP-E503");
        }
    }
}
