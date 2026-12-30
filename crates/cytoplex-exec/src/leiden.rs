//! Leiden and Louvain clustering of a cell graph (task 6.8), as scanpy runs them.
//!
//! Does: [`cluster`] optimises leidenalg's `RBConfigurationVertexPartition` (modularity
//! with a resolution `γ`) of the graph as scanpy hands it over (`directed=True`: each
//! stored entry an arc), with leidenalg's moves:
//! - **Move nodes** (both methods): nodes in an order shuffled by the seed, in a
//!   queue; each goes to the neighbouring community (or an empty one, if it is not
//!   alone) with the largest gain above `10 ε`, and its neighbours outside that
//!   community rejoin the queue. The gain of moving `v` to `c` is
//!   `w(v, c) - γ (k_out(v) K_in(c) + k_in(v) K_out(c)) / m`, against staying, `w`
//!   counting arcs both ways, `K` the community's strengths without `v`, `m` the
//!   total weight.
//! - **Leiden** (`tl.leiden`: weighted): after moving, each
//!   community is refined (leidenalg's `merge_nodes_constrained`: nodes in a shuffled
//!   order, each still alone joins the neighbouring refined community inside its
//!   community with the largest gain of at least 0), the graph is collapsed by the
//!   refined communities, starting from the moved ones, while that shrinks it; whole
//!   iterations repeat until one moves no node, or `n_iterations` ran.
//! - **Louvain** (`tl.louvain`'s `vtraag` flavour: every arc of weight 1, scanpy's
//!   `use_weights=False`): move, collapse by the communities, until a level moves no
//!   node.
//!
//! Labels number the clusters by size, largest first (leidenalg's
//! `renumber_communities`), ties by their first cell. `f64` sums in a fixed order,
//! randomness from SplitMix64 on the seed: the same labels on any thread count (R11) and
//! every run. The threads of the current rayon pool share the work without changing a
//! label (issue #115): **moving** looks up the neighbouring communities of the next nodes
//! of the queue in parallel, then decides node by node in the queue's order, looking up
//! again a node one of whose neighbours moved in between; **refining** works on each
//! community apart, as no node reads or changes anything outside its own.
//! Does not: copy leidenalg's random number stream (labels agree with it up to the
//! partition found, reported as an adjusted Rand index by the parity tests), or offer
//! scanpy's `use_weights`, `directed`, `partition_type` or the `igraph`
//! flavour (deviations.md), or restrict itself to some cells (`subclusters.rs`: the graph
//! handed over is the chosen cells').

use std::collections::VecDeque;
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::{Cluster, ClusterMethod};
use rayon::prelude::*;

use crate::cluster_graph::{CellGraph, Level, group_by};
use crate::neighbour_communities::NeighbourCommunities;
use crate::pca::mix;
use crate::run_control::RunControl;

/// The smallest gain a move must exceed (leidenalg's `10 * DBL_EPSILON`).
const MIN_GAIN: f64 = 10.0 * f64::EPSILON;

/// The fewest and the most nodes looked up ahead at once. The number changes the time
/// only, never the labels.
const LOOKAHEAD: std::ops::RangeInclusive<usize> = 512..=1 << 15;

/// Nodes one thread looks up at a time.
const LOOKUP_CHUNK: usize = 128;

/// The least nodes refined as one parallel task (whole communities).
const REFINE_TASK: usize = 4096;

/// A clustering of a graph's cells.
#[derive(Debug, Clone, PartialEq)]
pub struct Clustering {
    labels: Vec<u32>,
    n_clusters: u32,
    quality: f64,
}

impl Clustering {
    /// Each cell's cluster, `0..n_clusters()`, cluster 0 the largest.
    pub fn labels(&self) -> &[u32] {
        &self.labels
    }

    /// The number of clusters.
    pub fn n_clusters(&self) -> u32 {
        self.n_clusters
    }

    /// The partition's quality: modularity with the resolution on the graph clustered
    /// (unweighted for Louvain), `sum_c (W_c - γ K_out(c) K_in(c) / m) / m`; see
    /// [`partition_quality`].
    pub fn quality(&self) -> f64 {
        self.quality
    }
}

/// What a clustering node computed: its clustering of the graph's cells.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterStatistics {
    pub(crate) cells: Arc<Vec<u64>>,
    pub(crate) clustering: Clustering,
}

impl ClusterStatistics {
    /// The store table position of each clustered cell (the graph's rows).
    pub fn cells(&self) -> &[u64] {
        &self.cells
    }

    /// The clustering, in the order of [`ClusterStatistics::cells`].
    pub fn clustering(&self) -> &Clustering {
        &self.clustering
    }
}

/// The clusters of `graph`'s cells by `params.method` at `params.resolution` with
/// `params.seed` (`params.graph`, `params.into` and `params.restrict_to` are not read).
///
/// # Errors
/// `CP-E215` for a resolution that is not positive and finite.
pub fn cluster(graph: CellGraph<'_>, params: &Cluster) -> Result<Clustering, CytoplexError> {
    run(graph, params, &RunControl::new())
}

/// `cluster`, checking `control` for a cancel.
pub(crate) fn run(
    graph: CellGraph<'_>,
    params: &Cluster,
    control: &RunControl,
) -> Result<Clustering, CytoplexError> {
    check_resolution(params)?;
    let weighted = params.method == ClusterMethod::Leiden;
    let level = Level::from_graph(graph, weighted);
    let mut optimiser = Optimiser::new(&level, params.resolution, params.seed);
    let membership = match params.method {
        ClusterMethod::Leiden => optimiser.leiden(&level, params.n_iterations, control)?,
        ClusterMethod::Louvain => optimiser.louvain(&level, control)?,
    };
    let (labels, n_clusters) = renumber_by_size(&membership);
    let quality = quality_of(&level, &labels, params.resolution);
    Ok(Clustering {
        labels,
        n_clusters,
        quality,
    })
}

/// The quality [`Clustering::quality`] reports of `labels` on `graph`, with the
/// weights for `ClusterMethod::Leiden` and without for `ClusterMethod::Louvain`.
///
/// # Errors
/// `CP-E215` for a resolution that is not positive and finite, or `labels` of another
/// length than the graph's cells.
pub fn partition_quality(
    graph: CellGraph<'_>,
    labels: &[u32],
    params: &Cluster,
) -> Result<f64, CytoplexError> {
    check_resolution(params)?;
    if labels.len() != graph.n_cells() {
        return Err(CytoplexError::InvalidArgument {
            function: "partition_quality".to_owned(),
            parameter: "labels".to_owned(),
            value: format!("{} labels", labels.len()),
            problem: format!("the graph has {} cells", graph.n_cells()),
            accepted: "one label a cell".to_owned(),
        });
    }
    let level = Level::from_graph(graph, params.method == ClusterMethod::Leiden);
    Ok(quality_of(&level, labels, params.resolution))
}

fn check_resolution(params: &Cluster) -> Result<(), CytoplexError> {
    if params.resolution.is_finite() && params.resolution > 0.0 {
        return Ok(());
    }
    Err(CytoplexError::InvalidArgument {
        function: params.method.name().to_owned(),
        parameter: "resolution".to_owned(),
        value: params.resolution.to_string(),
        problem: "it is not positive and finite".to_owned(),
        accepted: "a positive finite float".to_owned(),
    })
}

/// `sum_c (W_c - γ K_out(c) K_in(c) / m) / m` on `level` (0 without arcs).
fn quality_of(level: &Level, labels: &[u32], resolution: f64) -> f64 {
    let total = level.total_weight();
    if total <= 0.0 {
        return 0.0;
    }
    let n_labels = labels
        .iter()
        .map(|&label| label as usize + 1)
        .max()
        .unwrap_or(0);
    let mut inside = vec![0.0_f64; n_labels];
    let mut out_total = vec![0.0_f64; n_labels];
    let mut in_total = vec![0.0_f64; n_labels];
    for node in 0..level.n {
        let label = labels[node] as usize;
        inside[label] += level.self_weight[node];
        for (target, weight) in level.out.of(node) {
            if labels[target as usize] as usize == label {
                inside[label] += weight;
            }
        }
        out_total[label] += level.out_strength[node];
        in_total[label] += level.in_strength[node];
    }
    let sum: f64 = (0..n_labels)
        .map(|label| inside[label] - resolution * out_total[label] * in_total[label] / total)
        .sum();
    sum / total
}

/// Labels `0..k` for the communities of `membership`, by size (cells) descending, ties
/// by the first cell, and `k`.
fn renumber_by_size(membership: &[u32]) -> (Vec<u32>, u32) {
    let (compact, n) = compact(membership);
    let mut sizes = vec![0_u64; n];
    let mut first = vec![usize::MAX; n];
    for (cell, &community) in compact.iter().enumerate() {
        sizes[community as usize] += 1;
        first[community as usize] = first[community as usize].min(cell);
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by_key(|&community| (std::cmp::Reverse(sizes[community]), first[community]));
    let mut label_of = vec![0_u32; n];
    for (label, &community) in order.iter().enumerate() {
        label_of[community] = label as u32;
    }
    let labels = compact
        .iter()
        .map(|&community| label_of[community as usize])
        .collect();
    (labels, n as u32)
}

/// Community ids `0..k` in order of first appearance, and `k`.
fn compact(membership: &[u32]) -> (Vec<u32>, usize) {
    let mut id = vec![u32::MAX; membership.len()];
    let mut n = 0_u32;
    let compacted = membership
        .iter()
        .map(|&community| {
            let slot = &mut id[community as usize];
            if *slot == u32::MAX {
                *slot = n;
                n += 1;
            }
            *slot
        })
        .collect();
    (compacted, n as usize)
}

/// SplitMix64 on the seed, integer arithmetic only.
struct Random {
    state: u64,
}

impl Random {
    fn new(seed: u64) -> Self {
        Self { state: mix(seed) }
    }

    /// `0..n` shuffled (Fisher-Yates).
    fn shuffled(&mut self, n: usize) -> Vec<u32> {
        let mut order: Vec<u32> = (0..n as u32).collect();
        for last in (1..n).rev() {
            self.state = self.state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let pick = (u128::from(mix(self.state)) * (last as u128 + 1)) >> 64;
            order.swap(last, pick as usize);
        }
        order
    }
}

/// A partition of a level's nodes into community slots `0..n`.
struct Partition {
    membership: Vec<u32>,
    out_total: Vec<f64>,
    in_total: Vec<f64>,
    /// Nodes in each community.
    n_nodes: Vec<u32>,
    /// Empty communities; the last is the one offered to a move.
    empty: Vec<u32>,
}

impl Partition {
    /// `membership` (ids below `level.n`) on `level`.
    fn new(level: &Level, membership: Vec<u32>) -> Self {
        let mut out_total = vec![0.0; level.n];
        let mut in_total = vec![0.0; level.n];
        let mut n_nodes = vec![0_u32; level.n];
        for (node, &community) in membership.iter().enumerate() {
            out_total[community as usize] += level.out_strength[node];
            in_total[community as usize] += level.in_strength[node];
            n_nodes[community as usize] += 1;
        }
        let empty = (0..level.n as u32)
            .rev()
            .filter(|&community| n_nodes[community as usize] == 0)
            .collect();
        Self {
            membership,
            out_total,
            in_total,
            n_nodes,
            empty,
        }
    }

    fn singletons(level: &Level) -> Self {
        Self::new(level, (0..level.n as u32).collect())
    }

    fn move_node(&mut self, level: &Level, node: usize, to: u32) {
        let from = self.membership[node] as usize;
        let to_slot = to as usize;
        if self.n_nodes[to_slot] == 0 {
            let position = self.empty.iter().rposition(|&community| community == to);
            if let Some(position) = position {
                self.empty.remove(position);
            }
        }
        self.out_total[from] -= level.out_strength[node];
        self.in_total[from] -= level.in_strength[node];
        self.n_nodes[from] -= 1;
        if self.n_nodes[from] == 0 {
            // Exactly 0, not a rounding residue, for an empty community.
            self.out_total[from] = 0.0;
            self.in_total[from] = 0.0;
            self.empty.push(from as u32);
        }
        self.out_total[to_slot] += level.out_strength[node];
        self.in_total[to_slot] += level.in_strength[node];
        self.n_nodes[to_slot] += 1;
        self.membership[node] = to;
    }
}

/// The neighbouring communities of a run of nodes, looked up ahead.
#[derive(Default)]
struct Lookups {
    scratch: NeighbourCommunities,
    found: Vec<(u32, f64)>,
    /// Where each node's communities end in `found`.
    ends: Vec<usize>,
}

impl Lookups {
    fn fill(&mut self, level: &Level, membership: &[u32], nodes: &[u32]) {
        self.found.clear();
        self.ends.clear();
        for &node in nodes {
            self.scratch
                .gather(level, node as usize, |other| Some(membership[other]));
            self.found.extend_from_slice(self.scratch.found());
            self.ends.push(self.found.len());
        }
    }

    fn of(&self, position: usize) -> &[(u32, f64)] {
        let start = position.checked_sub(1).map_or(0, |last| self.ends[last]);
        &self.found[start..self.ends[position]]
    }
}

/// The run's state: the random stream and the scale of the expected weight.
struct Optimiser {
    random: Random,
    /// `γ / m`.
    scale: f64,
}

impl Optimiser {
    fn new(level: &Level, resolution: f64, seed: u64) -> Self {
        let total = level.total_weight();
        Self {
            random: Random::new(seed),
            scale: if total > 0.0 { resolution / total } else { 0.0 },
        }
    }

    /// The quality gain of `node` joining a community it has arcs of `weight` to and
    /// whose strengths without `node` are `out_total` and `in_total`, up to the constant
    /// of leaving its own.
    fn gain(&self, level: &Level, node: usize, weight: f64, out_total: f64, in_total: f64) -> f64 {
        weight
            - self.scale
                * (level.out_strength[node] * in_total + level.in_strength[node] * out_total)
    }

    /// Where `node` goes, given the weights to its neighbours' communities `found`: its
    /// own community if no move gains enough.
    fn best_move(
        &self,
        level: &Level,
        partition: &Partition,
        node: usize,
        found: &[(u32, f64)],
    ) -> u32 {
        let own = partition.membership[node];
        let slot = own as usize;
        let to_own = found.iter().find(|(community, _)| *community == own);
        let stay = self.gain(
            level,
            node,
            to_own.map_or(0.0, |&(_, weight)| weight),
            partition.out_total[slot] - level.out_strength[node],
            partition.in_total[slot] - level.in_strength[node],
        );
        let (mut best, mut best_gain) = (own, MIN_GAIN);
        for &(community, weight) in found {
            if community == own {
                continue;
            }
            let slot = community as usize;
            let (out_total, in_total) = (partition.out_total[slot], partition.in_total[slot]);
            let gain = self.gain(level, node, weight, out_total, in_total) - stay;
            if gain > best_gain {
                (best, best_gain) = (community, gain);
            }
        }
        if partition.n_nodes[slot] > 1
            && let Some(&empty) = partition.empty.last()
            && -stay > best_gain
        {
            best = empty;
        }
        best
    }

    /// leidenalg's `move_nodes`: whether a node moved.
    fn move_nodes(
        &mut self,
        level: &Level,
        partition: &mut Partition,
        control: &RunControl,
    ) -> Result<bool, CytoplexError> {
        let mut queue: VecDeque<u32> = self.random.shuffled(level.n).into();
        let mut queued = vec![true; level.n];
        // The last round in which a neighbour of the node moved.
        let mut stale = vec![0_u32; level.n];
        let mut round = 0_u32;
        let mut moved = false;
        let mut ahead = *LOOKAHEAD.start();
        let mut nodes: Vec<u32> = Vec::new();
        let mut lookups: Vec<Lookups> = Vec::new();
        let mut scratch = NeighbourCommunities::default();
        let one_thread = rayon::current_num_threads() == 1;
        while !queue.is_empty() {
            control.check()?;
            round = round.wrapping_add(1);
            nodes.clear();
            // Nodes that rejoin the queue go to its end: these stay the next ones.
            nodes.extend(queue.drain(..ahead.min(queue.len())));
            let looked_up = !one_thread && nodes.len() >= *LOOKAHEAD.start();
            if looked_up {
                let n_chunks = nodes.len().div_ceil(LOOKUP_CHUNK);
                if lookups.len() < n_chunks {
                    lookups.resize_with(n_chunks, Lookups::default);
                }
                let membership = &partition.membership;
                lookups
                    .par_iter_mut()
                    .zip(nodes.par_chunks(LOOKUP_CHUNK))
                    .for_each(|(lookup, nodes)| lookup.fill(level, membership, nodes));
            }
            let mut n_stale = 0_usize;
            for (position, &node) in nodes.iter().enumerate() {
                let node = node as usize;
                queued[node] = false;
                let found = if looked_up && stale[node] != round {
                    lookups[position / LOOKUP_CHUNK].of(position % LOOKUP_CHUNK)
                } else {
                    n_stale += 1;
                    let membership = &partition.membership;
                    scratch.gather(level, node, |other| Some(membership[other]));
                    scratch.found()
                };
                let best = self.best_move(level, partition, node, found);
                if best == partition.membership[node] {
                    continue;
                }
                partition.move_node(level, node, best);
                moved = true;
                let mut requeue = |neighbour: u32| {
                    let neighbour = neighbour as usize;
                    stale[neighbour] = round;
                    if !queued[neighbour] && partition.membership[neighbour] != best {
                        queued[neighbour] = true;
                        queue.push_back(neighbour as u32);
                    }
                };
                for (target, _) in level.out.of(node) {
                    requeue(target);
                }
                if level.into.is_some() {
                    for (source, _) in level.incoming().of(node) {
                        requeue(source);
                    }
                }
            }
            // Look less far ahead where many lookups are done twice.
            if n_stale * 4 > nodes.len() {
                ahead = (ahead / 2).max(*LOOKAHEAD.start());
            } else if n_stale * 16 < nodes.len() {
                ahead = (ahead * 2).min(*LOOKAHEAD.end());
            }
        }
        Ok(moved)
    }

    /// leidenalg's `merge_nodes_constrained` from singletons inside each of the
    /// `n_groups` communities `constraint`: each node's refined community, named by one
    /// of its nodes.
    fn refine(&mut self, level: &Level, constraint: &[u32], n_groups: usize) -> Vec<u32> {
        // The nodes by group, in the shuffled order within each (a counting sort).
        let order = self.random.shuffled(level.n);
        let (starts, members) = group_by(constraint, n_groups, order.into_iter());
        let mut position = vec![0_u32; level.n];
        for (at, &node) in members.iter().enumerate() {
            position[node as usize] = at as u32;
        }
        // The refined community of the node at each position, as a position.
        let mut refined: Vec<u32> = vec![0; level.n];
        let mut tasks: Vec<(usize, &mut [u32])> = Vec::new();
        let (mut rest, mut start) = (refined.as_mut_slice(), 0_usize);
        for &end in &starts[1..] {
            if end - start >= REFINE_TASK || end == level.n && end > start {
                let (task, others) = rest.split_at_mut(end - start);
                tasks.push((start, task));
                (rest, start) = (others, end);
            }
        }
        let this = &*self;
        tasks.into_par_iter().for_each(|(start, refined)| {
            this.refine_groups(level, constraint, &members, &position, start, refined);
        });
        let mut communities = vec![0_u32; level.n];
        for (&node, &community) in members.iter().zip(&refined) {
            communities[node as usize] = members[community as usize];
        }
        communities
    }

    /// `refine` for the whole groups at the positions from `start` that `refined` covers.
    fn refine_groups(
        &self,
        level: &Level,
        constraint: &[u32],
        members: &[u32],
        position: &[u32],
        start: usize,
        refined: &mut [u32],
    ) {
        let nodes = &members[start..start + refined.len()];
        for (at, community) in refined.iter_mut().enumerate() {
            *community = (start + at) as u32;
        }
        let strengths =
            |of: &[f64]| -> Vec<f64> { nodes.iter().map(|&n| of[n as usize]).collect() };
        let mut out_total = strengths(&level.out_strength);
        let mut in_total = strengths(&level.in_strength);
        let mut n_nodes = vec![1_u32; nodes.len()];
        let mut scratch = NeighbourCommunities::default();
        for (at, &node) in nodes.iter().enumerate() {
            // A node is still where it began until its turn; others may have joined it.
            if n_nodes[at] != 1 {
                continue;
            }
            let node = node as usize;
            let own = (start + at) as u32;
            let group = constraint[node];
            scratch.gather(level, node, |other| {
                (constraint[other] == group).then(|| refined[position[other] as usize - start])
            });
            // Alone, so there is nothing to stay with but the node itself.
            let stay = self.gain(
                level,
                node,
                0.0,
                out_total[at] - level.out_strength[node],
                in_total[at] - level.in_strength[node],
            );
            let (mut best, mut best_gain) = (own, 0.0);
            for &(community, weight) in scratch.found() {
                let slot = community as usize - start;
                let gain = self.gain(level, node, weight, out_total[slot], in_total[slot]) - stay;
                if gain >= best_gain {
                    (best, best_gain) = (community, gain);
                }
            }
            if best != own {
                let slot = best as usize - start;
                n_nodes[at] = 0;
                refined[at] = best;
                out_total[slot] += level.out_strength[node];
                in_total[slot] += level.in_strength[node];
                n_nodes[slot] += 1;
            }
        }
    }

    /// leidenalg's `find_partition`: optimise from singletons until an iteration moves
    /// nothing or `limit` of them ran; each cell's community.
    fn leiden(
        &mut self,
        base: &Level,
        limit: Option<u64>,
        control: &RunControl,
    ) -> Result<Vec<u32>, CytoplexError> {
        let mut membership: Vec<u32> = (0..base.n as u32).collect();
        let mut n_iterations = 0;
        while limit.is_none_or(|limit| n_iterations < limit)
            && self.leiden_iteration(base, &mut membership, control)?
        {
            n_iterations += 1;
        }
        Ok(membership)
    }

    /// One `optimise_partition` from `membership`; whether a node moved.
    fn leiden_iteration(
        &mut self,
        base: &Level,
        membership: &mut [u32],
        control: &RunControl,
    ) -> Result<bool, CytoplexError> {
        control.check()?;
        let mut owned: Option<Level> = None;
        let mut partition = Partition::new(base, membership.to_vec());
        // Each cell's node at the current level.
        let mut node_of: Vec<u32> = (0..base.n as u32).collect();
        let mut moved = false;
        loop {
            let level = owned.as_ref().unwrap_or(base);
            moved |= self.move_nodes(level, &mut partition, control)?;
            let (communities, n_communities) = compact(&partition.membership);
            let refined = self.refine(level, &communities, n_communities);
            let (refined, n_refined) = compact(&refined);
            if n_refined >= level.n || level.n <= n_communities {
                break;
            }
            let next = level.aggregate(&refined, n_refined);
            let mut next_membership = vec![0_u32; n_refined];
            for (node, &group) in refined.iter().enumerate() {
                next_membership[group as usize] = communities[node];
            }
            for node in &mut node_of {
                *node = refined[*node as usize];
            }
            partition = Partition::new(&next, next_membership);
            owned = Some(next);
            control.check()?;
        }
        for (cell, node) in node_of.iter().enumerate() {
            membership[cell] = partition.membership[*node as usize];
        }
        Ok(moved)
    }

    /// leidenalg's Louvain loop: move, collapse, until a level moves nothing.
    fn louvain(&mut self, base: &Level, control: &RunControl) -> Result<Vec<u32>, CytoplexError> {
        let mut owned: Option<Level> = None;
        let mut partition = Partition::singletons(base);
        let mut node_of: Vec<u32> = (0..base.n as u32).collect();
        loop {
            control.check()?;
            let level = owned.as_ref().unwrap_or(base);
            if !self.move_nodes(level, &mut partition, control)? {
                break;
            }
            let (communities, n_communities) = compact(&partition.membership);
            let next = level.aggregate(&communities, n_communities);
            for node in &mut node_of {
                *node = communities[*node as usize];
            }
            partition = Partition::singletons(&next);
            owned = Some(next);
        }
        Ok(node_of
            .iter()
            .map(|&node| partition.membership[node as usize])
            .collect())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn params(method: ClusterMethod, resolution: f64, seed: u64) -> Cluster {
        Cluster {
            method,
            graph: "connectivities".to_owned(),
            resolution,
            seed,
            restrict_to: None,
            n_iterations: None,
            into: method.name().to_owned(),
        }
    }

    /// `n_groups` cliques of `size` cells (weight 1), each joined to the next by one
    /// edge of weight `bridge`; symmetric CSR.
    fn cliques(n_groups: usize, size: usize, bridge: f32) -> (Vec<u64>, Vec<u32>, Vec<f32>) {
        let n = n_groups * size;
        let mut rows: Vec<Vec<(u32, f32)>> = vec![Vec::new(); n];
        for group in 0..n_groups {
            for i in 0..size {
                for j in 0..size {
                    if i != j {
                        rows[group * size + i].push(((group * size + j) as u32, 1.0));
                    }
                }
            }
            let (a, b) = (group * size, ((group + 1) % n_groups) * size + 1);
            rows[a].push((b as u32, bridge));
            rows[b].push((a as u32, bridge));
        }
        let mut indptr = vec![0_u64];
        let (mut indices, mut weights) = (Vec::new(), Vec::new());
        for mut row in rows {
            row.sort_by_key(|&(index, _)| index);
            for (index, weight) in row {
                indices.push(index);
                weights.push(weight);
            }
            indptr.push(indices.len() as u64);
        }
        (indptr, indices, weights)
    }

    #[test]
    fn both_methods_find_the_cliques() {
        let (indptr, indices, weights) = cliques(6, 7, 0.1);
        let graph = CellGraph::new(&indptr, &indices, &weights).unwrap();
        for method in [ClusterMethod::Leiden, ClusterMethod::Louvain] {
            for seed in [0, 1, 99] {
                let found = cluster(graph, &params(method, 1.0, seed)).unwrap();
                assert_eq!(found.n_clusters(), 6, "{method:?} seed {seed}");
                for group in found.labels().chunks(7) {
                    assert!(group.iter().all(|&label| label == group[0]));
                }
                let expected = partition_quality(graph, found.labels(), &params(method, 1.0, 0));
                assert_eq!(found.quality(), expected.unwrap());
            }
        }
    }

    #[test]
    fn labels_number_clusters_by_size() {
        // Cliques of 3, 6 and 4 cells, unconnected.
        let sizes = [3_usize, 6, 4];
        let mut indptr = vec![0_u64];
        let (mut indices, mut weights) = (Vec::new(), Vec::new());
        let mut start = 0;
        for size in sizes {
            for i in 0..size {
                for j in 0..size {
                    if i != j {
                        indices.push((start + j) as u32);
                        weights.push(1.0);
                    }
                }
                indptr.push(indices.len() as u64);
            }
            start += size;
        }
        let graph = CellGraph::new(&indptr, &indices, &weights).unwrap();
        let found = cluster(graph, &params(ClusterMethod::Leiden, 1.0, 3)).unwrap();
        let expected: Vec<u32> = [2, 0, 1]
            .iter()
            .zip(sizes)
            .flat_map(|(&label, size)| std::iter::repeat_n(label, size))
            .collect();
        assert_eq!(found.labels(), expected);
    }

    #[test]
    fn a_graph_without_arcs_keeps_every_cell_apart() {
        let indptr = [0_u64; 5];
        let graph = CellGraph::new(&indptr, &[], &[]).unwrap();
        for method in [ClusterMethod::Leiden, ClusterMethod::Louvain] {
            let found = cluster(graph, &params(method, 1.0, 0)).unwrap();
            assert_eq!(found.labels(), [0, 1, 2, 3]);
            assert_eq!(found.quality(), 0.0);
        }
        let empty = CellGraph::new(&[0], &[], &[]).unwrap();
        let found = cluster(empty, &params(ClusterMethod::Leiden, 1.0, 0)).unwrap();
        assert!(found.labels().is_empty());
        assert_eq!(found.n_clusters(), 0);
    }

    #[test]
    fn resolution_trades_size_for_number() {
        let (indptr, indices, weights) = cliques(8, 5, 0.5);
        let graph = CellGraph::new(&indptr, &indices, &weights).unwrap();
        let low = cluster(graph, &params(ClusterMethod::Leiden, 0.01, 0)).unwrap();
        let high = cluster(graph, &params(ClusterMethod::Leiden, 1.0, 0)).unwrap();
        assert_eq!(low.n_clusters(), 1);
        assert_eq!(high.n_clusters(), 8);
    }

    #[test]
    fn a_directed_graph_and_self_loops_are_clustered() {
        // Two triangles as one-way cycles, joined by one arc; self loops on two cells.
        let indptr = [0_u64, 2, 3, 4, 5, 6, 8];
        let indices = [0_u32, 1, 2, 0, 4, 5, 3, 5];
        let weights = [2.0_f32, 1.0, 1.0, 1.0, 1.0, 1.0, 0.2, 3.0];
        let graph = CellGraph::new(&indptr, &indices, &weights).unwrap();
        let found = cluster(graph, &params(ClusterMethod::Leiden, 1.0, 0)).unwrap();
        assert_eq!(found.n_clusters(), 2);
        assert_eq!(found.labels()[0], found.labels()[2]);
        assert_ne!(found.labels()[0], found.labels()[3]);
        let quality = partition_quality(
            graph,
            found.labels(),
            &params(ClusterMethod::Leiden, 1.0, 0),
        );
        assert_eq!(found.quality(), quality.unwrap());
    }

    #[test]
    fn refuses_a_bad_resolution_and_malformed_graphs() {
        let graph = CellGraph::new(&[0, 0], &[], &[]).unwrap();
        for resolution in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            let error = cluster(graph, &params(ClusterMethod::Louvain, resolution, 0)).unwrap_err();
            assert_eq!(error.code(), "CP-E215");
        }
        let cases: [(&[u64], &[u32], &[f32]); 6] = [
            (&[], &[], &[]),
            (&[1, 1], &[0], &[1.0]),
            (&[0, 2, 1], &[0, 0], &[1.0, 1.0]),
            (&[0, 1], &[0], &[]),
            (&[0, 1], &[1], &[1.0]),
            (&[0, 1], &[0], &[f32::NAN]),
        ];
        for (indptr, indices, weights) in cases {
            let error = CellGraph::new(indptr, indices, weights).unwrap_err();
            assert_eq!(error.code(), "CP-E215", "{indptr:?}");
        }
        assert!(CellGraph::new(&[0, 1], &[0], &[-1.0]).is_err());
    }

    #[test]
    fn renumbering_breaks_ties_by_first_cell() {
        assert_eq!(renumber_by_size(&[4, 4, 2, 2, 3]), (vec![0, 0, 1, 1, 2], 3));
        assert_eq!(renumber_by_size(&[1, 0, 0, 1, 1]), (vec![0, 1, 1, 0, 0], 2));
    }

    /// 6,000 cells in 12 blurred groups on a line, 14 random arcs a cell; symmetric
    /// or one way.
    fn overlapping_groups(symmetric: bool) -> (Vec<u64>, Vec<u32>, Vec<f32>) {
        let n = 6000_usize;
        let mut random = Random::new(7);
        let mut rows: Vec<std::collections::BTreeMap<u32, f32>> = vec![Default::default(); n];
        let picks: Vec<Vec<u32>> = (0..14).map(|_| random.shuffled(1400)).collect();
        for cell in 0..n {
            for (arc, pick) in picks.iter().enumerate() {
                let step = pick[(cell * 7 + arc) % 1400] as usize;
                let near = cell / 500 * 500 + step % 500;
                let other = if arc < 3 { near } else { (cell + step) % n };
                if other == cell {
                    continue;
                }
                let weight = (1 + (cell * 31 + arc * 17) % 97) as f32 / 97.0;
                rows[cell].insert(other as u32, weight);
                if symmetric {
                    rows[other].insert(cell as u32, weight);
                }
            }
        }
        let mut indptr = vec![0_u64];
        let (mut indices, mut weights) = (Vec::new(), Vec::new());
        for row in rows {
            indices.extend(row.keys());
            weights.extend(row.values());
            indptr.push(indices.len() as u64);
        }
        (indptr, indices, weights)
    }

    #[test]
    fn a_limit_stops_the_iterations_early() {
        let (indptr, indices, weights) = overlapping_groups(true);
        let graph = CellGraph::new(&indptr, &indices, &weights).unwrap();
        let limited = |n_iterations| {
            let params = Cluster {
                n_iterations,
                ..params(ClusterMethod::Leiden, 1.0, 5)
            };
            cluster(graph, &params).unwrap()
        };
        let qualities = [Some(1), Some(2), Some(3), None].map(|n| limited(n).quality());
        assert!(qualities.is_sorted(), "{qualities:?}");
        assert!(qualities[0] < qualities[3], "{qualities:?}");
        // A limit it does not reach changes nothing.
        assert_eq!(limited(Some(u64::MAX)), limited(None));
    }

    /// The labels of version 0.6.0, which clustered on one thread (issue #115), on any
    /// number of threads.
    #[test]
    fn threads_do_not_change_the_labels() {
        let cases = [
            (
                true,
                ClusterMethod::Leiden,
                (4, 10688364680644614181, 4600633703233913006),
            ),
            (
                false,
                ClusterMethod::Leiden,
                (3, 18400765870815036798, 4600809293540909156),
            ),
            (
                true,
                ClusterMethod::Louvain,
                (3, 12281813474476147232, 4600682301067357492),
            ),
            (
                false,
                ClusterMethod::Louvain,
                (3, 3560354512642255606, 4600768323429582357),
            ),
        ];
        for (symmetric, method, expected) in cases {
            let (indptr, indices, weights) = overlapping_groups(symmetric);
            let graph = CellGraph::new(&indptr, &indices, &weights).unwrap();
            for threads in [1, 3, 8] {
                let pool = rayon::ThreadPoolBuilder::new().num_threads(threads).build();
                let found = pool
                    .unwrap()
                    .install(|| cluster(graph, &params(method, 1.0, 5)))
                    .unwrap();
                let digest = found
                    .labels()
                    .iter()
                    .fold(0_u64, |digest, &label| mix(digest ^ u64::from(label)));
                let got = (found.n_clusters(), digest, found.quality().to_bits());
                assert_eq!(
                    got, expected,
                    "{method:?}, symmetric {symmetric}, {threads} threads"
                );
            }
        }
    }
}
