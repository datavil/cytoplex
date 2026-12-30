//! The communities around a node and the weight to each (issue #115).
//!
//! Does: [`NeighbourCommunities`] sums weights by community, the communities in the order
//! they first came, in a hash table no larger than the arcs need, so each thread can have
//! its own.
//! Does not: choose a community (see `leiden.rs`).

use crate::cluster_graph::Level;

/// Weights summed by community, emptied by [`NeighbourCommunities::start`].
#[derive(Default)]
pub(crate) struct NeighbourCommunities {
    found: Vec<(u32, f64)>,
    /// Open addressing with linear probing, a power of two long: the generation that
    /// wrote the slot (high half) and the position in `found` (low half). Slots of an
    /// older generation are empty, so starting again clears nothing.
    slots: Vec<u64>,
    generation: u32,
}

impl NeighbourCommunities {
    /// Empty it, with room for `n_arcs` communities.
    pub(crate) fn start(&mut self, n_arcs: usize) {
        self.found.clear();
        let needed = (2 * n_arcs).next_power_of_two().max(16);
        if self.slots.len() < needed || self.generation == u32::MAX {
            self.slots = vec![0; needed.max(self.slots.len())];
            self.generation = 0;
        }
        self.generation += 1;
    }

    /// Add `weight` to `community`; at most as many communities as `start` made room for.
    #[inline]
    pub(crate) fn add(&mut self, community: u32, weight: f64) {
        let mask = self.slots.len() - 1;
        let mut slot = community.wrapping_mul(0x9E37_79B9) as usize;
        slot = (slot ^ (slot >> 16)) & mask;
        loop {
            let entry = self.slots[slot];
            if (entry >> 32) as u32 != self.generation {
                let position = self.found.len() as u64;
                self.slots[slot] = u64::from(self.generation) << 32 | position;
                self.found.push((community, weight));
                return;
            }
            let known = &mut self.found[entry as u32 as usize];
            if known.0 == community {
                known.1 += weight;
                return;
            }
            slot = (slot + 1) & mask;
        }
    }

    /// Sum the weight of `node`'s arcs (both ways) by the community `of` gives their other
    /// end; those it gives none are left out.
    #[inline]
    pub(crate) fn gather(&mut self, level: &Level, node: usize, of: impl Fn(usize) -> Option<u32>) {
        let both_ways = level.into.is_none();
        let n_into = level.into.as_ref().map_or(0, |into| into.degree(node));
        self.start(level.out.degree(node) + n_into);
        for (target, weight) in level.out.of(node) {
            if let Some(community) = of(target as usize) {
                self.add(community, if both_ways { 2.0 * weight } else { weight });
            }
        }
        if let Some(into) = &level.into {
            for (source, weight) in into.of(node) {
                if let Some(community) = of(source as usize) {
                    self.add(community, weight);
                }
            }
        }
    }

    /// Each community and its weight, in the order they first came.
    pub(crate) fn found(&self) -> &[(u32, f64)] {
        &self.found
    }

    /// Each community and its weight, by community.
    pub(crate) fn sorted(&mut self) -> &[(u32, f64)] {
        self.found.sort_unstable_by_key(|&(community, _)| community);
        &self.found
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sums_by_community_in_order_of_first_appearance() {
        let mut communities = NeighbourCommunities::default();
        communities.start(4);
        for (community, weight) in [(9, 1.0), (2, 0.5), (9, 2.0), (u32::MAX, 4.0)] {
            communities.add(community, weight);
        }
        assert_eq!(communities.found(), [(9, 3.0), (2, 0.5), (u32::MAX, 4.0)]);
        assert_eq!(communities.sorted(), [(2, 0.5), (9, 3.0), (u32::MAX, 4.0)]);
        communities.start(1);
        assert!(communities.found().is_empty());
        communities.add(2, 1.0);
        assert_eq!(communities.found(), [(2, 1.0)]);
    }

    #[test]
    fn grows_and_starts_over_when_the_generations_run_out() {
        let mut communities = NeighbourCommunities::default();
        communities.start(1);
        communities.add(1, 1.0);
        communities.generation = u32::MAX;
        for n in [3_u32, 1000, 10] {
            communities.start(n as usize);
            for community in 0..n {
                communities.add(community * 4096, 1.0);
                communities.add(community * 4096, 1.0);
            }
            assert_eq!(communities.found().len(), n as usize);
            assert!(communities.found().iter().all(|&(_, weight)| weight == 2.0));
        }
    }
}
