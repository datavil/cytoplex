//! numpy's draws without replacement (issue #37), so one seed picks what scanpy and
//! decoupler pick.
//!
//! Does: `numpy.random.seed(seed)` then `permutation(n)` of the legacy generator (MT19937
//! with masked rejection), which pandas' `sample` and so scanpy's `score_genes` draw from;
//! and `numpy.random.default_rng(seed).choice(n, n, replace=False)` (`SeedSequence`, PCG64,
//! Lemire's bounded integers, Floyd's sampling up to 10,000 items and a tail shuffle past
//! them), which decoupler orders the features by. Integer arithmetic only: the same on
//! every platform. numpy keeps the legacy stream fixed, and has kept `choice`'s since 1.17.
//! Does not: draw numbers of any other distribution.

use crate::harmony_random::Mt19937;

/// numpy's legacy global generator, `np.random.seed(seed)`.
pub(crate) struct LegacyRandom(Mt19937);

impl LegacyRandom {
    pub(crate) fn new(seed: u32) -> Self {
        Self(Mt19937::new(seed))
    }

    /// `permutation(n)`: Fisher and Yates' shuffle from the last item down.
    pub(crate) fn permutation(&mut self, n: usize) -> Vec<usize> {
        let mut items: Vec<usize> = (0..n).collect();
        for last in (1..n).rev() {
            let other = self.interval(last);
            items.swap(last, other);
        }
        items
    }

    /// `random_interval`: a number up to `max`, drawn under the smallest mask that holds it.
    fn interval(&mut self, max: usize) -> usize {
        // Features are counted in `u32` (format.md §4).
        let max = max as u32;
        let mask = u32::MAX.checked_shr(max.leading_zeros()).unwrap_or(0);
        loop {
            let drawn = self.0.next_u32() & mask;
            if drawn <= max {
                return drawn as usize;
            }
        }
    }
}

const PCG_MULTIPLIER: u128 = 0x2360_ED05_1FC6_5DA4_4385_DF64_9FCC_F645;

/// `numpy.random.default_rng(seed)`: PCG64 (XSL-RR 128/64).
struct Pcg64 {
    state: u128,
    increment: u128,
    /// The high half of the last 64-bit draw, the next 32-bit one.
    spare: Option<u32>,
}

impl Pcg64 {
    fn new(seed: u64) -> Self {
        let words = seed_state(seed);
        let wide = |high: u64, low: u64| (u128::from(high) << 64) | u128::from(low);
        let mut generator = Self {
            state: 0,
            increment: (wide(words[2], words[3]) << 1) | 1,
            spare: None,
        };
        generator.step();
        generator.state = generator.state.wrapping_add(wide(words[0], words[1]));
        generator.step();
        generator
    }

    fn step(&mut self) {
        self.state = self
            .state
            .wrapping_mul(PCG_MULTIPLIER)
            .wrapping_add(self.increment);
    }

    fn next_u64(&mut self) -> u64 {
        self.step();
        let folded = (self.state >> 64) as u64 ^ self.state as u64;
        folded.rotate_right((self.state >> 122) as u32)
    }

    fn next_u32(&mut self) -> u32 {
        if let Some(spare) = self.spare.take() {
            return spare;
        }
        let drawn = self.next_u64();
        self.spare = Some((drawn >> 32) as u32);
        drawn as u32
    }

    /// A number up to `max` (Lemire's method); nothing is drawn for a `max` of 0.
    fn up_to(&mut self, max: usize) -> usize {
        // Features are counted in `u32` (format.md §4).
        let max = max as u32;
        if max == 0 {
            return 0;
        }
        let count = u64::from(max) + 1;
        let mut product = u64::from(self.next_u32()) * count;
        if (product & 0xffff_ffff) < count {
            let threshold = u64::from(u32::MAX - max) % count;
            while (product & 0xffff_ffff) < threshold {
                product = u64::from(self.next_u32()) * count;
            }
        }
        (product >> 32) as usize
    }

    fn shuffle(&mut self, items: &mut [usize]) {
        for last in (1..items.len()).rev() {
            let other = self.up_to(last);
            items.swap(last, other);
        }
    }
}

/// `SeedSequence(seed).generate_state(4, uint64)`.
fn seed_state(seed: u64) -> [u64; 4] {
    fn hashed(value: u32, constant: &mut u32, multiplier: u32) -> u32 {
        let value = value ^ *constant;
        *constant = constant.wrapping_mul(multiplier);
        let value = value.wrapping_mul(*constant);
        value ^ (value >> 16)
    }
    const MULTIPLIER_A: u32 = 0x931e_8875;
    const MULTIPLIER_B: u32 = 0x58f3_8ded;
    let mut constant = 0x43b0_d7e5;
    // A seed below 2^32 is one word of entropy; the pool is filled up with zeros.
    let mut pool = [seed as u32, (seed >> 32) as u32, 0, 0]
        .map(|word| hashed(word, &mut constant, MULTIPLIER_A));
    for from in 0..pool.len() {
        for to in 0..pool.len() {
            if from != to {
                let other = hashed(pool[from], &mut constant, MULTIPLIER_A);
                let mixed = 0xca01_f9dd_u32
                    .wrapping_mul(pool[to])
                    .wrapping_sub(0x4973_f715_u32.wrapping_mul(other));
                pool[to] = mixed ^ (mixed >> 16);
            }
        }
    }
    let mut constant = 0x8b51_f9dd;
    let mut word = 0;
    let mut next = || {
        let hash = hashed(pool[word % pool.len()], &mut constant, MULTIPLIER_B);
        word += 1;
        u64::from(hash)
    };
    std::array::from_fn(|_| {
        let low = next();
        low | (next() << 32)
    })
}

/// `default_rng(seed).choice(n, n, replace=False)`: `0..n` in a random order.
pub(crate) fn random_order(seed: u64, n: usize) -> Vec<usize> {
    let mut generator = Pcg64::new(seed);
    let mut items: Vec<usize> = (0..n).collect();
    if n <= 10_000 {
        // Floyd's sampling of all `n` items: item `last` is drawn below, or is new itself.
        let mut taken = vec![false; n];
        for last in 0..n {
            let drawn = generator.up_to(last);
            items[last] = if taken[drawn] { last } else { drawn };
            taken[items[last]] = true;
        }
    }
    generator.shuffle(&mut items);
    items
}

#[cfg(test)]
mod tests {
    use super::*;

    // What numpy 2.5.4 draws.
    const LEGACY: [(u32, [[usize; 10]; 2]); 3] = [
        (
            0,
            [
                [2, 8, 4, 9, 1, 6, 7, 3, 0, 5],
                [3, 5, 1, 2, 9, 8, 0, 6, 7, 4],
            ],
        ),
        (
            1,
            [
                [2, 9, 6, 4, 0, 3, 1, 7, 8, 5],
                [9, 5, 3, 0, 8, 4, 2, 1, 6, 7],
            ],
        ),
        (
            u32::MAX,
            [
                [6, 9, 5, 1, 8, 0, 7, 4, 2, 3],
                [9, 0, 3, 4, 1, 5, 8, 7, 6, 2],
            ],
        ),
    ];
    const SMALL_ORDERS: [(u64, [usize; 10]); 4] = [
        (0, [0, 9, 1, 2, 4, 6, 3, 7, 5, 8]),
        (1, [0, 2, 8, 5, 6, 4, 1, 9, 7, 3]),
        (1 << 32, [2, 5, 3, 8, 6, 4, 7, 1, 9, 0]),
        (u64::MAX, [7, 9, 6, 4, 0, 3, 5, 8, 2, 1]),
    ];
    const LARGE_ORDER_STARTS: [(usize, [usize; 8]); 3] = [
        (10000, [772, 9160, 7039, 1032, 7141, 4226, 835, 2373]),
        (10001, [676, 9968, 2323, 9370, 8460, 3595, 3370, 825]),
        (13714, [1207, 10725, 4667, 1761, 8349, 6412, 2152, 5542]),
    ];

    #[test]
    fn legacy_permutations_are_numpys() {
        for (seed, expected) in LEGACY {
            let mut generator = LegacyRandom::new(seed);
            assert_eq!(generator.permutation(10), expected[0]);
            assert_eq!(generator.permutation(10), expected[1]);
        }
        assert_eq!(LegacyRandom::new(0).permutation(0), Vec::<usize>::new());
    }

    #[test]
    fn random_orders_are_numpys() {
        for (seed, expected) in SMALL_ORDERS {
            assert_eq!(random_order(seed, 10), expected);
        }
        for (n, expected) in LARGE_ORDER_STARTS {
            let order = random_order(0, n);
            assert_eq!(order[..8], expected);
            let mut sorted = order;
            sorted.sort_unstable();
            assert!(sorted.into_iter().eq(0..n));
        }
    }
}
