//! Harmony's random draws (task 6.21): the generator harmonypy 2.1 uses, so one seed
//! picks the same initial centroids and update orders.
//!
//! Does: the 32-bit Mersenne Twister (`std::mt19937`, integer arithmetic only, the same
//! on every platform), a uniform `float` in `[0, 1)` and a shuffle drawn from it as
//! LLVM's libc++ makes them (`std::uniform_real_distribution<float>`, `std::shuffle`
//! with `std::uniform_int_distribution<ptrdiff_t>`), which harmonypy's macOS wheels
//! use. GNU libstdc++ draws other shuffles from the same generator, so harmonypy's
//! Linux wheels order their updates differently (deviations.md "harmony").
//! Does not: draw anything else, or seed from more than 32 bits (the plan refuses
//! larger seeds, `CP-E215`).

/// The words of the generator's state.
const STATE_WORDS: usize = 624;
/// The offset of the twist's middle word.
const MIDDLE_WORD: usize = 397;
const MATRIX_A: u32 = 0x9908_b0df;
const UPPER_MASK: u32 = 0x8000_0000;
const LOWER_MASK: u32 = 0x7fff_ffff;

/// `std::mt19937`.
#[derive(Debug, Clone)]
pub(crate) struct Mt19937 {
    state: Box<[u32; STATE_WORDS]>,
    index: usize,
}

impl Mt19937 {
    /// The generator `std::mt19937 rng(seed)` makes.
    pub(crate) fn new(seed: u32) -> Self {
        let mut state = Box::new([0_u32; STATE_WORDS]);
        state[0] = seed;
        for i in 1..STATE_WORDS {
            let previous = state[i - 1];
            // `i < 624` fits a u32.
            #[allow(clippy::cast_possible_truncation)]
            let step = i as u32;
            state[i] = 1_812_433_253_u32
                .wrapping_mul(previous ^ (previous >> 30))
                .wrapping_add(step);
        }
        Self {
            state,
            index: STATE_WORDS,
        }
    }

    fn twist(&mut self) {
        for i in 0..STATE_WORDS {
            let word =
                (self.state[i] & UPPER_MASK) | (self.state[(i + 1) % STATE_WORDS] & LOWER_MASK);
            let mut shifted = word >> 1;
            if word & 1 != 0 {
                shifted ^= MATRIX_A;
            }
            self.state[i] = self.state[(i + MIDDLE_WORD) % STATE_WORDS] ^ shifted;
        }
        self.index = 0;
    }

    /// The next 32-bit output.
    pub(crate) fn next_u32(&mut self) -> u32 {
        if self.index >= STATE_WORDS {
            self.twist();
        }
        let mut value = self.state[self.index];
        self.index += 1;
        value ^= value >> 11;
        value ^= (value << 7) & 0x9d2c_5680;
        value ^= (value << 15) & 0xefc6_0000;
        value ^ (value >> 18)
    }

    /// A uniform `float` in `[0, 1]` as libc++'s `uniform_real_distribution<float>(0,
    /// 1)` draws it: one output, rounded to `float`, over `2^32` (1 itself for the
    /// largest 128 outputs, which round up to `2^32`).
    pub(crate) fn uniform_f32(&mut self) -> f32 {
        // The rounding to float is libc++'s.
        #[allow(clippy::cast_precision_loss)]
        let value = self.next_u32() as f32;
        value / 4_294_967_296.0_f32
    }

    /// An integer in `0..=upper` as libc++'s `uniform_int_distribution<ptrdiff_t>`
    /// draws it: the low `w` bits of one output (`w` the bits of `upper + 1`, one more
    /// unless a power of two), redrawn while not below `upper + 1`.
    fn below_or_equal(&mut self, upper: u64) -> u64 {
        let range = upper + 1;
        if range == 1 {
            return 0;
        }
        let mut bits = 63 - range.leading_zeros();
        if range & (u64::MAX >> (64 - bits)) != 0 {
            bits += 1;
        }
        let mask = if bits >= 32 {
            u32::MAX
        } else {
            u32::MAX >> (32 - bits)
        };
        loop {
            let value = u64::from(self.next_u32() & mask);
            if value < range {
                return value;
            }
        }
    }

    /// `values` shuffled in place as libc++'s `std::shuffle` does it: from the front,
    /// each position swaps with one drawn among those not yet visited.
    pub(crate) fn shuffle(&mut self, values: &mut [u32]) {
        let n = values.len();
        if n <= 1 {
            return;
        }
        let mut remaining = (n - 1) as u64;
        for first in 0..n - 1 {
            // At most n - 1 - first, so within the slice.
            #[allow(clippy::cast_possible_truncation)]
            let offset = self.below_or_equal(remaining) as usize;
            if offset != 0 {
                values.swap(first, first + offset);
            }
            remaining -= 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_generator_gives_the_standards_outputs() {
        // The C++ standard requires the 10000th output of a default-seeded
        // (5489) mt19937 to be 4123659995.
        let mut generator = Mt19937::new(5489);
        let mut value = 0;
        for _ in 0..10_000 {
            value = generator.next_u32();
        }
        assert_eq!(value, 4_123_659_995);
        // Seed 0's first outputs (as std::mt19937 rng(0)).
        let mut generator = Mt19937::new(0);
        assert_eq!(generator.next_u32(), 2_357_136_044);
        assert_eq!(generator.next_u32(), 2_546_248_239);
    }

    #[test]
    fn a_shuffle_is_a_permutation_and_one_item_stays() {
        let mut generator = Mt19937::new(7);
        let mut values: Vec<u32> = (0..1000).collect();
        generator.shuffle(&mut values);
        let mut sorted = values.clone();
        sorted.sort_unstable();
        assert_eq!(sorted, (0..1000).collect::<Vec<_>>());
        assert_ne!(values, sorted);
        let mut one = [5];
        generator.shuffle(&mut one);
        assert_eq!(one, [5]);
    }

    #[test]
    fn draws_stay_in_range() {
        let mut generator = Mt19937::new(1);
        for upper in [1, 2, 3, 7, 8, 1000, 2700] {
            for _ in 0..200 {
                assert!(generator.below_or_equal(upper) <= upper);
            }
        }
        for _ in 0..1000 {
            let value = generator.uniform_f32();
            assert!((0.0..=1.0).contains(&value));
        }
    }
}
