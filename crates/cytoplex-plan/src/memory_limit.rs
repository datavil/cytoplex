//! The memory limit (task 5.5): fit a physical plan's blocks to a number of bytes.
//!
//! **What a limit bounds** (decided by the user, Dec 14, 2026, issue #2; it was the whole
//! process before): what a call adds to the process's resident memory, its peak during the
//! call minus what the process held when the call began. The interpreter, other libraries,
//! the user's data and freed memory an earlier run left with the allocator are not in it,
//! so a limit means the same in a script, in a notebook and on a second run.
//!
//! Does: parse a limit given as bytes or text (`"4GB"`, [`MemoryLimit::parse`]) and
//! build the physical plan whose [`crate::CostEstimate::process_memory`], with the bytes
//! the terminal's result takes, fits it
//! ([`PhysicalPlan::within_memory_limit`]): the options as given if they fit, else
//! smaller blocks (each of the store's cell blocks split into blocks of fewer cells,
//! [`PhysicalOptions::max_block_cells`]) and fewer blocks in flight, keeping the most
//! cells in flight. Nodes with several statistics passes hold their input in memory
//! (task 5.12) if some blocks fit with it held; only otherwise do they stream every
//! pass from the store. When even one block of [`FEWEST_CELLS`] does not fit, `CP-E401` with the
//! smallest limit the plan can run in, before anything is read (R7: the limit is an
//! argument, never a global setting).
//! Does not: measure memory or watch the process (the estimate is the model, 4.6), or
//! shrink what does not stream (statistics, columns, embeddings, graphs, the opening
//! of a layer, the store writer's cell block, the result): those are the floor `CP-E401`
//! reports.

use std::num::NonZeroU64;
use std::sync::Arc;

use cytoplex_error::CytoplexError;

use crate::optimized_plan::OptimizedPlan;
use crate::physical_plan::{Blocks, PhysicalOptions, PhysicalPlan};
use crate::plan::Plan;

/// A memory limit in bytes (at least 1), and how many of them the other stages of the call
/// may take ([`MemoryLimit::beside`]).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct MemoryLimit {
    total: NonZeroU64,
    taken: u64,
}

/// Units [`MemoryLimit::parse`] accepts, with their bytes: decimal (`KB` = 1000) and
/// binary (`KiB` = 1024), as dask's `parse_bytes`. Matched without case.
const UNITS: [(&str, u64); 9] = [
    ("b", 1),
    ("kb", 1_000),
    ("mb", 1_000_000),
    ("gb", 1_000_000_000),
    ("tb", 1_000_000_000_000),
    ("kib", 1 << 10),
    ("mib", 1 << 20),
    ("gib", 1 << 30),
    ("tib", 1 << 40),
];

impl MemoryLimit {
    /// Check that `bytes` fit this limit, for a terminal that runs nothing: it only reads
    /// data the store already holds and returns it.
    ///
    /// # Errors
    /// `CP-E401` with `bytes` as the limit it needs.
    pub fn check(self, bytes: u64) -> Result<(), CytoplexError> {
        if bytes > self.bytes() {
            return Err(too_small(bytes, self));
        }
        Ok(())
    }

    /// A limit of `bytes` bytes.
    pub fn new(bytes: NonZeroU64) -> Self {
        Self {
            total: bytes,
            taken: 0,
        }
    }

    /// The bytes a run may take: the limit less what other stages take.
    pub fn bytes(self) -> u64 {
        self.total.get().saturating_sub(self.taken)
    }

    /// This limit for one stage of a call whose other stages take `bytes`: macOS keeps what a
    /// stage frees, so stages that follow each other add up (issue #69). A refusal names the
    /// whole call's need and limit.
    #[must_use]
    pub fn beside(self, bytes: u64) -> Self {
        Self {
            taken: self.taken.saturating_add(bytes),
            ..self
        }
    }

    /// Parse `text`: a number of bytes (`"1000000"`) or a number and a unit, with or
    /// without a space (`"4GB"`, `"1.5 GiB"`, `"512mb"`); units in [`UNITS`]. A
    /// fraction of a byte rounds down. `function` names the method the limit was given
    /// to, for the error.
    ///
    /// # Errors
    /// `CP-E215` if `text` is not such a size, is 0 bytes or is more than `2^64 - 1`.
    pub fn parse(text: &str, function: &str) -> Result<Self, CytoplexError> {
        let invalid = |problem: &str| {
            CytoplexError::InvalidArgument {
            function: function.to_owned(),
            parameter: "memory_limit".to_owned(),
            value: format!("'{text}'"),
            problem: problem.to_owned(),
            accepted: "a positive number of bytes, or a size such as '4GB', '512MiB' or '1.5 GiB' (units B, KB, MB, GB, TB, KiB, MiB, GiB, TiB)".to_owned(),
        }
        };
        let trimmed = text.trim();
        let split = trimmed
            .find(|character: char| !(character.is_ascii_digit() || character == '.'))
            .unwrap_or(trimmed.len());
        let (number, unit) = trimmed.split_at(split);
        let (whole, fraction) = number.split_once('.').unwrap_or((number, ""));
        let is_digits = |part: &str| part.bytes().all(|byte| byte.is_ascii_digit());
        if whole.is_empty() && fraction.is_empty() || !is_digits(whole) || !is_digits(fraction) {
            return Err(invalid("it does not start with a number"));
        }
        let unit = unit.trim_start().to_ascii_lowercase();
        let multiplier = if unit.is_empty() {
            1
        } else {
            UNITS
                .iter()
                .find(|(name, _)| *name == unit)
                .map(|(_, bytes)| *bytes)
                .ok_or_else(|| invalid("its unit is not one cytoplex knows"))?
        };
        // Exact arithmetic: whole * multiplier + fraction * multiplier / 10^digits.
        let too_large = || invalid("it is more than 2^64 - 1 bytes");
        let mut bytes = 0_u128;
        for digit in whole.bytes() {
            bytes = bytes * 10 + u128::from(digit - b'0');
            if bytes > u128::from(u64::MAX) {
                return Err(too_large());
            }
        }
        bytes *= u128::from(multiplier);
        // The fraction's first 19 digits (below 2^64; a multiplier is below 2^41, so
        // the product fits u128); later digits are below a byte.
        let (mut numerator, mut denominator) = (0_u128, 1_u128);
        for digit in fraction.bytes().take(19) {
            numerator = numerator * 10 + u128::from(digit - b'0');
            denominator *= 10;
        }
        bytes += numerator * u128::from(multiplier) / denominator;
        let bytes = u64::try_from(bytes).map_err(|_| too_large())?;
        NonZeroU64::new(bytes)
            .map(Self::new)
            .ok_or_else(|| invalid("a plan needs more than 0 bytes"))
    }
}

impl PhysicalPlan {
    /// The physical plan of `optimized` whose estimated memory
    /// ([`CostEstimate::process_memory`]) fits `limit` beside `result` bytes: what the
    /// terminal takes after the run to return its data (0 for one that returns none).
    ///
    /// `options` as given if the plan fits (with
    /// [`PhysicalOptions::store_blocks_in_flight`]'s smaller blocks on many threads,
    /// task 5.14). Otherwise the blocks shrink, from the store's: every
    /// combination of blocks in flight (the given number, then each power of two below
    /// it down to 1) and cells per block (the given cells, halved down to [`FEWEST_CELLS`]) is
    /// estimated, and the fitting one
    /// with the most cells in flight wins (then the larger blocks, then more blocks in
    /// flight). The estimate is the model (task 4.6); what the process held before the
    /// run is not in the limit (the module doc).
    ///
    /// The held store (task 12.10, [`PhysicalOptions::hold_store_bytes`]) is kept only
    /// when the plan fits with it at the blocks given; otherwise the search runs with
    /// the store read on every pass.
    ///
    /// With [`PhysicalOptions::hold_inputs`], held inputs (task 5.12) come first: the
    /// search runs with them held, and only if no combination fits does it run again
    /// with every pass streamed (reading the store once matters more than block size).
    ///
    /// # Errors
    /// `CP-E401` if no combination fits, with the smallest limit that would (one
    /// block of [`FEWEST_CELLS`] when the blocks dominate; what does not stream otherwise).
    /// Nothing has been read.
    pub fn within_memory_limit(
        optimized: OptimizedPlan,
        options: PhysicalOptions,
        limit: MemoryLimit,
        result: u64,
    ) -> Result<Self, CytoplexError> {
        // The held store (task 12.10) is kept only if the plan fits with it at the
        // blocks given: smaller blocks would not pay for it.
        if options.hold_store_bytes > 0 {
            let plan = Self::new(optimized.clone(), options);
            if needed(&plan, result) <= limit.bytes() {
                return Ok(plan);
            }
        }
        let options = PhysicalOptions {
            hold_store_bytes: 0,
            ..options
        };
        match Self::fit_blocks(optimized.clone(), options, limit, result) {
            Ok(plan) => Ok(plan),
            Err(held_smallest) if options.hold_inputs => {
                let streamed = PhysicalOptions {
                    hold_inputs: false,
                    ..options
                };
                Self::fit_blocks(optimized, streamed, limit, result)
                    .map_err(|smallest| too_small(smallest.min(held_smallest), limit))
            }
            Err(smallest) => Err(too_small(smallest, limit)),
        }
    }

    /// [`PhysicalPlan::within_memory_limit`]'s search for `options`' held inputs, or
    /// the smallest limit it found when nothing fits.
    fn fit_blocks(
        optimized: OptimizedPlan,
        options: PhysicalOptions,
        limit: MemoryLimit,
        result: u64,
    ) -> Result<Self, u64> {
        let plan = Self::new(optimized, options);
        let given = needed(&plan, result);
        if given <= limit.bytes() {
            return Ok(plan);
        }
        // The candidates choose every block size themselves, from the store's blocks
        // (not those shared out over many blocks in flight, task 5.14).
        let options = PhysicalOptions {
            store_blocks_in_flight: None,
            ..options
        };
        let Some(block_cells) = Self::new(plan.optimized().clone(), options).largest_block() else {
            // Nothing streams: no block to shrink.
            return Err(given);
        };
        let optimized = plan.optimized().clone();
        let mut best: Option<(u128, u64, u64)> = None;
        let mut smallest = given;
        for in_flight in in_flight_candidates(options.blocks_in_flight.get()) {
            for cells in halvings(block_cells) {
                let candidate = PhysicalOptions {
                    blocks_in_flight: nonzero(in_flight),
                    max_block_cells: Some(nonzero(cells)),
                    ..options
                };
                let peak = needed(&Self::new(optimized.clone(), candidate), result);
                smallest = smallest.min(peak);
                if peak > limit.bytes() {
                    continue;
                }
                let key = (u128::from(in_flight) * u128::from(cells), cells, in_flight);
                if best.is_none_or(|best| key > best) {
                    best = Some(key);
                }
            }
        }
        let Some((_, cells, in_flight)) = best else {
            return Err(smallest);
        };
        Ok(Self::new(
            optimized,
            PhysicalOptions {
                blocks_in_flight: nonzero(in_flight),
                max_block_cells: Some(nonzero(cells)),
                ..options
            },
        ))
    }

    /// The most cells of any streamed node's blocks, `None` if nothing streams.
    fn largest_block(&self) -> Option<u64> {
        self.executions()
            .iter()
            .filter_map(|execution| match execution.blocks() {
                Blocks::Cells(cells) => Some(cells),
                Blocks::InMemory | Blocks::None => None,
            })
            .max()
    }
}

impl Plan {
    /// This plan's physical plan with every optimizer rule, fitted to `limit`
    /// ([`PhysicalPlan::within_memory_limit`]), for a terminal that reads all of its
    /// output and returns none of it. The plan itself is unchanged.
    ///
    /// # Errors
    /// `CP-E401` if the plan cannot run within `limit`.
    pub fn physical_within_memory_limit(
        self: &Arc<Self>,
        options: PhysicalOptions,
        limit: MemoryLimit,
    ) -> Result<PhysicalPlan, CytoplexError> {
        PhysicalPlan::within_memory_limit(self.optimize(), options, limit, 0)
    }
}

/// The limit a run of `plan` needs beside `result` bytes.
fn needed(plan: &PhysicalPlan, result: u64) -> u64 {
    plan.estimate().process_memory().saturating_add(result)
}

/// The blocks in flight the fit tries: `value`, then every power of two below it, down
/// to 1 (`value` at least 1). Since task 5.13 `value` is the thread count, and halving
/// it would skip counts (3 to 1, never 2) that a limit fitting 2 blocks needs.
fn in_flight_candidates(value: u64) -> impl Iterator<Item = u64> {
    let value = value.max(1);
    let below = (value > 1).then(|| 1_u64 << (63 - (value - 1).leading_zeros()));
    std::iter::once(value).chain(std::iter::successors(below, |&power| {
        (power > 1).then_some(power / 2)
    }))
}

/// The fewest cells a limit splits blocks into. Each block of a compressed store decodes
/// the chunks its rows lie in again: `aggregate` of 40,000 cells took 90 s in blocks of one
/// cell and 1 s in whole ones, and the least limit a refusal names led there.
const FEWEST_CELLS: u64 = 64;

/// `value`, `value / 2`, ... while at least [`FEWEST_CELLS`] (`value` alone if it is less).
fn halvings(value: u64) -> impl Iterator<Item = u64> {
    std::iter::successors(Some(value.max(1)), |&value| {
        (value / 2 >= FEWEST_CELLS).then_some(value / 2)
    })
}

fn nonzero(value: u64) -> NonZeroU64 {
    NonZeroU64::new(value).unwrap_or(NonZeroU64::MIN)
}

fn too_small(required_bytes: u64, limit: MemoryLimit) -> CytoplexError {
    CytoplexError::MemoryLimit {
        required_bytes: required_bytes.saturating_add(limit.taken),
        limit_bytes: limit.total.get(),
    }
}

#[cfg(test)]
mod tests {
    use cytoplex_error::CytoplexError;

    use super::{MemoryLimit, halvings, in_flight_candidates};

    fn parse(text: &str) -> u64 {
        MemoryLimit::parse(text, "collect").unwrap().bytes()
    }

    /// Issue #69: a stage has what the others leave, and its refusal names the total.
    #[test]
    fn a_limit_beside_other_stages_refuses_with_the_total() {
        let limit = MemoryLimit::parse("100", "collect").unwrap();
        let stage = limit.beside(30).beside(20);
        assert_eq!(stage.bytes(), 50);
        stage.check(50).unwrap();
        let error = stage.check(51).unwrap_err();
        assert!(
            matches!(
                error,
                CytoplexError::MemoryLimit {
                    required_bytes: 101,
                    limit_bytes: 100
                }
            ),
            "{error}"
        );
        assert_eq!(limit.beside(200).bytes(), 0);
    }

    #[test]
    fn sizes_parse_in_decimal_and_binary_units() {
        assert_eq!(parse("4GB"), 4_000_000_000);
        assert_eq!(parse("4 gb"), 4_000_000_000);
        assert_eq!(parse(" 512MiB "), 512 << 20);
        assert_eq!(parse("1.5 GiB"), 3 << 29);
        assert_eq!(parse("1000000"), 1_000_000);
        assert_eq!(parse("7b"), 7);
        assert_eq!(parse("0.5KB"), 500);
        assert_eq!(parse(".25kib"), 256);
        assert_eq!(parse("1.0009b"), 1);
        assert_eq!(parse("2TiB"), 2 << 40);
        assert_eq!(parse("18446744073709551615"), u64::MAX);
    }

    #[test]
    fn bad_sizes_are_invalid_arguments() {
        for (text, problem) in [
            ("", "does not start with a number"),
            ("GB", "does not start with a number"),
            (".", "does not start with a number"),
            ("-1GB", "does not start with a number"),
            ("1.2.3GB", "does not start with a number"),
            ("4 GBs", "its unit is not one cytoplex knows"),
            ("4 G", "its unit is not one cytoplex knows"),
            ("0", "more than 0 bytes"),
            ("0.0001b", "more than 0 bytes"),
            ("18446744073709551616", "more than 2^64 - 1 bytes"),
            ("20000000TB", "more than 2^64 - 1 bytes"),
        ] {
            let error = MemoryLimit::parse(text, "collect").unwrap_err();
            assert_eq!(error.code(), "CP-E215", "{text}");
            let message = error.to_string();
            assert!(message.contains("collect(..., memory_limit="), "{message}");
            assert!(message.contains(problem), "{text}: {message}");
        }
    }

    #[test]
    fn in_flight_candidates_try_every_power_of_two_below() {
        let candidates = |value: u64| in_flight_candidates(value).collect::<Vec<_>>();
        assert_eq!(candidates(10), vec![10, 8, 4, 2, 1]);
        assert_eq!(candidates(3), vec![3, 2, 1]);
        assert_eq!(candidates(8), vec![8, 4, 2, 1]);
        assert_eq!(candidates(2), vec![2, 1]);
        assert_eq!(candidates(1), vec![1]);
        assert_eq!(candidates(0), vec![1]);
        assert_eq!(candidates(u64::MAX).len(), 65);
        assert_eq!(candidates(u64::MAX)[1], 1 << 63);
    }

    #[test]
    fn halvings_end_at_the_fewest_cells() {
        assert_eq!(halvings(300).collect::<Vec<_>>(), vec![300, 150, 75]);
        assert_eq!(halvings(256).collect::<Vec<_>>(), vec![256, 128, 64]);
        // A store with smaller blocks keeps them whole.
        assert_eq!(halvings(5).collect::<Vec<_>>(), vec![5]);
        assert_eq!(halvings(1).collect::<Vec<_>>(), vec![1]);
        assert_eq!(halvings(0).collect::<Vec<_>>(), vec![1]);
    }
}
