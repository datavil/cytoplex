//! Gene set enrichment analysis of ranked genes (issue #92): Subramanian et al. 2005 on a
//! ranking given, with permuted genes, as decoupler's `mt.gsea`.
//!
//! Does: rank each group's genes by a statistic, highest first; walk down the ranking, up by a
//! target's share of the set's `|statistic|` and down by an equal step for every other gene;
//! take the furthest point from 0 as the enrichment score; compare it with those of random
//! sets of the same size. The scores of random sets of its sign give the normalized score
//! (their mean is 1) and the p-value `(1 + as extreme) / (1 + of that sign)`.
//!
//! Genes of equal statistic have no order, so the walk is read only between them: a result
//! never depends on the order of the rows. Between two targets the walk only falls, so it is
//! read at the targets alone, and a random set costs its size, not the ranking's.
//!
//! The random sets depend on the seed, the size of the set and that of the ranking: sets of
//! one size share them, and neither the other sets, the other groups nor the threads change a
//! score or a p-value (R11).
//! Does not: permute samples (it has no matrix), or estimate p-values below those the number
//! of permutations allows (fgsea's multilevel).

use std::collections::BTreeMap;
use std::num::NonZeroUsize;

use cytoplex_error::CytoplexError;
use cytoplex_exec::Draws;
use polars::chunked_array::builder::{ListBuilderTrait, ListStringChunkedBuilder};
use polars::prelude::{DataFrame, IntoColumn, IntoSeries, NamedFrom, Series};
use rayon::iter::{IntoParallelIterator, IntoParallelRefIterator, ParallelIterator};

use crate::distributions::benjamini_hochberg;
use crate::gene_sets::{
    Enriched, GeneSetRows, GeneSetSizes, GeneSets, TestedGenes, built, column_names, refuse, shown,
};

const FUNCTION: &str = "gsea";

/// The columns of [`gsea()`]'s frame, in order.
pub const GSEA_COLUMNS: [&str; 8] = [
    "source",
    "enrichment_score",
    "normalized_score",
    "p_value",
    "adjusted_p_value",
    "n_targets",
    "n_leading_edge",
    "leading_edge",
];

/// The most random sets a set is compared with: more would run for hours, and none is needed
/// to correct for as many sets as there are.
pub const MAX_PERMUTATIONS: u64 = 10_000_000;

/// Random sets scored by one task; fixed, so the sums have the same bits on any threads.
const CHUNK: u64 = 256;

/// A random score this much closer to 0 than the set's still counts as equal: two walks with
/// the same steps in another order differ by rounding.
const ROUNDING: f64 = 1e-12;

/// The arguments of [`gsea()`] beside the genes and the network.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Gsea {
    /// The random sets each set is compared with (decoupler's `times`).
    pub n_permutations: u64,
    /// The random seed (R7).
    pub seed: u64,
    /// The sizes of the sets tested. A set of every gene is never tested.
    pub sizes: GeneSetSizes,
}

/// A group's genes, highest statistic first.
struct Ranking {
    /// The rows of the genes.
    rows: Vec<usize>,
    /// `|statistic|` by place.
    weights: Vec<f64>,
    /// For each place, the first place with the same statistic and the one after the last.
    ties: Vec<(u32, u32)>,
}

/// The furthest point of a walk from 0.
#[derive(Clone, Copy)]
struct Peak {
    score: f64,
    /// The targets passed at that point.
    n_passed: usize,
}

impl Ranking {
    /// The ranking of `rows`, whose statistics are finite.
    fn new(mut rows: Vec<usize>, statistics: &[Option<f64>]) -> Self {
        let value = |row: usize| statistics[row].unwrap_or(0.0);
        // Stable: equal ones keep the table's order, which only the leading edge shows.
        rows.sort_by(|&a, &b| {
            value(b)
                .partial_cmp(&value(a))
                .unwrap_or(std::cmp::Ordering::Equal)
        });
        let mut ties = Vec::with_capacity(rows.len());
        for equal in rows.chunk_by(|&a, &b| value(a) == value(b)) {
            // At most 2^32 genes: `gsea` checks.
            #[allow(clippy::cast_possible_truncation)]
            let bounds = (ties.len() as u32, (ties.len() + equal.len()) as u32);
            ties.resize(ties.len() + equal.len(), bounds);
        }
        let mut weights: Vec<f64> = rows.iter().map(|&row| value(row).abs()).collect();
        if weights.iter().sum::<f64>().is_infinite() {
            // Only their shares count.
            let largest = weights.iter().copied().fold(0.0, f64::max);
            weights.iter_mut().for_each(|weight| *weight /= largest);
        }
        Self {
            weights,
            rows,
            ties,
        }
    }

    fn len(&self) -> usize {
        self.rows.len()
    }

    /// The enrichment score of the genes at `places` (ascending, fewer than all).
    fn peak(&self, places: &[u32]) -> Peak {
        let none = Peak {
            score: 0.0,
            n_passed: 0,
        };
        let total: f64 = places
            .iter()
            .map(|&place| self.weights[place as usize])
            .sum();
        if total == 0.0 {
            return none;
        }
        let step = 1.0 / (self.len() - places.len()) as f64;
        let height = |sum: f64, place: u32, n_passed: usize| {
            sum / total - (place as usize - n_passed) as f64 * step
        };
        let (mut highest, mut lowest) = (none, none);
        let (mut sum, mut passed) = (0.0, 0);
        while passed < places.len() {
            let (start, end) = self.ties[places[passed] as usize];
            let before = height(sum, start, passed);
            if before < lowest.score {
                lowest = Peak {
                    score: before,
                    n_passed: passed,
                };
            }
            while passed < places.len() && places[passed] < end {
                sum += self.weights[places[passed] as usize];
                passed += 1;
            }
            let after = height(sum, end, passed);
            if after > highest.score {
                highest = Peak {
                    score: after,
                    n_passed: passed,
                };
            }
        }
        // As decoupler: the lowest when both are as far (but for rounding).
        if highest.score > -lowest.score {
            highest
        } else {
            lowest
        }
    }
}

/// `n_drawn` places of `0..n`, ascending, each set of them as likely.
fn random_places(
    draws: &mut Draws,
    n: usize,
    n_drawn: usize,
    bits: &mut [u64],
    out: &mut Vec<u32>,
) {
    // Whichever is fewer, those in or those out, so a draw is seldom one already taken.
    let is_out = n_drawn > n / 2;
    bits.fill(0);
    let mut left = if is_out { n - n_drawn } else { n_drawn };
    while left > 0 {
        // Below `n`, a `usize`.
        #[allow(clippy::cast_possible_truncation)]
        let place = draws.below_u64(n as u64) as usize;
        let (word, bit) = (place / 64, 1_u64 << (place % 64));
        if bits[word] & bit == 0 {
            bits[word] |= bit;
            left -= 1;
        }
    }
    out.clear();
    for (index, &word) in bits.iter().enumerate() {
        let mut word = if is_out { !word } else { word };
        if is_out && index == n / 64 {
            // The places from `n` on are none.
            word &= (1_u64 << (n % 64)) - 1;
        }
        while word != 0 {
            // At most 2^32 genes: `gsea` checks.
            #[allow(clippy::cast_possible_truncation)]
            out.push((index * 64) as u32 + word.trailing_zeros());
            word &= word - 1;
        }
    }
}

/// What the random sets of one size say of the sets of that size.
#[derive(Clone)]
struct Null {
    n_positive: u64,
    n_negative: u64,
    sum_positive: f64,
    sum_negative: f64,
    /// For each set, the random scores of its sign at least as far from 0.
    as_extreme: Vec<u64>,
}

impl Null {
    fn new(n_sets: usize) -> Self {
        Self {
            n_positive: 0,
            n_negative: 0,
            sum_positive: 0.0,
            sum_negative: 0.0,
            as_extreme: vec![0; n_sets],
        }
    }

    /// Score the random sets `numbers` of `size` genes against `scores`.
    fn of(
        ranking: &Ranking,
        size: usize,
        scores: &[f64],
        seed: u64,
        numbers: std::ops::Range<u64>,
    ) -> Self {
        let mut null = Self::new(scores.len());
        let mut bits = vec![0_u64; ranking.len() / 64 + 1];
        let mut places = Vec::with_capacity(size);
        for number in numbers {
            let mut draws = Draws::new(seed, number);
            random_places(&mut draws, ranking.len(), size, &mut bits, &mut places);
            let random = ranking.peak(&places).score;
            if random >= 0.0 {
                null.n_positive += 1;
                null.sum_positive += random;
            } else {
                null.n_negative += 1;
                null.sum_negative += random;
            }
            for (count, &score) in null.as_extreme.iter_mut().zip(scores) {
                let is_same_sign = (score >= 0.0) == (random >= 0.0);
                *count += u64::from(is_same_sign && random.abs() >= score.abs() * (1.0 - ROUNDING));
            }
        }
        null
    }

    fn add(&mut self, other: &Self) {
        self.n_positive += other.n_positive;
        self.n_negative += other.n_negative;
        self.sum_positive += other.sum_positive;
        self.sum_negative += other.sum_negative;
        for (count, more) in self.as_extreme.iter_mut().zip(&other.as_extreme) {
            *count += more;
        }
    }

    /// The normalized score and the p-value of the set `index`, which scored `score`.
    fn compare(&self, index: usize, score: f64) -> (Option<f64>, f64) {
        let (n, sum) = if score >= 0.0 {
            (self.n_positive, self.sum_positive)
        } else {
            (self.n_negative, -self.sum_negative)
        };
        // No random set of this sign, or all of them 0: nothing to divide by.
        let normalized = (sum > 0.0).then_some(score / (sum / n as f64));
        (
            normalized,
            (1 + self.as_extreme[index]) as f64 / (1 + n) as f64,
        )
    }
}

/// One set in one group.
struct Scored<'a> {
    group: usize,
    source: &'a str,
    score: f64,
    normalized: Option<f64>,
    p_value: f64,
    adjusted: f64,
    n_targets: u64,
    leading_edge: Vec<&'a str>,
}

/// Score each set of `network` in the ranking of each group of `genes` by `statistics`; a gene
/// without one was not tested. Rows come by group, then p-value (ties: the normalized score
/// furthest from 0, then the name).
///
/// # Errors
/// `CP-E215` for `n_permutations` above [`MAX_PERMUTATIONS`], a statistic that is infinite or `NaN`, a target in several rows of a group, a
/// set with a target twice, or no set of the accepted size in any group; `CP-E502` if the
/// threads do not start.
pub fn gsea(
    genes: &TestedGenes,
    statistics: &[Option<f64>],
    network: &GeneSetRows,
    parameters: &Gsea,
    threads: NonZeroUsize,
) -> Result<Enriched, CytoplexError> {
    if !(1..=MAX_PERMUTATIONS).contains(&parameters.n_permutations) {
        return Err(refuse(
            FUNCTION,
            "n_permutations",
            parameters.n_permutations.to_string(),
            "it is out of range",
            &format!("an int from 1 to {MAX_PERMUTATIONS}"),
        ));
    }
    let sets = GeneSets::new(FUNCTION, network)?;
    let infinite: Vec<&str> = (genes.names.iter().zip(statistics))
        .filter(|(_, statistic)| statistic.is_some_and(|value| !value.is_finite()))
        .map(|(name, _)| name.as_str())
        .collect();
    if !infinite.is_empty() {
        return Err(refuse(
            FUNCTION,
            "statistic",
            shown(&infinite),
            format!("the statistic of {} genes is infinite", infinite.len()),
            "a column of finite numbers (a p-value of 0 has an infinite logarithm: rank by the \
             test's statistic, or clip the values)",
        ));
    }
    if u32::try_from(genes.names.len()).is_err() {
        return Err(refuse(
            FUNCTION,
            "table",
            format!("{} rows", genes.names.len()),
            "it has too many rows",
            "a table of fewer than 2^32 rows",
        ));
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads.get())
        .thread_name(|index| format!("cytoplex-gsea-{index}"))
        .build()
        .map_err(|error| CytoplexError::ThreadStart {
            threads: threads.get() as u64,
            problem: error.to_string(),
        })?;
    let mut scored = Vec::new();
    for (group, mut rows) in genes.rows_by_group().into_iter().enumerate() {
        rows.retain(|&row| statistics[row].is_some());
        let ranking = Ranking::new(rows, statistics);
        let places = sets.places(genes, &ranking.rows)?;
        let mut of_group =
            pool.install(|| score_group(genes, group, &ranking, &places, &sets, parameters));
        let p_values: Vec<f64> = of_group.iter().map(|set| set.p_value).collect();
        for (set, adjusted) in of_group.iter_mut().zip(benjamini_hochberg(&p_values)) {
            set.adjusted = adjusted;
        }
        let far = |set: &Scored<'_>| set.normalized.map_or(0.0, f64::abs);
        // Stable: ties keep the order of the names.
        of_group.sort_by(|a, b| (a.p_value.total_cmp(&b.p_value)).then(far(b).total_cmp(&far(a))));
        scored.append(&mut of_group);
    }
    if scored.is_empty() {
        return Err(sets.none_tested(parameters.sizes));
    }
    Ok(Enriched {
        frame: frame(&scored)?,
        groups: scored.iter().map(|set| set.group).collect(),
    })
}

/// The sets of one group, by name, without corrected p-values. `places` holds the place of
/// each target in `ranking`.
fn score_group<'a>(
    genes: &'a TestedGenes,
    group: usize,
    ranking: &Ranking,
    places: &[Option<usize>],
    sets: &GeneSets<'a>,
    parameters: &Gsea,
) -> Vec<Scored<'a>> {
    let mut scored = Vec::new();
    // The sets of each size, indices into `scored`.
    let mut by_size: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for (source, targets) in &sets.sets {
        // At most 2^32 genes: `gsea` checks.
        #[allow(clippy::cast_possible_truncation)]
        let mut found: Vec<u32> = (targets.iter())
            .filter_map(|&target| places[target].map(|place| place as u32))
            .collect();
        let size = found.len();
        if !parameters.sizes.accepts(size) || size == 0 || size == ranking.len() {
            continue;
        }
        found.sort_unstable();
        let peak = ranking.peak(&found);
        // Towards the middle of the ranking, from the end the set gathers at.
        let mut edge: Vec<u32> = if peak.score >= 0.0 {
            found[..peak.n_passed].to_vec()
        } else {
            found[peak.n_passed..].to_vec()
        };
        if peak.score < 0.0 {
            edge.reverse();
        }
        by_size.entry(size).or_default().push(scored.len());
        scored.push(Scored {
            group,
            source,
            score: peak.score,
            normalized: None,
            p_value: 1.0,
            adjusted: 1.0,
            n_targets: size as u64,
            leading_edge: (edge.iter())
                .map(|&place| genes.names[ranking.rows[place as usize]].as_str())
                .collect(),
        });
    }
    let sizes: Vec<(usize, Vec<usize>)> = by_size.into_iter().collect();
    let compared: Vec<Vec<(Option<f64>, f64)>> = (sizes.par_iter())
        .map(|(size, members)| {
            let scores: Vec<f64> = members.iter().map(|&index| scored[index].score).collect();
            let seed = Draws::new(parameters.seed, *size as u64).next_u64();
            let parts: Vec<Null> = (0..parameters.n_permutations.div_ceil(CHUNK))
                .into_par_iter()
                .map(|part| {
                    let end = ((part + 1) * CHUNK).min(parameters.n_permutations);
                    Null::of(ranking, *size, &scores, seed, part * CHUNK..end)
                })
                .collect();
            let mut null = Null::new(scores.len());
            for part in &parts {
                null.add(part);
            }
            (scores.iter().enumerate())
                .map(|(index, &score)| null.compare(index, score))
                .collect()
        })
        .collect();
    for ((_, members), results) in sizes.iter().zip(compared) {
        for (&index, (normalized, p_value)) in members.iter().zip(results) {
            scored[index].normalized = normalized;
            scored[index].p_value = p_value;
        }
    }
    scored
}

fn frame(scored: &[Scored<'_>]) -> Result<DataFrame, CytoplexError> {
    let [
        source,
        score,
        normalized,
        p_value,
        adjusted,
        n_targets,
        n_edge,
        edge,
    ] = column_names(GSEA_COLUMNS);
    let float = |value: fn(&Scored<'_>) -> f64| -> Vec<f64> { scored.iter().map(value).collect() };
    let count = |value: fn(&Scored<'_>) -> u64| -> Vec<u64> { scored.iter().map(value).collect() };
    let n_genes = scored.iter().map(|set| set.leading_edge.len()).sum();
    let mut genes = ListStringChunkedBuilder::new(edge, scored.len(), n_genes);
    for set in scored {
        genes.append_values_iter(set.leading_edge.iter().copied());
    }
    let sources: Vec<&str> = scored.iter().map(|set| set.source).collect();
    let normalized_scores: Vec<Option<f64>> = scored.iter().map(|set| set.normalized).collect();
    let frame = DataFrame::new(
        scored.len(),
        vec![
            Series::new(source, sources).into_column(),
            Series::new(score, float(|set| set.score)).into_column(),
            Series::new(normalized, normalized_scores).into_column(),
            Series::new(p_value, float(|set| set.p_value)).into_column(),
            Series::new(adjusted, float(|set| set.adjusted)).into_column(),
            Series::new(n_targets, count(|set| set.n_targets)).into_column(),
            Series::new(n_edge, count(|set| set.leading_edge.len() as u64)).into_column(),
            genes.finish().into_series().into_column(),
        ],
    );
    built(frame, FUNCTION)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ranking(statistics: &[f64]) -> Ranking {
        let statistics: Vec<Option<f64>> = statistics.iter().copied().map(Some).collect();
        Ranking::new((0..statistics.len()).collect(), &statistics)
    }

    /// The walk gene by gene, read where the statistic changes.
    fn walked(ranking: &Ranking, places: &[u32]) -> f64 {
        let total: f64 = places
            .iter()
            .map(|&place| ranking.weights[place as usize])
            .sum();
        if total == 0.0 {
            return 0.0;
        }
        let step = 1.0 / (ranking.len() - places.len()) as f64;
        let (mut height, mut highest, mut lowest) = (0.0_f64, 0.0_f64, 0.0_f64);
        for place in 0..ranking.len() {
            if places.contains(&(place as u32)) {
                height += ranking.weights[place] / total;
            } else {
                height -= step;
            }
            if ranking.ties[place].1 as usize == place + 1 {
                highest = highest.max(height);
                lowest = lowest.min(height);
            }
        }
        if highest > -lowest { highest } else { lowest }
    }

    #[test]
    fn a_walk_by_hand() {
        let ranking = ranking(&[3.0, 2.0, 1.0, -1.0, -4.0]);
        // Up 3/4, down 1/3, up 1/4, then down.
        let peak = ranking.peak(&[0, 2]);
        assert_eq!((peak.score, peak.n_passed), (0.75, 1));
        // Down 3 times 1/3, then up.
        let peak = ranking.peak(&[3, 4]);
        assert_eq!((peak.score, peak.n_passed), (-1.0, 0));
        // Statistics whose sum overflows.
        let ranking = self::ranking(&[1.7e308, 1.7e308, 1.0, -1.0]);
        assert_eq!(ranking.peak(&[0, 1]).score, 1.0);
    }

    #[test]
    fn the_walk_read_at_the_targets_is_the_whole_walk() {
        let mut draws = Draws::new(3, 0);
        for n in [2_usize, 7, 64, 65, 150] {
            for n_values in [3, 1000] {
                let statistics: Vec<f64> = (0..n)
                    .map(|_| draws.below_u64(n_values) as f64 - n_values as f64 / 2.0)
                    .collect();
                let ranking = ranking(&statistics);
                let mut bits = vec![0; n / 64 + 1];
                let mut places = Vec::new();
                for size in 1..n {
                    random_places(&mut draws, n, size, &mut bits, &mut places);
                    assert_eq!(places.len(), size);
                    assert!(places.is_sorted_by(|a, b| a < b) && (places[size - 1] as usize) < n);
                    let expected = walked(&ranking, &places);
                    let found = ranking.peak(&places).score;
                    // Two extremes as far from 0 may swap by rounding.
                    let same = (found - expected).abs() < 1e-12
                        || (found.abs() - expected.abs()).abs() < 1e-12;
                    assert!(same, "{n} {size}: {found} {expected}");
                }
            }
        }
    }

    #[test]
    fn every_set_of_places_is_as_likely() {
        // The 10 pairs, and the 10 triples (drawn by those left out), of 5 places.
        for size in [2, 3] {
            let mut counts = BTreeMap::new();
            let (mut bits, mut places) = (vec![0], Vec::new());
            for number in 0..100_000 {
                random_places(&mut Draws::new(1, number), 5, size, &mut bits, &mut places);
                *counts.entry(places.clone()).or_insert(0_i64) += 1;
            }
            assert_eq!(counts.len(), 10);
            // 5 standard deviations of a binomial count.
            assert!(
                counts.values().all(|count| (count - 10_000).abs() < 475),
                "{counts:?}"
            );
        }
    }

    #[test]
    fn the_same_bits_on_any_threads_and_in_any_order() {
        let n = 300_usize;
        let mut draws = Draws::new(9, 0);
        let statistics: Vec<Option<f64>> = (0..n)
            .map(|_| Some((draws.below_u64(50) as f64 / 50.0 - 0.4) * 5.0))
            .collect();
        let network: Vec<(String, String)> = (0..40_u64)
            .flat_map(|set| {
                (0..5 + set % 7).map(move |target| {
                    (
                        format!("set {set}"),
                        format!("gene {}", (set * 31 + target * 13) % 300),
                    )
                })
            })
            .collect();
        let run = |threads: usize, rows: Vec<usize>| {
            let genes = TestedGenes {
                names: rows.iter().map(|row| format!("gene {row}")).collect(),
                groups: vec![0; n],
                labels: vec!["all".to_owned()],
            };
            let values: Vec<Option<f64>> = rows.iter().map(|&row| statistics[row]).collect();
            let parameters = Gsea {
                n_permutations: 1000,
                seed: 4,
                sizes: GeneSetSizes {
                    min_targets: 5,
                    max_targets: None,
                },
            };
            let threads = NonZeroUsize::new(threads).unwrap();
            gsea(&genes, &values, &network, &parameters, threads)
                .unwrap()
                .frame
        };
        let expected = run(1, (0..n).collect());
        assert_eq!(expected.height(), 40);
        assert!(run(7, (0..n).collect()).equals_missing(&expected));
        // The statistics have ties, whose order only the leading edge may show.
        let reversed = run(3, (0..n).rev().collect()).drop("leading_edge").unwrap();
        assert!(reversed.equals_missing(&expected.drop("leading_edge").unwrap()));
    }
}
