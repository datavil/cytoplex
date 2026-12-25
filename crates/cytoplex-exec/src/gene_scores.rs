//! Scores of gene sets in the executor (issue #37, plan 6.26): the statistics pass and the
//! apply pass of `score_genes` (scanpy) and `score_gene_sets` (decoupler's `ulm` and
//! `aucell`).
//!
//! Does: sum each feature over the cells in one pass ([`FeatureSums`]), then score the rows
//! of each block as they stream by, in `f64`, into `Float64` cell columns ([`GeneScoreMap`]):
//! - `score_genes`: rank the pool's features by mean, cut them into bins, draw reference
//!   genes from each bin a listed gene is in with numpy's generator as scanpy does, and
//!   score a cell by the mean of its listed genes less the mean of the reference genes;
//!   With two lists (`score_genes_cell_cycle`, issue #83) the phase is that of the higher
//!   score, S if they are equal, and G1 where both are below 0;
//! - `ulm`: the t-value of the slope of a cell's values on a set's weights, over the
//!   features some cell has (decoupler's `empty=True`), from sums over the stored values;
//! - `aucell`: rank a cell's features, highest first, ties in a seeded order as decoupler's,
//!   and sum how far above rank `n_up` a set's targets are, over the most they could be.
//!   Only the first `n_up` ranks are found, and the sums are whole numbers.
//!
//! Does not: hold more than the blocks in flight and what a cell's features count for, or
//! find features by name (cytoplex-plan's `gene_scores.rs`); features an earlier filter on
//! data dropped are left out here.

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::{CELL_CYCLE_PHASES, GeneSetMethod, ScoreGeneSets, ScoreGenes};
use cytoplex_store::{CellBlock, CellValues};
use polars::prelude::{
    Column, DataFrame, DataType, FrozenCategories, NamedFrom, PolarsError, PolarsResult, Series,
};

use crate::kernels::KernelValue;
use crate::numpy_random::{LegacyRandom, random_order};
use crate::pipeline_block::PipelineBlock;

/// What a gene score node scores.
#[derive(Debug, Clone)]
pub(crate) enum GeneScores {
    Genes(ScoreGenes),
    Sets(ScoreGeneSets),
}

impl GeneScores {
    fn method(&self) -> &'static str {
        match self {
            Self::Genes(params) => params.method(),
            Self::Sets(_) => "score_gene_sets",
        }
    }
}

/// The statistics pass: each feature's sum, and whether some cell has it.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct FeatureSums {
    n_cells: u64,
    sums: Vec<f64>,
    present: Vec<bool>,
    /// The first value that is NaN or infinite.
    not_finite: Option<f64>,
}

impl FeatureSums {
    pub(crate) fn new(n_features: usize) -> Self {
        Self {
            n_cells: 0,
            sums: vec![0.0; n_features],
            present: vec![false; n_features],
            not_finite: None,
        }
    }

    pub(crate) fn n_features(&self) -> usize {
        self.sums.len()
    }

    /// `self` (the cells before) and `right` (the cells after) as one.
    pub(crate) fn combine(&mut self, right: &Self) {
        self.n_cells += right.n_cells;
        for (sum, right) in self.sums.iter_mut().zip(&right.sums) {
            *sum += right;
        }
        for (present, right) in self.present.iter_mut().zip(&right.present) {
            *present |= right;
        }
        self.not_finite = self.not_finite.or(right.not_finite);
    }

    /// Add the rows of `layer`.
    ///
    /// # Errors
    /// `CP-E117` if the block's features are not the sums' (a cytoplex bug).
    pub(crate) fn fold(&mut self, layer: &CellBlock) -> Result<(), CytoplexError> {
        check_features("statistics", self.sums.len(), layer)?;
        self.n_cells += layer.indptr().len().saturating_sub(1) as u64;
        match layer.data() {
            CellValues::F32(values) => self.add(layer.indices(), values),
            CellValues::U32(values) => self.add(layer.indices(), values),
        }
        Ok(())
    }

    fn add<T: KernelValue>(&mut self, indices: &[u32], values: &[T]) {
        for (&feature, value) in indices.iter().zip(values) {
            let value = value.to_f64();
            if !value.is_finite() && self.not_finite.is_none() {
                self.not_finite = Some(value);
            }
            self.sums[feature as usize] += value;
            self.present[feature as usize] |= value != 0.0;
        }
    }

    /// The columns `scores` adds to each block of `layer`, whose features are `ids`, and
    /// what it found.
    ///
    /// # Errors
    /// `CP-E215` for a layer with a value that is not finite, too few features for the bins,
    /// no listed gene left, no reference gene, or an `n_up` above the features.
    pub(crate) fn finish(
        &self,
        layer: &str,
        scores: &GeneScores,
        ids: &[String],
    ) -> Result<(GeneScoreStatistics, GeneScoreMap), CytoplexError> {
        if let Some(value) = self.not_finite {
            return Err(refused(
                scores.method(),
                "layer",
                &format!("'{layer}'"),
                &format!("it holds the value {value}"),
                "a layer of finite values",
            ));
        }
        let positions: HashMap<&str, usize> = ids
            .iter()
            .enumerate()
            .map(|(position, id)| (id.as_str(), position))
            .collect();
        let (statistics, scorer) = match scores {
            GeneScores::Genes(params) => self.gene_list(params, ids, &positions)?,
            GeneScores::Sets(params) => self.gene_sets(params, &positions)?,
        };
        let names = match scores {
            GeneScores::Genes(params) => params.columns(),
            GeneScores::Sets(params) => params.columns(),
        };
        let map = GeneScoreMap {
            layer: layer.to_owned(),
            n_features: ids.len(),
            names: names.into_iter().map(|column| column.name).collect(),
            scorer: Arc::new(scorer),
        };
        Ok((statistics, map))
    }

    /// scanpy's `score_genes` up to the scores: the reference genes.
    fn gene_list(
        &self,
        params: &ScoreGenes,
        ids: &[String],
        positions: &HashMap<&str, usize>,
    ) -> Result<(GeneScoreStatistics, Scorer), CytoplexError> {
        let mut statistics = GeneScoreStatistics::default();
        let mut lists = Vec::new();
        for (parameter, genes) in params.gene_lists() {
            let (n_pool, reference, list) =
                self.scored_list(params, (parameter, genes), ids, positions)?;
            statistics.n_features = n_pool;
            statistics.n_targets.push(list.n_listed as u64);
            statistics.reference_genes.extend(reference);
            lists.push(list);
        }
        Ok((statistics, Scorer::Genes(lists)))
    }

    /// The size of the pool, the reference genes of the list `genes` and what each feature
    /// is to it.
    fn scored_list(
        &self,
        params: &ScoreGenes,
        (parameter, genes): (&str, &[String]),
        ids: &[String],
        positions: &HashMap<&str, usize>,
    ) -> Result<(u64, Vec<String>, ScoredList), CytoplexError> {
        let found = |names: &[String]| -> Vec<usize> {
            names
                .iter()
                .filter_map(|name| positions.get(name.as_str()).copied())
                .collect()
        };
        let listed = found(genes);
        if listed.is_empty() {
            return Err(refused(
                params.method(),
                parameter,
                &format!("({} genes)", genes.len()),
                "an earlier filter dropped every one of them",
                "genes that reach the step",
            ));
        }
        let pool = match &params.gene_pool {
            Some(pool) => found(pool),
            None => (0..ids.len()).collect(),
        };
        let mut is_listed = vec![false; ids.len()];
        for &gene in &listed {
            is_listed[gene] = true;
        }
        // Without cells there is no mean and nothing to score.
        let reference = if self.n_cells == 0 {
            BTreeSet::new()
        } else {
            self.reference_genes(params, parameter, &pool, &listed, &is_listed)?
        };
        let mut roles = vec![Role::Unused; ids.len()];
        for &gene in &reference {
            roles[gene] = Role::Reference;
        }
        for &gene in &listed {
            roles[gene] = Role::Listed;
        }
        let list = ScoredList {
            roles,
            n_listed: listed.len() as f64,
            n_reference: reference.len() as f64,
        };
        let reference = reference.iter().map(|&gene| ids[gene].clone()).collect();
        Ok((pool.len() as u64, reference, list))
    }

    /// The reference genes scanpy draws from the bins the listed genes are in.
    fn reference_genes(
        &self,
        params: &ScoreGenes,
        parameter: &str,
        pool: &[usize],
        listed: &[usize],
        is_listed: &[bool],
    ) -> Result<BTreeSet<usize>, CytoplexError> {
        let means: Vec<f64> = pool
            .iter()
            .map(|&gene| self.sums[gene] / self.n_cells as f64)
            .collect();
        // `np.round`: half to even.
        let per_bin = (pool.len() as f64 / (params.n_bins - 1) as f64).round_ties_even() as usize;
        if per_bin == 0 {
            return Err(refused(
                params.method(),
                "n_bins",
                &params.n_bins.to_string(),
                &format!("{} genes cannot fill that many bins", pool.len()),
                // Half a gene per bin rounds to none.
                &format!("an int of at most {}", 2 * pool.len()),
            ));
        }
        // pandas' `rank(method="min") // per_bin`: genes of equal means share a bin.
        let mut order: Vec<usize> = (0..pool.len()).collect();
        order.sort_by(|&left, &right| means[left].total_cmp(&means[right]));
        let mut bins = vec![0_usize; pool.len()];
        let mut rank = 0;
        for (position, &item) in order.iter().enumerate() {
            if position == 0 || means[order[position - 1]] != means[item] {
                rank = position + 1;
            }
            bins[item] = rank / per_bin;
        }
        let used: BTreeSet<usize> = pool
            .iter()
            .zip(&bins)
            .filter(|(gene, _)| is_listed[**gene])
            .map(|(_, &bin)| bin)
            .collect();
        let mut members: Vec<Vec<usize>> = vec![Vec::new(); used.last().map_or(0, |bin| bin + 1)];
        for (&gene, &bin) in pool.iter().zip(&bins) {
            if used.contains(&bin) && (params.ctrl_as_ref || !is_listed[gene]) {
                members[bin].push(gene);
            }
        }
        // The plan refuses a larger seed.
        let mut generator = LegacyRandom::new(params.seed as u32);
        let mut reference = BTreeSet::new();
        for bin in used {
            let genes = &members[bin];
            if params.ctrl_size < genes.len() as u64 {
                let drawn = generator.permutation(genes.len());
                let drawn = drawn.into_iter().take(params.ctrl_size as usize);
                reference.extend(drawn.map(|item| genes[item]));
            } else {
                reference.extend(genes);
            }
        }
        reference.retain(|&gene| !is_listed[gene]);
        if reference.is_empty() {
            return Err(refused(
                params.method(),
                parameter,
                &format!("({} genes)", listed.len()),
                &format!(
                    "every gene drawn from their bins is one of them, so no reference is left; \
                     a smaller n_bins, a larger {} or gene_pool, or ctrl_as_ref=False leaves some",
                    // The shorter list sets the other's `ctrl_size`.
                    match params.cell_cycle {
                        None => "ctrl_size",
                        Some(_) => "gene list",
                    }
                ),
                "genes that share their bins with others",
            ));
        }
        Ok(reference)
    }

    /// The targets of each set among the features some cell has, by feature.
    fn gene_sets(
        &self,
        params: &ScoreGeneSets,
        positions: &HashMap<&str, usize>,
    ) -> Result<(GeneScoreStatistics, Scorer), CytoplexError> {
        let n_features = self.sums.len();
        let n_present = self.present.iter().filter(|present| **present).count();
        let mut edges: Vec<Vec<(u32, f64)>> = vec![Vec::new(); n_features];
        let mut n_targets = Vec::with_capacity(params.sets.len());
        let mut weights = Vec::with_capacity(params.sets.len());
        for (set, gene_set) in params.sets.iter().enumerate() {
            let found: Vec<(usize, f64)> = gene_set
                .targets
                .iter()
                .enumerate()
                .filter_map(|(target, id)| {
                    let feature = *positions.get(id.as_str())?;
                    let weight = gene_set.weights.as_ref().map_or(1.0, |all| all[target]);
                    self.present[feature].then_some((feature, weight))
                })
                .collect();
            n_targets.push(found.len() as u64);
            if (found.len() as u64) < params.min_targets {
                weights.push(None);
                continue;
            }
            weights.push(Some(SetWeights {
                sum: found.iter().map(|(_, weight)| weight).sum(),
                squares: found.iter().map(|(_, weight)| weight * weight).sum(),
                n_targets: found.len() as u64,
            }));
            for (feature, weight) in found {
                edges[feature].push((set as u32, weight));
            }
        }
        let statistics = GeneScoreStatistics {
            n_features: n_present as u64,
            n_targets,
            reference_genes: Vec::new(),
        };
        let network = Network::new(&edges, weights);
        let scorer = match params.method {
            GeneSetMethod::Ulm => Scorer::Ulm {
                network,
                n_features: n_present as f64,
            },
            GeneSetMethod::Aucell { n_up, seed } => {
                let n_up = match n_up {
                    // decoupler's `np.clip(np.ceil(0.05 * n), 2, n)`.
                    None => ((0.05 * n_present as f64).ceil() as usize).max(2),
                    Some(n_up) => usize::try_from(n_up).unwrap_or(usize::MAX),
                };
                // No cell has a value: every score is null.
                if n_present > 0 && n_up > n_present {
                    return Err(refused(
                        "score_gene_sets",
                        "n_up",
                        &n_up.to_string(),
                        &format!("only {n_present} features have a value in some cell"),
                        "at most that many",
                    ));
                }
                let present: Vec<usize> = (0..n_features)
                    .filter(|&feature| self.present[feature])
                    .collect();
                let order: Vec<u32> = random_order(seed, n_present)
                    .into_iter()
                    .map(|item| present[item] as u32)
                    .collect();
                let mut places = vec![0_u32; n_features];
                for (place, &feature) in order.iter().enumerate() {
                    places[feature as usize] = place as u32;
                }
                Scorer::Aucell {
                    network,
                    n_up,
                    order,
                    places,
                }
            }
        };
        Ok((statistics, scorer))
    }
}

/// What the statistics pass of `score_genes` or `score_gene_sets` found.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GeneScoreStatistics {
    n_features: u64,
    n_targets: Vec<u64>,
    reference_genes: Vec<String>,
}

impl GeneScoreStatistics {
    /// The features scored over: the gene pool, or the features some cell has.
    pub fn n_features(&self) -> u64 {
        self.n_features
    }

    /// The genes of each list, or the targets of each set, among those features.
    pub fn n_targets(&self) -> &[u64] {
        &self.n_targets
    }

    /// The IDs of `score_genes`' reference genes, in feature order, list after list.
    pub fn reference_genes(&self) -> &[String] {
        &self.reference_genes
    }
}

/// What a feature is to `score_genes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Role {
    Unused,
    Listed,
    Reference,
}

/// Sums over a set's weights.
#[derive(Debug, Clone, Copy)]
struct SetWeights {
    sum: f64,
    squares: f64,
    n_targets: u64,
}

/// The sets each feature is a target of, as a sparse matrix by feature.
#[derive(Debug)]
struct Network {
    starts: Vec<usize>,
    sets: Vec<u32>,
    weights: Vec<f64>,
    /// `None` for a set of too few targets, which is not scored.
    totals: Vec<Option<SetWeights>>,
}

impl Network {
    fn new(edges: &[Vec<(u32, f64)>], totals: Vec<Option<SetWeights>>) -> Self {
        let mut starts = vec![0];
        let (mut sets, mut weights) = (Vec::new(), Vec::new());
        for targets in edges {
            for &(set, weight) in targets {
                sets.push(set);
                weights.push(weight);
            }
            starts.push(sets.len());
        }
        Self {
            starts,
            sets,
            weights,
            totals,
        }
    }

    fn targets(&self, feature: u32) -> std::ops::Range<usize> {
        self.starts[feature as usize]..self.starts[feature as usize + 1]
    }
}

/// What each feature is to one list of `score_genes`.
#[derive(Debug)]
struct ScoredList {
    roles: Vec<Role>,
    n_listed: f64,
    n_reference: f64,
}

/// How a row is scored.
#[derive(Debug)]
enum Scorer {
    /// A score per list; after two, the phase of the cell cycle.
    Genes(Vec<ScoredList>),
    Ulm {
        network: Network,
        n_features: f64,
    },
    Aucell {
        network: Network,
        n_up: usize,
        /// The features some cell has, in the order equal values are ranked in.
        order: Vec<u32>,
        /// Each feature's place in `order`.
        places: Vec<u32>,
    },
}

/// The apply pass: adds the columns of the scores to each block.
#[derive(Debug, Clone)]
pub(crate) struct GeneScoreMap {
    layer: String,
    n_features: usize,
    names: Vec<String>,
    scorer: Arc<Scorer>,
}

impl GeneScoreMap {
    /// The layer it reads (task 5.16).
    pub(crate) fn input_layer(&self) -> &str {
        &self.layer
    }

    /// `block` with its cells' scores as computed columns.
    ///
    /// # Errors
    /// `CP-E109` if the input layer is not in the block (never for a plan built by
    /// cytoplex); `CP-E117` if the block's features are not the statistics' (a cytoplex bug).
    pub(crate) fn apply(
        &self,
        mut block: PipelineBlock,
        store: &str,
    ) -> Result<PipelineBlock, CytoplexError> {
        let input = block
            .layers
            .get(&self.layer)
            .ok_or_else(|| CytoplexError::MissingMember {
                kind: "layer".to_owned(),
                name: self.layer.clone(),
                store: store.to_owned(),
                suggestions: Box::default(),
            })?;
        check_features("apply", self.n_features, input)?;
        let columns = match input.data() {
            CellValues::F32(values) => self.score(input, values),
            CellValues::U32(values) => self.score(input, values),
        };
        let internal = |error: PolarsError| CytoplexError::InvalidCellBlock {
            context: "gene scores".to_owned(),
            problem: error.to_string(),
        };
        // The one column more than there are scores is the phase.
        let phases = match (&columns[..], self.names.get(2)) {
            ([s, g2m], Some(name)) if matches!(self.scorer.as_ref(), Scorer::Genes(_)) => {
                Some(phase_column(name, &s.values, &g2m.values).map_err(internal)?)
            }
            _ => None,
        };
        let columns: Vec<Column> = self
            .names
            .iter()
            .zip(columns)
            .map(|(name, scores)| scores.into_column(name))
            .chain(phases)
            .collect();
        let rows = block.cells.len();
        let computed = std::mem::replace(&mut block.columns, DataFrame::empty_with_height(rows));
        // A column of a new name replaces one an earlier step computed.
        let replaced: Vec<&str> = computed
            .columns()
            .iter()
            .map(|column| column.name().as_str())
            .filter(|name| self.names.iter().any(|new| new == name))
            .collect();
        block.columns = computed
            .drop_many(replaced)
            .hstack(&columns)
            .map_err(internal)?;
        Ok(block)
    }

    fn score<T: KernelValue>(&self, input: &CellBlock, values: &[T]) -> Vec<Scores> {
        let rows = input
            .indptr()
            .windows(2)
            .map(|bounds| bounds[0] as usize..bounds[1] as usize)
            .map(|entries| {
                input.indices()[entries.clone()]
                    .iter()
                    .copied()
                    .zip(values[entries].iter().map(|value| value.to_f64()))
                    .filter(|(_, value)| *value != 0.0)
            });
        let n_rows = input.indptr().len().saturating_sub(1);
        match self.scorer.as_ref() {
            Scorer::Genes(lists) => lists
                .iter()
                .map(|list| {
                    let mut scores = Scores::new(n_rows);
                    for row in rows.clone() {
                        let (mut listed, mut reference) = (0.0, 0.0);
                        for (feature, value) in row {
                            match list.roles[feature as usize] {
                                Role::Unused => {}
                                Role::Listed => listed += value,
                                Role::Reference => reference += value,
                            }
                        }
                        scores.push(Some(listed / list.n_listed - reference / list.n_reference));
                    }
                    scores
                })
                .collect(),
            Scorer::Ulm {
                network,
                n_features,
            } => {
                let mut columns = vec![Scores::new(n_rows); network.totals.len()];
                let mut products = vec![0.0; network.totals.len()];
                for row in rows {
                    products.fill(0.0);
                    let (mut sum, mut squares) = (0.0, 0.0);
                    for (feature, value) in row {
                        sum += value;
                        squares += value * value;
                        for edge in network.targets(feature) {
                            products[network.sets[edge] as usize] += value * network.weights[edge];
                        }
                    }
                    for ((scores, product), totals) in
                        columns.iter_mut().zip(&products).zip(&network.totals)
                    {
                        scores.push(totals.as_ref().and_then(|weights| {
                            slope_t(*n_features, (sum, squares), *product, weights)
                        }));
                    }
                }
                columns
            }
            Scorer::Aucell {
                network,
                n_up,
                order,
                places,
            } => {
                let mut columns = vec![Scores::new(n_rows); network.totals.len()];
                let most: Vec<u64> = network
                    .totals
                    .iter()
                    .map(|totals| totals.map_or(0, |set| largest_area(set.n_targets, *n_up as u64)))
                    .collect();
                let mut areas = vec![0_u64; network.totals.len()];
                let mut stored = vec![false; self.n_features];
                let (mut top, mut entries) = (Vec::with_capacity(*n_up), Vec::new());
                for row in rows {
                    entries.clear();
                    entries.extend(row.map(|(feature, value)| (value, feature)));
                    top_features(&mut entries, *n_up, order, places, &mut stored, &mut top);
                    areas.fill(0);
                    for (rank, &feature) in (1_u64..).zip(&top) {
                        for edge in network.targets(feature) {
                            areas[network.sets[edge] as usize] += *n_up as u64 - rank;
                        }
                    }
                    for (set, scores) in columns.iter_mut().enumerate() {
                        let scored = !entries.is_empty() && network.totals[set].is_some();
                        scores.push(scored.then(|| areas[set] as f64 / most[set] as f64));
                    }
                }
                columns
            }
        }
    }
}

/// The phase of each cell from its S and G2/M scores, as scanpy's
/// `tl.score_genes_cell_cycle`; every block has the same categories.
fn phase_column(name: &str, s: &[f64], g2m: &[f64]) -> PolarsResult<Column> {
    let phases: Vec<&str> = s.iter().zip(g2m).map(|(&s, &g2m)| phase(s, g2m)).collect();
    let categories = FrozenCategories::new(CELL_CYCLE_PHASES)?;
    let series = Series::new(name.into(), phases);
    Ok(series
        .strict_cast(&DataType::from_frozen_categories(categories))?
        .into())
}

fn phase(s: f64, g2m: f64) -> &'static str {
    let [g1_phase, s_phase, g2m_phase] = CELL_CYCLE_PHASES;
    if s < 0.0 && g2m < 0.0 {
        g1_phase
    } else if g2m > s {
        g2m_phase
    } else {
        s_phase
    }
}

/// The t-value of the slope of a cell's values (their sum and sum of squares over
/// `n_features` features) on a set's weights, given the sum of their products; `None` where
/// the values or the weights do not vary. As decoupler, by the correlation, with its guard
/// against dividing by 0.
fn slope_t(
    n_features: f64,
    (sum, squares): (f64, f64),
    product: f64,
    weights: &SetWeights,
) -> Option<f64> {
    const GUARD: f64 = 2.2e-16;
    let spread = squares - sum * sum / n_features;
    let weight_spread = weights.squares - weights.sum * weights.sum / n_features;
    // Sums that cancel leave rounding errors, not a spread.
    if spread <= squares * 1e-13 || weight_spread <= weights.squares * 1e-13 {
        return None;
    }
    let covariance = product - sum * weights.sum / n_features;
    // A perfect fit can round past 1, where decoupler's t-value is NaN.
    let r = (covariance / (spread.sqrt() * weight_spread.sqrt())).clamp(-1.0, 1.0);
    let freedom = n_features - 2.0;
    let t = r * (freedom / ((1.0 - r + GUARD) * (1.0 + r + GUARD))).sqrt();
    t.is_finite().then_some(t)
}

/// The largest area `n_targets` targets can have below rank `n_up`: ranked first.
fn largest_area(n_targets: u64, n_up: u64) -> u64 {
    let counted = n_targets.min(n_up - 1);
    n_up * counted - counted * (counted + 1) / 2
}

/// The first `n_up` features of a cell by value, highest first and equal values by their
/// place in `order`, into `top`. `entries` are the cell's (value, feature) other than 0;
/// `stored` is all false before and after.
fn top_features(
    entries: &mut [(f64, u32)],
    n_up: usize,
    order: &[u32],
    places: &[u32],
    stored: &mut [bool],
    top: &mut Vec<u32>,
) {
    top.clear();
    let first = |left: &(f64, u32), right: &(f64, u32)| {
        right
            .0
            .total_cmp(&left.0)
            .then_with(|| places[left.1 as usize].cmp(&places[right.1 as usize]))
    };
    let highest = if entries.len() > n_up {
        entries.select_nth_unstable_by(n_up - 1, first);
        &mut entries[..n_up]
    } else {
        &mut *entries
    };
    highest.sort_unstable_by(first);
    let positive = highest.partition_point(|(value, _)| *value > 0.0);
    top.extend(highest[..positive].iter().map(|(_, feature)| *feature));
    if positive == n_up {
        return;
    }
    // Then the zeros in their order, then the values below 0.
    for (_, feature) in entries.iter() {
        stored[*feature as usize] = true;
    }
    let zeros = order.iter().filter(|feature| !stored[**feature as usize]);
    top.extend(zeros.take(n_up - positive));
    for (_, feature) in entries.iter() {
        stored[*feature as usize] = false;
    }
    if top.len() < n_up {
        let missing = n_up - top.len();
        entries.sort_unstable_by(first);
        top.extend(
            entries[positive..]
                .iter()
                .take(missing)
                .map(|(_, feature)| *feature),
        );
    }
}

/// A column of scores as it is filled.
#[derive(Debug, Clone)]
struct Scores {
    values: Vec<f64>,
    /// Set from the first null on.
    valid: Option<Vec<bool>>,
}

impl Scores {
    fn new(rows: usize) -> Self {
        Self {
            values: Vec::with_capacity(rows),
            valid: None,
        }
    }

    fn push(&mut self, score: Option<f64>) {
        if score.is_none() && self.valid.is_none() {
            self.valid = Some(vec![true; self.values.len()]);
        }
        self.values.push(score.unwrap_or(0.0));
        if let Some(valid) = &mut self.valid {
            valid.push(score.is_some());
        }
    }

    fn into_column(self, name: &str) -> Column {
        let series = match self.valid {
            None => Series::new(name.into(), self.values),
            Some(valid) => {
                let scores: Vec<Option<f64>> = self
                    .values
                    .into_iter()
                    .zip(valid)
                    .map(|(value, valid)| valid.then_some(value))
                    .collect();
                Series::new(name.into(), scores)
            }
        };
        series.into()
    }
}

fn refused(
    function: &str,
    parameter: &str,
    value: &str,
    problem: &str,
    accepted: &str,
) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: function.to_owned(),
        parameter: parameter.to_owned(),
        value: value.to_owned(),
        problem: problem.to_owned(),
        accepted: accepted.to_owned(),
    }
}

/// `CP-E117` for a block of other features than the `expected` ones.
fn check_features(pass: &str, expected: usize, layer: &CellBlock) -> Result<(), CytoplexError> {
    if layer.n_features() as usize == expected {
        return Ok(());
    }
    Err(CytoplexError::InvalidCellBlock {
        context: format!("gene scores {pass} pass"),
        problem: format!(
            "statistics of {expected} features, a block of {} features",
            layer.n_features()
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn top(values: &[f64], n_up: usize) -> Vec<u32> {
        // Equal values are ranked from the last feature to the first.
        let n = values.len() as u32;
        let order: Vec<u32> = (0..n).rev().collect();
        let places = order.clone();
        let mut entries: Vec<(f64, u32)> = values
            .iter()
            .copied()
            .zip(0..n)
            .filter(|(value, _)| *value != 0.0)
            .collect();
        let mut stored = vec![false; values.len()];
        let mut top = Vec::new();
        top_features(&mut entries, n_up, &order, &places, &mut stored, &mut top);
        assert!(stored.iter().all(|stored| !stored));
        top
    }

    #[test]
    fn zeros_are_ranked_between_the_signs() {
        let values = [0.0, 2.0, -1.0, 0.0, 2.0, 5.0, -3.0];
        let whole = [5, 4, 1, 3, 0, 2, 6];
        for n_up in 2..=values.len() {
            assert_eq!(top(&values, n_up), whole[..n_up], "n_up={n_up}");
        }
    }

    #[test]
    fn the_largest_area_is_of_targets_ranked_first() {
        for (n_targets, n_up) in [(1, 2), (3, 10), (9, 10), (10, 10), (50, 10)] {
            let expected: u64 = (1..=n_targets)
                .filter(|x| *x < n_up)
                .map(|x| n_up - x)
                .sum();
            assert_eq!(largest_area(n_targets, n_up), expected);
        }
    }

    #[test]
    fn the_phase_is_scanpys_on_ties_and_zeros() {
        for (s, g2m, expected) in [
            (0.0, 0.0, "S"),
            (0.5, 0.5, "S"),
            (-0.5, -0.1, "G1"),
            (-0.1, -0.1, "G1"),
            (-0.1, 0.0, "G2M"),
            (0.0, -0.1, "S"),
            (0.1, 0.2, "G2M"),
        ] {
            assert_eq!(phase(s, g2m), expected, "{s} {g2m}");
        }
    }

    #[test]
    fn constant_values_have_no_slope() {
        let weights = SetWeights {
            sum: 2.0,
            squares: 2.0,
            n_targets: 2,
        };
        // Four features of value 0.1: they do not vary.
        assert_eq!(slope_t(4.0, (0.4, 0.04), 0.2, &weights), None);
        assert_eq!(slope_t(4.0, (0.0, 0.0), 0.0, &weights), None);
        assert!(slope_t(4.0, (3.0, 5.0), 3.0, &weights).is_some());
        // Values that are the weights times a factor: large, never missing.
        for step in 1..200 {
            let value = f64::from(step) * 0.37;
            let sums = (2.0 * value, 2.0 * value * value);
            let score = slope_t(1000.0, sums, 2.0 * value, &weights);
            assert!(score.is_some_and(|score| score > 1e6), "{value}: {score:?}");
        }
    }
}
