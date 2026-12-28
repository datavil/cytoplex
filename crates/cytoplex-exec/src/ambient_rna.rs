//! Ambient RNA removal in the executor (issue #39, plan 6.25): the statistics passes and
//! the apply pass of `remove_ambient`, SoupX's method (Young and Behjati 2020) written as
//! sums over a stream.
//!
//! Does: with `a` the ambient profile as fractions, `n` a cell's total and `rho` the
//! contamination, find how much soup to take from every count:
//! 1. One pass sums each feature's counts, and the totals of the cells that have it, over
//!    each cluster.
//! 2. Without a given `rho`, estimate it as `autoEstCont`: rank marker features by tf-idf,
//!    keep those well seen in the soup, find by a Poisson test (one more pass) the clusters
//!    that do not express each, and take the highest point of the mean of the posteriors of
//!    `rho` that these pairs give.
//! 3. Share the soup of a cluster, `rho` times its counts, among its features by `a`, none
//!    getting more than its counts; then the soup of each feature among the cells by `n`,
//!    none more than its count. The second has as many limits as the layer has values, so
//!    it runs over the stream: cell `c` gives `min(count, share x n)`, and passes raise
//!    `share` from below until the soup is all given ([`cytoplex_plan::AMBIENT_PASSES`]).
//!
//! The apply pass writes `count - min(count, share x n)` as `float32`, leaving out zeros.
//! Every sum of a pass is of integers, exact in `f64`, so it does not depend on the order
//! of the blocks (R11).
//! Does not: hold the layer, or more than three values per feature and cluster in a leaf;
//! read empty droplets (the profile comes with the plan).

use std::collections::BTreeMap;
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::AmbientRna;
use cytoplex_store::{CellBlock, CellData, CellValues, ValueDtype};
use polars::prelude::{DataFrame, NamedFrom, Series};

use crate::cell_block_pool::CellBlockPool;
use crate::hvg_pass::{BatchColumn, row_labels};
use crate::kernels::KernelValue;
use crate::pearson::{is_count, not_counts};
use crate::pipeline_block::PipelineBlock;

const METHOD: &str = "remove_ambient";

/// The most clusters: each holds sums of every feature.
const MAX_CLUSTERS: usize = 100;

// SoupX's `autoEstCont` and `quickMarkers` defaults.
/// The least tf-idf of a marker.
const MIN_TFIDF: f64 = 1.0;
/// The quantile of the profile a marker is above.
const PROFILE_QUANTILE: f64 = 0.9;
/// The most markers used.
const MAX_MARKERS: usize = 100;
/// The false discovery rate of the markers.
const MARKER_FDR: f64 = 0.01;
/// The false discovery rate below which a cluster expresses a marker.
const EXPRESSED_FDR: f64 = 0.2;
/// The contaminations looked at, in thousandths, first and last.
const RHO_THOUSANDTHS: (u32, u32) = (10, 800);
/// The mode and the standard deviation of the prior of the contamination.
const PRIOR: (f64, f64) = (0.05, 0.1);
/// The estimate above which SoupX stops, and the one above which it warns.
const RHO_REFUSED: f64 = 0.5;
const RHO_HIGH: f64 = 0.3;
/// The number of markers or estimates below which SoupX warns.
const FEW: usize = 10;

/// The relative step below which a share is found.
const SHARE_PRECISION: f64 = 1e-14;
/// What is left of a count, relative to it, that is rounding.
const LEFT_PRECISION: f64 = 1e-9;

/// The sums of a pass over the cells of one cluster.
#[derive(Debug, Clone, PartialEq)]
struct ClusterSums {
    n_cells: u64,
    /// Every count.
    total: f64,
    /// Per feature: its counts (first pass), or those that are all soup (share passes).
    counts: Vec<f64>,
    /// Per feature: the totals of the cells it is stored in, or of those of them whose
    /// count is not all soup.
    weights: Vec<f64>,
    /// Per feature: the cells with a count. Empty in a share pass.
    detected: Vec<u32>,
}

impl ClusterSums {
    fn new(n_features: usize, first: bool) -> Self {
        Self {
            n_cells: 0,
            total: 0.0,
            counts: vec![0.0; n_features],
            weights: vec![0.0; n_features],
            detected: vec![0; if first { n_features } else { 0 }],
        }
    }

    fn combine(&mut self, right: &Self) {
        self.n_cells += right.n_cells;
        self.total += right.total;
        for (left, right) in self.counts.iter_mut().zip(&right.counts) {
            *left += right;
        }
        for (left, right) in self.weights.iter_mut().zip(&right.weights) {
            *left += right;
        }
        for (left, right) in self.detected.iter_mut().zip(&right.detected) {
            *left += right;
        }
    }
}

/// One leaf of a pass, or several combined.
#[derive(Debug, Clone, PartialEq, Default)]
pub(crate) struct AmbientPartial {
    clusters: BTreeMap<String, ClusterSums>,
    /// The first value that is not a count.
    non_count: Option<f64>,
    /// The test pass: per marker, the [`rank`] of every p-value that has one.
    ranks: Vec<Vec<u32>>,
    /// The test pass: per cluster, the lowest rank of each marker (`u32::MAX`: none).
    lowest: BTreeMap<String, Vec<u32>>,
}

impl AmbientPartial {
    /// `self` (the cells before) and `right` (the cells after) as one.
    pub(crate) fn combine(&mut self, right: Self) {
        for (label, sums) in right.clusters {
            match self.clusters.get_mut(&label) {
                Some(left) => left.combine(&sums),
                None => {
                    self.clusters.insert(label, sums);
                }
            }
        }
        self.non_count = self.non_count.or(right.non_count);
        if self.ranks.is_empty() {
            self.ranks = right.ranks;
        } else {
            for (left, mut right) in self.ranks.iter_mut().zip(right.ranks) {
                left.append(&mut right);
            }
        }
        for (label, ranks) in right.lowest {
            match self.lowest.get_mut(&label) {
                Some(left) => {
                    for (left, right) in left.iter_mut().zip(ranks) {
                        *left = right.min(*left);
                    }
                }
                None => {
                    self.lowest.insert(label, ranks);
                }
            }
        }
    }
}

/// A feature the contamination is estimated with.
#[derive(Debug, Clone)]
struct Marker {
    feature: usize,
    tfidf: f64,
}

/// How much soup every count gives.
#[derive(Debug, Clone, Default)]
struct Shares {
    /// Each cluster's place.
    clusters: BTreeMap<String, usize>,
    /// Per cluster, per feature: the share of a cell's total that is this feature's soup;
    /// infinite where every count is soup.
    shares: Vec<Vec<f64>>,
}

/// What `remove_ambient`'s passes have found so far.
#[derive(Debug, Clone)]
pub(crate) struct AmbientAccumulator {
    layer: String,
    into: String,
    params: AmbientRna,
    column: BatchColumn,
    n_features: usize,
    /// The profile's fraction of each feature that reaches the step.
    ambient: Vec<f64>,
    feature_ids: Vec<String>,
    /// The first pass.
    clusters: BTreeMap<String, ClusterSums>,
    n_cells: u64,
    markers: Vec<Marker>,
    /// Each feature's place among the markers.
    marker_of: Vec<Option<usize>>,
    n_estimates: usize,
    /// NaN until known (and for a plan without cells).
    contamination: f64,
    shares: Shares,
    /// Per cluster, per feature: the soup its cells share, while the share is not found.
    open: Vec<Vec<Option<f64>>>,
    n_open: usize,
}

impl AmbientAccumulator {
    pub(crate) fn new(
        layer: &str,
        into: &str,
        params: &AmbientRna,
        n_features: usize,
        column: BatchColumn,
    ) -> Self {
        Self {
            layer: layer.to_owned(),
            into: into.to_owned(),
            params: params.clone(),
            column,
            n_features,
            ambient: Vec::new(),
            feature_ids: Vec::new(),
            clusters: BTreeMap::new(),
            n_cells: 0,
            markers: Vec::new(),
            marker_of: Vec::new(),
            n_estimates: 0,
            contamination: f64::NAN,
            shares: Shares::default(),
            open: Vec::new(),
            n_open: 0,
        }
    }

    /// Take the profile's fractions of `ids`, the features that reach the step.
    ///
    /// # Errors
    /// `CP-E215` if none of them has a count in the profile.
    pub(crate) fn set_features(&mut self, ids: &[String]) -> Result<(), CytoplexError> {
        let profile: std::collections::HashMap<&str, f64> = (self.params.feature_ids.iter())
            .map(String::as_str)
            .zip(self.params.ambient_counts.iter().copied())
            .collect();
        let counts: Vec<f64> = ids
            .iter()
            .map(|id| profile.get(id.as_str()).copied().unwrap_or(0.0))
            .collect();
        let total: f64 = counts.iter().sum();
        if total <= 0.0 && !ids.is_empty() {
            return Err(refuse(
                "profile",
                &format!("({} features)", profile.len()),
                "no feature that reaches the step has a count in it".to_owned(),
                "the profile of the raw matrix, with the step before the features are filtered",
            ));
        }
        self.ambient = counts.iter().map(|count| count / total).collect();
        self.feature_ids = ids.to_vec();
        Ok(())
    }

    /// Whether pass `pass` has nothing to find.
    pub(crate) fn skips(&self, pass: u32) -> bool {
        match pass {
            0 => false,
            1 => self.markers.is_empty(),
            _ => self.n_open == 0,
        }
    }

    /// An empty leaf of pass `pass`.
    pub(crate) fn leaf(&self, pass: u32) -> AmbientPartial {
        AmbientPartial {
            ranks: vec![Vec::new(); if pass == 1 { self.markers.len() } else { 0 }],
            ..AmbientPartial::default()
        }
    }

    /// Add the rows of `layer` to `leaf`, a leaf of pass `pass`.
    ///
    /// # Errors
    /// `CP-E117` for a block of other features (a cytoplex bug); `CP-E215` for a cell
    /// without a cluster, or too many clusters.
    pub(crate) fn fold(
        &self,
        pass: u32,
        leaf: &mut AmbientPartial,
        layer: &CellBlock,
        block: &PipelineBlock,
    ) -> Result<(), CytoplexError> {
        check_features("statistics", self.n_features, layer)?;
        let labels = labels(&self.column, block, layer)?;
        match layer.data() {
            CellValues::F32(values) => self.fold_rows(pass, leaf, layer, values, &labels),
            CellValues::U32(values) => self.fold_rows(pass, leaf, layer, values, &labels),
        }
    }

    fn fold_rows<T: KernelValue>(
        &self,
        pass: u32,
        leaf: &mut AmbientPartial,
        layer: &CellBlock,
        values: &[T],
        labels: &[String],
    ) -> Result<(), CytoplexError> {
        for (row, label) in labels.iter().enumerate() {
            let entries = layer.indptr()[row] as usize..layer.indptr()[row + 1] as usize;
            let (indices, values) = (&layer.indices()[entries.clone()], &values[entries]);
            let total: f64 = values.iter().map(|value| value.to_f64()).sum();
            match pass {
                0 => self.add_counts(leaf, label, total, indices, values)?,
                1 => self.add_tests(leaf, label, total, indices, values),
                _ => self.add_shares(leaf, label, total, indices, values)?,
            }
        }
        Ok(())
    }

    fn add_counts<T: KernelValue>(
        &self,
        leaf: &mut AmbientPartial,
        label: &str,
        total: f64,
        indices: &[u32],
        values: &[T],
    ) -> Result<(), CytoplexError> {
        if !leaf.clusters.contains_key(label) {
            if leaf.clusters.len() == MAX_CLUSTERS {
                return Err(self.too_many_clusters());
            }
            leaf.clusters
                .insert(label.to_owned(), ClusterSums::new(self.n_features, true));
        }
        let Some(sums) = leaf.clusters.get_mut(label) else {
            unreachable!("the cluster was just added")
        };
        sums.n_cells += 1;
        sums.total += total;
        for (&feature, value) in indices.iter().zip(values) {
            let (feature, value) = (feature as usize, value.to_f64());
            if leaf.non_count.is_none() && !is_count(value) {
                leaf.non_count = Some(value);
            }
            sums.counts[feature] += value;
            sums.weights[feature] += total;
            sums.detected[feature] += u32::from(value > 0.0);
        }
        Ok(())
    }

    /// The Poisson tests of the markers in one cell: is the count more than the soup at the
    /// highest contamination gives? A count of 0 has a p-value of 1, which never counts.
    fn add_tests<T: KernelValue>(
        &self,
        leaf: &mut AmbientPartial,
        label: &str,
        total: f64,
        indices: &[u32],
        values: &[T],
    ) {
        let highest = f64::from(RHO_THOUSANDTHS.1) * 0.001;
        for (&feature, value) in indices.iter().zip(values) {
            let Some(marker) = self.marker_of[feature as usize] else {
                continue;
            };
            let expected = self.ambient[feature as usize] * total * highest;
            let p = poisson_at_least(value.to_f64(), expected);
            let Some(rank) = rank(p, self.n_cells) else {
                continue;
            };
            leaf.ranks[marker].push(rank);
            if !leaf.lowest.contains_key(label) {
                let none = vec![u32::MAX; self.markers.len()];
                leaf.lowest.insert(label.to_owned(), none);
            }
            if let Some(lowest) = leaf.lowest.get_mut(label) {
                lowest[marker] = lowest[marker].min(rank);
            }
        }
    }

    fn add_shares<T: KernelValue>(
        &self,
        leaf: &mut AmbientPartial,
        label: &str,
        total: f64,
        indices: &[u32],
        values: &[T],
    ) -> Result<(), CytoplexError> {
        let cluster = self.shares.place(label)?;
        let (open, shares) = (&self.open[cluster], &self.shares.shares[cluster]);
        if !leaf.clusters.contains_key(label) {
            leaf.clusters
                .insert(label.to_owned(), ClusterSums::new(self.n_features, false));
        }
        let Some(sums) = leaf.clusters.get_mut(label) else {
            unreachable!("the cluster was just added")
        };
        for (&feature, value) in indices.iter().zip(values) {
            let feature = feature as usize;
            if open[feature].is_none() {
                continue;
            }
            let value = value.to_f64();
            if shares[feature] * total >= value {
                sums.counts[feature] += value;
            } else {
                sums.weights[feature] += total;
            }
        }
        Ok(())
    }

    /// End pass `pass`.
    ///
    /// # Errors
    /// `CP-E215` for a layer that does not hold counts, too many clusters, or a
    /// contamination that cannot be estimated.
    pub(crate) fn end_pass(
        &mut self,
        pass: u32,
        reduced: Option<AmbientPartial>,
    ) -> Result<(), CytoplexError> {
        let reduced = reduced.unwrap_or_default();
        match pass {
            0 => {
                if let Some(value) = reduced.non_count {
                    let what = "the estimate of ambient RNA";
                    return Err(not_counts(METHOD, what, &self.layer, value));
                }
                if reduced.clusters.len() > MAX_CLUSTERS {
                    return Err(self.too_many_clusters());
                }
                self.clusters = reduced.clusters;
                self.n_cells = self.clusters.values().map(|sums| sums.n_cells).sum();
                match self.params.contamination {
                    _ if self.n_cells == 0 => {}
                    Some(contamination) => self.set_contamination(contamination),
                    None => self.find_markers()?,
                }
                Ok(())
            }
            1 => {
                let contamination = self.estimate(reduced)?;
                self.set_contamination(contamination);
                Ok(())
            }
            _ => {
                self.raise_shares(&reduced);
                Ok(())
            }
        }
    }

    /// `quickMarkers`, then the markers well seen in the soup.
    fn find_markers(&mut self) -> Result<(), CytoplexError> {
        let n_cells = self.n_cells as f64;
        let detected: Vec<f64> = (0..self.n_features)
            .map(|feature| {
                let cells = self
                    .clusters
                    .values()
                    .map(|sums| f64::from(sums.detected[feature]));
                cells.sum()
            })
            .collect();
        let mut best = vec![f64::NEG_INFINITY; self.n_features];
        for sums in self.clusters.values() {
            let size = sums.n_cells as f64;
            let p_values: Vec<f64> = sums
                .detected
                .iter()
                .zip(&detected)
                .map(|(&here, &all)| hypergeometric_at_least(f64::from(here), all, n_cells, size))
                .collect();
            let mut sorted: Vec<f64> = (p_values.iter().copied())
                .filter(|p| *p < MARKER_FDR)
                .collect();
            sorted.sort_unstable_by(f64::total_cmp);
            let n_tests = self.n_features as f64;
            let Some(last) = (sorted.iter().enumerate())
                .rposition(|(index, p)| p * n_tests / ((index + 1) as f64) < MARKER_FDR)
            else {
                continue;
            };
            for (feature, p) in p_values.iter().enumerate() {
                if *p <= sorted[last] {
                    let frequency = f64::from(sums.detected[feature]) / size;
                    let tfidf = frequency * (n_cells / detected[feature]).ln();
                    best[feature] = best[feature].max(tfidf);
                }
            }
        }
        let least = quantile(&self.ambient, PROFILE_QUANTILE);
        let mut markers: Vec<Marker> = best
            .iter()
            .enumerate()
            .filter(|&(feature, tfidf)| *tfidf > MIN_TFIDF && self.ambient[feature] > least)
            .map(|(feature, &tfidf)| Marker { feature, tfidf })
            .collect();
        markers.sort_by(|left, right| {
            let by_id = || self.feature_ids[left.feature].cmp(&self.feature_ids[right.feature]);
            right.tfidf.total_cmp(&left.tfidf).then_with(by_id)
        });
        markers.truncate(MAX_MARKERS);
        if markers.is_empty() {
            return Err(cannot_estimate(
                "no marker feature of a cluster is among the features most seen in the profile",
            ));
        }
        self.marker_of = vec![None; self.n_features];
        for (place, marker) in markers.iter().enumerate() {
            self.marker_of[marker.feature] = Some(place);
        }
        self.markers = markers;
        Ok(())
    }

    /// `autoEstCont`'s estimate from the tests of the markers.
    fn estimate(&mut self, tests: AmbientPartial) -> Result<f64, CytoplexError> {
        let (mode, sd) = PRIOR;
        let ratio = (sd / mode) * (sd / mode);
        // SoupX's own formula of the shape, `v2^-2 / 2 (1 + sqrt(1 + 4 v2))` (deviations.md).
        let shape = 1.0 + 1.0 / (ratio * ratio) / 2.0 * (1.0 + (1.0 + 4.0 * ratio).sqrt());
        let scale = mode / (shape - 1.0);
        // The posterior of each marker and cluster that does not express it: a Gamma of
        // this shape and rate.
        let mut posteriors = Vec::new();
        for (place, (marker, mut ranks)) in self.markers.iter().zip(tests.ranks).enumerate() {
            ranks.sort_unstable();
            // Benjamini-Hochberg: the last p-value whose rank is at most its place.
            let rejected = (ranks.iter().enumerate())
                .rposition(|(index, &rank)| rank as usize <= index + 1)
                .map_or(0, |index| index + 1);
            for (label, sums) in &self.clusters {
                let lowest = tests
                    .lowest
                    .get(label)
                    .map_or(u32::MAX, |ranks| ranks[place]);
                if lowest as usize <= rejected {
                    continue;
                }
                let expected = self.ambient[marker.feature] * sums.total;
                let shape = shape + sums.counts[marker.feature];
                posteriors.push((shape, 1.0 / scale + expected));
            }
        }
        self.n_estimates = posteriors.len();
        if posteriors.is_empty() {
            return Err(cannot_estimate(
                "every cluster expresses every marker feature",
            ));
        }
        let constants: Vec<f64> = posteriors
            .iter()
            .map(|&(shape, rate)| shape * rate.ln() - libm::lgamma(shape))
            .collect();
        let mut best = (f64::NEG_INFINITY, f64::NAN);
        for thousandth in RHO_THOUSANDTHS.0..=RHO_THOUSANDTHS.1 {
            let rho = f64::from(thousandth) * 0.001;
            let density: f64 = posteriors
                .iter()
                .zip(&constants)
                .map(|(&(shape, rate), constant)| {
                    (constant + (shape - 1.0) * rho.ln() - rate * rho).exp()
                })
                .sum();
            if density > best.0 {
                best = (density, rho);
            }
        }
        if best.0 <= 0.0 {
            return Err(cannot_estimate("no contamination from 0.01 to 0.8 fits"));
        }
        if best.1 > RHO_REFUSED {
            return Err(cannot_estimate(&format!(
                "the estimate is {:.3}: more than half of the counts would be ambient",
                best.1
            )));
        }
        Ok(best.1)
    }

    /// Take `contamination`: find each cluster's soup per feature, and the first shares.
    fn set_contamination(&mut self, contamination: f64) {
        self.contamination = contamination;
        for (place, (label, sums)) in self.clusters.iter().enumerate() {
            let soup = share_out(contamination * sums.total, &sums.counts, &self.ambient);
            let mut shares = vec![0.0; self.n_features];
            let mut open = vec![None; self.n_features];
            for (feature, &soup) in soup.iter().enumerate() {
                if sums.counts[feature] <= 0.0 || soup <= 0.0 {
                    continue;
                }
                if soup >= sums.counts[feature] {
                    shares[feature] = f64::INFINITY;
                } else {
                    // Without limits; a limit only raises it.
                    shares[feature] = soup / sums.weights[feature];
                    open[feature] = Some(soup);
                    self.n_open += 1;
                }
            }
            self.shares.clusters.insert(label.clone(), place);
            self.shares.shares.push(shares);
            self.open.push(open);
        }
        // Their sums are not needed any more.
        self.clusters = BTreeMap::new();
    }

    /// Raise every share that is not found to give the soup the limited cells leave.
    fn raise_shares(&mut self, sums: &AmbientPartial) {
        for (label, &cluster) in &self.shares.clusters {
            let Some(sums) = sums.clusters.get(label) else {
                continue;
            };
            let shares = &mut self.shares.shares[cluster];
            for (feature, open) in self.open[cluster].iter_mut().enumerate() {
                let Some(soup) = *open else { continue };
                let raised = (soup - sums.counts[feature]) / sums.weights[feature];
                if raised.is_finite() && raised > shares[feature] * (1.0 + SHARE_PRECISION) {
                    shares[feature] = raised;
                } else {
                    *open = None;
                    self.n_open -= 1;
                }
            }
        }
    }

    /// What the passes found, what the run warns about and the apply pass.
    pub(crate) fn finish(self) -> (AmbientStatistics, Vec<String>, AmbientMap) {
        let estimated = self.params.contamination.is_none() && self.n_cells > 0;
        let mut warnings = Vec::new();
        if estimated && self.contamination > RHO_HIGH {
            warnings.push(format!(
                "{METHOD} estimates a contamination of {:.3}, which is very high: check the \
                 clusters and the profile, or pass contamination=",
                self.contamination
            ));
        }
        if estimated && self.markers.len().min(self.n_estimates) < FEW {
            warnings.push(format!(
                "{METHOD} estimates a contamination of {:.3} from only {} marker features and {} \
                 pairs of a marker and a cluster without it: check the clusters, or pass \
                 contamination=",
                self.contamination,
                self.markers.len(),
                self.n_estimates
            ));
        }
        let statistics = AmbientStatistics {
            contamination: self.contamination,
            n_markers: self.markers.len(),
            n_estimates: self.n_estimates,
        };
        let map = AmbientMap {
            layer: self.layer,
            into: self.into,
            column: self.column,
            contamination: self.contamination,
            contamination_into: self.params.contamination_into,
            n_features: self.n_features,
            shares: Arc::new(self.shares),
        };
        (statistics, warnings, map)
    }

    fn too_many_clusters(&self) -> CytoplexError {
        refuse(
            "clusters",
            &format!("'{}'", self.column.name),
            format!("it has more than {MAX_CLUSTERS} different values"),
            "a cell column of cluster labels, such as the one leiden writes",
        )
    }
}

impl Shares {
    fn place(&self, label: &str) -> Result<usize, CytoplexError> {
        self.clusters.get(label).copied().ok_or_else(|| {
            refuse(
                "clusters",
                &format!("'{label}'"),
                "the first pass did not see this cluster".to_owned(),
                "a plan built by cytoplex",
            )
        })
    }
}

/// What `remove_ambient`'s statistics passes found.
#[derive(Debug, Clone, PartialEq)]
pub struct AmbientStatistics {
    contamination: f64,
    n_markers: usize,
    n_estimates: usize,
}

impl AmbientStatistics {
    /// The fraction of the counts taken as ambient (NaN without cells).
    pub fn contamination(&self) -> f64 {
        self.contamination
    }

    /// The marker features it was estimated with (0 for a given one).
    pub fn n_markers(&self) -> usize {
        self.n_markers
    }

    /// The pairs of a marker and a cluster that does not express it.
    pub fn n_estimates(&self) -> usize {
        self.n_estimates
    }
}

/// The apply pass: writes the corrected layer and the contamination column.
#[derive(Debug, Clone)]
pub(crate) struct AmbientMap {
    layer: String,
    into: String,
    column: BatchColumn,
    contamination: f64,
    contamination_into: String,
    n_features: usize,
    shares: Arc<Shares>,
}

impl AmbientMap {
    /// The layer it reads (task 5.16).
    pub(crate) fn input_layer(&self) -> &str {
        &self.layer
    }

    /// Write the corrected counts and the contamination into `block`.
    ///
    /// # Errors
    /// `CP-E109` if the input layer is not in the block, `CP-E117` for other features and
    /// `CP-E215` for a cluster the passes did not see (cytoplex bugs).
    pub(crate) fn apply(
        &self,
        mut block: PipelineBlock,
        pool: &CellBlockPool,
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
        let clusters = labels(&self.column, &block, input)?
            .iter()
            .map(|label| self.shares.place(label))
            .collect::<Result<Vec<_>, _>>()?;
        let output = match input.data() {
            CellValues::F32(values) => self.corrected(input, values, &clusters, pool)?,
            CellValues::U32(values) => self.corrected(input, values, &clusters, pool)?,
        };
        if let Some(replaced) = block.layers.insert(self.into.clone(), output) {
            pool.recycle(replaced);
        }
        let rows = block.cells.len();
        let mut computed =
            std::mem::replace(&mut block.columns, DataFrame::empty_with_height(rows));
        let fractions = vec![self.contamination; rows];
        computed
            .with_column(Series::new(self.contamination_into.as_str().into(), fractions).into())
            .map_err(|error| {
                refuse(
                    "contamination_into",
                    &format!("'{}'", self.contamination_into),
                    error.to_string(),
                    "a plan built by cytoplex",
                )
            })?;
        block.columns = computed;
        Ok(block)
    }

    fn corrected<T: KernelValue>(
        &self,
        input: &CellBlock,
        values: &[T],
        clusters: &[usize],
        pool: &CellBlockPool,
    ) -> Result<CellBlock, CytoplexError> {
        let mut parts = pool.take(ValueDtype::F32);
        let CellData::F32(data) = &mut parts.data else {
            unreachable!("the pool gives the dtype asked for")
        };
        let (indptr, indices) = (&mut parts.indptr, &mut parts.indices);
        indptr.push(0);
        indices.reserve(values.len());
        data.reserve(values.len());
        for (row, &cluster) in clusters.iter().enumerate() {
            let shares = &self.shares.shares[cluster];
            let entries = input.indptr()[row] as usize..input.indptr()[row + 1] as usize;
            let values = &values[entries.clone()];
            let total: f64 = values.iter().map(|value| value.to_f64()).sum();
            for (&feature, value) in input.indices()[entries].iter().zip(values) {
                let value = value.to_f64();
                let left = value - shares[feature as usize] * total;
                if left > value * LEFT_PRECISION {
                    indices.push(feature);
                    data.push(left as f32);
                }
            }
            indptr.push(indices.len() as u64);
        }
        CellBlock::from_parts(parts, input.n_features())
    }
}

/// The cluster of every row of `layer`.
///
/// # Errors
/// `CP-E215` for a cell without one; those of [`row_labels`].
fn labels(
    column: &BatchColumn,
    block: &PipelineBlock,
    layer: &CellBlock,
) -> Result<Vec<String>, CytoplexError> {
    let rows = layer.indptr().len().saturating_sub(1);
    row_labels(METHOD, column, block, rows).map_err(|error| match error {
        CytoplexError::InvalidArgument {
            function,
            value,
            problem,
            accepted,
            ..
        } => CytoplexError::InvalidArgument {
            function,
            parameter: "clusters".to_owned(),
            value,
            problem: problem.replace("has no batch", "has no cluster"),
            accepted,
        },
        other => other,
    })
}

/// `target` shared out in proportion to `weights`, none getting more than its limit: the
/// limits themselves when they do not add up to `target`.
fn share_out(target: f64, limits: &[f64], weights: &[f64]) -> Vec<f64> {
    let mut limited: Vec<bool> = limits
        .iter()
        .zip(weights)
        .map(|(&limit, &weight)| limit <= 0.0 || weight <= 0.0)
        .collect();
    let mut given = vec![0.0; limits.len()];
    loop {
        let (mut left, mut weight) = (target, 0.0);
        for (index, &limited) in limited.iter().enumerate() {
            if limited {
                left -= given[index];
            } else {
                weight += weights[index];
            }
        }
        let share = left / weight;
        let mut again = false;
        for index in 0..limits.len() {
            if limited[index] {
                continue;
            }
            given[index] = share * weights[index];
            if given[index] >= limits[index] {
                given[index] = limits[index];
                limited[index] = true;
                again = true;
            }
        }
        if !again {
            return given;
        }
    }
}

/// The place `i` from which on `p`, the `i`-th smallest of `n` p-values, passes
/// Benjamini-Hochberg at [`EXPRESSED_FDR`]: the least `i` with `p n / i` below it. `None`
/// if no place among the `n` does.
fn rank(p: f64, n: u64) -> Option<u32> {
    let rank = (p * n as f64 / EXPRESSED_FDR).floor() + 1.0;
    // `u32::MAX` stands for no rank.
    (rank <= n as f64 && rank < f64::from(u32::MAX)).then_some(rank as u32)
}

/// `P(X >= count)` of a Poisson variable of mean `mean`.
fn poisson_at_least(count: f64, mean: f64) -> f64 {
    if count <= 0.0 {
        return 1.0;
    }
    if mean <= 0.0 {
        return 0.0;
    }
    let term = |k: f64| (k * mean.ln() - mean - libm::lgamma(k + 1.0)).exp();
    if count > mean {
        let (mut k, mut last) = (count, term(count));
        let mut sum = last;
        while last > sum * f64::EPSILON {
            k += 1.0;
            last *= mean / k;
            sum += last;
        }
        sum.min(1.0)
    } else {
        let mut k = count - 1.0;
        let mut last = term(k);
        let mut sum = last;
        while k > 0.0 && last > sum * f64::EPSILON {
            last *= k / mean;
            k -= 1.0;
            sum += last;
        }
        (1.0 - sum).max(0.0)
    }
}

/// `P(X >= found)` when `drawn` of `all` cells are drawn, `marked` of them with the feature;
/// 1 for no more than expected, where it is far above any threshold.
pub(crate) fn hypergeometric_at_least(found: f64, marked: f64, all: f64, drawn: f64) -> f64 {
    if found <= 0.0 || found * all <= marked * drawn {
        return 1.0;
    }
    let ln_choose =
        |n: f64, k: f64| libm::lgamma(n + 1.0) - libm::lgamma(k + 1.0) - libm::lgamma(n - k + 1.0);
    let mut last = (ln_choose(marked, found) + ln_choose(all - marked, drawn - found)
        - ln_choose(all, drawn))
    .exp();
    let (mut sum, mut k) = (last, found);
    while k < marked.min(drawn) && last > sum * f64::EPSILON {
        last *= (marked - k) * (drawn - k) / ((k + 1.0) * (all - marked - drawn + k + 1.0));
        k += 1.0;
        sum += last;
    }
    sum.min(1.0)
}

/// The quantile `q` of `values`, linear between two of them (R's type 7); NaN for none.
fn quantile(values: &[f64], q: f64) -> f64 {
    let mut sorted = values.to_vec();
    sorted.sort_unstable_by(f64::total_cmp);
    let Some(last) = sorted.len().checked_sub(1) else {
        return f64::NAN;
    };
    let place = last as f64 * q;
    let below = place.floor() as usize;
    let above = (below + 1).min(last);
    sorted[below] + (sorted[above] - sorted[below]) * place.fract()
}

fn refuse(parameter: &str, value: &str, problem: String, accepted: &str) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: METHOD.to_owned(),
        parameter: parameter.to_owned(),
        value: value.to_owned(),
        problem,
        accepted: accepted.to_owned(),
    }
}

/// The refusal of `contamination=None` where the data gives no estimate.
fn cannot_estimate(problem: &str) -> CytoplexError {
    refuse(
        "contamination",
        "None",
        format!("it cannot be estimated: {problem}"),
        "a float from 0 to 1, such as 0.1, or clusters of different cell types and the \
         profile of the same sample",
    )
}

/// `CP-E117` for a block of other features than the `expected` ones.
fn check_features(pass: &str, expected: usize, layer: &CellBlock) -> Result<(), CytoplexError> {
    if layer.n_features() as usize == expected {
        return Ok(());
    }
    Err(CytoplexError::InvalidCellBlock {
        context: format!("{METHOD} {pass} pass"),
        problem: format!(
            "statistics of {expected} features, a block of {} features",
            layer.n_features()
        ),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(left: f64, right: f64) {
        assert!(
            (left - right).abs() <= 1e-12 * right.abs(),
            "{left} {right}"
        );
    }

    #[test]
    fn tails_are_scipys() {
        // scipy.stats.poisson.sf(k - 1, mu) and hypergeom.sf(x - 1, N, m, n).
        close(poisson_at_least(3.0, 0.5), 0.014_387_677_966_970_687);
        close(poisson_at_least(2.0, 4.0), 0.908_421_805_556_329_1);
        assert_eq!(poisson_at_least(0.0, 4.0), 1.0);
        assert_eq!(poisson_at_least(1.0, 0.0), 0.0);
        // C(4,3) C(6,1) / C(10,4) + 1 / C(10,4) = 25 / 210.
        close(hypergeometric_at_least(3.0, 4.0, 10.0, 4.0), 25.0 / 210.0);
        assert_eq!(hypergeometric_at_least(1.0, 5.0, 10.0, 4.0), 1.0);
    }

    #[test]
    fn soup_is_shared_within_the_limits() {
        assert_eq!(share_out(3.0, &[10.0, 10.0], &[1.0, 2.0]), [1.0, 2.0]);
        // The first is full at 0.5; the rest goes to the others by weight.
        assert_eq!(
            share_out(3.5, &[0.5, 10.0, 0.0, 9.0], &[1.0, 2.0, 5.0, 1.0]),
            [0.5, 2.0, 0.0, 1.0]
        );
        // Less room than soup: every limit is reached, and a weight of 0 gets none.
        assert_eq!(
            share_out(9.0, &[1.0, 2.0, 3.0], &[1.0, 1.0, 0.0]),
            [1.0, 2.0, 0.0]
        );
    }

    #[test]
    fn ranks_are_benjamini_hochbergs_places() {
        // 10 p-values: 0.02 passes at 0.2 from the 2nd place on (0.02 * 10 / 1 = 0.2).
        assert_eq!(rank(0.0, 10), Some(1));
        assert_eq!(rank(0.019, 10), Some(1));
        assert_eq!(rank(0.021, 10), Some(2));
        assert_eq!(rank(0.5, 10), None);
        assert_eq!(quantile(&[4.0, 1.0, 2.0, 3.0], 0.5), 2.5);
    }
}
