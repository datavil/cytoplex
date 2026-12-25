//! Cell types from a pretrained classifier in the executor (issue #38, plan 6.27): the vote
//! pass and the apply pass of `annotate_cell_types`, CellTypist's `annotate`.
//!
//! Does: score the rows of each block as they stream by, in `f64` ([`Classifier`]): each
//! value of a feature the model has, less the model's mean, over its standard deviation, at
//! most 10, times the feature's coefficients, plus the intercepts. A row's scores start as
//! those of a cell without values, and each stored value adds its difference, so the layer
//! stays sparse. Label the cell by its best type, or by every type above a probability.
//! With clusters, one pass before counts the labels in each cluster ([`Votes`]) and the
//! cells get their cluster's first one ([`CellTypeMap`]).
//! Does not: hold more than the blocks in flight, the model and the votes; read a model file
//! (cytoplex-store's `celltypist.rs`) or find its genes in the plan (cytoplex-plan's
//! `annotate.rs`). Features an earlier filter on data dropped are left out here.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_plan::{AnnotateCellTypes, CellTypeScores, HETEROGENEOUS, UNASSIGNED};
use cytoplex_store::{CellBlock, CellValues};
use polars::prelude::{Column, DataFrame, DataType, FrozenCategories, NamedFrom, Series};

use crate::hvg_pass::{BatchColumn, row_labels};
use crate::kernels::KernelValue;
use crate::pipeline_block::PipelineBlock;

const METHOD: &str = "annotate_cell_types";

/// The largest standardized value (CellTypist's, and the one its models are trained with).
const LARGEST_STANDARDIZED: f64 = 10.0;

/// The largest value of a layer of `log1p` of counts normalized to 10,000 per cell, as
/// CellTypist checks it.
const LARGEST_VALUE: f64 = 9.22;

/// A feature the model does not have.
const NOT_IN_MODEL: u32 = u32::MAX;

/// A model over the features of a stream, ready to score rows.
#[derive(Debug)]
struct Classifier {
    layer: String,
    params: AnnotateCellTypes,
    /// Each feature's place among those used, or [`NOT_IN_MODEL`].
    places: Vec<u32>,
    /// The mean, the standard deviation and the standardized 0 of each feature used.
    scaling: Vec<(f64, f64, f64)>,
    /// The coefficients of each feature used, feature by feature.
    coefficients: Vec<f64>,
    /// The scores of a cell without values.
    of_zeros: Vec<f64>,
}

impl Classifier {
    /// The model of `params` over the features `ids`.
    ///
    /// # Errors
    /// `CP-E215` if none of the model's features is left.
    fn new(layer: &str, params: &AnnotateCellTypes, ids: &[String]) -> Result<Self, CytoplexError> {
        let model = &params.model;
        let positions: HashMap<&str, usize> = ids
            .iter()
            .enumerate()
            .map(|(position, id)| (id.as_str(), position))
            .collect();
        let width = model.features.len();
        let n_scores = model.intercepts.len();
        let mut places = vec![NOT_IN_MODEL; ids.len()];
        let mut scaling = Vec::with_capacity(width);
        let mut coefficients = Vec::with_capacity(width * n_scores);
        let mut of_zeros = model.intercepts.clone();
        for (at, id) in model.features.iter().enumerate() {
            // The first feature of its symbol that filters on data left.
            let others = model.same_symbol.get(id).into_iter().flatten();
            let mut left = std::iter::once(id)
                .chain(others)
                .filter_map(|id| positions.get(id.as_str()));
            let Some(&position) = left.next() else {
                continue;
            };
            places[position] = scaling.len() as u32;
            let (mean, scale) = (model.means[at], model.scales[at]);
            let zero = (-mean / scale).min(LARGEST_STANDARDIZED);
            scaling.push((mean, scale, zero));
            for (score, of_zeros) in of_zeros.iter_mut().enumerate() {
                let coefficient = model.coefficients[score * width + at];
                coefficients.push(coefficient);
                *of_zeros += zero * coefficient;
            }
        }
        if scaling.is_empty() {
            return Err(refused(
                "model",
                &format!("'{}'", model.name),
                "an earlier filter dropped every one of its genes",
                "a model whose genes reach the step",
            ));
        }
        Ok(Self {
            layer: layer.to_owned(),
            params: params.clone(),
            places,
            scaling,
            coefficients,
            of_zeros,
        })
    }

    /// Call `each` with every row's decision scores, one per cell type.
    ///
    /// # Errors
    /// `CP-E117` if the block's features are not the classifier's (a cytoplex bug); `CP-E215`
    /// for a value that no `log1p` of normalized counts has.
    fn score(&self, input: &CellBlock, each: impl FnMut(&[f64])) -> Result<(), CytoplexError> {
        if input.n_features() as usize != self.places.len() {
            return Err(CytoplexError::InvalidCellBlock {
                context: METHOD.to_owned(),
                problem: format!(
                    "a model over {} features, a block of {} features",
                    self.places.len(),
                    input.n_features()
                ),
            });
        }
        match input.data() {
            CellValues::F32(values) => self.score_values(input, values, each),
            CellValues::U32(values) => self.score_values(input, values, each),
        }
    }

    fn score_values<T: KernelValue>(
        &self,
        input: &CellBlock,
        values: &[T],
        mut each: impl FnMut(&[f64]),
    ) -> Result<(), CytoplexError> {
        let n_scores = self.of_zeros.len();
        let mut scores = self.of_zeros.clone();
        for bounds in input.indptr().windows(2) {
            let entries = bounds[0] as usize..bounds[1] as usize;
            scores.copy_from_slice(&self.of_zeros);
            for (&feature, value) in input.indices()[entries.clone()]
                .iter()
                .zip(&values[entries])
            {
                let value = value.to_f64();
                if !(0.0..=LARGEST_VALUE).contains(&value) {
                    return Err(refused(
                        "layer",
                        &format!("'{}'", self.layer),
                        &format!("it holds the value {value}"),
                        "a layer of log1p of counts normalized to 10,000 per cell, whose values \
                         are from 0 to 9.22, such as normalize_total(1e4).log1p()",
                    ));
                }
                let place = self.places[feature as usize];
                if place == NOT_IN_MODEL {
                    continue;
                }
                let place = place as usize;
                let (mean, scale, zero) = self.scaling[place];
                let added = ((value - mean) / scale).min(LARGEST_STANDARDIZED) - zero;
                let row = &self.coefficients[place * n_scores..][..n_scores];
                for (score, coefficient) in scores.iter_mut().zip(row) {
                    *score += added * coefficient;
                }
            }
            // A model of two types scores the second one.
            if let &[score] = scores.as_slice() {
                each(&[-score, score]);
            } else {
                each(&scores);
            }
        }
        Ok(())
    }

    /// The label of a cell of these decision scores.
    fn label(&self, scores: &[f64]) -> String {
        let types = &self.params.model.cell_types;
        let Some(least) = self.params.min_probability else {
            return types[best(scores)].clone();
        };
        let above: Vec<&str> = scores
            .iter()
            .zip(types)
            .filter(|(score, _)| probability(**score) > least)
            .map(|(_, name)| name.as_str())
            .collect();
        if above.is_empty() {
            UNASSIGNED.to_owned()
        } else {
            above.join("|")
        }
    }
}

/// The sigmoid of a decision score.
fn probability(score: f64) -> f64 {
    1.0 / (1.0 + (-score).exp())
}

/// The place of the highest score, the first of equal ones.
fn best(scores: &[f64]) -> usize {
    let mut best = 0;
    for (at, score) in scores.iter().enumerate() {
        if *score > scores[best] {
            best = at;
        }
    }
    best
}

/// The cells of each label in each cluster.
pub(crate) type VoteTable = BTreeMap<String, BTreeMap<String, u64>>;

/// Add the votes `right` to `left`.
pub(crate) fn combine_votes(left: &mut VoteTable, right: VoteTable) {
    for (cluster, labels) in right {
        let counts = left.entry(cluster).or_default();
        for (label, n_cells) in labels {
            *counts.entry(label).or_default() += n_cells;
        }
    }
}

/// The vote pass: the model and what it has counted.
#[derive(Debug, Clone)]
pub(crate) struct Votes {
    classifier: Arc<Classifier>,
    /// The column of the clusters; `None` for no vote (and no pass).
    clusters: Option<BatchColumn>,
    pub(crate) table: VoteTable,
}

impl Votes {
    /// No votes yet by the model of `params` on `layer`, whose features are `ids`.
    ///
    /// # Errors
    /// `CP-E215` if none of the model's features is among them.
    pub(crate) fn new(
        layer: &str,
        params: &AnnotateCellTypes,
        ids: &[String],
        clusters: Option<BatchColumn>,
    ) -> Result<Self, CytoplexError> {
        Ok(Self {
            classifier: Arc::new(Classifier::new(layer, params, ids)?),
            clusters,
            table: VoteTable::new(),
        })
    }

    /// Count the labels of the rows of `layer` (the input layer of `block`) into `leaf`.
    ///
    /// # Errors
    /// Those of [`Classifier::score`] and [`clusters_of`].
    pub(crate) fn fold(
        &self,
        leaf: &mut VoteTable,
        layer: &CellBlock,
        block: &PipelineBlock,
    ) -> Result<(), CytoplexError> {
        let Some(clusters) = &self.clusters else {
            return Ok(());
        };
        let mut clusters = clusters_of(clusters, block)?.into_iter();
        self.classifier.score(layer, |scores| {
            if let Some(cluster) = clusters.next() {
                let labels = leaf.entry(cluster).or_default();
                *labels.entry(self.classifier.label(scores)).or_default() += 1;
            }
        })
    }

    /// What the votes gave, and the operator that labels the cells.
    ///
    /// # Errors
    /// `CP-E215` if the cell types cannot be categories (a cytoplex bug).
    pub(crate) fn finish(self) -> Result<(CellTypeStatistics, CellTypeMap), CytoplexError> {
        let least = self.classifier.params.min_proportion;
        let clusters: Vec<ClusterVote> = self
            .table
            .into_iter()
            .map(|(cluster, labels)| {
                let n_cells: u64 = labels.values().sum();
                // The first of equal counts in the order of the names, as pandas' `idxmax`.
                let (label, most) =
                    labels
                        .into_iter()
                        .fold((String::new(), 0), |most, (label, n)| {
                            if n > most.1 { (label, n) } else { most }
                        });
                let proportion = most as f64 / n_cells as f64;
                ClusterVote {
                    cluster,
                    label: if proportion < least {
                        HETEROGENEOUS.to_owned()
                    } else {
                        label
                    },
                    proportion,
                }
            })
            .collect();
        let params = &self.classifier.params;
        let categories = |names: &[String]| match params.min_probability {
            Some(_) => Ok(DataType::String),
            None => FrozenCategories::new(names.iter().map(String::as_str))
                .map(DataType::from_frozen_categories)
                .map_err(|error| internal(&error.to_string())),
        };
        let map = CellTypeMap {
            names: params.columns().into_iter().map(|c| c.name).collect(),
            label_dtype: categories(&params.model.cell_types)?,
            voted_dtype: categories(&params.voted_categories())?,
            voted: self.clusters.map(|column| {
                let labels = clusters
                    .iter()
                    .map(|vote| (vote.cluster.clone(), vote.label.clone()));
                (column, Arc::new(labels.collect()))
            }),
            classifier: Arc::clone(&self.classifier),
        };
        let statistics = CellTypeStatistics {
            n_features: self.classifier.scaling.len() as u64,
            clusters,
        };
        Ok((statistics, map))
    }
}

/// The cluster of each row of `block`.
///
/// # Errors
/// `CP-E215` for a cell without a cluster; `CP-E113` if the column cannot be read as text.
fn clusters_of(
    clusters: &BatchColumn,
    block: &PipelineBlock,
) -> Result<Vec<String>, CytoplexError> {
    row_labels(METHOD, clusters, block, block.cells.len()).map_err(|error| match error {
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

/// What `annotate_cell_types` found besides the cells' columns.
#[derive(Debug, Clone, PartialEq)]
pub struct CellTypeStatistics {
    n_features: u64,
    clusters: Vec<ClusterVote>,
}

/// A cluster's vote.
#[derive(Debug, Clone, PartialEq)]
pub struct ClusterVote {
    /// The cluster.
    pub cluster: String,
    /// The label its cells get.
    pub label: String,
    /// The fraction of its cells that have the most frequent label.
    pub proportion: f64,
}

impl CellTypeStatistics {
    /// The features the scores are over.
    pub fn n_features(&self) -> u64 {
        self.n_features
    }

    /// The clusters' votes, by cluster name.
    pub fn clusters(&self) -> &[ClusterVote] {
        &self.clusters
    }
}

/// The apply pass: adds the columns of the cell types to each block.
#[derive(Debug, Clone)]
pub(crate) struct CellTypeMap {
    classifier: Arc<Classifier>,
    /// The column of the clusters, and each cluster's label.
    voted: Option<(BatchColumn, Arc<HashMap<String, String>>)>,
    names: Vec<String>,
    label_dtype: DataType,
    voted_dtype: DataType,
}

impl CellTypeMap {
    /// The layer it reads (task 5.16).
    pub(crate) fn input_layer(&self) -> &str {
        &self.classifier.layer
    }

    /// `block` with its cells' types as computed columns.
    ///
    /// # Errors
    /// `CP-E109` if the input layer is not in the block (never for a plan built by
    /// cytoplex); those of [`Classifier::score`] and [`clusters_of`].
    pub(crate) fn apply(
        &self,
        mut block: PipelineBlock,
        store: &str,
    ) -> Result<PipelineBlock, CytoplexError> {
        let layer = &self.classifier.layer;
        let input = block
            .layers
            .get(layer)
            .ok_or_else(|| CytoplexError::MissingMember {
                kind: "layer".to_owned(),
                name: layer.clone(),
                store: store.to_owned(),
                suggestions: Box::default(),
            })?;
        let rows = block.cells.len();
        let kind = self.classifier.params.scores;
        let n_types = self.classifier.params.model.cell_types.len();
        let mut labels = Vec::with_capacity(rows);
        let mut confidence = Vec::with_capacity(rows);
        let mut of_types = vec![Vec::new(); if kind.is_some() { n_types } else { 0 }];
        self.classifier.score(input, |scores| {
            labels.push(self.classifier.label(scores));
            confidence.push(probability(scores[best(scores)]));
            for (column, score) in of_types.iter_mut().zip(scores) {
                column.push(match kind {
                    Some(CellTypeScores::Decision) => *score,
                    _ => probability(*score),
                });
            }
        })?;
        let mut values = vec![text(labels, &self.label_dtype)?];
        if let Some((column, labels)) = &self.voted {
            let voted = clusters_of(column, &block)?
                .iter()
                .map(|cluster| labels.get(cluster).cloned())
                .collect::<Option<Vec<String>>>()
                .ok_or_else(|| internal("a cluster has no vote"))?;
            values.push(text(voted, &self.voted_dtype)?);
        }
        values.push(Series::new("".into(), confidence));
        values.extend(
            of_types
                .into_iter()
                .map(|scores| Series::new("".into(), scores)),
        );
        let mut computed =
            std::mem::replace(&mut block.columns, DataFrame::empty_with_height(rows));
        for (name, series) in self.names.iter().zip(values) {
            // A column of a new name replaces one an earlier step computed.
            computed
                .with_column(Column::from(series.with_name(name.as_str().into())))
                .map_err(|error| internal(&error.to_string()))?;
        }
        block.columns = computed;
        Ok(block)
    }
}

fn text(labels: Vec<String>, dtype: &DataType) -> Result<Series, CytoplexError> {
    Series::new("".into(), labels)
        .strict_cast(dtype)
        .map_err(|error| internal(&error.to_string()))
}

fn refused(parameter: &str, value: &str, problem: &str, accepted: &str) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: METHOD.to_owned(),
        parameter: parameter.to_owned(),
        value: value.to_owned(),
        problem: problem.to_owned(),
        accepted: accepted.to_owned(),
    }
}

fn internal(problem: &str) -> CytoplexError {
    refused(
        "plan",
        METHOD,
        &format!("the cell type columns: {problem}"),
        "a plan built by cytoplex",
    )
}
