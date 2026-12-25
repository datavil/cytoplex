//! Per-cell scores of gene sets (issue #37, plan 6.26): the parameters of `score_genes`
//! (scanpy's `tl.score_genes`) and of `score_gene_sets` (decoupler's `mt.ulm` and
//! `mt.aucell`), and the names they are given, found among the plan's features.
//!
//! Does: resolve each name to a feature ID once, when the plan is built (R6), by ID or by
//! symbol; leave out the names the plan has no feature for, as the references do; refuse a
//! symbol of several features, a pair given twice, a weight that is not finite and sets of
//! too few targets; and name the cell columns written: `Float64` scores, and the phase of
//! `score_genes_cell_cycle` (issue #83), which is `score_genes` with a second list. Both are cross-cell steps
//! (`CrossCellOp`): one pass over the layer finds the features' means, or which features no
//! cell has, before the cells are scored.
//! Does not: score cells (cytoplex-exec's `gene_scores.rs`).

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::sync::Arc;

use cytoplex_core::{Axis, ColumnDtype, ColumnSchema};
use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::cross_cell::CrossCellOp;
use crate::plan::Plan;
use crate::select_features::quoted;

/// How many names an error or an `explain` line lists.
const SHOWN_NAMES: usize = 5;

/// The parameters of `score_genes` (scanpy 1.12.5 `tl.score_genes`' names and defaults).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreGenes {
    /// The IDs of the genes scored, each once.
    pub gene_list: Arc<[String]>,
    /// The IDs of the genes the reference genes are drawn from; `None` for every feature
    /// that reaches the step.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gene_pool: Option<Arc<[String]>>,
    /// Whether genes of `gene_list` count when reference genes are drawn from a bin (they
    /// are taken out after the draw), as scanpy 1 does; else they are taken out before it.
    pub ctrl_as_ref: bool,
    /// Reference genes drawn from each bin.
    pub ctrl_size: u64,
    /// Bins of mean expression.
    pub n_bins: u64,
    /// The random seed of the draws (R7).
    pub seed: u64,
    /// The cell column written.
    pub into: String,
    /// The second list of `score_genes_cell_cycle`; `gene_list` is then that of S phase.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cell_cycle: Option<CellCycle>,
}

/// What `score_genes_cell_cycle` scores and writes beside the S phase score (issue #83).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CellCycle {
    /// The IDs of the G2/M phase genes, each once; scored as `gene_list` is, from the same
    /// seed.
    pub g2m_genes: Arc<[String]>,
    /// The cell column of their score.
    pub g2m_into: String,
    /// The cell column of the phase, one of [`CELL_CYCLE_PHASES`].
    pub phase_into: String,
}

/// The phases of `score_genes_cell_cycle`, in the order of the column's categories.
pub const CELL_CYCLE_PHASES: [&str; 3] = ["G1", "S", "G2M"];

impl ScoreGenes {
    /// scanpy's defaults for `gene_list`, seed 0, scanpy's column name.
    pub fn new(gene_list: impl Into<Arc<[String]>>) -> Self {
        Self {
            gene_list: gene_list.into(),
            gene_pool: None,
            ctrl_as_ref: true,
            ctrl_size: 50,
            n_bins: 25,
            seed: 0,
            into: "score".to_owned(),
            cell_cycle: None,
        }
    }

    /// The name of the method that takes these parameters.
    pub fn method(&self) -> &'static str {
        match self.cell_cycle {
            None => "score_genes",
            Some(_) => "score_genes_cell_cycle",
        }
    }

    /// Each list scored, with the name of its parameter.
    pub fn gene_lists(&self) -> Vec<(&'static str, &[String])> {
        match &self.cell_cycle {
            None => vec![("gene_list", &self.gene_list)],
            Some(cycle) => vec![
                ("s_genes", &self.gene_list),
                ("g2m_genes", &cycle.g2m_genes),
            ],
        }
    }

    /// The cell columns written: a score per list, then the phase.
    pub fn columns(&self) -> Vec<ColumnSchema> {
        let score = |name: &String| ColumnSchema::new(name.clone(), ColumnDtype::Float64);
        let mut columns = vec![score(&self.into)];
        if let Some(cycle) = &self.cell_cycle {
            columns.push(score(&cycle.g2m_into));
            let phases = ColumnDtype::Enum {
                n_categories: Some(CELL_CYCLE_PHASES.len() as u64),
                ordered: false,
            };
            columns.push(ColumnSchema::new(cycle.phase_into.clone(), phases));
        }
        columns
    }
}

impl fmt::Display for ScoreGenes {
    /// The arguments as `explain` prints them.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let columns: Vec<String> = self
            .columns()
            .iter()
            .map(|column| format!("{:?}", column.name))
            .collect();
        write!(formatter, "-> {}", columns.join(", "))?;
        for (parameter, genes) in self.gene_lists() {
            let genes = shown(genes.iter().map(String::as_str));
            write!(formatter, " {parameter}={genes}")?;
        }
        if let Some(pool) = &self.gene_pool {
            write!(formatter, " gene_pool=({} genes)", pool.len())?;
        }
        write!(
            formatter,
            " ctrl_as_ref={} ctrl_size={} n_bins={} seed={}",
            self.ctrl_as_ref, self.ctrl_size, self.n_bins, self.seed
        )
    }
}

/// How `score_gene_sets` scores a set.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case", tag = "name", deny_unknown_fields)]
pub enum GeneSetMethod {
    /// The t-value of the slope of a cell's values on the set's weights (0 for a feature
    /// that is no target): decoupler's `ulm`.
    Ulm,
    /// The area under the curve of the set's targets found along the cell's features,
    /// highest first: decoupler's `aucell`. Weights are not used.
    Aucell {
        /// The features from the top counted; `None` for 5% of them (at least 2).
        n_up: Option<u64>,
        /// The random seed of the order features of equal value are ranked in (R7).
        seed: u64,
    },
}

impl GeneSetMethod {
    /// Its name in the API.
    pub fn name(&self) -> &'static str {
        match self {
            Self::Ulm => "ulm",
            Self::Aucell { .. } => "aucell",
        }
    }
}

/// One gene set: its name and its targets with their weights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GeneSet {
    /// The set's name (a network's `source`).
    pub name: String,
    /// The IDs of its features, each once.
    pub targets: Vec<String>,
    /// A weight per target; `None` when each is 1.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub weights: Option<Vec<f64>>,
}

/// The parameters of `score_gene_sets`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ScoreGeneSets {
    /// The sets scored, by name.
    pub sets: Arc<[GeneSet]>,
    /// The method and its own arguments.
    pub method: GeneSetMethod,
    /// The least targets a set needs among the features some cell has (decoupler's `tmin`).
    pub min_targets: u64,
    /// The start of the columns' names: `into`, `_`, the set's name.
    pub into: String,
}

impl ScoreGeneSets {
    /// The cell columns written, one per set.
    pub fn columns(&self) -> Vec<ColumnSchema> {
        self.sets
            .iter()
            .map(|set| ColumnSchema::new(self.column_name(set), ColumnDtype::Float64))
            .collect()
    }

    /// The column of `set`.
    pub fn column_name(&self, set: &GeneSet) -> String {
        format!("{}_{}", self.into, set.name)
    }

    /// The targets of all sets, a target of two sets counted twice.
    pub fn n_edges(&self) -> usize {
        self.sets.iter().map(|set| set.targets.len()).sum()
    }
}

impl fmt::Display for ScoreGeneSets {
    /// The arguments as `explain` prints them.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "-> \"{}_*\" sets={} targets={} method={}",
            self.into,
            shown(self.sets.iter().map(|set| set.name.as_str())),
            self.n_edges(),
            self.method.name()
        )?;
        if let GeneSetMethod::Aucell { n_up, seed } = self.method {
            match n_up {
                Some(n_up) => write!(formatter, " n_up={n_up}")?,
                None => write!(formatter, " n_up=auto")?,
            }
            write!(formatter, " seed={seed}")?;
        }
        write!(formatter, " min_targets={}", self.min_targets)
    }
}

/// `['a', 'b', ... 3 more]`.
fn shown<'a>(names: impl ExactSizeIterator<Item = &'a str>) -> String {
    let len = names.len();
    let mut text = names
        .take(SHOWN_NAMES)
        .map(quoted)
        .collect::<Vec<_>>()
        .join(", ");
    if len > SHOWN_NAMES {
        text.push_str(&format!(", ... {} more", len - SHOWN_NAMES));
    }
    format!("[{text}]")
}

/// What a name given for a feature stands for in a plan.
enum Found<'a> {
    One(&'a str),
    None,
    Several,
}

/// A row of a network: a set, the name of a target, its weight.
pub type NetworkRow = (String, String, f64);

impl Plan {
    /// The IDs of the features `names` (IDs, or symbols with `by_symbol`), each once in the
    /// order given, and the names no feature of this plan has.
    ///
    /// # Errors
    /// `CP-E204` for a symbol of several features; `CP-E210` for symbols on a store without
    /// them.
    pub fn features_named(
        self: &Arc<Self>,
        method: &str,
        names: &[String],
        by_symbol: bool,
    ) -> Result<(Vec<String>, Vec<String>), CytoplexError> {
        self.check_symbols(method, names.first(), by_symbol)?;
        let (mut ids, mut missing) = (Vec::new(), Vec::new());
        let mut seen = HashSet::new();
        for name in names {
            match self.feature_named(name, by_symbol) {
                Found::One(id) => {
                    if seen.insert(id) {
                        ids.push(id.to_owned());
                    }
                }
                Found::None => missing.push(name.clone()),
                // The resolver's own error, which lists the features.
                Found::Several => {
                    let call = format!("{method}([..., {}, ...], by='symbol')", quoted(name));
                    self.resolver().feature_id_of_symbol(name, &call)?;
                }
            }
        }
        Ok((ids, missing))
    }

    /// The sets of a network's `rows`, by name, with the targets that are features of this
    /// plan; a set of fewer than `min_targets` of them is left out.
    ///
    /// # Errors
    /// `CP-E210` for symbols on a store without them; `CP-E215` for a target that names
    /// several features, a set that has a target twice, a weight that is not finite, or no
    /// set left.
    pub fn gene_sets(
        self: &Arc<Self>,
        method: &str,
        rows: &[NetworkRow],
        by_symbol: bool,
        min_targets: u64,
    ) -> Result<Vec<GeneSet>, CytoplexError> {
        let refuse = |value: &str, problem: &str, accepted: &str| {
            Err(Self::invalid_argument(
                method, "network", value, problem, accepted,
            ))
        };
        self.check_symbols(method, rows.first().map(|(_, target, _)| target), by_symbol)?;
        let unweighted = rows.iter().all(|(_, _, weight)| *weight == 1.0);
        let n_sets = rows
            .iter()
            .map(|(set, _, _)| set)
            .collect::<HashSet<_>>()
            .len();
        let mut sets: BTreeMap<String, Vec<(String, f64)>> = BTreeMap::new();
        let mut pairs = HashSet::with_capacity(rows.len());
        let mut several = Vec::new();
        for (set, target, weight) in rows {
            if !weight.is_finite() {
                return refuse(
                    &format!("{} -> {}", quoted(set), quoted(target)),
                    &format!("its weight is {weight}"),
                    "finite weights",
                );
            }
            match self.feature_named(target, by_symbol) {
                Found::None => {}
                Found::Several => {
                    if !several.contains(target) {
                        several.push(target.clone());
                    }
                }
                Found::One(id) => {
                    if !pairs.insert((set, id)) {
                        return refuse(
                            &format!("{} -> {}", quoted(set), quoted(target)),
                            "the set has this target more than once",
                            "each pair of source and target once (such as \
                             network.unique(['source', 'target']))",
                        );
                    }
                    sets.entry(set.clone())
                        .or_default()
                        .push((id.to_owned(), *weight));
                }
            }
        }
        if !several.is_empty() {
            let names = shown(several.iter().map(String::as_str));
            return refuse(
                &names,
                &format!("{} targets are symbols of several features", several.len()),
                "targets that name one feature: give the feature IDs with by='id', or leave \
                 these rows out",
            );
        }
        sets.retain(|_, targets| targets.len() as u64 >= min_targets);
        if sets.is_empty() {
            let hint = if by_symbol {
                "a network whose targets are symbols of the plan's features"
            } else {
                "a network whose targets are feature IDs of the plan (by='symbol' for symbols)"
            };
            return refuse(
                &format!("{n_sets} sets"),
                &format!(
                    "no set has {min_targets} or more targets (min_targets) among the plan's \
                     features"
                ),
                hint,
            );
        }
        Ok(sets
            .into_iter()
            .map(|(name, targets)| {
                let (targets, weights) = targets.into_iter().unzip();
                GeneSet {
                    name,
                    targets,
                    weights: (!unweighted).then_some(weights),
                }
            })
            .collect())
    }

    /// `CP-E210` if features are named by symbol and the store has none (`name`: one of the
    /// names, for the message).
    fn check_symbols(
        &self,
        method: &str,
        name: Option<&String>,
        by_symbol: bool,
    ) -> Result<(), CytoplexError> {
        match name {
            Some(name) if by_symbol && !self.state().feature_ids.has_symbols() => {
                let call = format!("{method}(..., by='symbol')");
                self.resolver()
                    .feature_id_of_symbol(name, &call)
                    .map(|_| ())
            }
            _ => Ok(()),
        }
    }

    /// The feature of this plan that `name` stands for; one removed upstream is none.
    fn feature_named<'a>(&'a self, name: &'a str, by_symbol: bool) -> Found<'a> {
        let state = self.state();
        let kept = |id: &str| state.removed_features.removed_by(id).is_none();
        if !by_symbol {
            return if state.feature_ids.contains(name) && kept(name) {
                Found::One(name)
            } else {
                Found::None
            };
        }
        let mut carriers = state.feature_ids.with_symbol(name);
        carriers.retain(|id| kept(id));
        match carriers.as_slice() {
            [] => Found::None,
            [id] => Found::One(id),
            _ => Found::Several,
        }
    }

    /// This plan with the score of `params.gene_list` in each cell as the cell column
    /// `params.into`: the mean of the genes in `layer` (or the layer of the chain) less the
    /// mean of reference genes of similar expression, as scanpy's `tl.score_genes`. A listed
    /// gene that an earlier filter on data drops is left out when the plan runs. With
    /// `params.cell_cycle`, scanpy's `tl.score_genes_cell_cycle`: a score per list and the
    /// phase they give.
    ///
    /// # Errors
    /// `CP-E109` and `CP-E211` for the layer as [`Plan::scale`]; `CP-E215` for no gene, a
    /// `gene_pool` without a listed gene, `ctrl_size` of 0, `n_bins` below 2, a seed of more
    /// than 32 bits or a column name that is given twice, breaks format.md §5.6 or is reserved; `CP-E216` if
    /// this plan ends in a sink.
    pub fn score_genes(
        self: &Arc<Self>,
        layer: Option<&str>,
        params: ScoreGenes,
    ) -> Result<Arc<Self>, CytoplexError> {
        let method = params.method();
        self.check_open(method)?;
        let layer = self.input_layer(method, layer)?;
        let refuse = |parameter: &str, value: &str, problem: &str, accepted: &str| {
            Err(Self::invalid_argument(
                method, parameter, value, problem, accepted,
            ))
        };
        let pool: Option<HashSet<&str>> = params
            .gene_pool
            .as_ref()
            .map(|pool| pool.iter().map(String::as_str).collect());
        for (parameter, genes) in params.gene_lists() {
            if genes.is_empty() {
                return refuse(
                    parameter,
                    "[]",
                    "none of the genes is a feature of the plan",
                    "at least one feature ID of the plan (by='symbol' for symbols)",
                );
            }
            if let Some(pool) = &pool
                && let Some(gene) = genes.iter().find(|gene| !pool.contains(gene.as_str()))
            {
                return refuse(
                    "gene_pool",
                    &format!("({} genes)", pool.len()),
                    &format!("{} of {parameter} is not in it", quoted(gene)),
                    &format!(
                        "a list that holds every gene of {parameter} (None for every feature)"
                    ),
                );
            }
        }
        if params.ctrl_size == 0 {
            return refuse("ctrl_size", "0", "it must be at least 1", "a positive int");
        }
        if params.n_bins < 2 {
            return refuse(
                "n_bins",
                &params.n_bins.to_string(),
                "it must be at least 2",
                "an int of at least 2",
            );
        }
        if u32::try_from(params.seed).is_err() {
            return refuse(
                "seed",
                &params.seed.to_string(),
                "numpy's RandomState, whose draws scanpy uses, takes 32 bits",
                "an int from 0 to 4294967295",
            );
        }
        let mut names = HashSet::new();
        for column in params.columns() {
            Self::check_column_name(method, "into", Axis::Cells, &column.name)?;
            if !names.insert(column.name.clone()) {
                return refuse(
                    "into",
                    &quoted(&column.name),
                    "two columns would have this name",
                    "a name of its own for each column",
                );
            }
        }
        self.cross_cell(CrossCellOp::ScoreGenes { layer, params })
    }

    /// This plan with the score of each of `params.sets` in each cell as a cell column
    /// ([`ScoreGeneSets::columns`]), from `layer` (or the layer of the chain). A set left
    /// with fewer than `params.min_targets` targets when the plan runs, because an earlier
    /// filter dropped features or no cell has them, is null in every cell; so is every set
    /// in a cell without values.
    ///
    /// # Errors
    /// `CP-E109` and `CP-E211` for the layer as [`Plan::scale`]; `CP-E215` for no set, two of
    /// one name, `min_targets` of 0, an `n_up` below 2 or column names that break format.md
    /// §5.6 or are reserved; `CP-E216` if this plan ends in a sink.
    pub fn score_gene_sets(
        self: &Arc<Self>,
        layer: Option<&str>,
        params: ScoreGeneSets,
    ) -> Result<Arc<Self>, CytoplexError> {
        const METHOD: &str = "score_gene_sets";
        self.check_open(METHOD)?;
        let layer = self.input_layer(METHOD, layer)?;
        let refuse = |parameter: &str, value: &str, problem: &str, accepted: &str| {
            Err(Self::invalid_argument(
                METHOD, parameter, value, problem, accepted,
            ))
        };
        let mut names = HashSet::new();
        for set in params.sets.iter() {
            let n_weights = set.weights.as_ref().map(Vec::len);
            let distinct: HashSet<&String> = set.targets.iter().collect();
            if !names.insert(&set.name)
                || distinct.len() != set.targets.len()
                || n_weights.is_some_and(|n_weights| n_weights != set.targets.len())
            {
                return refuse(
                    "network",
                    &quoted(&set.name),
                    "it is repeated, has a target twice or not one weight per target",
                    "sets of distinct names and targets, with a weight per target",
                );
            }
            Self::check_column_name(METHOD, "network", Axis::Cells, &params.column_name(set))?;
        }
        if params.sets.is_empty() {
            return refuse("network", "0 sets", "it has no set", "at least one set");
        }
        if params.min_targets == 0 {
            return refuse(
                "min_targets",
                "0",
                "it must be at least 1",
                "a positive int",
            );
        }
        if let GeneSetMethod::Aucell {
            n_up: Some(n_up), ..
        } = params.method
            && n_up < 2
        {
            return refuse(
                "n_up",
                &n_up.to_string(),
                "a curve needs at least 2 features",
                "an int of at least 2, or None for 5% of the features",
            );
        }
        self.cross_cell(CrossCellOp::ScoreGeneSets { layer, params })
    }
}
