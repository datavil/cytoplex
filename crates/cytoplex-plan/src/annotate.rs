//! Cell types from a pretrained classifier (issue #38, plan 6.27): the parameters of
//! `annotate_cell_types`, CellTypist's `annotate`.
//!
//! Does: hold a linear model's numbers for the features of this plan, found once when the
//! plan is built (R6), by ID or by symbol; leave out the model's other genes, as CellTypist
//! does; check the arguments; and name the cell columns written. A cross-cell step
//! (`CrossCellOp`): with `clusters`, one pass over the layer counts the votes before the
//! cells are labelled; without, no pass is needed.
//! Does not: read a model file (cytoplex-store's `celltypist.rs`) or score cells
//! (cytoplex-exec's `annotate.rs`).

use std::collections::{BTreeMap, HashSet};
use std::fmt;
use std::sync::Arc;

use cytoplex_core::{Axis, CellExpr, ColumnDtype, ColumnSchema, ExprNode, Source};
use cytoplex_error::CytoplexError;
use serde::{Deserialize, Serialize};

use crate::cross_cell::CrossCellOp;
use crate::plan::Plan;
use crate::select_features::quoted;

const METHOD: &str = "annotate_cell_types";

/// The label of a cluster whose first cell type has too few of its cells.
pub const HETEROGENEOUS: &str = "Heterogeneous";

/// The label of a cell no type of which passes `min_probability`.
pub const UNASSIGNED: &str = "Unassigned";

/// A linear classifier of cell types, over features of a plan. A cell's score of a type is
/// the type's intercept plus the sum over the features of its coefficient times the cell's
/// value less `means`, over `scales`, at most 10.
#[derive(Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CellTypeModel {
    /// The model file's name, for messages and `explain`.
    pub name: String,
    /// The cell types, in the order of the scores.
    pub cell_types: Vec<String>,
    /// The features the whole model has.
    pub n_features: u64,
    /// The IDs of those that are features of the plan, each once.
    pub features: Vec<String>,
    /// For a feature of `features` whose symbol other features of the plan have too, those
    /// in table order: the first one that filters on data leave takes its place.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub same_symbol: BTreeMap<String, Vec<String>>,
    /// The mean of each of `features` in the model's own data.
    pub means: Vec<f64>,
    /// The standard deviation of each of `features` there.
    pub scales: Vec<f64>,
    /// A coefficient per score and feature, score by score; a model of two cell types has
    /// one score, the second type's (the first type's is its negative).
    pub coefficients: Vec<f64>,
    /// An intercept per score.
    pub intercepts: Vec<f64>,
}

impl CellTypeModel {
    /// The model with only the features of `kept`: positions in its `features` and the IDs
    /// they have in a plan, several for a symbol of several features.
    #[must_use]
    fn with_features(self, kept: &[(usize, Vec<String>)]) -> Self {
        let width = self.features.len();
        let of_kept = |values: &[f64]| kept.iter().map(|(at, _)| values[*at]).collect();
        Self {
            features: kept.iter().map(|(_, ids)| ids[0].clone()).collect(),
            same_symbol: kept
                .iter()
                .filter(|(_, ids)| ids.len() > 1)
                .map(|(_, ids)| (ids[0].clone(), ids[1..].to_vec()))
                .collect(),
            means: of_kept(&self.means),
            scales: of_kept(&self.scales),
            coefficients: self
                .coefficients
                .chunks_exact(width.max(1))
                .flat_map(|row| kept.iter().map(|(at, _)| row[*at]))
                .collect(),
            ..self
        }
    }

    /// Why its parts do not fit each other, if they do not (text cytoplex did not write).
    fn problem(&self) -> Option<&'static str> {
        let distinct = |names: &[String]| {
            let mut seen = HashSet::with_capacity(names.len());
            names.iter().all(|name| seen.insert(name))
        };
        let known: HashSet<&String> = self.features.iter().collect();
        let mut others = HashSet::new();
        let others_fit = self.same_symbol.iter().all(|(id, ids)| {
            let new = |id| !known.contains(id) && others.insert(id);
            known.contains(id) && ids.iter().all(new)
        });
        let (n_types, n_features) = (self.cell_types.len(), self.features.len());
        let n_scores = if n_types == 2 { 1 } else { n_types };
        let finite = |values: &[f64]| values.iter().all(|value| value.is_finite());
        if n_types < 2 {
            Some("it has fewer than two cell types")
        } else if !distinct(&self.cell_types) || !distinct(&self.features) || !others_fit {
            Some("it has a cell type or a feature twice")
        } else if self.means.len() != n_features
            || self.scales.len() != n_features
            || self.intercepts.len() != n_scores
            || Some(self.coefficients.len()) != n_scores.checked_mul(n_features)
        {
            Some("its numbers are not one per feature and score")
        } else if !(finite(&self.means) && finite(&self.coefficients) && finite(&self.intercepts))
            || !self
                .scales
                .iter()
                .all(|scale| scale.is_finite() && *scale > 0.0)
        {
            Some("it has a number that is not finite, or a scale that is not positive")
        } else {
            None
        }
    }
}

/// Its sizes only: a model has hundreds of thousands of numbers.
impl fmt::Debug for CellTypeModel {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "CellTypeModel({}, {} cell types, {} of {} features)",
            quoted(&self.name),
            self.cell_types.len(),
            self.features.len(),
            self.n_features
        )
    }
}

/// The numbers `annotate_cell_types` can write for each cell type.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CellTypeScores {
    /// The sigmoid of the decision score.
    Probability,
    /// The linear score itself.
    Decision,
}

impl CellTypeScores {
    /// Its name in the API.
    pub fn name(self) -> &'static str {
        match self {
            Self::Probability => "probability",
            Self::Decision => "decision",
        }
    }
}

/// The parameters of `annotate_cell_types`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AnnotateCellTypes {
    /// The model, its features those of the plan.
    pub model: Arc<CellTypeModel>,
    /// The cell column whose groups vote on one label each (CellTypist's
    /// `majority_voting` with this `over_clustering`); `None` for no vote.
    pub clusters: Option<String>,
    /// The least fraction of a cluster's cells its label needs (`min_prop`).
    pub min_proportion: f64,
    /// `None`: each cell has the type of its highest score. A number: every type of a
    /// higher probability (`mode="prob match"` with this `p_thres`).
    pub min_probability: Option<f64>,
    /// The numbers written for each cell type, if any.
    pub scores: Option<CellTypeScores>,
    /// The start of every column's name.
    pub prefix: String,
}

impl AnnotateCellTypes {
    /// CellTypist's defaults for `model`.
    pub fn new(model: Arc<CellTypeModel>) -> Self {
        Self {
            model,
            clusters: None,
            min_proportion: 0.0,
            min_probability: None,
            scores: None,
            prefix: String::new(),
        }
    }

    /// The categories of the `majority_voting` column (those of `predicted_labels` and, if a
    /// cluster can have it, [`HETEROGENEOUS`]), when labels are single cell types.
    pub fn voted_categories(&self) -> Vec<String> {
        let mut categories = self.model.cell_types.clone();
        if self.min_proportion > 0.0 && !categories.iter().any(|name| name == HETEROGENEOUS) {
            categories.push(HETEROGENEOUS.to_owned());
        }
        categories
    }

    /// The name of the column `name`.
    fn column(&self, name: &str) -> String {
        format!("{}{name}", self.prefix)
    }

    /// The cell columns written, in this order: `predicted_labels`, `majority_voting` with
    /// `clusters`, `conf_score`, then one per cell type with `scores`.
    pub fn columns(&self) -> Vec<ColumnSchema> {
        let labels = |categories: usize| match self.min_probability {
            None => ColumnDtype::Enum {
                n_categories: Some(categories as u64),
                ordered: false,
            },
            Some(_) => ColumnDtype::String,
        };
        let n_types = self.model.cell_types.len();
        let mut columns = vec![ColumnSchema::new(
            self.column("predicted_labels"),
            labels(n_types),
        )];
        if self.clusters.is_some() {
            columns.push(ColumnSchema::new(
                self.column("majority_voting"),
                labels(self.voted_categories().len()),
            ));
        }
        columns.push(ColumnSchema::new(
            self.column("conf_score"),
            ColumnDtype::Float64,
        ));
        if self.scores.is_some() {
            let types = self.model.cell_types.iter();
            columns.extend(
                types.map(|name| ColumnSchema::new(self.column(name), ColumnDtype::Float64)),
            );
        }
        columns
    }
}

impl fmt::Display for AnnotateCellTypes {
    /// The arguments as `explain` prints them.
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            formatter,
            "-> {:?} model={:?} cell_types={} features={}/{}",
            self.column("predicted_labels"),
            self.model.name,
            self.model.cell_types.len(),
            self.model.features.len(),
            self.model.n_features
        )?;
        if let Some(clusters) = &self.clusters {
            write!(
                formatter,
                " clusters={clusters:?} min_proportion={}",
                self.min_proportion
            )?;
        }
        if let Some(min_probability) = self.min_probability {
            write!(formatter, " min_probability={min_probability}")?;
        }
        if let Some(scores) = self.scores {
            write!(formatter, " scores={}", scores.name())?;
        }
        Ok(())
    }
}

impl Plan {
    /// `model`, whose features are named by ID (or by symbol with `by_symbol`), with the IDs
    /// of this plan's features and without its other ones. Of several features of one symbol
    /// the first counts, as CellTypist's `var_names_make_unique` has it.
    ///
    /// # Errors
    /// `CP-E210` for symbols on a store without them; `CP-E215` if the model's parts do not
    /// fit each other or the plan has none of its features.
    pub fn cell_type_model(
        self: &Arc<Self>,
        model: CellTypeModel,
        by_symbol: bool,
    ) -> Result<CellTypeModel, CytoplexError> {
        if let Some(problem) = model.problem() {
            return Err(refuse_model(&model, problem));
        }
        let state = self.state();
        if by_symbol && !state.feature_ids.has_symbols() {
            // The resolver's own error, which says what the store has.
            let name = model.features.first().map_or("", String::as_str);
            let call = format!("{METHOD}(..., by='symbol')");
            self.resolver().feature_id_of_symbol(name, &call)?;
        }
        let kept_upstream = |id: &str| state.removed_features.removed_by(id).is_none();
        let found: Vec<(usize, Vec<String>)> = model
            .features
            .iter()
            .enumerate()
            .filter_map(|(at, name)| {
                let mut ids = if by_symbol {
                    state.feature_ids.with_symbol(name)
                } else if state.feature_ids.contains(name) {
                    vec![name.as_str()]
                } else {
                    Vec::new()
                };
                ids.retain(|id| kept_upstream(id));
                let ids: Vec<String> = ids.into_iter().map(str::to_owned).collect();
                (!ids.is_empty()).then_some((at, ids))
            })
            .collect();
        if found.is_empty() {
            let accepted = if by_symbol {
                "a model of the plan's species, whose genes are symbols of the plan's features"
            } else {
                "a model whose genes are feature IDs of the plan (by='symbol' for symbols, which \
                 CellTypist's own models have)"
            };
            return Err(Self::invalid_argument(
                METHOD,
                "model",
                &quoted(&model.name),
                &format!(
                    "none of its {} genes is a feature of the plan",
                    model.features.len()
                ),
                accepted,
            ));
        }
        Ok(model.with_features(&found))
    }

    /// This plan with each cell's type by `params.model` from `layer` (or the layer of the
    /// chain) as cell columns ([`AnnotateCellTypes::columns`]): CellTypist's `annotate`. The
    /// layer must hold `log1p` of counts normalized to 10,000 per cell. A feature that an
    /// earlier filter on data drops is left out of the scores when the plan runs.
    ///
    /// # Errors
    /// `CP-E109` and `CP-E211` for the layer as [`Plan::scale`]; any error of
    /// [`Plan::resolve`] for `cell_column(clusters)`; `CP-E215` for a model whose parts do
    /// not fit each other or with an unknown feature, `min_proportion` or `min_probability` outside 0 to 1,
    /// `min_proportion` without `clusters`, or column names that break format.md §5.6, are
    /// reserved or are the same; `CP-E216` if this plan ends in a sink.
    pub fn annotate_cell_types(
        self: &Arc<Self>,
        layer: Option<&str>,
        params: AnnotateCellTypes,
    ) -> Result<Arc<Self>, CytoplexError> {
        self.check_open(METHOD)?;
        let layer = self.input_layer(METHOD, layer)?;
        let mut params = params;
        if let Some(problem) = params.model.problem() {
            return Err(refuse_model(&params.model, problem));
        }
        let ids = &self.state().feature_ids;
        let others = params.model.same_symbol.values().flatten();
        if params
            .model
            .features
            .iter()
            .chain(others)
            .any(|id| !ids.contains(id))
        {
            let problem = "it has a feature ID that the store does not have";
            return Err(refuse_model(&params.model, problem));
        }
        if let Some(name) = &params.clusters {
            let resolved = self.resolve(&CellExpr::column(name))?;
            if let ExprNode::Source(Source::Column { name }) = resolved.node().as_ref() {
                params.clusters = Some(name.clone());
            }
        }
        for (parameter, value) in [
            ("min_proportion", Some(params.min_proportion)),
            ("min_probability", params.min_probability),
        ] {
            if let Some(value) = value
                && !(0.0..=1.0).contains(&value)
            {
                return Err(Self::invalid_argument(
                    METHOD,
                    parameter,
                    &value.to_string(),
                    "it is not from 0 to 1",
                    "a float from 0 to 1",
                ));
            }
        }
        if params.min_proportion > 0.0 && params.clusters.is_none() {
            return Err(Self::invalid_argument(
                METHOD,
                "min_proportion",
                &params.min_proportion.to_string(),
                "it is a fraction of a cluster's cells, and clusters is None",
                "0 without clusters",
            ));
        }
        let mut names = HashSet::new();
        let columns = params.columns();
        let own = columns.len() - params.scores.map_or(0, |_| params.model.cell_types.len());
        for (at, column) in columns.iter().enumerate() {
            let parameter = if at < own { "prefix" } else { "scores" };
            Self::check_column_name(METHOD, parameter, Axis::Cells, &column.name)?;
            if !names.insert(column.name.clone()) {
                return Err(Self::invalid_argument(
                    METHOD,
                    "scores",
                    &quoted(&column.name),
                    "a cell type of the model has the name of another column written",
                    "None for this model",
                ));
            }
        }
        self.cross_cell(CrossCellOp::AnnotateCellTypes { layer, params })
    }
}

fn refuse_model(model: &CellTypeModel, problem: &str) -> CytoplexError {
    Plan::invalid_argument(
        METHOD,
        "model",
        &quoted(&model.name),
        problem,
        "a model read by cytoplex",
    )
}
