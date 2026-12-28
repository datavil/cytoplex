//! Differential expression per group of cells (task 6.10): scanpy 1.12.5's
//! `rank_genes_groups` with `method="t-test"` (Welch) or `"wilcoxon"`, streamed,
//! returning one Polars frame.
//!
//! Does: run a plan's output (the tested layer and the `groupby` cell column) through
//! the executor and fold it in cell order: per group feature moments ([`GroupMoments`]) in
//! a first pass, which is all the t-test needs (its groups folded in parallel on the
//! run's pool, each group's cells in order, so the bits never depend on threads); Wilcoxon
//! also ranks each feature's values among the compared cells ([`RankEntries`]): in that
//! same pass when all stored non-zero values fit in `max_rank_values`, otherwise in
//! one more pass per range of features that fits. Then each compared group's statistic,
//! log2 fold change (`expm1` of the group and rest means, or with
//! `mean_in_log_space=false` the means of `expm1`; `+1e-9`), p-value, adjusted p-value (over all features), features ordered by statistic (descending), as
//! `sc.get.rank_genes_groups_df`.
//! Groups: the `groupby` values as text, in scanpy's category order (an `Enum`'s
//! categories, numbers by value, text sorted) or as listed in
//! `groups` (with the reference added); a cell with a null value is in no group but,
//! against `"rest"`, still in every group's rest (scanpy's remainder).
//! Does not: build a plan node (the result is a frame, not a member of the atlas),
//! estimate its memory, or provide scanpy's `logreg`, `t-test_overestim_var`, `mask_var`
//! or `use_raw` (deviations.md).

use std::collections::HashSet;
use std::num::NonZeroUsize;
use std::sync::Arc;

use cytoplex_error::CytoplexError;
use cytoplex_exec::{
    CellValues, ExecuteOptions, Pipeline, PipelineBlock, check_finite, scan_source,
};
use cytoplex_plan::{Member, OptimizeOptions, Output, PhysicalOptions, Plan, physical_plan};
use polars::prelude::{DataFrame, IntoColumn, NamedFrom, Series};
use rayon::iter::{IntoParallelIterator, ParallelIterator};

use crate::distributions::{benjamini_hochberg, bonferroni, normal_two_sided};
use crate::group_labels::{GroupColumn, LabelCodes};
use crate::rank_genes_moments::{GroupMoments, GroupStatistics, MomentKind, welch};
use crate::rank_genes_wilcoxon::{
    REMAINDER, RankEntries, rank_sums, z_versus_reference, z_versus_rest,
};

/// The default of [`RankGenesGroups::max_rank_values`]: 2^25 values (512 MiB of
/// value and slot pairs) collected at once for Wilcoxon's ranks.
pub const DEFAULT_MAX_RANK_VALUES: NonZeroUsize = NonZeroUsize::new(1 << 25).unwrap();

/// The columns of [`rank_genes_groups`]' frame, in order (before
/// [`RANK_GENES_FRACTION_COLUMNS`]).
pub const RANK_GENES_COLUMNS: [&str; 6] = [
    "group",
    "feature_id",
    "statistic",
    "log_fold_change",
    "p_value",
    "adjusted_p_value",
];

/// The columns [`RankGenesGroups::pts`] adds after [`RANK_GENES_COLUMNS`]: the share of
/// cells (0 to 1) with a non-zero value, in the group and in what it is compared with.
pub const RANK_GENES_FRACTION_COLUMNS: [&str; 2] = ["fraction_in_group", "fraction_in_reference"];

/// The test (scanpy's `method`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DifferentialTest {
    /// Welch's t-test (`"t-test"`).
    TTest,
    /// Wilcoxon's rank-sum test, normal approximation (`"wilcoxon"`).
    Wilcoxon,
}

impl DifferentialTest {
    /// The name scanpy uses.
    pub fn name(self) -> &'static str {
        match self {
            Self::TTest => "t-test",
            Self::Wilcoxon => "wilcoxon",
        }
    }
}

/// How p-values are adjusted for testing every feature (scanpy's `corr_method`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PValueCorrection {
    /// Benjamini-Hochberg false discovery rate (`"benjamini-hochberg"`).
    BenjaminiHochberg,
    /// Bonferroni (`"bonferroni"`).
    Bonferroni,
}

/// The arguments of [`rank_genes_groups`] (scanpy's names, but `max_rank_values`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RankGenesGroups {
    /// The cell column whose values are the groups.
    pub groupby: String,
    /// The test.
    pub method: DifferentialTest,
    /// The layer tested; `None` takes the layer the latest step of the plan wrote, or
    /// its default layer ([`Plan::input_layer`]).
    pub layer: Option<String>,
    /// The groups tested, in this order; `None` tests every group (sorted). Against
    /// `"rest"`, the rest is still every other cell.
    pub groups: Option<Vec<String>>,
    /// The group every other is compared with; `None` compares with the rest.
    pub reference: Option<String>,
    /// Keep the first this many features of each group; `None` keeps every feature.
    pub n_features: Option<NonZeroUsize>,
    /// Order features by the absolute statistic.
    pub rankby_abs: bool,
    /// Wilcoxon only: correct the variance for ties.
    pub tie_correct: bool,
    /// Where the log fold change averages: `true` averages the (log) values, then takes
    /// `expm1`; `false` takes `expm1` of each value, then averages the expression. It never
    /// changes the test.
    pub mean_in_log_space: bool,
    /// Add [`RANK_GENES_FRACTION_COLUMNS`].
    pub pts: bool,
    /// The p-value adjustment.
    pub correction: PValueCorrection,
    /// Wilcoxon only: at most this many stored values are held at once for ranking;
    /// more take one more pass over the plan per range of features that fits.
    pub max_rank_values: NonZeroUsize,
}

impl RankGenesGroups {
    /// Test every group of `groupby` against the rest with `method`, with the defaults of
    /// scanpy 2 otherwise (ties corrected, expression averaged; deviations.md).
    pub fn new(groupby: impl Into<String>, method: DifferentialTest) -> Self {
        Self {
            groupby: groupby.into(),
            method,
            layer: None,
            groups: None,
            reference: None,
            n_features: None,
            rankby_abs: false,
            tie_correct: true,
            mean_in_log_space: false,
            pts: false,
            correction: PValueCorrection::BenjaminiHochberg,
            max_rank_values: DEFAULT_MAX_RANK_VALUES,
        }
    }

    /// The columns of the frame these parameters give, in order.
    pub fn columns(&self) -> Vec<&'static str> {
        let mut columns = RANK_GENES_COLUMNS.to_vec();
        if self.pts {
            columns.extend(RANK_GENES_FRACTION_COLUMNS);
        }
        columns
    }
}

const FUNCTION: &str = "rank_genes_groups";

/// `CP-E214`'s hint lists at most this many of the column's groups.
const SHOWN_GROUPS: usize = 5;

fn invalid(parameter: &str, value: &str, problem: &str, accepted: &str) -> CytoplexError {
    CytoplexError::InvalidArgument {
        function: FUNCTION.to_owned(),
        parameter: parameter.to_owned(),
        value: value.to_owned(),
        problem: problem.to_owned(),
        accepted: accepted.to_owned(),
    }
}

/// Rank the features of each group of `parameters.groupby` in `plan`'s output by a
/// differential expression test against the rest (or a reference group), as scanpy's
/// `rank_genes_groups` then `rank_genes_groups_df`: one row per (group, feature), groups
/// in order, each group's features by statistic, descending (ties in feature order);
/// columns [`RankGenesGroups::columns`] (`String`, `String`, then `Float64`). The plan runs with
/// `physical` and `execute` once, or more for Wilcoxon over many values.
///
/// # Errors
/// Before reading data: `CP-E211` without a layer and a default layer; `CP-E109` for a
/// layer or `groupby` column the plan does not output; `CP-E215` for an empty or
/// repeated `groups` list. While running: any error of the run; `CP-E214` for a group
/// in `groups` or a `reference` no cell has; `CP-E215` when no cell has a group or a
/// tested group has fewer than two cells (scanpy's "only contain one sample").
pub fn rank_genes_groups(
    plan: &Arc<Plan>,
    parameters: &RankGenesGroups,
    physical: PhysicalOptions,
    execute: &ExecuteOptions,
) -> Result<DataFrame, CytoplexError> {
    let layer = plan.input_layer(FUNCTION, parameters.layer.as_deref())?;
    let selection = Selection::new(parameters)?;
    let output = Output::members(
        plan,
        [
            Member::Layer(layer.clone()),
            Member::CellColumn(parameters.groupby.clone()),
        ],
    )?;
    let physical = physical_plan(
        std::slice::from_ref(&output),
        OptimizeOptions::ALL,
        physical,
    );
    let store = plan.root().source().to_owned();
    let unmet = (0..selection.listed.as_ref().map_or(0, Vec::len)).collect();
    let mut run = Run {
        pipeline: Pipeline::new(&physical, 0)?,
        plan_feature_ids: plan.features().to_vec(),
        execute,
        layer,
        store,
        column: GroupColumn::new(
            &parameters.groupby,
            &scan_source(plan.root()),
            plan.root().schema().n_cells,
        ),
        selection,
        codes: LabelCodes::default(),
        unmet,
        unlisted: Vec::new(),
        slots: Vec::new(),
    };
    let mut first = run.first_pass(parameters)?;
    let groups = run.groups(&first, parameters)?;
    let n_features = first.feature_ids.len();
    let n_cells = first.n_cells;
    let compared: Vec<usize> = (0..groups.order.len())
        .filter(|group| Some(*group) != groups.reference)
        .collect();
    let entries = first.entries.take();
    let statistics = {
        let mut moments: Vec<&GroupMoments> = groups
            .order
            .iter()
            .map(|slot| &first.slots[*slot])
            .collect();
        moments.push(&first.remainder);
        GroupStatistics::new(&moments)
    };
    let tests = match parameters.method {
        DifferentialTest::TTest => t_test(&statistics, &compared, groups.reference, n_cells),
        DifferentialTest::Wilcoxon => {
            let table = run.rank_sums(entries, &first, &groups, parameters)?;
            wilcoxon(&table, &statistics, &compared, &groups, n_cells, parameters)
        }
    };
    let mut frame = FrameColumns::default();
    for (group, (statistic, p_values)) in compared.iter().zip(tests) {
        let fold_changes = log_fold_changes(&statistics, *group, groups.reference, n_cells);
        let adjusted = match parameters.correction {
            PValueCorrection::BenjaminiHochberg => benjamini_hochberg(&p_values),
            PValueCorrection::Bonferroni => bonferroni(&p_values, n_features),
        };
        let key = |feature: usize| {
            if parameters.rankby_abs {
                statistic[feature].abs()
            } else {
                statistic[feature]
            }
        };
        let mut features: Vec<usize> = (0..n_features).collect();
        features.sort_by(|left, right| key(*right).total_cmp(&key(*left)));
        let kept = parameters
            .n_features
            .map_or(n_features, |n| n.get().min(n_features));
        let fractions = parameters
            .pts
            .then(|| statistics.nonzero_fractions(*group, groups.reference));
        let label = &groups.labels[*group];
        for feature in features.into_iter().take(kept) {
            frame.group.push(label.clone());
            frame.feature_id.push(first.feature_ids[feature].clone());
            frame.statistic.push(statistic[feature]);
            frame.log_fold_change.push(fold_changes[feature]);
            frame.p_value.push(p_values[feature]);
            frame.adjusted_p_value.push(adjusted[feature]);
            if let Some((in_group, in_reference)) = &fractions {
                frame.fraction_in_group.push(in_group[feature]);
                frame.fraction_in_reference.push(in_reference[feature]);
            }
        }
    }
    frame.finish(parameters.pts)
}

/// Which groups are tested, known before the data: the listed groups (with the
/// reference added), or every group.
#[derive(Debug)]
struct Selection {
    /// `groups` with the reference added, in order; `None` for every group.
    listed: Option<Vec<String>>,
}

impl Selection {
    fn new(parameters: &RankGenesGroups) -> Result<Self, CytoplexError> {
        let Some(groups) = &parameters.groups else {
            return Ok(Self { listed: None });
        };
        let value = format!("{groups:?}");
        if groups.is_empty() {
            return Err(invalid(
                "groups",
                &value,
                "the list is empty",
                "None (every group) or a list of group labels",
            ));
        }
        let mut seen = HashSet::new();
        if let Some(repeated) = groups.iter().find(|group| !seen.insert(*group)) {
            return Err(invalid(
                "groups",
                &value,
                &format!("'{repeated}' is listed twice"),
                "a list of distinct group labels",
            ));
        }
        let mut listed = groups.clone();
        if let Some(reference) = &parameters.reference
            && !listed.contains(reference)
        {
            listed.push(reference.clone());
        }
        Ok(Self {
            listed: Some(listed),
        })
    }
}

/// What the first pass found.
struct FirstPass {
    feature_ids: Vec<String>,
    n_cells: u64,
    /// Moments by slot (a listed group's position, or a label's code).
    slots: Vec<GroupMoments>,
    /// Moments of the cells in no slot.
    remainder: GroupMoments,
    /// Wilcoxon's values, when they fitted.
    entries: Option<RankEntries>,
}

impl FirstPass {
    /// Stored non-zero values per feature over every cell.
    fn nonzero(&self) -> Vec<u64> {
        let mut nonzero = self.remainder.nonzero().to_vec();
        for slot in &self.slots {
            for (total, count) in nonzero.iter_mut().zip(slot.nonzero()) {
                *total += count;
            }
        }
        nonzero
    }
}

/// The tested groups in scanpy's order.
struct Groups {
    /// The slot of each group.
    order: Vec<usize>,
    /// The label of each group.
    labels: Vec<String>,
    /// The reference's position in `order`.
    reference: Option<usize>,
}

/// One block's cells: each row's slot and its stored features and values, straight from
/// the block (no copy, task 12.9).
struct BlockRows<'a> {
    /// The slot of each row ([`REMAINDER`] for no slot).
    slots: &'a [u32],
    indptr: &'a [u64],
    indices: &'a [u32],
    data: CellValues<'a>,
}

impl<'a> BlockRows<'a> {
    /// Row `row`'s features and values.
    fn row(&self, row: usize) -> CellRow<'a> {
        let range = self.indptr[row] as usize..self.indptr[row + 1] as usize;
        let values = match self.data {
            CellValues::F32(values) => CellValues::F32(&values[range.clone()]),
            CellValues::U32(values) => CellValues::U32(&values[range.clone()]),
        };
        CellRow {
            features: &self.indices[range],
            values,
        }
    }
}

/// One cell's stored features and values.
#[derive(Debug, Clone, Copy)]
struct CellRow<'a> {
    features: &'a [u32],
    values: CellValues<'a>,
}

impl CellRow<'_> {
    /// Fold the cell into a group's moments (each value widened to `f64`).
    fn add_to_moments(self, moments: &mut GroupMoments) {
        match self.values {
            CellValues::F32(values) => moments.add_cell(row_entries(self.features, values)),
            CellValues::U32(values) => moments.add_cell(row_entries(self.features, values)),
        }
    }

    /// Add the cell's values to Wilcoxon's values to rank, as slot `slot`.
    fn add_to_entries(self, slot: u32, entries: &mut RankEntries) {
        match self.values {
            CellValues::F32(values) => entries.add_cell(slot, row_entries(self.features, values)),
            CellValues::U32(values) => entries.add_cell(slot, row_entries(self.features, values)),
        }
    }
}

/// `(feature, value as f64)` of one cell's stored entries.
fn row_entries<'a, T: Copy + Into<f64>>(
    features: &'a [u32],
    values: &'a [T],
) -> impl Iterator<Item = (usize, f64)> + 'a {
    features
        .iter()
        .zip(values)
        .map(|(feature, value)| (*feature as usize, (*value).into()))
}

/// Fold one block's rows into their groups' moments, the groups in parallel on
/// `thread_pool` (task 12.9). Each group folds its own rows in cell order, so every
/// (group, feature) Welford chain sees the same values in the same order as one sequential
/// fold over the cells: the same bits on any number of threads (R11). `groups` are the
/// slots' moments, the remainder last (it takes the rows of slot [`REMAINDER`]).
fn fold_groups_parallel(
    thread_pool: &rayon::ThreadPool,
    rows: &BlockRows<'_>,
    groups: Vec<&mut GroupMoments>,
    order: &mut Vec<u32>,
) {
    let remainder = groups.len() - 1;
    let group_of = |slot: u32| {
        if slot == REMAINDER {
            remainder
        } else {
            slot as usize
        }
    };
    // A stable counting sort of the block's rows by group.
    let mut starts = vec![0_usize; groups.len() + 1];
    for slot in rows.slots {
        starts[group_of(*slot) + 1] += 1;
    }
    for group in 0..groups.len() {
        starts[group + 1] += starts[group];
    }
    let mut next = starts.clone();
    order.clear();
    order.resize(rows.slots.len(), 0);
    for (row, slot) in rows.slots.iter().enumerate() {
        let group = group_of(*slot);
        order[next[group]] = row as u32;
        next[group] += 1;
    }
    let order = &order[..];
    let work: Vec<(&mut GroupMoments, &[u32])> = groups
        .into_iter()
        .enumerate()
        .map(|(group, moments)| (moments, &order[starts[group]..starts[group + 1]]))
        .filter(|(_, group_rows)| !group_rows.is_empty())
        .collect();
    thread_pool.install(|| {
        work.into_par_iter().for_each(|(moments, group_rows)| {
            for row in group_rows {
                rows.row(*row as usize).add_to_moments(moments);
            }
        });
    });
}

/// One call's run: the pipeline, and how labels become slots.
struct Run<'a> {
    pipeline: Pipeline,
    plan_feature_ids: Vec<String>,
    execute: &'a ExecuteOptions,
    layer: String,
    store: String,
    column: GroupColumn,
    selection: Selection,
    codes: LabelCodes,
    /// The listed groups no cell had so far, by position.
    unmet: Vec<usize>,
    /// The first labels, in the column's order, of the cells in no listed group, for
    /// `CP-E214`'s hint: taken only while a group is unmet (after that, none is refused),
    /// and one more than [`SHOWN_GROUPS`] at most (a column can have a label per cell).
    unlisted: Vec<String>,
    /// Each row's slot, reused across blocks.
    slots: Vec<u32>,
}

impl Run<'_> {
    /// The slot of a cell with `label`, or [`REMAINDER`].
    fn slot(&mut self, label: Option<&str>) -> u32 {
        let Some(label) = label else {
            return REMAINDER;
        };
        let Some(listed) = &self.selection.listed else {
            return self.codes.code(label);
        };
        if let Some(position) = listed.iter().position(|group| group == label) {
            if !self.unmet.is_empty() {
                self.unmet.retain(|unmet| *unmet != position);
            }
            return u32::try_from(position).unwrap_or(REMAINDER);
        }
        if !self.unmet.is_empty() && !self.unlisted.iter().any(|known| known == label) {
            let position = self
                .unlisted
                .partition_point(|known| self.column.compare(known, label).is_lt());
            if position <= SHOWN_GROUPS {
                self.unlisted.insert(position, label.to_owned());
                self.unlisted.truncate(SHOWN_GROUPS + 1);
            }
        }
        REMAINDER
    }

    fn corrupt(&self, problem: String) -> CytoplexError {
        CytoplexError::CorruptTable {
            path: self.store.clone(),
            problem,
        }
    }

    /// Stream the plan once: the feature IDs, then each block's rows (in cell order, with
    /// their slots) handed to `fold` with the run's thread pool, and the number of cells.
    fn pass(
        &mut self,
        mut fold: impl FnMut(&[String], &rayon::ThreadPool, &BlockRows<'_>),
    ) -> Result<(Vec<String>, u64), CytoplexError> {
        let mut stream = self.pipeline.run(self.execute.clone())?;
        let feature_ids: Vec<String> = match stream.features() {
            Some(features) => features
                .table()
                .column("feature_id")
                .and_then(|column| column.str().cloned())
                .map(|ids| {
                    ids.iter()
                        .map(|id| id.unwrap_or_default().to_owned())
                        .collect()
                })
                .map_err(|error| self.corrupt(format!("features.parquet: {error}")))?,
            // No feature steps: the plan's features are exactly the stream's.
            None => self.plan_feature_ids.clone(),
        };
        let thread_pool = Arc::clone(stream.thread_pool());
        let mut n_cells = 0;
        while let Some(block) = stream.next() {
            let block = block?;
            n_cells += self.block(&block, &feature_ids, &thread_pool, &mut fold)?;
            stream.recycle(block);
        }
        Ok((feature_ids, n_cells))
    }

    fn block(
        &mut self,
        block: &PipelineBlock,
        feature_ids: &[String],
        thread_pool: &rayon::ThreadPool,
        fold: &mut impl FnMut(&[String], &rayon::ThreadPool, &BlockRows<'_>),
    ) -> Result<u64, CytoplexError> {
        let labels = self.column.labels(block)?;
        let Some(layer) = block.layers.get(&self.layer) else {
            return Err(self.corrupt(format!("the stream does not carry layer '{}'", self.layer)));
        };
        if layer.n_features() != feature_ids.len() as u64 {
            return Err(self.corrupt(format!(
                "a block of layer '{}' has {} features, the stream's feature table {}",
                self.layer,
                layer.n_features(),
                feature_ids.len()
            )));
        }
        check_finite(FUNCTION, &self.layer, layer)?;
        let mut slots = std::mem::take(&mut self.slots);
        slots.clear();
        slots.extend(labels.iter().map(|label| self.slot(label)));
        fold(
            feature_ids,
            thread_pool,
            &BlockRows {
                slots: &slots,
                indptr: layer.indptr(),
                indices: layer.indices(),
                data: layer.data(),
            },
        );
        self.slots = slots;
        Ok(labels.len() as u64)
    }
}
impl Run<'_> {
    /// The first pass: every slot's moments and, for Wilcoxon, the values to rank if
    /// they fit. The t-test folds each block's groups in parallel
    /// ([`fold_groups_parallel`]); Wilcoxon folds its cells one by one, in cell order,
    /// as its values to rank are collected in that order.
    fn first_pass(&mut self, parameters: &RankGenesGroups) -> Result<FirstPass, CytoplexError> {
        let kind = match parameters.method {
            DifferentialTest::TTest => MomentKind::Welford,
            DifferentialTest::Wilcoxon => MomentKind::Sums,
        };
        let expression = !parameters.mean_in_log_space;
        let wilcoxon = parameters.method == DifferentialTest::Wilcoxon;
        let capacity = parameters.max_rank_values.get();
        let mut slots: Vec<GroupMoments> = Vec::new();
        let mut remainder: Option<GroupMoments> = None;
        let mut entries: Option<RankEntries> = None;
        let mut order: Vec<u32> = Vec::new();
        let (feature_ids, n_cells) = self.pass(|feature_ids, thread_pool, rows| {
            let n_features = feature_ids.len();
            let remainder = remainder.get_or_insert_with(|| {
                if wilcoxon {
                    entries = Some(RankEntries::new(0, n_features, capacity));
                }
                GroupMoments::new(kind, expression, n_features)
            });
            if let Some(largest) = rows.slots.iter().filter(|slot| **slot != REMAINDER).max() {
                while slots.len() <= *largest as usize {
                    slots.push(GroupMoments::new(kind, expression, n_features));
                }
            }
            if !wilcoxon && thread_pool.current_num_threads() > 1 {
                let groups = slots.iter_mut().chain(std::iter::once(remainder)).collect();
                fold_groups_parallel(thread_pool, rows, groups, &mut order);
                return;
            }
            for (row, slot) in rows.slots.iter().enumerate() {
                let values = rows.row(row);
                let moments = if *slot == REMAINDER {
                    &mut *remainder
                } else {
                    &mut slots[*slot as usize]
                };
                values.add_to_moments(moments);
                if let Some(entries) = &mut entries {
                    values.add_to_entries(*slot, entries);
                }
            }
        })?;
        let n_features = feature_ids.len();
        let listed = self.selection.listed.as_ref().map_or(0, Vec::len);
        while slots.len() < listed {
            slots.push(GroupMoments::new(kind, expression, n_features));
        }
        if wilcoxon && entries.is_none() {
            entries = Some(RankEntries::new(0, n_features, capacity));
        }
        Ok(FirstPass {
            feature_ids,
            n_cells,
            slots,
            remainder: remainder.unwrap_or_else(|| GroupMoments::new(kind, expression, n_features)),
            entries: entries.filter(|entries| !entries.overflowed()),
        })
    }

    /// The tested groups, checked against what the cells hold.
    fn groups(
        &self,
        first: &FirstPass,
        parameters: &RankGenesGroups,
    ) -> Result<Groups, CytoplexError> {
        let seen: Vec<String> = match &self.selection.listed {
            None => self.codes.labels().to_vec(),
            Some(listed) => listed
                .iter()
                .zip(&first.slots)
                .filter(|(_, moments)| moments.n_cells() > 0)
                .map(|(label, _)| label.clone())
                .collect(),
        };
        if seen.is_empty() && self.unlisted.is_empty() {
            return Err(invalid(
                "groupby",
                &format!("'{}'", parameters.groupby),
                "no cell has a group (every value is null, or there are no cells)",
                "a cell column with a value for at least two cells of a group",
            ));
        }
        let column_groups = || {
            let mut labels = seen.clone();
            labels.extend_from_slice(&self.unlisted);
            labels.sort_by(|left, right| self.column.compare(left, right));
            if labels.len() > SHOWN_GROUPS {
                labels.truncate(SHOWN_GROUPS);
                labels.push("...".to_owned());
            }
            labels
        };
        let (order, labels): (Vec<usize>, Vec<String>) = match &self.selection.listed {
            None => {
                let mut order: Vec<usize> = (0..seen.len()).collect();
                order.sort_by(|left, right| self.column.compare(&seen[*left], &seen[*right]));
                let labels = order.iter().map(|slot| seen[*slot].clone()).collect();
                (order, labels)
            }
            Some(listed) => {
                if let Some((position, missing)) = listed
                    .iter()
                    .enumerate()
                    .find(|(position, _)| first.slots[*position].n_cells() == 0)
                {
                    let parameter = if Some(missing) == parameters.reference.as_ref()
                        && parameters
                            .groups
                            .as_ref()
                            .is_some_and(|groups| position >= groups.len())
                    {
                        "reference"
                    } else {
                        "groups"
                    };
                    return Err(CytoplexError::InvalidChoice {
                        function: FUNCTION.to_owned(),
                        parameter: parameter.to_owned(),
                        value: format!("'{missing}'"),
                        accepted: column_groups(),
                    });
                }
                ((0..listed.len()).collect(), listed.clone())
            }
        };
        let reference = match &parameters.reference {
            None => None,
            Some(reference) => match labels.iter().position(|label| label == reference) {
                Some(position) => Some(position),
                None => {
                    return Err(CytoplexError::InvalidChoice {
                        function: FUNCTION.to_owned(),
                        parameter: "reference".to_owned(),
                        value: format!("'{reference}'"),
                        accepted: column_groups(),
                    });
                }
            },
        };
        let small: Vec<&str> = order
            .iter()
            .zip(&labels)
            .filter(|(slot, _)| first.slots[**slot].n_cells() < 2)
            .map(|(_, label)| label.as_str())
            .collect();
        if !small.is_empty() {
            return Err(invalid(
                "groupby",
                &format!("'{}'", parameters.groupby),
                &format!(
                    "group(s) {} have only one cell, too few for a test",
                    small
                        .iter()
                        .map(|label| format!("'{label}'"))
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                "groups of at least two cells; leave the others out with groups=[...] \
                 or filter their cells first",
            ));
        }
        Ok(Groups {
            order,
            labels,
            reference,
        })
    }

    /// Wilcoxon's rank sums `[group][feature]` of every compared group (`compared` order
    /// as in [`rank_genes_groups`]: groups but the reference), and each feature's tie
    /// coefficient per compared group: `(sums, ties)`.
    fn rank_sums(
        &mut self,
        entries: Option<RankEntries>,
        first: &FirstPass,
        groups: &Groups,
        parameters: &RankGenesGroups,
    ) -> Result<RankSumTable, CytoplexError> {
        let n_features = first.feature_ids.len();
        let compared: Vec<usize> = (0..groups.order.len())
            .filter(|group| Some(*group) != groups.reference)
            .collect();
        let mut table = RankSumTable {
            sums: vec![vec![0.0; n_features]; compared.len()],
            ties: vec![vec![1.0; n_features]; compared.len()],
        };
        let counts: Vec<u64> = groups
            .order
            .iter()
            .map(|slot| first.slots[*slot].n_cells())
            .collect();
        // The position in `compared` of each slot's group (against the rest).
        let mut positions = vec![None; first.slots.len()];
        for (position, group) in compared.iter().enumerate() {
            positions[groups.order[*group]] = Some(position);
        }
        let compared_counts: Vec<u64> = compared.iter().map(|group| counts[*group]).collect();
        // Against a reference: only the compared group's ranks are summed.
        let alone: Vec<Vec<Option<usize>>> = compared
            .iter()
            .map(|group| {
                let mut alone = vec![None; first.slots.len()];
                alone[groups.order[*group]] = Some(0);
                alone
            })
            .collect();
        let mut rank = |start: usize, features: Vec<Vec<(f64, u32)>>| {
            let mut scratch = Vec::new();
            for (offset, mut values) in features.into_iter().enumerate() {
                let feature = start + offset;
                match groups.reference {
                    None => {
                        let result =
                            rank_sums(&mut values, first.n_cells, &positions, &compared_counts);
                        for (position, sum) in result.sums.iter().enumerate() {
                            table.sums[position][feature] = *sum;
                            table.ties[position][feature] = result.tie;
                        }
                    }
                    Some(reference) => {
                        let reference_slot = groups.order[reference] as u32;
                        for (position, group) in compared.iter().enumerate() {
                            let slot = groups.order[*group] as u32;
                            scratch.clear();
                            scratch.extend(
                                values
                                    .iter()
                                    .copied()
                                    .filter(|(_, cell)| *cell == slot || *cell == reference_slot),
                            );
                            let result = rank_sums(
                                &mut scratch,
                                counts[*group] + counts[reference],
                                &alone[position],
                                &[counts[*group]],
                            );
                            table.sums[position][feature] = result.sums[0];
                            table.ties[position][feature] = result.tie;
                        }
                    }
                }
            }
        };
        if let Some(entries) = entries {
            let (start, features) = entries.into_features();
            rank(start, features);
            return Ok(table);
        }
        // Too many values at once: one pass per range of features that fits.
        let capacity = parameters.max_rank_values.get();
        let nonzero = first.nonzero();
        let mut start = 0;
        while start < n_features {
            let mut end = start;
            let mut held = 0_u64;
            while end < n_features && (end == start || held + nonzero[end] <= capacity as u64) {
                held += nonzero[end];
                end += 1;
            }
            let mut entries = RankEntries::new(
                start,
                end,
                capacity.max(usize::try_from(held).unwrap_or(usize::MAX)),
            );
            self.pass(|_, _, rows| {
                for (row, slot) in rows.slots.iter().enumerate() {
                    rows.row(row).add_to_entries(*slot, &mut entries);
                }
            })?;
            if entries.overflowed() {
                return Err(
                    self.corrupt("a later pass streamed more values than the first".to_owned())
                );
            }
            let (start_feature, features) = entries.into_features();
            rank(start_feature, features);
            start = end;
        }
        Ok(table)
    }
}

/// Wilcoxon's rank sums and tie coefficients, `[compared group][feature]`.
struct RankSumTable {
    sums: Vec<Vec<f64>>,
    ties: Vec<Vec<f64>>,
}

/// The log2 fold change of each feature between `group` and the reference or the rest, as
/// scanpy's: of the averaged expression if the moments kept it, else of `expm1` of the
/// averaged values.
fn log_fold_changes(
    statistics: &GroupStatistics<'_>,
    group: usize,
    reference: Option<usize>,
    n_cells: u64,
) -> Vec<f64> {
    let ratio = |group: f64, rest: f64| ((group + 1e-9) / (rest + 1e-9)).log2();
    if let Some((means, rest_means)) = statistics.expression_means(group, reference) {
        return means
            .iter()
            .zip(&rest_means)
            .map(|(mean, rest_mean)| ratio(*mean, *rest_mean))
            .collect();
    }
    let rest_means = match reference {
        Some(reference) => statistics.means[reference].clone(),
        None => statistics.rest_means(group, n_cells),
    };
    statistics.means[group]
        .iter()
        .zip(&rest_means)
        .map(|(mean, rest_mean)| ratio(mean.exp_m1(), rest_mean.exp_m1()))
        .collect()
}

/// Welch's t statistics and p-values of each compared group, `(statistic, p)` per
/// feature, as scanpy's `_RankGenes.t_test`.
fn t_test(
    statistics: &GroupStatistics<'_>,
    compared: &[usize],
    reference: Option<usize>,
    n_cells: u64,
) -> Vec<(Vec<f64>, Vec<f64>)> {
    let Some(variances) = &statistics.variances else {
        unreachable!("the t-test's moments have variances")
    };
    let rest_variances = reference.is_none().then(|| statistics.rest_variances());
    compared
        .iter()
        .map(|group| {
            let n_group = statistics.counts[*group] as f64;
            let (rest_means, rest_variances, n_rest) = match reference {
                Some(reference) => (
                    statistics.means[reference].clone(),
                    variances[reference].clone(),
                    statistics.counts[reference] as f64,
                ),
                None => (
                    statistics.rest_means(*group, n_cells),
                    rest_variances
                        .as_ref()
                        .map_or_else(Vec::new, |rest| rest[*group].clone()),
                    (n_cells - statistics.counts[*group]) as f64,
                ),
            };
            statistics.means[*group]
                .iter()
                .zip(&variances[*group])
                .zip(rest_means.iter().zip(&rest_variances))
                .map(|((mean, variance), (rest_mean, rest_variance))| {
                    welch(
                        (*mean, *variance, n_group),
                        (*rest_mean, *rest_variance, n_rest),
                    )
                })
                .unzip()
        })
        .collect()
}

/// Wilcoxon's z-scores and p-values of each compared group, as scanpy's
/// `_RankGenes.wilcoxon`.
fn wilcoxon(
    table: &RankSumTable,
    statistics: &GroupStatistics<'_>,
    compared: &[usize],
    groups: &Groups,
    n_cells: u64,
    parameters: &RankGenesGroups,
) -> Vec<(Vec<f64>, Vec<f64>)> {
    compared
        .iter()
        .enumerate()
        .map(|(position, group)| {
            let n = statistics.counts[*group];
            table.sums[position]
                .iter()
                .zip(&table.ties[position])
                .map(|(sum, tie)| {
                    let tie = parameters.tie_correct.then_some(*tie);
                    let z = match groups.reference {
                        None => z_versus_rest(*sum, n, n_cells, tie),
                        Some(reference) => {
                            z_versus_reference(*sum, n, statistics.counts[reference], tie)
                        }
                    };
                    (z, normal_two_sided(z))
                })
                .unzip()
        })
        .collect()
}

/// The frame's columns as they fill.
#[derive(Debug, Default)]
struct FrameColumns {
    group: Vec<String>,
    feature_id: Vec<String>,
    statistic: Vec<f64>,
    log_fold_change: Vec<f64>,
    p_value: Vec<f64>,
    adjusted_p_value: Vec<f64>,
    /// Empty without `pts`, as the next.
    fraction_in_group: Vec<f64>,
    fraction_in_reference: Vec<f64>,
}

impl FrameColumns {
    fn finish(self, pts: bool) -> Result<DataFrame, CytoplexError> {
        let height = self.group.len();
        let [
            group,
            feature_id,
            statistic,
            log_fold_change,
            p_value,
            adjusted_p_value,
        ] = RANK_GENES_COLUMNS;
        let mut columns = vec![
            Series::new(group.into(), self.group).into_column(),
            Series::new(feature_id.into(), self.feature_id).into_column(),
            Series::new(statistic.into(), self.statistic).into_column(),
            Series::new(log_fold_change.into(), self.log_fold_change).into_column(),
            Series::new(p_value.into(), self.p_value).into_column(),
            Series::new(adjusted_p_value.into(), self.adjusted_p_value).into_column(),
        ];
        if pts {
            let [in_group, in_reference] = RANK_GENES_FRACTION_COLUMNS;
            columns.push(Series::new(in_group.into(), self.fraction_in_group).into_column());
            columns
                .push(Series::new(in_reference.into(), self.fraction_in_reference).into_column());
        }
        DataFrame::new(height, columns).map_err(|error| CytoplexError::CorruptTable {
            path: FUNCTION.to_owned(),
            problem: error.to_string(),
        })
    }
}
