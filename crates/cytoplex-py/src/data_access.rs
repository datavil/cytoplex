//! Feature access (task 7.4): an `Atlas`'s values by feature, and its cell and feature
//! IDs and counts, as Polars objects and ints.
//!
//! Does: compute the features asked for as hidden `with_cells`/`with_features` columns of
//! the plan (so every name is resolved and checked when the call is made, R6) and run
//! only what reading them needs (an output reading those columns: the optimizer leaves
//! out the rest, and no layer is read that the features do not read), keeping the rows
//! the stream yields; pair them with the store's cell IDs (`select`, `pull_features`); give
//! the cell and feature IDs and counts of the plan's output from the plan when it knows
//! them (no filter on data), and by running the plan otherwise; list the feature names
//! the plan resolves (`features`, metadata only); show the first rows of the plan's
//! cell table from the store's tables alone (`peek`, task 8.3); read the scanned
//! store's `provenance.json` (`metadata`).
//! Does not: write anything (no temporary store, but for an aggregate staged before a
//! run, task 6.19), read a layer outside the features
//! leaves, or decide how a name resolves (`cytoplex_core::Resolver` does).

use std::sync::Arc;

use cytoplex_core::{
    Axis, BinaryOp, CellExpr, ColumnDtype, ExprNode, FeatureExpr, FeatureQcMetric, Literal,
    QcMetric, Source,
};
use cytoplex_error::CytoplexError;
use cytoplex_exec::{ExecuteOptions, Features, Pipeline, scan_source};
use cytoplex_plan::{Aggregate, Columns, JoinedValues, Member, Output, Plan, Returned, Scan};
use cytoplex_store::{AtlasSource, TableAxis};
use polars::prelude::{
    Column, DataFrame, DataType, FrozenCategories, IntoColumn, NamedFrom, Series,
};
use pyo3::exceptions::{PyRecursionError, PyValueError};
use pyo3::prelude::*;

use crate::dsb::or_not_finite;
use crate::errors::to_py_err;
use crate::handoff;
use crate::run::run_with;
use crate::stage::{Staged, stage};
use crate::terminal::{self, Limit, invalid};

/// The prefix of the hidden columns a feature-access call computes. Never written: the
/// columns live only in the plan the call builds and runs.
const HIDDEN: &str = "__cytoplex_feature_";

/// A terminal's shared arguments, as the Python methods take them.
#[derive(Clone, Copy)]
pub struct RunArgs<'a, 'py> {
    /// `memory_limit`: as `Atlas.collect` takes it.
    pub memory_limit: Option<&'a Bound<'py, PyAny>>,
    /// `threads`: `None` for one per CPU core.
    pub threads: Option<&'a Bound<'py, PyAny>>,
    /// `progress`: a callable or `None`.
    pub progress: Option<&'a Bound<'py, PyAny>>,
}

impl RunArgs<'_, '_> {
    /// Check the arguments of a call that runs nothing and returns `result` bytes
    /// (`CP-E215`, `CP-E401`), so they mean the same on every plan.
    fn check(&self, py: Python<'_>, function: &str, result: u64) -> PyResult<()> {
        terminal::check_unrun(
            py,
            function,
            self.memory_limit,
            self.threads,
            self.progress,
            result,
        )
    }
}

/// What a run of an output kept: the store position of each cell row, in stream order,
/// the hidden cell columns read, and the features present (when the plan changes them or
/// computes feature columns).
struct Streamed {
    cells: Vec<u64>,
    columns: Vec<DataFrame>,
    features: Option<Features>,
    /// The plan that ran: the one given, or rebased onto the store an aggregate wrote
    /// (task 6.19; positions and features refer to its store), with that store kept.
    staged: Staged,
    /// What the run and its stages take beside later stages of the call.
    memory: u64,
}

/// Run `plan`, reading only `reads`, keeping the cell positions, the cell columns in
/// `reads` and the features present. The memory limit holds the run beside `returned`.
fn stream(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    reads: Vec<Member>,
    args: RunArgs<'_, '_>,
    returned: &Returned,
) -> PyResult<Streamed> {
    let limit = args.memory_limit.into();
    stream_within(py, function, plan, reads, args, returned, limit)
}

/// [`stream`] with `limit` for the memory limit.
fn stream_within<'a, 'py: 'a>(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    reads: Vec<Member>,
    args: RunArgs<'_, '_>,
    returned: &Returned,
    limit: Limit<'a, 'py>,
) -> PyResult<Streamed> {
    let result = returned.memory(plan);
    let names: Vec<String> = reads
        .iter()
        .filter_map(|member| match member {
            Member::CellColumn(name) => Some(name.clone()),
            _ => None,
        })
        .collect();
    // An aggregated atlas runs on the store its aggregation writes (task 6.19).
    let output = Output::members(plan, reads).map_err(|error| to_py_err(py, &error))?;
    let staged = stage(
        py,
        function,
        plan,
        Some((&output, result)),
        limit,
        args.threads,
        args.progress,
    )?;
    let plan = &staged.plan;
    let store = plan.root().source().to_owned();
    let output = output
        .with_plan(plan)
        .map_err(|error| to_py_err(py, &error))?;
    let run = terminal::output_run_arguments(
        py,
        function,
        output,
        staged.limit,
        args.threads,
        args.progress,
        result,
    )?;
    let streamed = run_with(
        py,
        &run.physical,
        run.threads,
        args.progress,
        move |pipeline: &Pipeline, options: ExecuteOptions| {
            let mut stream = pipeline.run(options)?;
            let mut cells = Vec::new();
            let mut columns = Vec::new();
            while let Some(block) = stream.next() {
                let mut block = block?;
                cells.extend_from_slice(&block.cells);
                if !names.is_empty() {
                    let frame = std::mem::take(&mut block.columns);
                    columns.push(frame.select(names.iter().map(String::as_str)).map_err(
                        |error| CytoplexError::CorruptTable {
                            path: store.clone(),
                            problem: format!("a computed column is missing: {error}"),
                        },
                    )?);
                }
                stream.recycle(block);
            }
            Ok((cells, columns, stream.features().cloned()))
        },
    )?;
    let (cells, columns, features) = streamed;
    let memory = run.stage_memory().saturating_add(staged.memory);
    Ok(Streamed {
        memory,
        cells,
        columns,
        features,
        staged,
    })
}

/// The scanned store or `.h5ad` file, after checking that its schema is still the one
/// the plan read (`CP-E127` otherwise, as 7.3's terminals).
fn checked_source(py: Python<'_>, plan: &Plan) -> PyResult<AtlasSource> {
    let root = plan.root();
    let source = scan_source(root);
    py.detach(|| source.check_schema(root.schema()))
        .map_err(|error| to_py_err(py, &error))?;
    Ok(source)
}

/// The cell IDs of the store at the store positions `cells`.
fn cell_ids_at(py: Python<'_>, plan: &Plan, cells: &[u64]) -> PyResult<Vec<String>> {
    let source = checked_source(py, plan)?;
    let n_cells = plan.root().schema().n_cells;
    let ids = py
        .detach(|| source.ids(TableAxis::Cells, n_cells))
        .map_err(|error| to_py_err(py, &error))?;
    Ok(cells
        .iter()
        .map(|&position| ids[position as usize].clone())
        .collect())
}

/// Every cell ID of the store, in store order.
fn all_cell_ids(py: Python<'_>, plan: &Plan) -> PyResult<Vec<String>> {
    let source = checked_source(py, plan)?;
    let n_cells = plan.root().schema().n_cells;
    py.detach(|| source.ids(TableAxis::Cells, n_cells))
        .map_err(|error| to_py_err(py, &error))
}

/// The hidden name of feature `index`.
fn hidden(index: usize) -> String {
    format!("{HIDDEN}{index}")
}

/// `CP-E215` for `function`'s argument `parameter`.
pub(crate) fn refuse(
    py: Python<'_>,
    function: &str,
    parameter: &str,
    value: &str,
    problem: &str,
    accepted: &str,
) -> PyErr {
    to_py_err(
        py,
        &invalid(function, parameter, value.to_owned(), problem, accepted),
    )
}

/// The cell columns `named` (output name, expression) of `plan`'s output as a frame:
/// `cell_id` first, then one column per feature, in the order given, each named as
/// given. Names must be distinct and not `cell_id` (`CP-E215`).
pub fn select_cells<'py>(
    py: Python<'py>,
    function: &str,
    plan: &Arc<Plan>,
    parameter: &str,
    named: Vec<(String, CellExpr)>,
    args: RunArgs<'_, 'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let frame = cell_frame(py, function, plan, parameter, named, args, None)?;
    handoff::to_polars(py, frame)
}

/// One cell feature of `plan`'s output as a Polars `Series` named `name`.
pub fn pull_cells<'py>(
    py: Python<'py>,
    function: &str,
    plan: &Arc<Plan>,
    name: String,
    expression: CellExpr,
    args: RunArgs<'_, 'py>,
) -> PyResult<Bound<'py, PyAny>> {
    // The frame's column name is not the output name: `pull("cell_id")` is fine.
    let frame = cell_frame(
        py,
        function,
        plan,
        "feature",
        vec![("value".to_owned(), expression)],
        args,
        None,
    )?;
    let values = frame
        .column("value")
        .map_err(|error| polars_error(py, plan, &error))?
        .clone()
        .with_name(name.as_str().into());
    let frame = DataFrame::new_infer_height(vec![values])
        .map_err(|error| polars_error(py, plan, &error))?;
    handoff::to_polars(py, frame)?.call_method1("to_series", (0,))
}

/// One feature expression of `plan`'s output as a Polars `Series` named `name`, one row per
/// feature present, in the plan's feature order.
pub fn pull_features_column<'py>(
    py: Python<'py>,
    function: &str,
    plan: &Arc<Plan>,
    name: String,
    expression: FeatureExpr,
    args: RunArgs<'_, 'py>,
) -> PyResult<Bound<'py, PyAny>> {
    let column = hidden(0);
    let resolved = plan
        .resolve(&expression)
        .map_err(|error| to_py_err(py, &error))?;
    let computed = plan
        .with_features([(column.clone(), resolved)])
        .map_err(|error| to_py_err(py, &error))?;
    let streamed = stream(
        py,
        function,
        &computed,
        vec![Member::FeatureColumn(column.clone())],
        args,
        &Returned::Columns(Axis::Features, 1),
    )?;
    let Some(features) = streamed.features else {
        // A `with_features` step always streams its feature table; a missing one is a bug.
        let error = CytoplexError::CorruptTable {
            path: plan.root().source().to_owned(),
            problem: "the run gave no feature table for a computed feature column".to_owned(),
        };
        return Err(to_py_err(py, &error));
    };
    let values = features
        .table()
        .column(&column)
        .map_err(|error| polars_error(py, plan, &error))?
        .clone()
        .with_name(name.as_str().into());
    let frame = DataFrame::new_infer_height(vec![values])
        .map_err(|error| polars_error(py, plan, &error))?;
    handoff::to_polars(py, frame)?.call_method1("to_series", (0,))
}

/// The ambient profile of a raw matrix (issue #39): each feature's counts in the droplets
/// of `plan` with at least one count and fewer than `max_counts`, and its fraction of them.
pub fn ambient_profile<'py>(
    py: Python<'py>,
    function: &str,
    plan: &Arc<Plan>,
    layer: Option<String>,
    max_counts: f64,
    args: RunArgs<'_, 'py>,
) -> PyResult<Bound<'py, PyAny>> {
    // Polars orders NaN above every number, so every droplet would pass.
    if max_counts.is_nan() || max_counts <= 0.0 {
        return Err(refuse(
            py,
            function,
            "max_counts",
            &max_counts.to_string(),
            "an empty droplet has at least one count and fewer than this",
            "a float above 0, such as 100",
        ));
    }
    let column = hidden(0);
    let computed = (|| {
        let total = CellExpr::qc(layer.clone(), QcMetric::TotalCounts)?;
        let some = CellExpr::binary(total.clone(), BinaryOp::Gt, Literal::Float(0.0))?;
        let few = CellExpr::binary(total.clone(), BinaryOp::Lt, Literal::Float(max_counts))?;
        let empty = CellExpr::binary(some, BinaryOp::And, few)?;
        let empty = plan.filter_cells(&or_not_finite(&empty, &total)?)?;
        let counts = FeatureExpr::qc(layer.clone(), FeatureQcMetric::TotalCounts);
        let counts = empty.resolve(&counts)?;
        empty.with_features([(column.clone(), counts)])
    })()
    .map_err(|error| to_py_err(py, &error))?;
    let streamed = stream(
        py,
        function,
        &computed,
        vec![Member::FeatureColumn(column.clone())],
        args,
        &Returned::Columns(Axis::Features, 1),
    )?;
    let ids = present_features(&streamed.staged.plan, streamed.features.as_ref());
    let counts = match &streamed.features {
        Some(features) => features
            .table()
            .column(&column)
            .and_then(|counts| counts.cast(&DataType::Float64))
            .map_err(|error| polars_error(py, plan, &error))?,
        // Never for a plan with `with_features`.
        None => Series::new_empty(column.as_str().into(), &DataType::Float64).into_column(),
    };
    let values = (counts.f64()).map_err(|error| polars_error(py, plan, &error))?;
    if let Some(at) = values
        .iter()
        .position(|sum| !sum.is_some_and(f64::is_finite))
    {
        let layer = layer
            .as_deref()
            .or(plan.default_layer())
            .unwrap_or_default();
        let problem = format!(
            "feature '{}' holds a value that is NaN or infinite",
            ids[at]
        );
        let accepted = "a layer of finite values, such as the raw counts";
        let value = format!("'{layer}'");
        return Err(refuse(py, function, "layer", &value, &problem, accepted));
    }
    let total = (counts.as_materialized_series())
        .sum::<f64>()
        .map_err(|error| polars_error(py, plan, &error))?;
    if total <= 0.0 || total.is_nan() {
        return Err(refuse(
            py,
            function,
            "max_counts",
            &max_counts.to_string(),
            "no droplet has at least one count and fewer than this",
            "a scan of the raw (unfiltered) matrix, or a larger max_counts",
        ));
    }
    let fractions = &counts / total;
    let frame = DataFrame::new_infer_height(vec![
        Series::new("feature_id".into(), ids).into_column(),
        counts.with_name("counts".into()),
        fractions.with_name("fraction".into()),
    ])
    .map_err(|error| polars_error(py, plan, &error))?;
    handoff::to_polars(py, frame)
}

/// `cell_id` and the `named` cell features of `plan`'s output, as a Rust frame: every
/// cell, or with a `limit` the first `limit` cells. The run is whole either way: a check
/// made at its end (`take_cells` of a cell that a filter removed) still fires.
fn cell_frame(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    parameter: &str,
    named: Vec<(String, CellExpr)>,
    args: RunArgs<'_, '_>,
    limit: Option<usize>,
) -> PyResult<DataFrame> {
    if named.is_empty() {
        return Err(refuse(
            py,
            function,
            parameter,
            "()",
            "no feature is given",
            "one or more",
        ));
    }
    let mut names: Vec<String> = Vec::with_capacity(named.len());
    for (name, _) in &named {
        if name == "cell_id" || names.contains(name) {
            let problem = if name == "cell_id" {
                "'cell_id' is the ID column, which comes first already"
            } else {
                "the name is given twice"
            };
            return Err(refuse(
                py,
                function,
                parameter,
                &format!("'{name}'"),
                problem,
                "distinct output names other than 'cell_id'",
            ));
        }
        names.push(name.clone());
    }
    // Resolve each feature against the plan first: errors then quote the feature, not
    // a hidden column (R6; the stored expression names everything in full).
    let mut columns = Vec::with_capacity(named.len());
    for (index, (_, expression)) in named.into_iter().enumerate() {
        let resolved = plan
            .resolve(&expression)
            .map_err(|error| to_py_err(py, &error))?;
        columns.push((hidden(index), resolved));
    }
    let hidden_names: Vec<String> = columns.iter().map(|(name, _)| name.clone()).collect();
    let computed = plan
        .with_cells(columns)
        .map_err(|error| to_py_err(py, &error))?;
    let reads = hidden_names
        .iter()
        .map(|name| Member::CellColumn(name.clone()))
        .collect();
    let streamed = stream(
        py,
        function,
        &computed,
        reads,
        args,
        &Returned::Columns(Axis::Cells, names.len()),
    )?;
    let kept = limit.map_or(streamed.cells.len(), |limit| {
        streamed.cells.len().min(limit)
    });
    let ids = cell_ids_at(py, &streamed.staged.plan, &streamed.cells[..kept])?;
    // A replayed collect's store holds the categories of the labels it wrote (issue #26).
    let built = match computed.root().collected() {
        Some(_) => &streamed.staged.plan,
        None => &computed,
    };
    let mut frame_columns: Vec<Column> = Vec::with_capacity(names.len() + 1);
    frame_columns.push(Series::new("cell_id".into(), ids).into_column());
    for (hidden_name, name) in hidden_names.iter().zip(&names) {
        let values = column_values(py, built, &streamed.columns, hidden_name)?;
        let values = if kept < values.len() {
            values.head(Some(kept))
        } else {
            values
        };
        frame_columns.push(values.with_name(name.as_str().into()).into_column());
    }
    DataFrame::new_infer_height(frame_columns).map_err(|error| polars_error(py, plan, &error))
}

/// Column `name` of every streamed block, in stream order; an empty column of the
/// declared dtype when nothing streamed, an `Enum` with the categories of the stored
/// column it reads (issue 19). Labels the plan computes (`leiden`, `metacells`) have no
/// category then: only a run that yields cells gives them. `plan` is the plan as built,
/// before an aggregate is staged.
fn column_values(
    py: Python<'_>,
    plan: &Arc<Plan>,
    blocks: &[DataFrame],
    name: &str,
) -> PyResult<Series> {
    let mut parts = blocks.iter().map(|frame| frame.column(name));
    let Some(first) = parts.next() else {
        let dtype = empty_column_dtype(py, plan, name)?;
        return Ok(Series::new_empty(name.into(), &dtype));
    };
    let mut values = first
        .map_err(|error| polars_error(py, plan, &error))?
        .as_materialized_series()
        .clone();
    for part in parts {
        let part = part.map_err(|error| polars_error(py, plan, &error))?;
        values
            .append(part.as_materialized_series())
            .map_err(|error| polars_error(py, plan, &error))?;
    }
    Ok(values)
}

/// The Polars dtype of cell column `name` of `plan`'s output when no block streamed.
fn empty_column_dtype(py: Python<'_>, plan: &Plan, name: &str) -> PyResult<DataType> {
    use ColumnDtype as D;
    let declared = plan
        .schema()
        .cells
        .columns
        .iter()
        .find(|column| column.name == name)
        .map(|column| column.dtype);
    Ok(match declared {
        None => DataType::Null,
        Some(D::Boolean) => DataType::Boolean,
        Some(D::Int8) => DataType::Int8,
        Some(D::Int16) => DataType::Int16,
        Some(D::Int32) => DataType::Int32,
        Some(D::Int64) => DataType::Int64,
        Some(D::UInt8) => DataType::UInt8,
        Some(D::UInt16) => DataType::UInt16,
        Some(D::UInt32) => DataType::UInt32,
        Some(D::UInt64) => DataType::UInt64,
        Some(D::Float32) => DataType::Float32,
        Some(D::Float64) => DataType::Float64,
        Some(D::String) => DataType::String,
        // Labels no cell has: no category either, as `cells.to_polars()` gives them.
        Some(D::Enum {
            n_categories: None, ..
        }) => no_categories(py, plan)?,
        // The schema holds the number of categories, not the categories.
        Some(D::Enum { .. }) => {
            let (root, stored) = match stored_column(plan, name) {
                StoredLabels::Column(root, stored) => (root, stored),
                StoredLabels::Joined(categories) => {
                    return FrozenCategories::new(categories.iter().map(String::as_str))
                        .map(DataType::from_frozen_categories)
                        .map_err(|error| polars_error(py, plan, &error));
                }
            };
            let columns = &root.schema().cells.columns;
            if !columns.iter().any(|column| column.name == stored) {
                // Labels computed below a replayed collect that an aggregate grouped.
                return no_categories(py, plan);
            }
            py.detach(|| {
                scan_source(root).table_column(TableAxis::Cells, stored, root.schema().n_cells)
            })
            .map_err(|error| to_py_err(py, &error))?
            .dtype()
            .clone()
        }
    })
}

/// An `Enum` without categories.
fn no_categories(py: Python<'_>, plan: &Plan) -> PyResult<DataType> {
    FrozenCategories::new(std::iter::empty::<&str>())
        .map(DataType::from_frozen_categories)
        .map_err(|error| polars_error(py, plan, &error))
}

/// Where the categories of an `Enum` cell column are.
enum StoredLabels<'p> {
    /// In this column of the scanned store.
    Column(&'p Scan, &'p str),
    /// In the plan: a `join_cells` gave the column (issue #21).
    Joined(&'p [String]),
}

/// The stored cell column that `plan`'s `Enum` column `name` holds the values of, and
/// the scan of its store. A step declares an `Enum` with a number of categories only for
/// a plain read of another one
/// (`cytoplex_plan::column_dtype`), so each `with_cells` that computes the column names
/// the one it reads. An aggregate keeps the columns it groups by, so the walk goes on in
/// its input: the temporary store it is staged to has no categories for a computed
/// column when no cell is left. A replayed collect below it keeps every column of its own
/// input (issue #26), whose store is gone by then.
fn stored_column<'p>(mut plan: &'p Plan, mut name: &'p str) -> StoredLabels<'p> {
    loop {
        for node in plan.nodes() {
            if let Plan::JoinTable(join) = node
                && join.params().axis() == Axis::Cells
                && let Some(column) = join.params().columns().iter().find(|c| c.name == name)
                && let JoinedValues::Enum { categories, .. } = &column.values
            {
                return StoredLabels::Joined(categories);
            }
            if let Plan::WithColumns(step) = node
                && let Columns::Cells(columns) = step.params().columns()
                && let Some((_, expression)) = columns.iter().find(|(column, _)| column == name)
                && let ExprNode::Source(
                    Source::Column { name: read } | Source::Recompute { name: read },
                ) = &**expression.node()
            {
                name = read;
            }
        }
        let root = plan.root();
        match root.aggregated().map(Aggregate::input).or(root.collected()) {
            Some(input) => plan = input,
            None => return StoredLabels::Column(root, name),
        }
    }
}

/// A Polars error while assembling a result: a cytoplex bug or a corrupt table
/// (`CP-E113`).
pub(crate) fn polars_error(
    py: Python<'_>,
    plan: &Plan,
    error: &polars::prelude::PolarsError,
) -> PyErr {
    let error = CytoplexError::CorruptTable {
        path: plan.root().source().to_owned(),
        problem: format!("assembling a feature-access result failed: {error}"),
    };
    to_py_err(py, &error)
}

/// The first `n` rows of `plan`'s cell table (`cell_id`, then every cell column in
/// table order that is not stale), read from the store's tables alone (task 8.3):
/// `Plan::peek_output` refuses a plan whose cell table needs a layer, an embedding or a
/// graph (`CP-E219`), and the whole (tables-only) run is cut to `n` cells.
pub fn peek<'py>(py: Python<'py>, plan: &Arc<Plan>, n: usize) -> PyResult<Bound<'py, PyAny>> {
    plan.peek_output().map_err(|error| to_py_err(py, &error))?;
    // Before the tables are read: a replaced store is `CP-E127`, not a corrupt table.
    checked_source(py, plan)?;
    let args = RunArgs {
        memory_limit: None,
        threads: None,
        progress: None,
    };
    // Each column is read as `select` reads a stored or computed cell column. A stored
    // column a step made stale is left out, as the sinks and `cells.to_polars()` do.
    let mut named: Vec<(String, CellExpr)> = Vec::new();
    for column in &plan.schema().cells.columns {
        if column.name == "cell_id" {
            continue;
        }
        let expression = CellExpr::column(column.name.clone());
        match plan.resolve(&expression) {
            Ok(_) => named.push((column.name.clone(), expression)),
            Err(CytoplexError::StaleColumn { .. }) => {}
            Err(error) => return Err(to_py_err(py, &error)),
        }
    }
    let frame = if named.is_empty() {
        let streamed = stream(
            py,
            "peek",
            plan,
            Vec::new(),
            args,
            &Returned::Columns(Axis::Cells, 0),
        )?;
        let kept = streamed.cells.len().min(n);
        let ids = cell_ids_at(py, plan, &streamed.cells[..kept])?;
        DataFrame::new_infer_height(vec![Series::new("cell_id".into(), ids).into_column()])
            .map_err(|error| polars_error(py, plan, &error))?
    } else {
        cell_frame(py, "peek", plan, "n", named, args, Some(n))?
    };
    handoff::to_polars(py, frame)
}

/// The cell IDs of `plan`'s output, in order: the store's when no step changes the
/// cells (read in place, nothing runs), else from a run of the plan. The store of a
/// replayed collect does not exist before a run writes it (issue #26).
pub fn cell_ids(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    args: RunArgs<'_, '_>,
) -> PyResult<Vec<String>> {
    cell_ids_staged(py, function, plan, args, args.memory_limit.into()).map(|(ids, _)| ids)
}

/// [`cell_ids`] as one stage of a call, with what the stages before it leave of the memory
/// limit; also what this one takes beside the later ones, the IDs included.
pub fn cell_ids_staged<'a, 'py: 'a>(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    args: RunArgs<'_, '_>,
    limit: Limit<'a, 'py>,
) -> PyResult<(Vec<String>, u64)> {
    let returned = Returned::Columns(Axis::Cells, 0);
    let result = returned.memory(plan);
    if plan.cell_axis_changed_by().is_none() && plan.root().is_stored() {
        terminal::check_unrun(py, function, limit, args.threads, args.progress, result)?;
        return Ok((all_cell_ids(py, plan)?, result));
    }
    let streamed = stream_within(py, function, plan, Vec::new(), args, &returned, limit)?;
    let ids = cell_ids_at(py, &streamed.staged.plan, &streamed.cells)?;
    Ok((ids, streamed.memory))
}

/// The cell IDs and the feature IDs of `plan`'s output, as [`cell_ids_staged`] gives the
/// first; one run at most.
pub(crate) fn axis_ids_staged<'a, 'py: 'a>(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    args: RunArgs<'_, '_>,
    limit: Limit<'a, 'py>,
) -> PyResult<(Vec<String>, Vec<String>, u64)> {
    if plan.output_schema().axis_len(Axis::Features).is_some() {
        let (cells, memory) = cell_ids_staged(py, function, plan, args, limit)?;
        return Ok((cells, plan.features().to_vec(), memory));
    }
    let returned = Returned::Columns(Axis::Cells, 0);
    let streamed = stream_within(py, function, plan, Vec::new(), args, &returned, limit)?;
    let cells = cell_ids_at(py, &streamed.staged.plan, &streamed.cells)?;
    let features = present_features(&streamed.staged.plan, streamed.features.as_ref());
    Ok((cells, features, streamed.memory))
}

/// The feature IDs of `plan`'s output, in order: from the plan when it knows them (no
/// filter on data; nothing is read), else from a run of the plan.
pub fn feature_ids(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    args: RunArgs<'_, '_>,
) -> PyResult<Vec<String>> {
    let returned = Returned::Columns(Axis::Features, 0);
    if plan.output_schema().n_features().is_some() {
        args.check(py, function, returned.memory(plan))?;
        return Ok(plan.features().to_vec());
    }
    let streamed = stream(py, function, plan, Vec::new(), args, &returned)?;
    Ok(present_features(
        &streamed.staged.plan,
        streamed.features.as_ref(),
    ))
}

/// The IDs of the features a run left present (`None`: every feature of the store).
pub(crate) fn present_features(plan: &Plan, features: Option<&Features>) -> Vec<String> {
    let ordered = plan.root().feature_ids().ordered();
    match features {
        None => ordered.to_vec(),
        Some(features) => features
            .positions()
            .iter()
            .map(|&position| ordered[position as usize].clone())
            .collect(),
    }
}

/// The number of cells (`Axis::Cells`) or features of `plan`'s output: from the plan when
/// it knows it, else from a run of the plan.
pub fn count(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    axis: Axis,
    args: RunArgs<'_, '_>,
) -> PyResult<u64> {
    count_within(py, function, plan, axis, args, args.memory_limit.into())
}

/// [`count`] with `limit` for the memory limit.
pub(crate) fn count_within<'a, 'py: 'a>(
    py: Python<'_>,
    function: &str,
    plan: &Arc<Plan>,
    axis: Axis,
    args: RunArgs<'_, '_>,
    limit: Limit<'a, 'py>,
) -> PyResult<u64> {
    if let Some(known) = plan.output_schema().axis_len(axis) {
        args.check(py, function, 0)?;
        return Ok(known);
    }
    // The run keeps the position of each cell it streams.
    let returned = Returned::Columns(Axis::Cells, 0);
    let streamed = stream_within(py, function, plan, Vec::new(), args, &returned, limit)?;
    Ok(match axis {
        Axis::Cells => streamed.cells.len() as u64,
        Axis::Features => streamed.features.as_ref().map_or(
            streamed.staged.plan.root().schema().n_features,
            |features| features.len() as u64,
        ),
    })
}

/// The names `plan` resolves for a cell, as a frame (`name`, `kind`, `symbol`): every
/// cell column (`meta:<column>`), every feature of every layer that may remain
/// (`<layer>:<feature_id>`, with its symbol), and every component of every cell embedding
/// (`<embedding>:<component>`). Metadata only.
pub fn names(plan: &Plan) -> Result<DataFrame, polars::prelude::PolarsError> {
    let schema = plan.schema();
    let mut names: Vec<String> = Vec::new();
    let mut kinds: Vec<&str> = Vec::new();
    let mut symbols: Vec<Option<String>> = Vec::new();
    for column in &schema.cells.columns {
        names.push(format!("meta:{}", column.name));
        kinds.push("cell column");
        symbols.push(None);
    }
    let feature_ids = plan.root().feature_ids();
    let symbol_of: std::collections::HashMap<&str, &str> = feature_ids
        .symbols()
        .map(|symbols| {
            feature_ids
                .ordered()
                .iter()
                .zip(symbols)
                .filter_map(|(id, symbol)| symbol.map(|symbol| (id.as_str(), symbol)))
                .collect()
        })
        .unwrap_or_default();
    let removed = plan.removed_features();
    for layer in &schema.layers {
        for feature in plan.features() {
            if removed.removed_by(feature).is_some() {
                continue;
            }
            names.push(format!("{}:{feature}", layer.name));
            kinds.push("feature");
            symbols.push(
                symbol_of
                    .get(feature.as_str())
                    .map(|symbol| (*symbol).to_owned()),
            );
        }
    }
    for embedding in schema
        .embeddings
        .iter()
        .filter(|embedding| embedding.axis == Axis::Cells)
    {
        for component in 0..embedding.width {
            names.push(format!("{}:{component}", embedding.name));
            kinds.push("embedding component");
            symbols.push(None);
        }
    }
    DataFrame::new_infer_height(vec![
        Series::new("name".into(), names).into_column(),
        Series::new("kind".into(), kinds).into_column(),
        Series::new("symbol".into(), symbols).into_column(),
    ])
}

/// The scanned store's `provenance.json` (format.md section 9), parsed by Python's
/// `json`.
///
/// # Errors
/// `CP-E110` if the file cannot be read (an AnnData has none), `CP-E304` if it is
/// not JSON, `CP-E127` if the store was replaced since the scan.
pub fn provenance<'py>(py: Python<'py>, plan: &Plan) -> PyResult<Bound<'py, PyAny>> {
    let source = scan_source(plan.root());
    if source.h5ad().is_some() {
        let error = CytoplexError::StoreIo {
            operation: "read provenance.json".to_owned(),
            path: plan.root().source().to_owned(),
            detail: "it is an .h5ad file or AnnData .zarr folder, which has no provenance.json; only a cytoplex store has"
                .to_owned(),
        };
        return Err(to_py_err(py, &error));
    }
    let path = source.path().join("provenance.json");
    let text = py
        .detach(|| {
            String::from_utf8(source.provenance()?).map_err(|error| CytoplexError::StoreIo {
                operation: "read provenance.json".to_owned(),
                path: path.display().to_string(),
                detail: error.to_string(),
            })
        })
        .map_err(|error| to_py_err(py, &error))?;
    py.import("json")?
        .call_method1("loads", (text,))
        .map_err(|error| {
            // `json.JSONDecodeError` is a `ValueError`; nesting too deep to parse is a
            // `RecursionError`. Anything else is not the file's.
            if !error.is_instance_of::<PyValueError>(py)
                && !error.is_instance_of::<PyRecursionError>(py)
            {
                return error;
            }
            let error = CytoplexError::NoProvenancePlan {
                store: plan.root().source().to_owned(),
                problem: format!("{} is not JSON ({})", path.display(), error.value(py)),
            };
            to_py_err(py, &error)
        })
}
